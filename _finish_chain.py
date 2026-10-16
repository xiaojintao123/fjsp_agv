# -*- coding: utf-8 -*-
"""
训练收尾链（后台常驻）：

  1. 记录当前正在跑的 _train_caliber.py 训练进程；
  2. 轮询等待它们全部退出（或超时）；
  3. 汇总各实验日志的最终指标；
  4. 生成次日可直接阅读的结果文件 _RESULTS_READY.md（+ _results_ready.json）。

本脚本自身只读日志、不触发任何训练/评估，可安全反复运行。
"""

import datetime
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(ROOT, "logs_sweep")
CHAIN_LOG = os.path.join(LOG_DIR, "_finish_chain.log")
# 输出文件名前缀可用 CHAIN_OUT 覆盖，避免新一轮汇总覆盖上一轮已达标的结果文件
OUT_PREFIX = os.environ.get("CHAIN_OUT", "_RESULTS_READY")
OUT_MD = os.path.join(ROOT, OUT_PREFIX + ".md")
OUT_JSON = os.path.join(ROOT, OUT_PREFIX + ".json")

POLL_SEC = 60          # 轮询间隔
SETTLE_SEC = 30        # 进程退出后等待落盘的缓冲
MAX_HOURS = 24.0       # 最长等待（本轮 BD0/BD2 实际跑了约 16 小时，12 小时上限不够）
EMPTY_STRIKES = 2      # 连续多少次"无训练进程"才判定结束（防抖动）

# 关机前（2026-10-15 23:15）手动记录的快照，用于对比增量
BASELINE_TIME = "2026-10-15 23:15"
BASELINE = {
    "eL0": {"ep": 2860, "total": 3000, "best": 5341,  "entropy": "0.03/0.25/1.84"},
    "eL1": {"ep": 2860, "total": 3000, "best": 6678,  "entropy": "0.03/0.30/1.87"},
    "eM":  {"ep": 2580, "total": 3000, "best": 11180, "entropy": "0.03/0.25/1.80"},
    "BD0": {"ep": 840,  "total": 1500, "best": 11616, "entropy": "0.03/0.26/1.92"},
    "BD2": {"ep": 850,  "total": 1500, "best": 7937,  "entropy": "0.03/0.26/1.85"},
}

# 进程查询：只用单引号，避免 PowerShell 与 subprocess 的引号地狱
PS_PROC_QUERY = (
    "Get-CimInstance Win32_Process | "
    "Where-Object { $_.Name -eq 'python.exe' -or $_.Name -eq 'pythonw.exe' } | "
    "ForEach-Object { '{0}||{1}' -f $_.ProcessId, $_.CommandLine }"
)

RE_PROGRESS = re.compile(
    r"^\s*ep\s+(\d+)/(\d+)\s+TTC近10平均=\s*(-?\d+)\s+最佳=\s*(-?\d+)"
    r"\s+决策=(\d+)\s+更新=(\d+)\s+策略熵\(task/machine/agv\)=([\d.]+)/([\d.]+)/([\d.]+)"
)
RE_HOLDOUT = re.compile(r"留出评估\(前4个实例, 确定性\): 平均=\s*(-?\d+)\s*\[([^\]]*)\]")
RE_SELECT_BEST = re.compile(r"周期评估的历史最优:\s*(-?\d+)\s*\(ep(\d+)\)")
RE_SAVED = re.compile(r"已保存权重\s*->\s*(.+)")
RE_TAG = re.compile(r"tag=([A-Za-z0-9_.\-]+)")
RE_SUFFIX = re.compile(r"--tag-suffix\s+([A-Za-z0-9_\-]+)")
RE_TRACEBACK = re.compile(r"Traceback \(most recent call last\)|^\s*\w*Error:")

FALLBACK_MAP = {"eL0": "swL0", "eL1": "swL1", "eM": "swM", "BD0": "swBD0", "BD2": "swBD2"}


# ---------------------------------------------------------------- 基础工具
def log(msg):
    line = "[{0}] {1}".format(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), msg)
    try:
        print(line, flush=True)
    except Exception:
        pass
    try:
        os.makedirs(LOG_DIR, exist_ok=True)
        with open(CHAIN_LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def read_text(path):
    for enc in ("utf-8-sig", "utf-8", "gbk"):
        try:
            with open(path, "r", encoding=enc) as f:
                return f.read()
        except (UnicodeDecodeError, LookupError):
            continue
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def query_train_procs():
    """返回 (ok, [(pid, cmdline), ...])，ok=False 表示查询失败。"""
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", PS_PROC_QUERY],
            capture_output=True, text=True, encoding="gbk", errors="replace", timeout=180,
        )
    except Exception as e:  # pragma: no cover
        return False, [], "powershell 调用异常: {0}".format(e)
    if r.returncode != 0:
        return False, [], "powershell 退出码 {0}: {1}".format(
            r.returncode, (r.stderr or "").strip()[:200])

    me = os.getpid()
    found = []
    for ln in (r.stdout or "").splitlines():
        if "||" not in ln:
            continue
        pid_s, cmd = ln.split("||", 1)
        pid_s = pid_s.strip()
        if not pid_s.isdigit():
            continue
        if int(pid_s) == me:
            continue
        if "_train_caliber.py" not in cmd:
            continue
        found.append((int(pid_s), cmd.strip()))
    return True, found, ""


def probe_log_stem(log_path):
    """从日志头部读出 tag，用于定位模型目录。"""
    head = read_text(log_path)[:4000]
    m = RE_TAG.search(head)
    return m.group(1) if m else None


def locate_model_dir(log_stem):
    """日志 stem -> 模型目录。优先按日志头部的 tag 解析。"""
    log_path = os.path.join(LOG_DIR, log_stem + ".log")
    tag = probe_log_stem(log_path) if os.path.isfile(log_path) else None
    if tag:
        cand = os.path.join(ROOT, "models_" + tag)
        if os.path.isdir(cand):
            return cand, tag, "日志头部 tag"
        for name in os.listdir(ROOT):
            if name.startswith("models_") and name.endswith(tag):
                return os.path.join(ROOT, name), tag, "目录名后缀匹配"
    suffix = FALLBACK_MAP.get(log_stem)
    if suffix:
        for name in os.listdir(ROOT):
            if name.startswith("models_") and name.endswith("_" + suffix):
                return os.path.join(ROOT, name), None, "已知映射"
    return None, tag, "未匹配"


# ---------------------------------------------------------------- 解析日志
def parse_log(log_stem):
    path = os.path.join(LOG_DIR, log_stem + ".log")
    info = {
        "stem": log_stem,
        "log": path.replace("\\", "/"),
        "exists": os.path.isfile(path),
        "size_kb": None,
        "mtime": None,
        "ep": None,
        "total": None,
        "best": None,
        "ttc10": None,
        "entropy": None,
        "holdout_mean": None,
        "holdout_instances": None,
        "holdout_best": None,
        "holdout_best_ep": None,
        "table3": False,
        "error": False,
        "finished": False,
        "saved_to": None,
        "model_dir": None,
        "model_dir_src": None,
        "has_best_dir": False,
    }
    if not info["exists"]:
        return info

    st = os.stat(path)
    info["size_kb"] = round(st.st_size / 1024.0, 1)
    info["mtime"] = datetime.datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S")

    text = read_text(path)
    for line in text.splitlines():
        m = RE_PROGRESS.match(line)
        if m:
            info["ep"] = int(m.group(1))
            info["total"] = int(m.group(2))
            info["ttc10"] = int(m.group(3))
            info["best"] = int(m.group(4))
            info["entropy"] = "{0}/{1}/{2}".format(m.group(7), m.group(8), m.group(9))
            continue
        m = RE_HOLDOUT.search(line)
        if m:
            info["holdout_mean"] = int(m.group(1))
            info["holdout_instances"] = m.group(2).strip()
            continue
        m = RE_SELECT_BEST.search(line)
        if m:
            info["holdout_best"] = int(m.group(1))
            info["holdout_best_ep"] = int(m.group(2))
            continue
        m = RE_SAVED.search(line)
        if m:
            info["saved_to"] = m.group(1).strip()
            continue

    info["table3"] = "Table III" in text
    info["error"] = bool(RE_TRACEBACK.search(text))
    info["finished"] = bool(
        (info["ep"] is not None and info["total"] is not None and info["ep"] >= info["total"])
        or info["saved_to"]
        or info["holdout_mean"] is not None
    )

    model_dir, tag, src = locate_model_dir(log_stem)
    info["model_dir"] = model_dir.replace("\\", "/") if model_dir else None
    info["model_dir_src"] = src
    info["tag"] = tag
    if model_dir:
        info["has_best_dir"] = os.path.isdir(os.path.join(model_dir, "best"))
    return info


def agg_from_tag(tag):
    if not tag:
        return "wavg"
    m = re.search(r"legacy\d+_([A-Za-z]+?)_dis", tag)
    return m.group(1) if m else "wavg"


def status_of(info):
    if not info["exists"]:
        return "日志缺失"
    if info["error"]:
        return "报错"
    if info["finished"]:
        return "已完成"
    return "中断"


# ---------------------------------------------------------------- 报告生成
def build_report(pids, suffixes, started_at, ended_at, timed_out, parse_fail, extra_note=""):
    rows = [parse_log(stem) for stem in suffixes]
    secs = (ended_at - started_at).total_seconds()

    lines = []
    lines.append("# 训练收尾汇总（自动生成）")
    lines.append("")
    lines.append("- 生成时间：{0}".format(ended_at.strftime("%Y-%m-%d %H:%M:%S")))
    lines.append("- 链启动时间：{0}".format(started_at.strftime("%Y-%m-%d %H:%M:%S")))
    lines.append("- 监控训练进程：{0} 个（{1}）".format(
        len(pids), ", ".join("PID {0}".format(p) for p, _ in pids) or "无"))
    lines.append("- 全部退出耗时：{0}".format(
        "等待超时（{0:.1f} 小时上限）".format(MAX_HOURS) if timed_out
        else "{0} 分 {1} 秒".format(int(secs // 60), int(secs % 60))))
    lines.append("- 对比基线快照：{0}".format(BASELINE_TIME))
    lines.append("- 汇总方式：{0}".format(extra_note or "训练进程全部退出后自动汇总"))
    if timed_out:
        lines.append("- **警告**：本次汇总发生等待超时，报告中的指标可能为训练中途快照，需复核。")
    lines.append("")

    lines.append("## 结果总览")
    lines.append("")
    lines.append("| 实验 | 进度 | 状态 | 训练最佳 | 周期评估历史最优 | 留出评估(前4实例) | 策略熵 task/machine/agv |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in rows:
        prog = "{0}/{1}".format(r["ep"], r["total"]) if r["ep"] is not None else "-"
        hb = ("{0} (ep{1})".format(r["holdout_best"], r["holdout_best_ep"])
              if r["holdout_best"] is not None else "-")
        ho = "{0}".format(r["holdout_mean"]) if r["holdout_mean"] is not None else "-"
        lines.append("| {0} | {1} | {2} | {3} | {4} | {5} | {6} |".format(
            r["stem"], prog, status_of(r),
            r["best"] if r["best"] is not None else "-", hb, ho, r["entropy"] or "-"))
    lines.append("")

    lines.append("## 与基线对比（ep 增量 / 最佳值变化）")
    lines.append("")
    lines.append("| 实验 | ep 基线→现在 | 增量 | 最佳 基线→现在 | 是否改进 |")
    lines.append("|---|---|---|---|---|")
    for r in rows:
        b = BASELINE.get(r["stem"])
        if not b:
            lines.append("| {0} | - | - | - | 基线无记录 |".format(r["stem"]))
            continue
        cur_ep = r["ep"] if r["ep"] is not None else b["ep"]
        cur_best = r["best"] if r["best"] is not None else b["best"]
        delta = cur_ep - b["ep"]
        if cur_best < b["best"]:
            verdict = "改进 {0}".format(b["best"] - cur_best)
        elif cur_best == b["best"]:
            verdict = "持平"
        else:
            verdict = "变差 {0}".format(cur_best - b["best"])
        lines.append("| {0} | {1}→{2} | +{3} | {4}→{5} | {6} |".format(
            r["stem"], b["ep"], cur_ep, delta, b["best"], cur_best, verdict))
    lines.append("")

    lines.append("## 模型与日志位置")
    lines.append("")
    lines.append("| 实验 | 模型目录 | 含 best/ | 日志最后写入 | 日志大小 |")
    lines.append("|---|---|---|---|---|")
    for r in rows:
        lines.append("| {0} | {1} | {2} | {3} | {4} KB |".format(
            r["stem"],
            (r["model_dir"] or "-").replace(ROOT.replace("\\", "/") + "/", ""),
            "是" if r["has_best_dir"] else "否",
            r["mtime"] or "-", r["size_kb"] if r["size_kb"] is not None else "-"))
    lines.append("")

    lines.append("## 收尾细节")
    lines.append("")
    for r in rows:
        lines.append("### {0} —— {1}".format(r["stem"], status_of(r)))
        lines.append("")
        if r["holdout_instances"]:
            lines.append("- 留出评估实例明细：[{0}]".format(r["holdout_instances"]))
        if r["saved_to"]:
            lines.append("- 权重保存于：`{0}`".format(r["saved_to"]))
        lines.append("- Table III 自检：{0}".format("已产出" if r["table3"] else "未产出"))
        lines.append("- 日志报错：{0}".format("有（见日志）" if r["error"] else "无"))
        md = (r["model_dir"] or "").replace(ROOT.replace("\\", "/") + "/", "")
        if md:
            lines.append("- 复现/复核命令：`python _ablate_decode.py --agg {0} --no-verify {1}`".format(
                agg_from_tag(r.get("tag")), md))
        lines.append("")

    if parse_fail:
        lines.append("## 注意")
        lines.append("")
        lines.append("- 汇总期间检测到日志解析异常：{0}".format(parse_fail))
        lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("本文件由 `_finish_chain.py` 在 5 个训练进程退出后自动生成；")
    lines.append("链自身的运行记录见 `logs_sweep/_finish_chain.log`。")
    return "\n".join(lines) + "\n", rows, secs


def _collect_stems():
    """汇总范围：默认本轮 sweep 的 5 个实验；可用 CHAIN_STEMS 显式指定（逗号分隔）。"""
    env = os.environ.get("CHAIN_STEMS")
    if env:
        want = [s.strip() for s in env.split(",") if s.strip()]
        return [s for s in want if os.path.isfile(os.path.join(LOG_DIR, s + ".log"))]
    return [s for s in FALLBACK_MAP if os.path.isfile(os.path.join(LOG_DIR, s + ".log"))]


def dry_run():
    """不等待、不覆盖正式结果，用当前日志生成一份预览，便于挂链前自检。"""
    now = datetime.datetime.now()
    md, rows, secs = build_report([], _collect_stems(), now, now, False, "",
                                  "当前日志预览（未等待进程退出，不覆盖正式结果）")
    prev = os.path.join(ROOT, OUT_PREFIX + ".preview.md")
    with open(prev, "w", encoding="utf-8-sig") as f:
        f.write(md)
    print(md)
    print(">>> 预览已写入: {0}".format(prev))
    return 0


def finalize_now():
    """进程已退出后补跑一次汇总，直接覆盖正式结果文件（用于链超时后的补救）。"""
    now = datetime.datetime.now()
    log("=== 补跑汇总（--final，不等待进程）pid={0} ===".format(os.getpid()))
    ok, pids, err = query_train_procs()
    if ok and pids:
        log("警告：仍有 {0} 个训练进程在跑（{1}），结果为中途快照".format(
            len(pids), ", ".join(str(p) for p, _ in pids)))
    md, rows, secs = build_report(
        pids if ok else [], _collect_stems(), now, now, bool(ok and pids), "",
        "进程退出后补跑汇总（{0}）".format(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    with open(OUT_MD, "w", encoding="utf-8-sig") as f:
        f.write(md)
    payload = {
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "mode": "final",
        "experiments": rows,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    log("最终结果已写入：{0}".format(OUT_MD))
    for r in rows:
        log("  {0}: {1} ep={2}/{3} best={4} holdout={5}".format(
            r["stem"], status_of(r), r["ep"], r["total"], r["best"], r["holdout_mean"]))
    print(md)
    return 0


def main():
    if "--dry-run" in sys.argv:
        return dry_run()
    if "--final" in sys.argv:
        return finalize_now()

    started_at = datetime.datetime.now()
    log("=== 收尾链启动 pid={0} ===".format(os.getpid()))

    ok, pids, err = query_train_procs()
    if not ok:
        log("警告：进程查询失败（{0}），将以已知 5 个实验为汇总范围".format(err))
        pids = []
    log("检测到训练进程 {0} 个：{1}".format(
        len(pids), ", ".join(str(p) for p, _ in pids) or "无"))

    suffixes = []
    for _, cmd in pids:
        m = RE_SUFFIX.search(cmd)
        if m:
            suffixes.append(m.group(1))
    if not suffixes:
        suffixes = list(FALLBACK_MAP.values())
        log("未能从命令行取到 tag-suffix，改用已知映射：{0}".format(", ".join(suffixes)))

    # tag-suffix (swL0) -> 日志 stem（日志名可能与 suffix 不同，靠日志头部 tag 反查）
    log_stems = []
    for suf in suffixes:
        hit = None
        for fn in sorted(os.listdir(LOG_DIR)):
            if not fn.endswith(".log") or fn.startswith("_"):
                continue
            stem = fn[:-4]
            tag = probe_log_stem(os.path.join(LOG_DIR, fn))
            if tag and tag.endswith(suf):
                hit = stem
                break
        if hit is None:
            for stem, s in FALLBACK_MAP.items():
                if s == suf:
                    hit = stem
                    break
        if hit and hit not in log_stems:
            log_stems.append(hit)
            log("绑定：tag-suffix {0} -> 日志 {1}.log".format(suf, hit))
        else:
            log("警告：tag-suffix {0} 未能绑定到日志文件".format(suf))

    if not log_stems:
        log("错误：没有可汇总的日志，退出。")
        return 2

    # ---- 等待 ----
    empty_strikes = 0
    timed_out = False
    failures = 0
    while True:
        ok, cur, err = query_train_procs()
        if not ok:
            failures += 1
            log("进程查询失败（第 {0} 次）：{1}".format(failures, err))
            if failures >= 5:
                log("连续查询失败过多，改用 tasklist 兜底计数")
                try:
                    t = subprocess.run(["tasklist", "/FI", "IMAGENAME eq python.exe", "/FO", "CSV", "/NH"],
                                       capture_output=True, text=True, encoding="gbk", errors="replace", timeout=60)
                    n = len([x for x in (t.stdout or "").splitlines() if "python" in x.lower()])
                    log("tasklist 兜底：python.exe 进程数约 {0}".format(n))
                    cur = [] if n <= 1 else [(0, "_train_caliber.py?")]
                    ok = True
                except Exception as e:
                    log("tasklist 兜底也失败：{0}".format(e))
        if ok:
            if not cur:
                empty_strikes += 1
                log("未发现训练进程（连续 {0}/{1} 次）".format(empty_strikes, EMPTY_STRIKES))
                if empty_strikes >= EMPTY_STRIKES:
                    break
            else:
                if empty_strikes:
                    log("训练进程又出现，计数清零")
                empty_strikes = 0
                log("仍在训练：{0}".format(", ".join("PID {0}".format(p) for p, _ in cur)))

        if (datetime.datetime.now() - started_at).total_seconds() > MAX_HOURS * 3600:
            timed_out = True
            log("等待超过 {0} 小时上限，强制进入汇总".format(MAX_HOURS))
            break
        time.sleep(POLL_SEC)

    ended_at = datetime.datetime.now()
    log("训练进程已全部结束，等待 {0} 秒落盘后汇总".format(SETTLE_SEC))
    time.sleep(SETTLE_SEC)

    parse_fail = ""
    try:
        md, rows, secs = build_report(pids, log_stems, started_at, ended_at, timed_out, parse_fail)
        with open(OUT_MD, "w", encoding="utf-8-sig") as f:
            f.write(md)
        payload = {
            "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "chain_started_at": started_at.strftime("%Y-%m-%d %H:%M:%S"),
            "chain_finished_at": ended_at.strftime("%Y-%m-%d %H:%M:%S"),
            "waited_seconds": round(secs, 1),
            "timed_out": timed_out,
            "watched_pids": [p for p, _ in pids],
            "baseline_time": BASELINE_TIME,
            "experiments": rows,
        }
        with open(OUT_JSON, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        log("结果已写入：{0}".format(OUT_MD))
        log("机器可读结果：{0}".format(OUT_JSON))
        for r in rows:
            log("  {0}: {1} ep={2}/{3} best={4} holdout={5}".format(
                r["stem"], status_of(r), r["ep"], r["total"], r["best"], r["holdout_mean"]))
    except Exception as e:
        log("汇总失败：{0!r}".format(e))
        import traceback
        log(traceback.format_exc())
        return 3

    log("=== 收尾链结束 ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
