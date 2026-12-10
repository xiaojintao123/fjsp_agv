"""Audit and compare two bounded rollout dispatchers on the three A5 holdouts."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import sys

from rollout_b4 import A5, ROOT, b0, run_arm
from factory_worker.atomic_io import atomic_json
from research_delivery.src.scenario_grid_admission import digest, read_json


FIX = A5 / "frontier_search_fix"
B3 = A5 / "e2e3"
SPEC = ROOT / "protocol.json"
LOCK = ROOT / "lock.json"
SAFE = {"formal_test_cases_read": 0, "training_episodes": 0}


def state(phase, **data):
    atomic_json(ROOT / "status.json", {"phase": phase, **SAFE, **data})


def verify_lock():
    for name, expected in read_json(LOCK)["sha256"].items():
        b0.checked(b0.PROJECT / name, expected)
    b0.checked(b0.a4.WORKBOOK, digest(b0.a4.FROZEN))


def register():
    spec = read_json(SPEC)
    b0.a4.verify_lock()
    a5 = read_json(A5 / "decision.json")
    fix = read_json(FIX / "decision.json")
    b3 = read_json(B3 / "decision.json")
    b0.checked(A5 / "capacity_variant.xlsx", a5["workbook_sha256"])
    b0.checked(FIX / "case_freeze.json", fix["case_freeze_sha256"])
    b0.checked(FIX / "best.json", fix["best_sha256"])
    b0.checked(B3 / "lock.json", b3["lock_sha256"])
    b0.checked(B3 / "scorer/checkpoint.pt", b3["checkpoint_sha256"])
    for label, receipt in (("B0-fix", fix), ("B3", b3)):
        if receipt["formal_test_cases_read"]:
            raise RuntimeError(f"Unexpected formal-test access in {label}")
    retained = read_json(FIX / "case_freeze.json")["cases"]
    sa = read_json(FIX / "best.json")["cases"]
    if set(spec["case_seeds"]) != set(retained) or set(spec["arms"]) != {"B3", "EDD"}:
        raise RuntimeError("B4 must use exactly three registered development holdouts and two arms")
    refs = {}
    files = [
        SPEC, Path(__file__), ROOT / "rollout_b4.py", A5 / "decision.json",
        A5 / "A5.lock.json", A5 / "calibration.json", A5 / "capacity_variant.xlsx",
        A5 / "scenario_freeze.json", b0.a4.FROZEN, FIX / "decision.json",
        FIX / "case_freeze.json", FIX / "best.json", B3 / "decision.json",
        B3 / "lock.json", B3 / "scorer/checkpoint.pt",
        *(b0.PROJECT / name for name in read_json(FIX / "lock.json")["sha256"]),
    ]
    for seed in spec["case_seeds"]:
        entry = retained[seed]
        case_path = b0.PROJECT / entry["path"]
        b0.checked(case_path, entry["sha256"])
        b3_eval = B3 / "eval" / f"{seed}.json"
        priority = B3 / "scorer" / f"{seed}_priority.json"
        b0.checked(b3_eval, b3["cases"][seed]["rollout_sha256"])
        stored = read_json(b3_eval)
        b0.checked(priority, stored["prediction_sha256"])
        if (read_json(case_path)["split"] != "development" or read_json(priority)["case_sha256"] != entry["sha256"]
            or read_json(priority)["checkpoint_sha256"] != b3["checkpoint_sha256"]
            or not stored["stock_and_indexed_agree"] or sa[seed]["best_feasible"]["node_deficit"]
            or entry["original_R0_deficit"] or sa[seed]["case_sha256"] != entry["sha256"]):
            raise RuntimeError(f"B4 cannot use an invalid or unpaired evaluation case: {seed}")
        r0, teacher = entry["original_R0_TWT"], sa[seed]["best_feasible"]["twt"]
        if not teacher < r0:
            raise RuntimeError(f"B4 relative-gain target requires a positive observed SA gain: {seed}")
        refs[seed] = {
            **entry, "R0": r0, "SA": teacher, "B3": stored["result"]["twt"],
            "B3_deficit": stored["result"]["node_deficit"],
            "B3_priority_sha256": digest(priority),
            "cutoff": r0 - spec["target"]["recovered_fraction_of_R0_to_SA_gain"] * (r0 - teacher),
        }
        files.extend((case_path, b3_eval, priority))
    b0.a4.seal(LOCK, {"experiment": spec["experiment"], **SAFE, "references": refs,
                     "sha256": {p.relative_to(b0.PROJECT).as_posix(): digest(p) for p in files}})
    verify_lock()
    return spec, refs


def run_one(job):
    seed, arm, reference, spec = job
    name = f"{seed}_{arm}"
    destination = ROOT / "eval" / f"{name}.json"
    trace = ROOT / "rollout" / f"{name}.jsonl"
    if destination.exists():
        saved = read_json(destination)
        b0.checked(trace, saved["trace_sha256"])
        b0.checked(LOCK, saved["lock_sha256"])
        return name, saved
    if trace.exists():
        serial = 1
        while (trace.parent / f"{name}.interrupted_{serial}.jsonl").exists():
            serial += 1
        trace.rename(trace.parent / f"{name}.interrupted_{serial}.jsonl")
    case = b0.case_for(reference)
    priority_data = B3 / "scorer" / f"{seed}_priority.json"
    b0.checked(priority_data, reference["B3_priority_sha256"])
    with trace.open("x", encoding="utf-8") as output:
        def log(row):
            output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            output.flush()
            index = row["search_index"]
            if index == 1 or index % 10 == 0:
                print(f"B4 {name}: search={index}/120 rollouts={row['cumulative_rollouts']} "
                      f"search_seconds={row['cumulative_search_seconds']:.1f}", flush=True)
        result = run_arm(case, seed, arm, read_json(priority_data)["priority"], spec, log)
    if abs(result["curve"]["0"]["result"]["twt"] - reference["R0"]) > 1e-8:
        raise RuntimeError(f"B4 exact R0 does not match the frozen reference: {name}")
    result.update(trace_sha256=digest(trace), lock_sha256=digest(LOCK), case_sha256=reference["sha256"])
    b0.a4.seal(destination, result)
    final = result["curve"]["120"]["result"]
    print(f"B4 {name}: TWT={final['twt']:.2f} node_deficit={final['node_deficit']}", flush=True)
    return name, result


def report(spec, refs, measured):
    trials = {}
    lines = [
        "# B4 A5 有限预算 rollout 搜索", "",
        "每个候选从实际派工状态出发，强制执行候选动作后用 R0 跑到完工。"
        "按节点欠产、加权拖期、候选原排序依次择优。两种方法均保留前五候选。", "",
        "预测保留已发布的人员日历与已发生故障的维修预计时间，屏蔽未来故障及其恢复事件。"
        "物理执行用原 A5 工况和未经修改的完整事件流。0 点与最终预算均用原执行器独立复播。", "",
        "通过要求同一种候选方法在三份留出均零欠产，且收回至少 95% 的 R0 到可行 SA 的差值。"
        "SA 是本地搜索找到的可行参照解。", "",
        "| 工况 | R0 | 可行 SA | B3 静态 TWT／欠产 | 95% TWT 上限 |",
        "|---|---:|---:|---:|---:|",
    ]
    for seed, ref in refs.items():
        lines.append(f"| {seed} | {ref['R0']:,.2f} | {ref['SA']:,.2f} | "
                     f"{ref['B3']:,.2f}／{ref['B3_deficit']} | {ref['cutoff']:,.2f} |")
    lines += ["", "| 工况／候选 | 预算 | 实搜点 | rollout | 搜索墙钟秒 | TWT | 欠产 | 收回 SA 改善 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, output in sorted(measured.items()):
        ref = refs[output["seed"]]
        series = {}
        for budget in spec["curve_prefix_budgets"]:
            receipt = output["curve"][str(budget)]
            actual = receipt["result"]
            recovered = (ref["R0"] - actual["twt"]) / (ref["R0"] - ref["SA"])
            passed = actual["valid"] and actual["node_deficit"] == 0 and actual["twt"] <= ref["cutoff"] + 1e-8
            compact = {"search_points": receipt["search_points"], "rollouts": receipt["rollouts"],
                       "search_seconds": receipt["search_seconds"], "TWT": actual["twt"],
                       "node_deficit": actual["node_deficit"], "recovered_fraction": recovered, "passed": passed}
            series[str(budget)] = compact
            lines.append(f"| {name} | {budget} | {compact['search_points']} | {compact['rollouts']} | "
                         f"{compact['search_seconds']:.1f} | {compact['TWT']:,.2f} | "
                         f"{compact['node_deficit']} | {recovered:.2%} |")
        trials[name] = {
            "seed": output["seed"], "arm": output["arm"], "budgets": series,
            "first_observed_pass_budget": next((budget for budget in spec["curve_prefix_budgets"]
                                               if series[str(budget)]["passed"]), None),
            "wall_seconds_including_replays": output["wall_seconds"],
            "R0_in_top_k_count": output["R0_in_top_k_count"],
            "changed_from_R0": output["changed_from_R0"],
            "eval_sha256": digest(ROOT / "eval" / f"{name}.json"),
            "trace_sha256": output["trace_sha256"],
        }
    arms = {arm: all(trial["budgets"][str(spec["search_points"])]["passed"]
                    for trial in trials.values() if trial["arm"] == arm) for arm in spec["arms"]}
    eligible = [arm for arm in spec["arms"] if arms[arm]]
    dispatch_name = min(eligible, key=lambda arm: sum(trial["budgets"]["120"]["TWT"] for trial in trials.values()
                                                      if trial["arm"] == arm)) if eligible else None
    lines += ["", "曲线预算沿同一搜索轨迹截断，关闭后续搜索并以 R0 完工。"
              "达到门槛的最小预算只在实测点内报告。未达到的工况无法据此估出所需预算。", "",
              "可部署性还依赖现场事件接口、维修预计信息与延迟要求。"
              "下表耗时来自六个并行实验进程，含资源争用。", "",
              "| 工况／候选 | 总墙钟秒（含复播） | 采用非 R0 首动作次数 | R0 进入候选次数 | 最早通过预算点 |",
              "|---|---:|---:|---:|---:|"]
    for name, trial in trials.items():
        label = trial["first_observed_pass_budget"]
        lines.append(f"| {name} | {trial['wall_seconds_including_replays']:.1f} | {trial['changed_from_R0']} | "
                     f"{trial['R0_in_top_k_count']} | {label if label is not None else '未观测到'} |")
    report_path = ROOT / "report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    decision = {"phase": "bounded_search_passed" if eligible else "bounded_search_gate_failed",
                **SAFE, "passed": bool(eligible), "qualified_arm": dispatch_name, "passed_by_arm": arms,
                "references": refs, "trials": trials, "lock_sha256": digest(LOCK), "report_sha256": digest(report_path)}
    b0.a4.seal(ROOT / "decision.json", decision)
    atomic_json(ROOT / "status.json", decision)
    print(f"B4 {decision['phase']}: {arms}", flush=True)


def execute():
    spec, refs = register()
    for name in ("eval", "rollout"):
        (ROOT / name).mkdir(exist_ok=True)
    jobs = [(seed, arm, refs[seed], spec) for seed in spec["case_seeds"] for arm in spec["arms"]]
    measured = {}
    state("searching", completed=[])
    with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
        for task in as_completed(pool.submit(run_one, job) for job in jobs):
            name, result = task.result()
            measured[name] = result
            state("searching", completed=sorted(measured))
    verify_lock()
    report(spec, refs, measured)


if __name__ == "__main__":
    if sys.argv[1:]:
        raise SystemExit("B4 only accepts the sealed A5 budget protocol")
    if (ROOT / "decision.json").exists():
        verify_lock()
        print("B4 already has a sealed decision.")
    else:
        try:
            execute()
        except Exception as error:
            state("stopped", error=str(error))
            raise
