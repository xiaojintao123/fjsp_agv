"""Regenerate A5 milestone cutoffs and reuse the frozen B0 search engine."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import gzip
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
A5 = ROOT.parent
B0 = A5 / "frontier_search"
sys.path.insert(0, str(B0))

import run_b0 as b0
from runtime_b0 import PROJECT, a4, catalog, simulate
from factory_worker.atomic_io import atomic_json
from research_delivery.src.scenario_grid_admission import digest, read_json
from research_delivery.src.scenario_grid_development import fingerprint


SPEC = ROOT / "protocol.json"
LOCK = ROOT / "lock.json"
ADMISSION = ROOT / "case_freeze.json"
SAFE = b0.SAFE


def bind_engine():
    b0.ROOT = ROOT
    b0.SPEC = SPEC
    b0.LOCK = LOCK
    b0.report = report


def register():
    spec = read_json(SPEC)
    original_lock = read_json(B0 / "lock.json")
    for path, sha in original_lock["sha256"].items():
        b0.checked(PROJECT / path, sha)
    a4.verify_lock()
    old_spec = read_json(B0 / "protocol.json")
    for key in ("cases", "rules", "headroom_ratio", "approx_equal_relative_tolerance"):
        if spec[key] != old_spec[key]:
            raise RuntimeError(f"B0-fix changed a locked search constant: {key}")
    for key in ("starts", "proposals_per_start", "node_penalty", "start_temperature", "end_temperature", "extra_repair_rollouts"):
        if spec["annealing"][key] != old_spec["annealing"][key]:
            raise RuntimeError(f"B0-fix changed an annealing constant: {key}")
    old_decision = read_json(B0 / "decision.json")
    if old_decision != read_json(B0 / "status.json") or old_decision["training_episodes"] or old_decision["formal_test_cases_read"]:
        raise RuntimeError("B0 historical receipt differs or opened a reserved split")
    b0.checked(B0 / "lock.json", old_decision["protocol_sha256"])
    b0.checked(B0 / "rules.md", old_decision["rules_sha256"])
    b0.checked(B0 / "best.json", old_decision["best_sha256"])
    a5_decision = read_json(A5 / "decision.json")
    b0.checked(A5 / "scenario_freeze.json", a5_decision["scenario_freeze_sha256"])
    b0.checked(A5 / "capacity_variant.xlsx", a5_decision["workbook_sha256"])
    freeze = read_json(A5 / "scenario_freeze.json")
    b0.checked(A5 / "calibration.json", freeze["calibration_sha256"])
    files = [SPEC, Path(__file__), B0 / "best.json", B0 / "decision.json", B0 / "status.json", B0 / "lock.json",
             *[PROJECT / file for file in original_lock["sha256"]]]
    entries = []
    for receipt in read_json(A5 / "calibration.json")["cases"]:
        seed = str(receipt["seed"])
        case = A5 / receipt["case"]
        trace = case.parent / "witness.jsonl.gz"
        setup = case.parent / "witness_setup.jsonl.gz"
        b0.checked(case, freeze["cases"][seed])
        b0.checked(trace, receipt["witness_sha256"])
        b0.checked(setup, receipt["setup_trace_sha256"])
        files.extend((case, trace, setup, case.parent / "receipt.json"))
        entries.append((seed, case, trace, receipt))
    a4.seal(LOCK, {"experiment": spec["experiment"], **SAFE,
                   "b0_decision_sha256": digest(B0 / "decision.json"),
                   "sha256": {p.relative_to(PROJECT).as_posix():digest(p) for p in files}})
    b0.verify_lock()
    return spec, entries


def completions(original, trace):
    lots = catalog(original)
    target = {(node["model"], node["operation"]) for node in original["nodes"]}
    with gzip.open(trace, "rt", encoding="utf-8") as handle:
        data = [json.loads(line) for line in handle]
    if fingerprint(data) != original["neutral_reference"]["schedule_sha256"]:
        raise RuntimeError("Archived A5 neutral processing trace differs from its receipt")
    counts = defaultdict(dict)
    for record in data:
        lot = record["operation"]
        _, unit, model, family, repeat = lots[lot]
        key = model, family
        if key not in target or repeat != original["instance"]["bom"][model][family]["runs_per_product"]:
            continue
        if unit in counts[key] or record["product_unit_id"] != unit:
            raise RuntimeError(f"Invalid A5 neutral milestone unit: {lot}")
        counts[key][unit] = record["end"]
    return counts


def admit(job):
    seed, path, trace, receipt = job
    case = read_json(path)
    before = deepcopy(case["nodes"])
    unit_finishes = completions(case, trace)
    model_counts = defaultdict(int)
    for order in case["orders"]:
        model_counts[order["model"]] += order["quantity"]
    changes = []
    for node in case["nodes"]:
        key = node["model"], node["operation"]
        completed = unit_finishes[key]
        count = node["quantity"]
        if count != len(completed) or count != model_counts[node["model"]]:
            raise RuntimeError(f"{seed}/{key} milestone count disagrees with the A5 witness")
        previous = node["due_minutes"]
        node["due_minutes"] = max(completed.values())
        changes.append({"model": key[0], "operation": key[1], "old_due": previous, "new_due": node["due_minutes"],
                        "quantity": count, "per_unit_completion": completed})
    r0, _ = simulate(case, catalog(case), "R0")
    expected = case["neutral_reference"]
    if (not r0["valid"] or r0["node_deficit"] != 0 or r0["resource_audit"] != expected["resource_audit"]
            or r0["schedule_sha256"] != expected["schedule_sha256"] or r0["outages"] != expected["outages"]
            or r0["twt"] != receipt["TWT"] or r0["makespan"] != expected["resource_audit"]["makespan_productive_minutes"]):
        raise RuntimeError(f"{seed}: revised R0 failed exact physical replay or zero-node admission")
    for node, audit in zip(case["nodes"], r0["nodes"], strict=True):
        if audit["completed_on_time"] != node["quantity"]:
            raise RuntimeError(f"{seed}: node quantities do not reconcile after cutoff generation")
    case["neutral_reference"]["nodes"] = r0["nodes"]
    case["node_cutoff_revision"] = {"id": "B0-fix", "parent_case_sha256": digest(path), "witness_trace_sha256": digest(trace)}
    old = read_json(path)
    assert {k for k, value in old.items() if value != case[k]} <= {"nodes","neutral_reference"}
    for n0,n1 in zip(before,case["nodes"],strict=True):
        assert {k for k, value in n0.items() if value != n1[k]} <= {"due_minutes"}
    folder = ROOT / "cases" / seed
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / "case.json"
    a4.seal(out, case)
    result = {"seed": seed, "load": len(case["orders"]), "path": out.relative_to(PROJECT).as_posix(), "sha256": digest(out),
              "original_R0_TWT": r0["twt"], "original_R0_deficit": r0["node_deficit"],
              "historical_deficit": receipt["node_deficit"], "resource_audit": r0["resource_audit"],
              "schedule_sha256": r0["schedule_sha256"], "parent_case_sha256": digest(path), "node_changes": changes}
    a4.seal(folder / "receipt.json", result)
    print(f"B0-fix {seed}: R0 {receipt['node_deficit']} -> 0 shortfall, TWT={r0['twt']:.2f}, physical trace exact", flush=True)
    return seed,result


def rule(job):
    bind_engine()
    return b0.control(job)


def walk(job):
    bind_engine()
    return b0.run_walk(job)


def report(result, rows):
    freeze = read_json(ADMISSION)
    result.update(case_freeze_sha256=digest(ADMISSION), historical_B0_sha256=digest(B0/"decision.json"),
                  node_regeneration={s: {"old_deficit":r["historical_deficit"],"new_deficit":r["original_R0_deficit"],
                                         "TWT":r["original_R0_TWT"],"exact_R0_schedule_sha256":r["schedule_sha256"]}
                                     for s,r in freeze["cases"].items()})
    titles = {
        "headroom": "至少一份工况找到达到 90% TWT 门槛的零欠产解，BC 候选已归档。",
        "close_tested_frontier": "三份工况的最优可行 TWT 均落在 R0 的 3% 范围内，收口本轮学习路线。",
        "feasible_witness_without_registered_improvement": "零欠产见证已核实，搜索未达到登记的 10% 改善门槛。"
    }
    lines = ["# B0-fix 用 A5 中性见证重建节点截止", "",
             "**"+titles[result["phase"]]+"**",
             "B0 保留为 A4 节点截止下的搜索历史。该轮 R0 欠产 7／12／6，预算内找不到零欠产解，"
             "因此废止用 B0 判定 A5 产能下的学习空间。旧节点集合的全局不可行性未被证明。", "",
             "## 节点重生成与硬校验", "",
             "| 案例 | R0 TWT | R0 节点欠产 B0 → B0-fix | 节点截止变更数 | 资源及排程核验 |",
             "|---:|---:|---:|---:|---|"]
    for seed,r in freeze["cases"].items():
        count = sum(n["new_due"]!=n["old_due"] for n in r["node_changes"])
        lines.append(f"| {seed} | {r['original_R0_TWT']:,.2f} | {r['historical_deficit']} → {r['original_R0_deficit']} | {count} | 原执行器逐记录一致 |")
    lines.extend(["", "节点截止取同型号所需最后一台的实际完工时刻。冻结订单交期、事件、容量与工艺。",
                  "", "## 规则带与逐单完工一致率", "",
                  "| 案例 | 规则 | TWT（加权分钟） | 节点欠产（台次） | 逐单完工与 R0 相同 |",
                  "|---:|---|---:|---:|---:|"])
    for seed, case in rows.items():
        for name,row in case["rules"].items():
            same, n = row["completion_identical_to_R0"]
            lines.append(f"| {seed} | {name} | {row['twt']:,.2f} | {row['node_deficit']} | {same}/{n}（{same/n:.1%}） |")
    lines.extend(["", "## 双起点退火", "",
                  "| 案例 | EDD 可行提案 | R0 可行提案 | 最优可行来源 | 最优可行 TWT | 相对 R0 | BC 目标 |",
                  "|---:|---:|---:|---|---:|---:|---|"])
    walk_overlap = {}
    for seed,row in result["per_case"].items():
        best = row["best_feasible"]
        ratio = row["best_feasible_TWT_over_R0"]
        lines.append(f"| {seed} | {row['walks']['EDD']['feasible_evaluations']}/300 | {row['walks']['R0']['feasible_evaluations']}/300 | "
                     f"{best['source']} | {best['twt']:,.2f} | {ratio:.2%} | {'达到门槛' if row['qualifies_for_BC'] else '未达到门槛'} |")
        initial = [read_json(ROOT/"rules"/f"{seed}_{arm}.json")["result"] for arm in ("EDD","R0")]
        a,b = [read_json(ROOT/"runs"/seed/arm/"result.json")["history"] for arm in ("EDD","R0")]
        walk_overlap[seed] = {"same_initial_priority": initial[0]["priority"] == initial[1]["priority"],
                              "same_trace_at_proposal": sum(bool(x.get("schedule_sha256")) and x["schedule_sha256"]==y.get("schedule_sha256")
                                                           for x,y in zip(a,b,strict=True))}
    result["walk_overlap"] = walk_overlap
    repeated = [seed for seed,row in walk_overlap.items() if row["same_trace_at_proposal"]==300]
    lines.extend(["", "同一案例的搜索沿用 B0 的同种子安排。"
                  + (f" {'、'.join(repeated)} 的两路共 300 个对应排程完全重合。" if repeated else ""),
                  "入选结果经原执行器重放。搜索结果仅覆盖登记预算和换位邻域。",
                  "训练回合和正式测试读取均为零。", ""])
    path = ROOT / "rules.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return digest(path)


def execute():
    bind_engine()
    spec, source = register()
    b0.state("node_admission", expected_cases=len(source))
    (ROOT/"rules").mkdir(exist_ok=True)
    try:
        with ProcessPoolExecutor(max_workers=6) as pool:
            cases = dict(pool.map(admit, source))
    except Exception as error:
        result = {"phase":"r0_admission_failed", **SAFE, "proposals":0, "error":str(error),
                  "protocol_sha256":digest(LOCK)}
        a4.seal(ROOT/"decision.json",result)
        atomic_json(ROOT/"status.json",result)
        raise
    if set(map(int,cases)) != set(spec["cases"]) or any(row["original_R0_deficit"] for row in cases.values()):
        raise RuntimeError("Cannot proceed before all three R0s pass zero-deficit admission")
    a4.seal(ADMISSION, {"phase":"r0_admission_passed", "protocol_sha256":digest(LOCK), "cases":cases})
    b0.state("controls", verified_r0_cases=len(cases))
    rule_rows = {seed:{} for seed in cases}
    walks = {seed:{} for seed in cases}
    with ProcessPoolExecutor(max_workers=6) as pool:
        pending = [pool.submit(rule,(seed,entry,name)) for seed,entry in cases.items() for name in spec["rules"]]
        for job in as_completed(pending):
            seed,name,result = job.result()
            rule_rows[seed][name] = result
            b0.state("controls", verified_rules=sum(map(len,rule_rows.values())))
        for seed in cases:
            rule_rows[seed] = {name:rule_rows[seed][name] for name in spec["rules"]}
            if rule_rows[seed]["R0"]["result"]["schedule_sha256"] != cases[seed]["schedule_sha256"]:
                raise RuntimeError(f"B0-fix rule-band R0 does not match the admission witness: {seed}")
        b0.state("annealing", completed_walks=0, requested_proposals=1800)
        pending = [pool.submit(walk,(seed,entry,arm,ROOT/"rules"/f"{seed}_{arm}.json"))
                   for seed,entry in cases.items() for arm in spec["annealing"]["starts"]]
        for job in as_completed(pending):
            seed,arm,result = job.result()
            walks[seed][arm] = result
            b0.state("annealing", completed_walks=sum(map(len,walks.values())), requested_proposals=1800)
    b0.verify_lock()
    for entry in cases.values():
        b0.checked(PROJECT/entry["path"],entry["sha256"])
    b0.outputs(spec,cases,rule_rows,walks)


if __name__ == "__main__":
    if sys.argv[1:]:
        raise SystemExit("B0-fix only opens frozen development cases")
    if (ROOT/"decision.json").exists():
        bind_engine()
        b0.verify_lock()
        print("B0-fix already has a decision receipt.")
    else:
        try:
            execute()
        except Exception as error:
            if not (ROOT/"decision.json").exists():
                b0.state("stopped", error=str(error))
            raise
