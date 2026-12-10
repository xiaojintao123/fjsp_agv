"""Run the B0 rule band and two M9-style walks on each frozen A5 case."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import json
import math
from pathlib import Path
from random import Random
import sys
from time import perf_counter

from runtime_b0 import A4, EXPERIMENTS, M9, PROJECT, ROOT, a4, catalog, initial_order, install_audit_index, m9, ranked_replay, simulate
from factory_worker import worker_environment
from factory_worker.atomic_io import atomic_json
from research_delivery.src.scenario_grid_admission import digest, read_json


A5 = ROOT.parent
SPEC = ROOT / "protocol.json"
LOCK = ROOT / "lock.json"
M10 = EXPERIMENTS / "scenario_grid_M10_20261209"
SAFE = {"training_episodes": 0, "formal_test_cases_read": 0, "training_locked": True}


def state(phase, **data):
    atomic_json(ROOT / "status.json", {"phase": phase, **SAFE, **data})


def checked(path, expected):
    if digest(path) != expected:
        raise RuntimeError(f"B0 frozen file changed: {path}")


def verify_lock():
    for name, sha in read_json(LOCK)["sha256"].items():
        checked(PROJECT / name, sha)
    checked(a4.WORKBOOK, digest(a4.FROZEN))


def register():
    a4.verify_lock()
    spec = read_json(SPEC)
    archive = read_json(A5 / "decision.json")
    freeze_path = A5 / "scenario_freeze.json"
    checked(freeze_path, archive["scenario_freeze_sha256"])
    checked(A5 / "A5.lock.json", archive["lock_sha256"])
    checked(A5 / "capacity_variant.xlsx", archive["workbook_sha256"])
    frozen = read_json(freeze_path)
    calibration_file = A5 / "calibration.json"
    checked(calibration_file, frozen["calibration_sha256"])
    registered = read_json(calibration_file)["cases"]
    rule = spec["annealing"]
    if (rule["proposals_per_start"], rule["node_penalty"], rule["start_temperature"], rule["end_temperature"]) != (
            m9.STEPS, m9.PENALTY, m9.START_TEMP, m9.END_TEMP):
        raise RuntimeError("B0 annealing parameters differ from M9")
    files = [SPEC, Path(__file__), ROOT / "runtime_b0.py", A5 / "decision.json", A5 / "A5.lock.json", calibration_file,
             freeze_path, A5 / "capacity_variant.xlsx", a4.FROZEN, A4 / "A4.setup.lock.json",
             M9 / "search_m9.py", M9 / "list_scheduler.py", M9 / "search.md", M10 / "curve.md",
             EXPERIMENTS / "scenario_grid_M7_20261209/search.py",
             EXPERIMENTS / "scenario_grid_L1_20261208/indexed_runtime.py",
             EXPERIMENTS / "scenario_grid_L1_20261208/runtime.py"]
    cases = {}
    for entry in registered:
        seed = str(entry["seed"])
        path = A5 / entry["case"]
        checked(path, frozen["cases"][seed])
        case = read_json(path)
        if case["split"] != "development" or not entry["resource_audit"]["valid"]:
            raise RuntimeError(f"B0 requires an audited A5 development case: {seed}")
        cases[seed] = {"path": path.relative_to(PROJECT).as_posix(), "sha256": digest(path),
                       "load": len(case["orders"]), "original_R0_TWT": entry["TWT"], "original_R0_deficit": entry["node_deficit"]}
        files.append(path)
    if set(map(int,cases)) != set(spec["cases"]):
        raise RuntimeError("B0 frozen case list differs")
    a4.seal(LOCK, {"id": spec["experiment"], **SAFE, "cases": cases,
                   "sha256": {path.relative_to(PROJECT).as_posix(): digest(path) for path in files}})
    verify_lock()
    return spec, cases


@contextmanager
def indexed_audit():
    stock = install_audit_index()
    try:
        yield
    finally:
        worker_environment.check_schedule = stock


def case_for(entry):
    source = PROJECT / entry["path"]
    checked(source, entry["sha256"])
    return read_json(source)


def control(job):
    seed, entry, rule = job
    case = case_for(entry)
    lots = catalog(case)
    folder = ROOT / "rules"
    path = folder / f"{seed}_{rule}.json"
    if path.exists():
        row = read_json(path)
        if row["case_sha256"] != entry["sha256"] or row["protocol_sha256"] != digest(LOCK):
            raise RuntimeError(f"Cached B0 reference differs: {seed}/{rule}")
        return seed, rule, row
    priority = initial_order(case, lots, rule) if rule in ("R0", "EDD") else None
    started = perf_counter()
    stock, _ = simulate(case, lots, rule, priority)
    stock_seconds = perf_counter()-started
    with indexed_audit():
        started = perf_counter()
        fast, _ = simulate(case, lots, rule, priority, fast=True)
        fast_seconds = perf_counter()-started
    if stock != fast or not fast["valid"]:
        keys = [key for key in stock if stock[key] != fast.get(key)]
        raise RuntimeError(f"B0 indexed rule differs from stock replay: {seed}/{rule}: {keys}, {stock.get('audit_errors')}")
    if rule == "R0":
        expected = case["neutral_reference"]
        if (fast["twt"] != entry["original_R0_TWT"] or fast["node_deficit"] != entry["original_R0_deficit"]
                or fast["schedule_sha256"] != expected["schedule_sha256"]
                or fast["outages"] != expected["outages"] or fast["nodes"] != expected["nodes"]):
            raise RuntimeError(f"B0 failed exact archived A5 neutral replay: {seed}")
    row = {"case_sha256": entry["sha256"], "protocol_sha256": digest(LOCK), "stock_seconds": stock_seconds,
           "indexed_seconds": fast_seconds, "equivalent_full_trace": True, "result": stock}
    a4.seal(path, row)
    print(f"B0 {seed} {rule}: TWT={fast['twt']:.2f} deficit={fast['node_deficit']}  fast={fast_seconds:.2f}s", flush=True)
    return seed, rule, row


def compact(row):
    if not row["valid"]:
        return {"valid": False, "audit_errors": row["audit_errors"]}
    return {key:row[key] for key in ("valid","source","twt","node_deficit","objective","makespan","schedule_sha256")}


def archive_offer(archive, candidate):
    if not candidate["valid"]:
        return
    bucket = "hard_feasible" if candidate["node_deficit"] == 0 else "node_deficient"
    old = archive.get(bucket)
    if old is None or (candidate["objective"],candidate["makespan"]) < (old["objective"],old["makespan"]):
        archive[bucket] = candidate


def run_walk(job):
    seed, entry, arm, control_path = job
    folder = ROOT / "runs" / seed / arm
    folder.mkdir(parents=True, exist_ok=True)
    identity = digest(LOCK)
    final = folder / "result.json"
    if final.exists():
        row = read_json(final)
        if row["protocol_sha256"] != identity or row["case_sha256"] != entry["sha256"]:
            raise RuntimeError("Stored B0 run has a different protocol")
        return seed, arm, row
    case = case_for(entry)
    lots = catalog(case)
    start = read_json(control_path)["result"]
    rng = Random(int(seed))
    progress = folder / "progress.json"
    archive = {}
    history = []
    current = start
    archive_offer(archive, current)
    with indexed_audit():
        if progress.exists():
            last = read_json(progress)
            if last["protocol_sha256"] != identity or last["case_sha256"] != entry["sha256"]:
                raise RuntimeError("B0 resume protocol changed")
            history, archive, current = last["history"], last["archive"], last["current"]
            version, numbers, gaussian = last["rng"]
            rng.setstate((version, tuple(numbers), gaussian))
        replay, current_trace = ranked_replay(case, lots, current["source"], current["priority"])
        if replay != current:
            raise RuntimeError(f"B0 {seed}/{arm} failed replay before annealing")
        priority = current["priority"]
        prefix_verified = any(item.get("prefix_verified") for item in history)
        for step in range(len(history) + 1, m9.STEPS + 1):
            left, right, kind = m9.proposed_swap(rng, step, priority, current, current_trace.conflicts, lots)
            proposal = priority.copy()
            a, b = proposal.index(left), proposal.index(right)
            proposal[a], proposal[b] = proposal[b], proposal[a]
            trial, trial_trace = ranked_replay(case, lots, f"{arm}_anneal_{step:03d}", proposal, current_trace, (left,right))
            accept = False
            temperature = m9.temperature(step)
            verified_this_step = False
            if trial["valid"] and trial_trace.reused_starts and not prefix_verified:
                original, original_trace = ranked_replay(case, lots, trial["source"], proposal)
                if (original != trial or original_trace.conflicts != trial_trace.conflicts
                        or original_trace.dispatches != trial_trace.dispatches):
                    raise RuntimeError(f"B0 {seed}/{arm} prefix replay changed the full replay at step {step}")
                verified_this_step = prefix_verified = True
            if trial["valid"]:
                difference = trial["objective"] - current["objective"]
                accept = difference <= 0 or rng.random() < math.exp(-difference/temperature)
                if accept:
                    current, priority, current_trace = trial, proposal, trial_trace
                archive_offer(archive, trial)
            history.append({"evaluation": step, "move":[left,right], "mode":kind, "temperature":temperature,
                            "accepted_for_walk": accept, "prefix_verified":verified_this_step,
                            "reused_prefix_starts":trial_trace.reused_starts if trial_trace is not None else 0,
                            **compact(trial)})
            if step % 10 == 0:
                atomic_json(progress, {"protocol_sha256": identity, "case_sha256": entry["sha256"], "completed": step,
                                      "rng": rng.getstate(), "current": current, "archive": archive, "history": history})
            if step % 25 == 0:
                print(f"B0 {seed}/{arm} {step}/{m9.STEPS} "
                      f"best feasible={archive.get('hard_feasible',{}).get('twt')} "
                      f"best deficient={archive.get('node_deficient',{}).get('node_deficit')}", flush=True)
    for candidate in archive.values():
        replay, _ = simulate(case, lots, candidate["source"], candidate["priority"])
        if replay != candidate:
            raise RuntimeError(f"B0 {seed}/{arm} best result failed independent stock replay")
    result = {"protocol_sha256":identity, "case_sha256":entry["sha256"], "arm":arm, "evaluations":len(history),
              "valid_evaluations":sum(row["valid"] for row in history),
              "feasible_evaluations":sum(row["valid"] and row["node_deficit"]==0 for row in history),
              "archive":archive, "history":history, "independent_replay_passed":True}
    a4.seal(final, result)
    print(f"B0 {seed}/{arm} 300 proposals sealed", flush=True)
    return seed, arm, result


def completion_same(row, baseline):
    times = {order["id"]:order["completion_minutes"] for order in baseline["orders"]}
    return sum(order["completion_minutes"] == times[order["id"]] for order in row["orders"]), len(times)


def outputs(spec, entries, rule_rows, walks):
    observations, targets, rows = {}, {}, {}
    for seed,entry in entries.items():
        controls = {name: value["result"] for name,value in rule_rows[seed].items()}
        r0 = controls["R0"]
        tolerance = spec["approx_equal_relative_tolerance"]
        archive = {}
        for candidate in controls.values():
            archive_offer(archive, candidate)
        for run in walks[seed].values():
            for candidate in run["archive"].values():
                archive_offer(archive, candidate)
        feasible = archive.get("hard_feasible")
        if feasible and feasible["source"] in controls:
            case = case_for(entry)
            replay, _ = simulate(case, catalog(case), feasible["source"], feasible["priority"])
            if replay != feasible:
                raise RuntimeError(f"B0 rule-derived priority failed independent replay: {seed}")
        ratio = None if not feasible or r0["twt"] <= 0 else feasible["twt"]/r0["twt"]
        hit = bool(feasible and feasible["twt"] <= spec["headroom_ratio"]*r0["twt"]+1e-8)
        if hit:
            targets[seed] = {"case_sha256":entry["sha256"], "policy_encoding":"complete lot priority list + A5 fastest crew",
                             "witness": feasible}
        observations[seed] = {
            "load": entry["load"], "r0": compact(r0), "r0_is_hard_feasible": r0["node_deficit"]==0,
            "best_feasible": compact(feasible) if feasible else None, "best_feasible_TWT_over_R0": ratio,
            "best_node_deficient": compact(archive["node_deficient"]) if archive.get("node_deficient") else None,
            "within_3pct_of_R0": ratio is not None and abs(ratio-1)<=tolerance,
            "qualifies_for_BC": hit,
            "walks": {name: {key:walk[key] for key in ("evaluations","valid_evaluations","feasible_evaluations","independent_replay_passed")}
                      for name,walk in walks[seed].items()}
        }
        rows[seed] = {"case_sha256":entry["sha256"], "best_feasible":feasible, "best_node_deficient":archive.get("node_deficient"),
                      "rules":{name: {**compact(row),"completion_identical_to_R0":list(completion_same(row,r0))}
                               for name,row in controls.items()}}
    total = sum(walk["evaluations"] for entry in walks.values() for walk in entry.values())
    if total != len(entries) * len(spec["annealing"]["starts"]) * m9.STEPS:
        raise RuntimeError("B0 cannot decide from an incomplete search budget")
    if targets:
        phase = "headroom"
    elif all(observation["within_3pct_of_R0"] for observation in observations.values()):
        phase = "close_tested_frontier"
    elif not any(observation["best_feasible"] for observation in observations.values()):
        phase = "no_feasible_witness_within_budget"
    else:
        phase = "feasible_witness_without_registered_improvement"
    a4.seal(ROOT / "best.json", {"protocol_sha256":digest(LOCK), "cases":rows, "BC_targets":targets, **SAFE})
    result = {"phase":phase, **SAFE, "proposals":total, "bc_target_cases":list(targets), "per_case":observations,
              "protocol_sha256":digest(LOCK), "best_sha256":digest(ROOT/"best.json"),
              "walk_results_sha256":{f"{seed}/{arm}":digest(ROOT/"runs"/seed/arm/"result.json")
                                     for seed in entries for arm in walks[seed]}}
    result["rules_sha256"] = report(result, rows)
    a4.seal(ROOT / "decision.json", result)
    atomic_json(ROOT / "status.json", result)
    print(json.dumps({"phase":phase,"proposals":total,"BC_targets":list(targets),
                      "best":{seed:row["best_feasible"] for seed,row in observations.items()}}, ensure_ascii=False), flush=True)


def report(result, rows):
    titles = {"headroom":"找到达到登记门槛的零欠产见证，优先序可供 BC 复放。",
              "close_tested_frontier":"三档零欠产解的 TWT 均在 R0 的 ±3% 内，结束本轮搜索。",
              "no_feasible_witness_within_budget":"登记预算内未找到零欠产排程，未形成可用 BC 目标。",
              "feasible_witness_without_registered_improvement":"找到零欠产见证，未达到 R0 的 90% TWT 门槛。"}
    lines = ["# B0 A5 固定工况可行前沿", "", "**"+titles[result["phase"]]+"**",
             "A5 三个 R0 均欠产。R0 的 TWT 用作数值参照。本轮的有限搜索无法证明全局可行性或全局最优性。",
             "", "## 规则带", "",
             "| 案例 | 规则 | TWT（加权分钟） | 欠产 | 逐单完工与 R0 相同 |",
             "|---:|---|---:|---:|---:|"]
    for seed in result["per_case"]:
        for name,row in rows[seed]["rules"].items():
            same, n = row["completion_identical_to_R0"]
            lines.append(f"| {seed} | {name} | {row['twt']:,.2f} | {row['node_deficit']} | {same}/{n}（{same/n:.1%}） |")
    lines.extend(["", "## 双起点退火", "",
                  "| 案例 | R0 TWT／欠产 | EDD 起点可行提案 | R0 起点可行提案 | 最优可行 TWT | 相对 R0 | 最优欠产排程 TWT／欠产 |",
                  "|---:|---:|---:|---:|---:|---:|---:|"])
    for seed, row in result["per_case"].items():
        r0, feasible, deficient = row["r0"], row["best_feasible"], row["best_node_deficient"]
        best = "—" if not feasible else f"{feasible['twt']:,.2f}"
        ratio = row["best_feasible_TWT_over_R0"]
        relative = "—" if ratio is None else f"{ratio:.1%}"
        other = "—" if not deficient else f"{deficient['twt']:,.2f}／{deficient['node_deficit']}"
        lines.append(f"| {seed} | {r0['twt']:,.2f}／{r0['node_deficit']} | "
                     f"{row['walks']['EDD']['feasible_evaluations']}/300 | {row['walks']['R0']['feasible_evaluations']}/300 | "
                     f"{best} | {relative} | {other} |")
    lines.extend(["", "本轮共完成 1,800 次提案。归档最佳解用原换型执行器重放，核对逐单收货、节点计数、工序记录及换型时间轴。",
                  "M9 使用相同罚项、温度和换位邻域，在节点余量 5% 的 M4 工况从修复后的 EDD 单路搜索，两个负荷的最优可行值均为 R0。",
                  "M10 使用同一内核扫描节点余量，24 单 5.1% 有零 TWT、零欠产见证。"
                  "B0 使用 A5 的冻结节点日期和换型，两个原始起点各跑 300 次，未增加单独修复预算。", "",
                  "训练回合为 0，正式测试读取为 0。", ""])
    path = ROOT / "rules.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return digest(path)


def execute():
    spec, cases = register()
    (ROOT / "rules").mkdir(exist_ok=True)
    rule_rows = {seed:{} for seed in cases}
    walks = {seed:{} for seed in cases}
    with ProcessPoolExecutor(max_workers=6) as pool:
        state("controls")
        pending = [pool.submit(control,(seed,entry,rule))
                   for seed,entry in cases.items() for rule in spec["rules"]]
        for job in as_completed(pending):
            seed, arm, row = job.result()
            rule_rows[seed][arm] = row
            state("controls", verified_rules=sum(map(len,rule_rows.values())))
        state("annealing", completed_walks=0, requested_proposals=1800)
        pending = [pool.submit(run_walk,(seed,entry,arm,ROOT/"rules"/f"{seed}_{arm}.json"))
                   for seed,entry in cases.items() for arm in spec["annealing"]["starts"]]
        for job in as_completed(pending):
            seed, arm, row = job.result()
            walks[seed][arm] = row
            state("annealing", completed_walks=sum(map(len,walks.values())), requested_proposals=1800)
    verify_lock()
    for seed in rule_rows:
        rule_rows[seed] = {rule:rule_rows[seed][rule] for rule in spec["rules"]}
    outputs(spec,cases,rule_rows,walks)


if __name__ == "__main__":
    if sys.argv[1:]:
        raise SystemExit("B0 only searches frozen development cases")
    if (ROOT / "decision.json").exists():
        verify_lock()
        print("B0 is already sealed.")
    else:
        try:
            execute()
        except Exception as error:
            state("stopped",error=str(error))
            raise
