"""Repair an EDD priority list and search the locked M8 feasible neighborhood."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import math
from pathlib import Path
from random import Random
from time import perf_counter

from list_scheduler import M8, PENALTY, bas, catalog, evaluate, initial_order, repair_moves
from factory_worker.atomic_io import atomic_json


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
SEEDS = ("400000", "400100")
STEPS = 300
START_TEMP = 10000.
END_TEMP = 100.
STALE_LIMIT = 10


def prepare():
    decision = bas.read_json(M8 / "decision.json")
    if decision["phase"] != "complete" or .05 not in decision["slacks_completed"] or decision["formal_test_cases_read"] != 0:
        raise RuntimeError("M9 requires the completed 5% development artifacts")
    bas.checked(bas.WORKBOOK, decision["workbook_sha256"])
    bas.checked(M8 / "summary.json", decision["summary_sha256"])
    bas.checked(M8 / "protocol.lock.json", decision["protocol_sha256"])
    summary = bas.read_json(M8 / "summary.json")
    stage, = (row for row in summary["stages"] if row["slack"] == .05)
    files = [Path(__file__), ROOT / "list_scheduler.py", ROOT / "spec.md", M8 / "decision.json", M8 / "summary.json",
             M8 / "protocol.lock.json", bas.ROOT.parents[0] / "scenario_grid_L1_20261208/indexed_runtime.py",
             bas.ROOT.parents[0] / "scenario_grid_L1_20261208/runtime.py"]
    inputs = {}
    for seed in SEEDS:
        receipt = stage["case_receipts"][seed]
        case_path = M8 / receipt["case"]
        bas.checked(case_path, receipt["case_sha256"])
        sample = bas.read_json(case_path)
        if sample["split"] != "development" or receipt["slack"] != .05 or len(sample["nodes"]) != 8:
            raise RuntimeError("M9 is scoped to M8's 5% development cases")
        controls = {}
        for name in ("EDD", "R0"):
            path = M8 / "runs/s_0.05" / f"{seed}_{name}.json"
            bas.checked(path, summary["result_sha256"][path.relative_to(M8).as_posix()])
            controls[name] = path.relative_to(PROJECT).as_posix()
            files.append(path)
        files.extend((case_path, case_path.with_name("receipt.json")))
        inputs[seed] = {"case": case_path.relative_to(PROJECT).as_posix(), "case_sha256": receipt["case_sha256"], "controls": controls}
    lock = {"cases": inputs, "slack": .05, "optimizer": {"steps_per_load": STEPS, "start_temp": START_TEMP,
            "end_temp": END_TEMP, "repair_stale_limit": STALE_LIMIT, "node_penalty": PENALTY}, "random_seeds": [int(seed) for seed in SEEDS],
            "workbook_sha256": decision["workbook_sha256"], "sha256": {p.relative_to(PROJECT).as_posix(): bas.digest(p) for p in files},
            "training_episodes": 0, "formal_test_cases_read": 0}
    bas.seal(ROOT / "protocol.lock.json", lock)
    return lock


def record(source, priority, result):
    return {"source": source, "priority": priority, **result}


def compact(row):
    return {k: row[k] for k in ("twt", "node_deficit", "objective", "makespan", "schedule_sha256")}


def update_archive(archive, origin, priority, result):
    bucket = "infeasible" if result["node_deficit"] else "feasible"
    previous = archive.get(bucket)
    field = "objective" if bucket == "infeasible" else "twt"
    if previous is None or (result[field], result["makespan"]) < (previous[field], previous["makespan"]):
        archive[bucket] = record(origin, priority, result)


def control(case, lots, policy, frozen):
    order = initial_order(case, lots, policy)
    start = perf_counter()
    stock, _, _ = evaluate(case, order, lots, accelerated=False)
    stock_seconds = perf_counter()-start
    start = perf_counter()
    fast, rows, pairs = evaluate(case, order, lots)
    fast_seconds = perf_counter()-start
    if stock != fast:
        raise RuntimeError(f"Ranked index changes the original {policy} simulator")
    for field in ("twt", "node_deficit", "makespan", "nodes", "schedule_sha256", "resource_audit"):
        if fast[field] != frozen[field]:
            raise RuntimeError(f"Static lot order does not reproduce {policy}: {field}")
    equivalence = {"stock_seconds": stock_seconds, "indexed_seconds": fast_seconds, "verified_exact": True,
                   "schedule_sha256": fast["schedule_sha256"]}
    return order, fast, rows, pairs, equivalence


def repaired(case, lots, initial, archive, folder):
    priority, result, records, conflicts = initial
    attempts = []
    stale = 0
    status = "node_feasible" if result["node_deficit"] == 0 else "neighbors_exhausted"
    while result["node_deficit"] > 0 and stale < STALE_LIMIT:
        incumbent = result
        current_moves = repair_moves(case, priority, result, records, conflicts, lots)
        for task, blocker, method in current_moves:
            proposal = priority.copy()
            proposal.remove(task)
            proposal.insert(proposal.index(blocker), task)
            trial, trial_records, trial_pairs = evaluate(case, proposal, lots)
            updated = trial["objective"] < result["objective"]
            attempts.append({"evaluation": len(attempts)+1, "task": task, "before": blocker, "source": method,
                             "accepted": updated, **compact(trial)})
            update_archive(archive, f"repair_{len(attempts)}", proposal, trial)
            if updated:
                priority, result, records, conflicts = proposal, trial, trial_records, trial_pairs
                stale = 0
                break
            stale += 1
            if stale >= STALE_LIMIT:
                break
        if result is incumbent:
            break
    if result["node_deficit"] == 0:
        status = "node_feasible"
    elif stale == STALE_LIMIT:
        status = "ten_without_improvement"
    final = {"termination": status, "evaluations": attempts, "result": record("repaired_EDD", priority, result)}
    bas.seal(folder / "repair.json", final)
    return priority, result, conflicts, final


def proposed_swap(rng, step, current, result, conflicts, lots):
    if step % 5 == 0 or not conflicts:
        return (*rng.sample(current, 2), "uniform")
    unique = list(dict.fromkeys(conflicts))
    missed = {row["unit"] for row in result["missed_units"]}
    located = [(task, other) for task, other in unique if lots[task][1] in missed or lots[other][1] in missed]
    task, other = rng.choice(located or unique)
    return task, other, "missed_unit_conflict" if located else "joint_ready_conflict"


def temperature(step):
    return START_TEMP * (END_TEMP / START_TEMP) ** ((step - 1) / (STEPS - 1))


def walk(case, lots, seed, initial, archive, folder, identity):
    current, result, conflicts = initial
    rng = Random(int(seed))
    history = []
    elapsed = 0.
    path = folder / "anneal_checkpoint.json"
    if path.exists():
        state = bas.read_json(path)
        if state["protocol_sha256"] != identity:
            raise RuntimeError("M9 annealing checkpoint belongs to a different lock")
        current = state["current"]["priority"]
        result, _, conflicts = evaluate(case, current, lots)
        if compact(result) != compact(state["current"]):
            raise RuntimeError("M9 resume rank list did not reproduce the saved schedule")
        history = state["history"]
        elapsed = state["full_simulation_seconds"]
        archive.clear()
        archive.update(state["archive"])
        version, numbers, gaussian = state["rng"]
        rng.setstate((version, tuple(numbers), gaussian))
    for step in range(len(history)+1, STEPS+1):
        task, other, mode = proposed_swap(rng, step, current, result, conflicts, lots)
        proposal = current.copy()
        a, b = proposal.index(task), proposal.index(other)
        proposal[a], proposal[b] = proposal[b], proposal[a]
        threshold = temperature(step)
        start = perf_counter()
        trial, _, trial_conflicts = evaluate(case, proposal, lots)
        elapsed += perf_counter()-start
        difference = trial["objective"] - result["objective"]
        accepted = difference <= 0 or rng.random() < math.exp(-difference/threshold)
        if accepted:
            current, result, conflicts = proposal, trial, trial_conflicts
        update_archive(archive, f"anneal_{step}", proposal, trial)
        history.append({"evaluation": step, "swap": [task, other], "source": mode, "temperature": threshold, "accepted": accepted,
                        **compact(trial), "incumbent_feasible_twt": archive["feasible"]["twt"], "current_deficit": result["node_deficit"]})
        atomic_json(path, {"protocol_sha256": identity, "current": record("anneal_current", current, result), "archive": archive,
                           "history": history, "rng": rng.getstate(), "full_simulation_seconds": elapsed})
        if step % 25 == 0 or step == STEPS:
            atomic_json(folder / "status.json", {"phase": "annealing", "evaluations": step, "budget": STEPS,
                        "best_feasible_twt": archive["feasible"]["twt"], "best_infeasible_node_deficit": archive["infeasible"]["node_deficit"]})
            print(f"M9 {seed} anneal {step}/{STEPS}, best feasible TWT={archive['feasible']['twt']:.2f}", flush=True)
    return {"evaluations": len(history), "full_simulation_seconds": elapsed, "history": history, "last_current": compact(result)}


def run_case(seed):
    lock = bas.read_json(ROOT / "protocol.lock.json")
    identity = bas.digest(ROOT / "protocol.lock.json")
    entry = lock["cases"][seed]
    bas.checked(PROJECT / entry["case"], entry["case_sha256"])
    case = bas.read_json(PROJECT / entry["case"])
    lots = catalog(case)
    home = ROOT / "runs" / seed
    home.mkdir(parents=True, exist_ok=True)
    ending = home / "result.json"
    if ending.exists():
        answer = bas.read_json(ending)
        if answer["protocol_sha256"] != identity:
            raise RuntimeError("Stored M9 results belong to a different lock")
        return answer
    atomic_json(home / "status.json", {"phase": "validating_static_reference_lists", "lot_count": len(lots)})
    edd = control(case, lots, "EDD", bas.read_json(PROJECT / entry["controls"]["EDD"]))
    neutral = control(case, lots, "R0", bas.read_json(PROJECT / entry["controls"]["R0"]))
    if neutral[1]["node_deficit"] or edd[1]["node_deficit"] <= 0 or edd[1]["twt"] != 0:
        raise RuntimeError("M9 controls do not contain the locked feasible/reference tradeoff")
    archive = {}
    update_archive(archive, "R0", neutral[0], neutral[1])
    update_archive(archive, "EDD", edd[0], edd[1])
    atomic_json(home / "status.json", {"phase": "repairing_edd", "lot_count": len(lots), "initial_deficit": edd[1]["node_deficit"]})
    priority, repaired_result, pairs, repair_log = repaired(case, lots, edd[:4], archive, home)
    print(f"M9 {seed} repaired EDD: TWT={repaired_result['twt']:.2f}, deficit={repaired_result['node_deficit']}, "
          f"evaluations={len(repair_log['evaluations'])}", flush=True)
    anneal = walk(case, lots, seed, (priority, repaired_result, pairs), archive, home, identity)
    # Validate the exported list with the original readiness and crew selectors.
    stock_best, _, _ = evaluate(case, archive["feasible"]["priority"], lots, accelerated=False)
    if stock_best != {key: value for key, value in archive["feasible"].items() if key not in ("source", "priority")}:
        raise RuntimeError("Exported feasible incumbent failed the original-simulator replay")
    ref = neutral[1]["twt"]
    ratio = stock_best["twt"]/ref
    verdict = "headroom" if ratio <= .90 else "thin_headroom" if ratio <= .97 else "closed_for_tested_neighborhood"
    answer = {"seed": seed, "load": len(case["orders"]), "lot_count": len(lots), "baseline": record("R0", neutral[0], neutral[1]),
              "edd": record("EDD", edd[0], edd[1]), "repair": repair_log, "anneal": anneal, "best_feasible": archive["feasible"],
              "best_infeasible": archive["infeasible"], "ratio_to_r0": ratio, "verdict": verdict,
              "bc_priority_candidate": verdict == "headroom", "controls_equivalence": {"EDD": edd[4], "R0": neutral[4]},
              "best_original_executor_replay_valid": True, "protocol_sha256": identity, "case_sha256": entry["case_sha256"]}
    bas.seal(ending, answer)
    atomic_json(home / "status.json", {"phase": "complete", "evaluations": anneal["evaluations"], "verdict": verdict})
    print(f"M9 {seed} status={verdict} ratio={ratio:.6f}", flush=True)
    return answer


def write_report(results):
    lines = ["# M9 可行域局部搜索", "", "订单采用 M4 交期，节点采用 M8 的 5% 截止。TWT 以加权分钟计。"
             "退火各用 300 次完整仿真评估。所有纳入结果均通过资源审计，两个起点和最优可行排程均用原模拟器核对。", "",
             "| 工况 | 来源 | TWT | 节点欠产 | 工期（分钟） |", "|---|---|---:|---:|---:|"]
    for seed, row in results.items():
        for title, result in (("R0", row["baseline"]), ("EDD 起点", row["edd"]), ("定点修复后", row["repair"]["result"]),
                              ("退火过程中最优可行", row["best_feasible"]), ("最优不可行", row["best_infeasible"])):
            lines.append(f"| {row['load']} 单（{seed}） | {title} | {result['twt']:,.2f} | {result['node_deficit']} | {result['makespan']:,.2f} |")
    for seed, row in results.items():
        best = row["best_feasible"]
        lines.extend(["", f"- {seed} 修复运行 {len(row['repair']['evaluations'])} 次，结束状态为 `{row['repair']['termination']}`。"
                      f"最优可行源自 `{best['source']}`，TWT 为同档 R0 的 {row['ratio_to_r0']:.2%}。"
                      f"退火完整评估平均 {row['anneal']['full_simulation_seconds']/STEPS:.2f} 秒。"])
        if row["edd"]["missed_units"]:
            units = "／".join(f"{item['model']} {item['unit']} {item['operation']}（{item['completion']:g}>{item['cutoff']:g}）"
                             for item in row["edd"]["missed_units"])
            lines.append(f"  EDD 初始欠产单元为 {units}。括号内为完工与截止时刻。")
    (ROOT / "search.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    lock = prepare()
    common = {"protocol_sha256": bas.digest(ROOT / "protocol.lock.json"), "workbook_sha256": lock["workbook_sha256"],
              "training_episodes": 0, "formal_test_cases_read": 0}
    path = ROOT / "decision.json"
    atomic_json(path, {**common, "phase": "searching"})
    with ProcessPoolExecutor(max_workers=2, initializer=bas.install_audit_index) as pool:
        jobs = {pool.submit(run_case, seed): seed for seed in SEEDS}
        raw = {jobs[future]: future.result() for future in as_completed(jobs)}
    results = {seed: raw[seed] for seed in SEEDS}
    exported = {seed: {key: row[key] for key in ("load", "case_sha256", "best_feasible", "best_infeasible", "ratio_to_r0",
                 "verdict", "bc_priority_candidate", "best_original_executor_replay_valid")} for seed, row in results.items()}
    bas.seal(ROOT / "best_schedule.json", {"scope": "development and offline fixed cases", "cases": exported, **common})
    write_report(results)
    for name, sha in lock["sha256"].items():
        bas.checked(PROJECT / name, sha)
    bas.checked(bas.WORKBOOK, common["workbook_sha256"])
    final = {seed: {"verdict": row["verdict"], "best": compact(row["best_feasible"]), "ratio_to_r0": row["ratio_to_r0"],
                    "repair_evaluations": len(row["repair"]["evaluations"]), "anneal_evaluations": row["anneal"]["evaluations"],
                    "bc_priority_candidate": row["bc_priority_candidate"],
                    "result_sha256": bas.digest(ROOT / "runs" / seed / "result.json")} for seed, row in results.items()}
    warm = [seed for seed, row in final.items() if row["bc_priority_candidate"]]
    overall = "headroom" if warm else "thin_headroom" if any(row["verdict"] == "thin_headroom" for row in final.values()) else "closed_for_tested_neighborhood"
    atomic_json(path, {**common, "phase": "complete", "verdict": overall, "warm_start_case_seeds": warm, "per_case": final,
                       "best_schedule_sha256": bas.digest(ROOT / "best_schedule.json"), "search_sha256": bas.digest(ROOT / "search.md")})
    print({"verdict": overall, "cases": {seed: row["ratio_to_r0"] for seed, row in results.items()}}, flush=True)


if __name__ == "__main__":
    main()
