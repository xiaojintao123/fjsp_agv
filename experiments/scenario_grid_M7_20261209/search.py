"""Deterministic frontier over the locked M7 node-aware rule set."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from graphlib import TopologicalSorter
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
M4 = ROOT.parent / "scenario_grid_M4_20261208"
M6 = ROOT.parent / "scenario_grid_M6_20261208"
sys.path.insert(0, str(M4))

import m4
from factory_worker.atomic_io import atomic_json
from factory_worker.delivery_objective import score_deliveries


bas = m4.baseline
PROJECT = ROOT.parents[1]
DIRECT = {"GX056", "GX149"}
THRESHOLDS = (1., 1.5, 2.)
RULES = [{"id": "R0", "family": "R0"}, {"id": "EDD", "family": "EDD"}]
RULES.extend({"id": f"{name}_{threshold:.1f}", "family": name, "threshold": threshold}
             for name in ("N1", "N2", "N3") for threshold in THRESHOLDS)
RULES.extend({"id": f"N4_{alpha}_{beta}", "family": "N4", "alpha": alpha, "beta": beta}
             for alpha, beta in ((1, 1), (2, 1), (1, 2)))
RULES.append({"id": "N5", "family": "N5"})


def order_information(case):
    return [{key: value for key, value in row.items() if key != "due_minutes"} for row in case["orders"]]


def frozen_cases():
    m4_decision = bas.read_json(M4 / "decision.json")
    m6_decision = bas.read_json(M6 / "decision.json")
    if (m4_decision["phase"] != "pilot_complete" or m6_decision["phase"] != "pilot_complete"
            or m6_decision["completed_episodes"] != 180 or m6_decision["formal_test_cases_read"] != 0):
        raise RuntimeError("M7 requires the archived development-only M4 and M6 results")
    bas.checked(bas.WORKBOOK, m4_decision["workbook_sha256"])
    bas.checked(M4 / "protocol.lock.json", m4_decision["protocol_sha256"])
    cases, dependencies = {}, {}
    for key in bas.MAIN_CASES:
        original, _, paths = bas.source(key)
        seed = str(key[0])
        dependencies.update(paths)
        folder = M4 / "cases" / seed
        bas.checked(folder / "receipt.json", m4_decision["derived_receipts_sha256"][seed])
        receipt = bas.read_json(folder / "receipt.json")
        bas.checked(folder / "case.json", receipt["case_sha256"])
        current = bas.read_json(folder / "case.json")
        if (any(current[k] != original[k] for k in ("instance", "nodes", "equipment_outages")) or current["split"] != "development"
                or order_information(current) != order_information(original)):
            raise RuntimeError(f"M4 changes more than order due dates for {seed}")
        if len(current["nodes"]) != 8 or len({(r["model"], r["operation"]) for r in current["nodes"]}) != 8:
            raise RuntimeError(f"Unexpected node list: {seed}")
        baselines = {}
        for name, suffix in (("R0", "R0"), ("EDD", "R1")):
            path = M4 / "runs" / f"{seed}_{suffix}.json"
            result = bas.read_json(path)
            if not result["audit"]["valid"]:
                raise RuntimeError(f"Frozen M4 reference is invalid: {path}")
            baselines[name] = result
            dependencies[path.relative_to(PROJECT).as_posix()] = bas.digest(path)
        if (baselines["R0"]["twt"] != receipt["twt_ref"] or baselines["R0"]["schedule_sha256"] != receipt["schedule_sha256"]
                or any(node["deficit"] for node in baselines["R0"]["nodes"]) or baselines["EDD"]["twt"] != 0):
            raise RuntimeError(f"Source results do not reproduce the expected reference tradeoff: {seed}")
        cases[seed] = (current, baselines)
        for path in (folder / "case.json", folder / "receipt.json"):
            dependencies[path.relative_to(PROJECT).as_posix()] = bas.digest(path)
    for path in (Path(__file__), ROOT / "spec.md", M4 / "decision.json", M4 / "protocol.lock.json", M6 / "decision.json", bas.ROOT / "rules.py"):
        dependencies[path.relative_to(PROJECT).as_posix()] = bas.digest(path)
    lock = {"cases": list(cases), "deadlines": "M4 de-aligned deadlines", "physical_origin": "M2 tau=0.20",
            "rules": RULES, "cutoffs": [.90, .97], "workbook_sha256": m4_decision["workbook_sha256"],
            "formal_test_cases_read": 0, "training_episodes": 0, "sha256": dependencies}
    bas.seal(ROOT / "protocol.lock.json", lock)
    return cases, lock


def node_tails(case):
    """Map a ready operation to each targeted descendant and its nominal tail."""
    durations = {row["id"]: row["cycle_minutes"] for row in case["instance"]["operations"]}
    routes = case["instance"]["bom"]
    by_family = defaultdict(list)
    for node in case["nodes"]:
        model, target = node["model"], node["operation"]
        route = routes[model]
        order = list(TopologicalSorter({name: row["predecessors"] for name, row in route.items()}).static_order())
        trailing = {target: 0.}
        for family in reversed(order):
            if family not in trailing:
                continue
            end = durations[family] * route[family]["runs_per_product"] + trailing[family]
            for parent in route[family]["predecessors"]:
                trailing[parent] = max(trailing.get(parent, 0.), end)
        for family, minutes in trailing.items():
            by_family[(model, family)].append(((model, target), minutes, route[family]["runs_per_product"]))
    return dict(by_family)


def first_edd(env, tasks):
    return min(tasks, key=lambda task: (env.specs[env.operations[task]["order_id"]]["due_minutes"], task))


def remaining_slack(env, task, node):
    op = env.operations[task]
    repetition = int(task.rsplit(":", 1)[1])
    count = env.bom[op["product_model"]][op["family"]]["runs_per_product"] - repetition + 1
    crew = bas.fastest_crew(env, task)
    return node["due_minutes"] - env.t - count * env.processing_duration(task, crew)


def choose(env, case, rule, tails):
    family = rule["family"]
    if family == "R0":
        return env.ready()[0], "baseline"
    tasks = env.all_ready()
    edd = first_edd(env, tasks)
    if family == "EDD":
        return edd, "edd"
    nodes = {(n["model"], n["operation"]): n for n in env.node_metrics(case["nodes"])
             if n["deficit"] > 0 and env.t < n["due_minutes"]}
    if not nodes and family != "N4":
        return (env.ready()[0], "neutral_fallback") if family == "N1" else (edd, "edd_fallback")
    priorities = {key: (n["deficit"] / max(1., n["due_minutes"] - env.t)) / (n["quantity"] / max(1., n["due_minutes"]))
                  for key, n in nodes.items()}

    def task_key(task):
        op = env.operations[task]
        return op["product_model"], op["family"]

    if family == "N5":
        urgent = []
        for task in tasks:
            op = env.operations[task]
            repetition = int(task.rsplit(":", 1)[1])
            bounds = [nodes[node]["due_minutes"] - after - (runs - repetition + 1) * op["cycle_minutes"]
                      for node, after, runs in tails.get(task_key(task), ()) if node in nodes]
            if bounds:
                urgent.append((min(bounds), task))
        return (min(urgent)[1], "latest_start") if urgent else (edd, "edd_fallback")

    if family == "N3" and env.operations[edd]["family"] in DIRECT:
        return edd, "edd_kept_node"
    action_stats = {}
    for task in tasks:
        key = task_key(task)
        if key in nodes:
            slack = remaining_slack(env, task, nodes[key])
            if slack >= -1e-8:
                action_stats[task] = (priorities[key], slack)
    if family == "N4":
        remaining = env.remaining()
        day = env.day_minutes

        def score(task):
            order_id = env.operations[task]["order_id"]
            slack = env.specs[order_id]["due_minutes"] - env.t - remaining[order_id]
            excess = max(0., action_stats.get(task, (0., 0.))[0] - 1.)
            return rule["alpha"] * excess - rule["beta"] * slack / day

        return min(tasks, key=lambda task: (-score(task), task)), "weighted_score"
    late = {task: slack for task, (ratio, slack) in action_stats.items() if ratio > rule["threshold"]}
    if late:
        order = min(late, key=lambda task: (late[task], task)) if family == "N3" else min(late)
        return order, "behind_node"
    return (env.ready()[0], "neutral_fallback") if family == "N1" else (edd, "edd_fallback")


def run_rule(job):
    seed, case, references, rule = job
    target = ROOT / "runs" / f"{seed}_{rule['id']}.json"
    case_sha = bas.digest(M4 / "cases" / seed / "case.json")
    if target.exists():
        row = bas.read_json(target)
        if row["case_sha256"] != case_sha or row["rule"] != rule or not row["resource_audit"]["valid"]:
            raise RuntimeError(f"Unusable M7 cached run: {target}")
        return row
    env = bas.WorkloadEnv(case["instance"], case["orders"], case["equipment_outages"])
    tails = node_tails(case) if rule["family"] == "N5" else {}
    reasons = defaultdict(int)
    while not env.done:
        env.advance()
        if not env.done:
            task, why = choose(env, case, rule, tails)
            reasons[why] += 1
            env.start(task, bas.fastest_crew(env, task))
    score = score_deliveries(case["orders"], env.receipts, env.t)
    audit = bas.audit_mixed_schedule(env)
    if not audit["valid"] or not score["all_registered_orders_complete"] or any(abs(x) > 1e-8 for x in env.pending_work.values()):
        raise RuntimeError(f"Invalid M7 schedule {seed} {rule['id']}: {audit['errors']}")
    nodes = env.node_metrics(case["nodes"])
    trace = bas.fingerprint(env.records)
    twt = score["weighted_tardiness_minutes"]
    if rule["id"] in references:
        source = references[rule["id"]]
        if (source["schedule_sha256"] != trace or source["twt"] != twt or source["nodes"] != nodes
                or source["makespan"] != score["makespan_minutes"]):
            raise RuntimeError(f"Frozen M4 {rule['id']} replay diverged on {seed}")
    row = {"seed": seed, "load": len(case["orders"]), "rule": rule, "twt": twt,
           "node_deficit": sum(n["deficit"] for n in nodes), "nodes": nodes, "makespan": score["makespan_minutes"],
           "late_orders": score["deadline_violation_count"], "external_person_minutes": env.external_minutes,
           "resource_audit": audit, "dispatch_reasons": dict(reasons), "case_sha256": case_sha, "schedule_sha256": trace}
    bas.seal(target, row)
    print(f"M7 {seed} {rule['id']} TWT={twt:.2f} deficit={row['node_deficit']}", flush=True)
    return row


def dominates(first, second):
    a, b = (first["twt"], first["node_deficit"]), (second["twt"], second["node_deficit"])
    return a[0] <= b[0] and a[1] <= b[1] and a != b


def frontier(rows):
    by_id = {row["rule"]["id"]: row for row in rows}
    if set(by_id) != {rule["id"] for rule in RULES} or not all(row["resource_audit"]["valid"] for row in rows):
        raise RuntimeError("Missing M7 rules or failed schedule audits")
    ref = by_id["R0"]
    if ref["node_deficit"] != 0 or ref["twt"] <= 0:
        raise RuntimeError("M7 denominator must be a positive-TWT node-feasible schedule")

    def point(row):
        return {"rule": row["rule"]["id"], "twt": row["twt"], "node_deficit": row["node_deficit"],
                "makespan": row["makespan"], "ratio_to_r0": row["twt"] / ref["twt"]}

    ordered = sorted(rows, key=lambda row: (row["twt"], row["node_deficit"], row["rule"]["id"]))
    feasible = [point(row) for row in ordered if row["node_deficit"] == 0]
    infeasible = [point(row) for row in ordered if row["node_deficit"] > 0]
    best = feasible[0]
    ratio = best["ratio_to_r0"]
    verdict = "headroom" if ratio <= .90 else "thin_headroom" if ratio <= .97 else "closed_for_tested_rules"
    minimum = infeasible[0]["twt"] if infeasible else None
    return {"load": ref["load"], "verdict": verdict, "baseline": point(ref), "edd": point(by_id["EDD"]),
            "feasible_points": feasible, "best_feasible_points": [row for row in feasible if row["twt"] == best["twt"]],
            "best_feasible_ratio": ratio, "infeasible_minimum_twt": minimum,
            "infeasible_minimum_points": [row for row in infeasible if row["twt"] == minimum],
            "sampled_frontier": [point(row) for row in ordered if not any(dominates(other, row) for other in ordered)],
            "warm_start_candidates": [row for row in feasible if row["ratio_to_r0"] <= .90],
            "runs": {rule["id"]: by_id[rule["id"]] for rule in RULES}}


def write_rules(cases):
    lines = ["# M7 节点感知规则搜索", "", "TWT 以加权分钟计。欠产按各型号节点加总为台次。加粗为该档最低可行 TWT。"
             "逐条节点完成量、总工期、资源审计和分支计数保存在 `frontier.json` 及 `runs/`。", "",
             "| 规则 | 12 单 TWT | 节点欠产 | 24 单 TWT | 节点欠产 |", "|---|---:|---:|---:|---:|"]
    for rule in RULES:
        name = rule["id"]
        cells = []
        for case in cases.values():
            value = case["runs"][name]
            twt = f"{value['twt']:,.2f}"
            if any(row["rule"] == name for row in case["best_feasible_points"]):
                twt = f"**{twt}**"
            cells.extend((twt, str(value["node_deficit"])))
        lines.append("| " + " | ".join([name, *cells]) + " |")
    lines.extend(["", "## 逐档判定", ""])
    for seed, case in cases.items():
        rules = "／".join(row["rule"] for row in case["best_feasible_points"])
        lines.append(f"- {case['load']} 单（{seed}）最低可行解为 {rules}，TWT 为 R0 的 {case['best_feasible_ratio']:.2%}。")
    (ROOT / "rules.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    cases, lock = frozen_cases()
    path = ROOT / "decision.json"
    common = {"training_episodes": 0, "formal_test_cases_read": 0, "workbook_sha256": lock["workbook_sha256"],
              "protocol_sha256": bas.digest(ROOT / "protocol.lock.json")}
    atomic_json(path, {**common, "phase": "running_rules", "completed_runs": 0})
    (ROOT / "runs").mkdir(exist_ok=True)
    by_seed = defaultdict(list)
    with ProcessPoolExecutor(max_workers=10, initializer=bas.install_audit_index) as pool:
        futures = [pool.submit(run_rule, (seed, case, references, rule))
                   for seed, (case, references) in cases.items() for rule in RULES]
        for i, future in enumerate(as_completed(futures), 1):
            row = future.result()
            by_seed[row["seed"]].append(row)
            atomic_json(path, {**common, "phase": "running_rules", "completed_runs": i})
    results = {seed: frontier(by_seed[seed]) for seed in cases}
    feasible_sets = [{row["rule"] for row in case["feasible_points"]} for case in results.values()]
    candidate_sets = [{row["rule"] for row in case["warm_start_candidates"]} for case in results.values()]
    shared = {"node_feasible_both_loads": sorted(set.intersection(*feasible_sets)),
              "ten_percent_reduction_both_loads": sorted(set.intersection(*candidate_sets))}
    trace = {file.name: bas.digest(file) for file in sorted((ROOT / "runs").glob("*.json"))}
    bas.seal(ROOT / "frontier.json", {"cases": results, "joint_rule_diagnostics": shared,
             "protocol_sha256": common["protocol_sha256"], "run_sha256": trace})
    write_rules(results)
    bas.checked(bas.WORKBOOK, common["workbook_sha256"])
    for name, sha in lock["sha256"].items():
        bas.checked(PROJECT / name, sha)
    per_case = {seed: {key: row[key] for key in ("load", "verdict", "best_feasible_ratio", "best_feasible_points", "warm_start_candidates")}
                for seed, row in results.items()}
    verdicts = {row["verdict"] for row in results.values()}
    overall = "headroom" if "headroom" in verdicts else "thin_headroom" if "thin_headroom" in verdicts else "closed_for_tested_rules"
    atomic_json(path, {**common, "phase": "complete", "verdict": overall, "completed_runs": len(trace), "per_case": per_case,
                       "joint_rule_diagnostics": shared, "frontier_sha256": bas.digest(ROOT / "frontier.json"),
                       "rules_sha256": bas.digest(ROOT / "rules.md")})
    print({"verdict": overall, "cases": {seed: case["best_feasible_ratio"] for seed, case in results.items()}, "joint": shared}, flush=True)


if __name__ == "__main__":
    main()
