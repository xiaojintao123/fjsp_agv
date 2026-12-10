"""Freeze the A4 setup development bank and run its paired probe."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path
import pickle
from random import Random
from shutil import copyfile
import sys
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[2]
sys.path.insert(0, str(PROJECT))

from factory_worker.atomic_io import atomic_json
from factory_worker.delivery_objective import score_deliveries
from factory_worker.environment import InfeasibleSchedule
from factory_worker.workbook import SourceWorkbook
from research_delivery.src import scenario_grid_a3_cases as a3
from research_delivery.src.scenario_grid_a3_input import audit_a3, read_a3
from research_delivery.src.scenario_grid_admission import digest, read_json, write_new
from research_delivery.src.scenario_grid_development import archive_trace, fastest_crew, finish, fingerprint
from research_delivery.src.scenario_grid_probe import EPS, dominates, replace_future_recovery
from research_delivery.src.scenario_grid_setup import SHEET, SetupMixedEnv, audit_setup_schedule, read_setup_matrix
from research_delivery.src.scenario_grid_setup_checks import run_selfcheck


WORKBOOK = Path("C:/Users/15971/Desktop/副本模板2.xlsx")
FROZEN = ROOT / "source_workbook.xlsx"
OLD = ROOT.parents[0]
DIRECTION = OLD.parent / "scenario_grid_weighted_ttc_20261208"
A3R = OLD.parent / "scenario_grid_A3R" / "source_workbook.xlsx"
LOCK = ROOT / "A4.setup.lock.json"
SPEC = ROOT / "protocol.json"
SAFE = {"training_episodes": 0, "formal_test_cases_read": 0, "training_locked": True, "auto_resume": False}


def state(phase, **details):
    atomic_json(ROOT / "status.json", {"phase": phase, **SAFE, **details})


def seal(path, value):
    if path.exists():
        if read_json(path) != json.loads(json.dumps(value, ensure_ascii=False)):
            raise RuntimeError(f"Frozen receipt differs: {path}")
    else:
        write_new(path, value)


def verify_lock():
    lock = read_json(LOCK)
    for name, sha in lock["sha256"].items():
        if digest(PROJECT / name) != sha:
            raise RuntimeError(f"Frozen A4 setup input changed: {name}")
    return read_json(SPEC)


def freeze_input():
    source_sha = digest(WORKBOOK)
    if not FROZEN.exists():
        with WORKBOOK.open("rb") as source, FROZEN.open("xb") as target:
            target.write(source.read())
    if digest(FROZEN) != source_sha or digest(WORKBOOK) != source_sha:
        raise ValueError("Desktop and frozen workbook SHA-256 differ")
    raw, previous = SourceWorkbook(FROZEN), SourceWorkbook(A3R)
    if set(raw.cells) != set(previous.cells) | {SHEET}:
        raise ValueError(f"Unexpected workbook sheets: {list(raw.cells)}")
    matrix = read_setup_matrix(raw)
    active, old_data = read_a3(FROZEN), read_a3(A3R)
    bad = [name for name in old_data if name != "source" and active[name] != old_data[name]]
    if bad:
        raise ValueError(f"Changed A3R scheduling data fields: {bad}")
    changes = {}
    for name, older in previous.cells.items():
        current = raw.cells[name]
        cells = sorted(key for key in current.keys() | older.keys() if current.get(key) != older.get(key))
        if cells:
            changes[name] = [{"cell": key, "previous": older.get(key), "current": current.get(key)} for key in cells]
    seal(ROOT / "input_audit.json", {"workbook_sha256": source_sha, "a3r_workbook_sha256": digest(A3R),
                                     "rows": {name: sum(any(v is not None and v != "" for v in row)
                                                        for row in raw.rows(name))
                                              for name in raw.cells},
                                     "data": audit_a3(active), "matrix_rows": 112, "matrix": matrix,
                                     "changed_source_cells": changes})
    return matrix


def register():
    matrix = freeze_input()
    checks = run_selfcheck(matrix)
    seal(ROOT / "selfcheck.json", {"passed": True, "checks": checks})
    src = PROJECT / "research_delivery/src"
    factory = PROJECT / "factory_worker"
    files = [Path(__file__), ROOT / "RUNBOOK.md", SPEC, FROZEN, ROOT / "input_audit.json", ROOT / "selfcheck.json",
             A3R, OLD / "status.json", DIRECTION / "protocol.json", DIRECTION / "status.json",
             PROJECT / "research_delivery/SCENARIO_GRID_SEEDS.json", PROJECT / "research_delivery/SCENARIO_GRID_SEEDS.A4.json",
             *[src / name for name in ("scenario_grid_setup.py", "scenario_grid_setup_checks.py", "scenario_grid_a3_cases.py",
                                       "scenario_grid_a3_input.py", "scenario_grid_a3_environment.py",
                                       "scenario_grid_development.py", "scenario_grid_probe.py", "scenario_grid_environment.py",
                                       "scenario_grid_probe_fast.py", "scenario_grid_v24.py")],
             *[factory / name for name in ("environment.py", "order_environment.py", "worker_environment.py",
                                           "workbook.py", "delivery_objective.py")]]
    seal(LOCK, {"amendment": "A4_sequence_setup", **SAFE,
                "workbook_sha256": digest(FROZEN), "desktop_source": str(WORKBOOK),
                "sha256": {path.relative_to(PROJECT).as_posix(): digest(path) for path in files}})
    return verify_lock()


def build_group(group):
    spec = verify_lock()
    matrix = read_setup_matrix(FROZEN)
    compile_instance, build_case = a3.factory_instance, a3.build_case
    realized = None

    def instance_with_setup(data, routes):
        return {**compile_instance(data, routes), "setup_matrix": matrix}

    def realize(env):
        nonlocal realized
        realized = finish(env)
        return realized

    def archive_case(data, split, cell, seed, course, directory):
        case = build_case(data, split, cell, seed, course, directory)
        trace = directory / "witness_setup.jsonl.gz"
        archive_trace(trace, realized.setup_intervals + [{**row, "kind": "setup_hold"} for row in realized.setup_holds])
        case["protocol"] = spec["amendment"]
        case["neutral_reference"]["setup_trace_sha256"] = digest(trace)
        case["change_manifest"].append({"origin": "10换型矩阵表", "change": "activate unit-local setup durations"})
        return case

    bounds = group["case_seeds"]
    with patch.multiple(a3, ROOT=ROOT, WORKBOOK=FROZEN, PROTOCOL=LOCK, SLACK=tuple(spec["slack"]),
                        MixedModelEnv=SetupMixedEnv, audit_mixed_schedule=audit_setup_schedule,
                        factory_instance=instance_with_setup, build_case=archive_case, finish=realize):
        row = a3.generate_group(("development", f"{group['load']}_tight_events", *bounds, 1, 165))
    return {**row, "group": group}


def load_cases(freeze, spec):
    for item in freeze["groups"]:
        draw, = item["accepted"]
        folder = ROOT / draw["path"]
        if any(digest(folder / name) != expected for name, expected in draw["sha256"].items()):
            raise RuntimeError(f"Changed A4 development artifacts: {folder}")
        case = read_json(folder / "case.json")
        margins = {row["margin"] for row in case["change_manifest"] if row.get("change") == "order deadline"}
        if (case["split"] != "development" or case["protocol"] != spec["amendment"]
                or case["data_seed"] != draw["seed"] or not case["neutral_reference"]["resource_audit"]["valid"]
                or not margins or not margins <= set(spec["slack"])):
            raise RuntimeError(f"Unexpected A4 development input: {folder}")
        yield item["group"], case


def environment(case):
    return SetupMixedEnv(case["instance"], case["orders"], case["equipment_outages"])


def setup_pair(env):
    shared = defaultdict(dict)
    for oid in env.all_ready():
        device, plan = env.setup_assignment(oid)
        model = env.operations[oid]["product_model"]
        if device is not None and len(plan) == env.operations[oid]["equipment"][device]:
            for unit, previous, minutes in plan:
                if previous is not None:
                    shared[device, unit].setdefault(model, []).append((oid, minutes))
    relevant = {env.operations[oid]["order_id"] for models in shared.values()
                if len(models) >= 2 for actions in models.values() for oid, _ in actions}
    if len(relevant) < 2:
        return None
    remaining = defaultdict(Counter)
    for order in relevant:
        for oid in env.order_lots[order]:
            op = env.operations[oid]
            work = (op["quantity"] - env.completed[oid]) * op["cycle_minutes"]
            for team, people in op["crews"].items():
                remaining[order][team] += work * people
    risk = {order: env.t - env.specs[order]["due_minutes"]
            + max((work / len(env.role_workers[team]) for team, work in teams.items()), default=0)
            for order, teams in remaining.items()}
    best_key = None
    result = None
    for (resource, unit), models in shared.items():
        if len(models) < 2:
            continue
        # Extrema per model suffice for the greatest cross-model risk gap.
        extrema = []
        for model, actions in models.items():
            ranked = [(risk[env.operations[oid]["order_id"]], oid, model, minutes) for oid, minutes in actions]
            extrema.extend((min(ranked), max(ranked)))
        for low in extrema:
            for high in extrema:
                if high[2] == low[2] or high < low or max(high[3], low[3]) <= 0:
                    continue
                gap = high[0] - low[0]
                key = (-gap, high[1], low[1], resource, unit)
                if best_key is None or key < best_key:
                    best_key = key
                    result = {"high": high[1], "low": low[1], "risk_gap": gap, "equipment": resource, "unit": unit,
                              "last_model": env.unit_models[resource][unit], "high_model": high[2], "low_model": low[2],
                              "high_setup_minutes": high[3], "low_setup_minutes": low[3]}
    return result


def collect(case):
    env = environment(case)
    fault = min(outage.start for outage in env.outages)
    candidates = []
    step = 0
    while not env.done:
        env.advance()
        if env.done or env.t >= fault:
            break
        if pair := setup_pair(env):
            candidates.append({"time": env.t, "dispatch": step, **pair})
        task = env.ready()[0]
        env.start(task, fastest_crew(env, task))
        step += 1
    print(f"Case {case['data_seed']}: {len(candidates)} setup-related states", flush=True)
    return candidates


def sample(groups, case_lists, spec):
    quotas = [min(len(items), group["target_sites"]) for (group, _), items in zip(groups, case_lists, strict=True)]
    for index, (group, _) in enumerate(groups):
        missing = max(0, group["target_sites"] - len(case_lists[index]))
        options = sorted(range(len(groups)), key=lambda j: (groups[j][0]["load"] != group["load"], j))
        for other in options:
            take = min(missing, len(case_lists[other]) - quotas[other])
            quotas[other] += take
            missing -= take
    selected = []
    for (group, case), candidates, count in zip(groups, case_lists, quotas, strict=True):
        rng = Random(group["sample_seed"])
        ranked = sorted((site["risk_gap"], rng.random(), site["dispatch"], site) for site in candidates)
        sites = []
        for i in range(count):
            site = ranked[(2 * i + 1) * len(ranked) // (2 * count)][3]
            ordinal = sum(len(rows) for rows in selected) + len(sites)
            base = spec["draw_seeds"][0] + ordinal * spec["event_draws"]
            seeds = list(range(base, base + spec["event_draws"]))
            if seeds[-1] > spec["draw_seeds"][1]:
                raise RuntimeError("Site draw seeds exceed the registered subsegment")
            sites.append({**site, "ordinal": ordinal, "load": group["load"], "case_seed": case["data_seed"],
                          "event_seeds": seeds})
        selected.append(sites)
    return selected


def snapshots(case, sites):
    env = environment(case)
    dispatch = 0
    for site in sorted(sites, key=lambda row: row["dispatch"]):
        while dispatch < site["dispatch"]:
            env.advance()
            task = env.ready()[0]
            env.start(task, fastest_crew(env, task))
            dispatch += 1
        env.advance()
        pair = setup_pair(env)
        if env.t != site["time"] or pair is None or any(site[key] != value for key, value in pair.items()):
            raise RuntimeError(f"Frozen setup prefix failed to replay: {site}")
        yield site, pickle.dumps(env, protocol=pickle.HIGHEST_PROTOCOL), sorted(env.released_ids), case["nodes"]


def branch(snapshot, action, duration, nodes):
    env = pickle.loads(snapshot)
    replace_future_recovery(env, duration)
    try:
        env.start(action, fastest_crew(env, action))
        finish(env)
    except InfeasibleSchedule as error:
        return {"valid": False, "errors": [str(error)]}
    audit = audit_setup_schedule(env)
    score = score_deliveries(env._original_orders, env.receipts, env.t)
    actual = math.fsum(env.specs[row["id"]]["tardiness_weight"]
                       * max(0., row["completion_minutes"] - row["effective_due_minutes"]) for row in score["orders"])
    if not math.isclose(actual, score["weighted_tardiness_minutes"], rel_tol=0, abs_tol=EPS * len(env.specs)):
        raise RuntimeError("Branch TTC does not match independently recomputed weighted TTC")
    record = next(row for row in env.records if row["operation"] == action)
    return {"valid": audit["valid"] and score["all_registered_orders_complete"], "errors": audit["errors"],
            "ttc": score["weighted_tardiness_minutes"], "late": score["deadline_violation_count"], "orders": score["orders"],
            "nodes": env.node_metrics(nodes), "outages": env.outage_log, "schedule_sha256": fingerprint(env.records),
            "setup_trace_sha256": fingerprint(env.setup_intervals), "resource_audit": audit,
            "forced_action": {"record": record, "setup": [row for row in env.setup_intervals if row["operation"] == action]}}


def completion_vector(branch_result):
    return {row["id"]: row["completion_minutes"] for row in branch_result["orders"]}


def run_site(job, spec):
    site, snapshot, commitments, nodes = job
    draws = []
    for seed in site["event_seeds"]:
        duration = Random(seed).choice(spec["outage_minutes"])
        branches = {side: branch(snapshot, site[side], duration, nodes) for side in ("high", "low")}
        high, low = branches["high"], branches["low"]
        classification = "invalid"
        equal = None
        legacy = None
        if high["valid"] and low["valid"]:
            diff = low["ttc"] - high["ttc"]
            classification = ("high" if diff > EPS else "low" if diff < -EPS
                              else "tie0" if max(abs(high["ttc"]), abs(low["ttc"])) <= EPS else "tie_nonzero")
            equal = completion_vector(high) == completion_vector(low)
            legacy = next((name for name, rival in (("high", "low"), ("low", "high"))
                           if dominates(branches[name], branches[rival], commitments)), None)
        draws.append({"seed": seed, "duration": duration, "class": classification, "completion_equal": equal,
                      "legacy_winner": legacy, "branches": branches})
    bins = Counter(draw["class"] for draw in draws)
    vote = next((side for side in ("high", "low") if bins[side] >= spec["votes_needed_per_state"]), None)
    strict = next((side for side in ("high", "low") if bins[side] >= spec["direction_a_comparison_votes_needed"]), None)
    category = "conflict" if bins["high"] and bins["low"] else vote or (
        draws[0]["class"] if len(bins) == 1 else "mixed")
    result = {"site": site, "commitments": commitments, "draws": draws, "vote": vote, "strict_3_of_3_vote": strict,
              "site_class": category}
    seal(ROOT / "probe" / f"site_{site['ordinal']:02}.json", result)
    print(f"Site {site['ordinal']:02} ({site['load']} orders): {dict(bins)} vote={vote}", flush=True)
    return result


def totals(rows):
    draws = [draw for row in rows for draw in row["draws"]]
    by_draw = Counter(draw["class"] for draw in draws)
    by_site = Counter(row["site_class"] for row in rows)
    valid = sum(draw["completion_equal"] is not None for draw in draws)
    identical = sum(draw["completion_equal"] is True for draw in draws)
    return {"states": len(rows), "votes": sum(bool(row["vote"]) for row in rows),
            "strict_3_of_3_votes": sum(bool(row["strict_3_of_3_vote"]) for row in rows),
            "draw_classes": {name: by_draw[name] for name in ("high", "low", "tie0", "tie_nonzero", "invalid")},
            "site_classes": {name: by_site[name] for name in ("high", "low", "tie0", "tie_nonzero", "conflict", "mixed", "invalid")},
            "ttc_winner_blocked_by_legacy_dominance": sum(draw["class"] in ("high", "low")
                                                         and draw["legacy_winner"] != draw["class"] for draw in draws),
            "completion_equal": identical, "valid_pairs": valid, "completion_equal_rate": identical / valid if valid else None}


def historic_rates():
    rates = defaultdict(Counter)
    status = read_json(DIRECTION / "status.json")
    for name, sha in status["files_sha256"].items():
        path = DIRECTION / "probe" / name
        if digest(path) != sha:
            raise RuntimeError(f"Changed Direction A artifact: {name}")
        row = read_json(path)
        for draw in row["draws"]:
            high, low = (draw["branches"][side] for side in ("high", "low"))
            if high["valid"] and low["valid"]:
                rate = rates[str(row["site"]["load"])]
                rate["valid_pairs"] += 1
                rate["completion_equal"] += completion_vector(high) == completion_vector(low)
    return {load: {**counts, "completion_equal_rate": counts["completion_equal"] / counts["valid_pairs"]}
            for load, counts in sorted(rates.items())}


def execute(spec):
    with ProcessPoolExecutor(max_workers=8) as pool:
        state("development_bank", lock_sha256=digest(LOCK))
        groups = list(pool.map(build_group, spec["groups"]))
        complete = all(row["complete"] for row in groups)
        freeze = {"protocol_sha256": digest(LOCK), "groups": groups, "complete": complete}
        seal(ROOT / "scenario_freeze.json", freeze)
        if not complete:
            raise RuntimeError("A4 setup development bank did not meet the registered witness requirements")
        cases = list(load_cases(freeze, spec))
        state("screening_setup_states")
        candidates = list(pool.map(collect, [case for _, case in cases]))
        selected = sample(cases, candidates, spec)
        folder = ROOT / "probe"
        folder.mkdir(exist_ok=True)
        counts = {str(case["data_seed"]): len(items) for (_, case), items in zip(cases, candidates, strict=True)}
        seal(folder / "sites.lock.json", {"scenario_freeze_sha256": digest(ROOT / "scenario_freeze.json"),
                                        "qualifying_by_case": counts, "sites": selected})
        jobs = [pool.submit(run_site, job, spec)
                for (_, case), sites in zip(cases, selected, strict=True) for job in snapshots(case, sites)]
        state("development_probe", states=len(jobs), states_done=0)
        rows = []
        for future in as_completed(jobs):
            rows.append(future.result())
            state("development_probe", states=len(jobs), states_done=len(rows))
    aggregate = totals(rows)
    passed = aggregate["votes"] >= spec["threshold"]
    by_load = {str(load): totals([row for row in rows if row["site"]["load"] == load]) for load in (12, 24)}
    phase = "probe_passed_awaiting_confirmation" if passed else "probe_failed"
    decision = {"phase": phase, **SAFE, "passed": passed, "target_states": spec["target_states"],
                "threshold": spec["threshold"], "totals": aggregate, "by_load": by_load,
                "direction_a": historic_rates(), "qualifying_by_case": counts,
                "votes_by_load": {load: row["votes"] for load, row in by_load.items()},
                "protocol_sha256": digest(LOCK), "scenario_freeze_sha256": digest(ROOT / "scenario_freeze.json"),
                "sites_sha256": digest(folder / "sites.lock.json"), "workbook_sha256": digest(FROZEN),
                "files_sha256": {f"site_{row['site']['ordinal']:02}.json":
                                 digest(folder / f"site_{row['site']['ordinal']:02}.json") for row in rows}}
    verify_lock()
    if digest(WORKBOOK) != digest(FROZEN):
        raise RuntimeError("The desktop workbook changed during the probe")
    seal(folder / "decision.json", decision)
    atomic_json(ROOT / "status.json", decision)
    print(json.dumps({key: decision[key] for key in ("phase", "totals", "votes_by_load")}, ensure_ascii=False), flush=True)


def main():
    register_only = sys.argv[1:] == ["--register-only"]
    if sys.argv[1:] and not register_only:
        print("A4 setup training is locked. This entry point only runs the development probe.", file=sys.stderr)
        return 2
    if (ROOT / "probe" / "decision.json").exists():
        verify_lock()
        print("A4 setup probe has already been sealed.")
        return 0
    try:
        state("input_and_selfcheck")
        spec = register()
    except (ValueError, RuntimeError) as error:
        state("selfcheck_failed", error=str(error))
        print(str(error), file=sys.stderr)
        return 2
    if register_only:
        state("locked_before_generation", lock_sha256=digest(LOCK))
        print(f"Frozen A4 setup protocol: {digest(LOCK)}")
        return 0
    try:
        execute(spec)
    except Exception as error:
        state("stopped", error=str(error))
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
