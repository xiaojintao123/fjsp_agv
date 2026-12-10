"""Run bounded A5 rollout search from serialized dispatch states."""

import heapq
from itertools import islice
from pathlib import Path
import pickle
import sys
from time import perf_counter


ROOT = Path(__file__).resolve().parent
A5 = ROOT.parent
sys.path.insert(0, str(A5 / "frontier_search"))

import run_b0 as b0
from runtime_b0 import IndexedSetup, catalog, result_for
from factory_worker.delivery_objective import score_deliveries
from factory_worker.environment import InfeasibleSchedule
from research_delivery.src.scenario_grid_development import fastest_crew, finish, fingerprint


FUTURE_OUTAGE_EVENTS = {"equipment_failure", "equipment_recovery"}


def forecast_snapshot(snapshot):
    env = pickle.loads(snapshot)
    secret = {event.id for event in env.outages if event.start > env.t}
    if secret:
        env.events[:] = [
            event for event in env.events
            if event[2] not in FUTURE_OUTAGE_EVENTS or event[3].id not in secret
        ]
        heapq.heapify(env.events)
        env.outages = tuple(event for event in env.outages if event.id not in secret)
        if any(event.start > env.t for event in env.outages):
            raise RuntimeError("A forecast still contains a future equipment failure")
    return pickle.dumps(env, protocol=pickle.HIGHEST_PROTOCOL), sorted(secret)


def score_action(snapshot, case, task, crew, rank):
    start = perf_counter()
    branch = pickle.loads(snapshot)
    row = {"task": task, "crew": crew, "candidate_rank": rank}
    try:
        branch.start(task, crew)
        finish(branch)
        deliveries = score_deliveries(case["orders"], branch.receipts, branch.t)
        if not deliveries["all_registered_orders_complete"]:
            raise RuntimeError(f"Forecast ended with undelivered orders: {task}")
        row.update(
            twt=deliveries["weighted_tardiness_minutes"],
            node_deficit=sum(node["deficit"] for node in branch.node_metrics(case["nodes"])),
            status="complete",
        )
    except InfeasibleSchedule as error:
        row.update(status="infeasible", reason=str(error))
    row["seconds"] = perf_counter() - start
    return row


def branch_key(row):
    return row["node_deficit"], round(row["twt"], 8), row["candidate_rank"]


def dispatch_r0(env, dispatches, forced):
    """Replay an actual prefix if supplied, otherwise dispatch R0."""
    while not env.done:
        env.advance()
        if env.done:
            break
        if len(dispatches) < len(forced):
            original_time, task, crew = forced[len(dispatches)]
            if abs(original_time - env.t) > 1e-8 or tuple(crew) != tuple(fastest_crew(env, task)):
                raise RuntimeError(f"Stock dispatch does not reproduce the actual prefix: {task}")
        else:
            task = env.ready()[0]
            crew = fastest_crew(env, task)
        dispatches.append([env.t, task, crew])
        env.start(task, crew)
    return dispatches


def actual_result(env, case, lots, dispatches, source, indexed):
    if indexed:
        with b0.indexed_audit():
            row = result_for(env, case, lots, None, source, dispatches)
    else:
        row = result_for(env, case, lots, None, source, dispatches)
    if not row["valid"] or len(dispatches) != len(lots):
        raise RuntimeError(f"Actual A5 schedule failed resource audit: {row.get('audit_errors')}")
    return row


def record_curve(env, case, lots, dispatches, source, stock_check=False):
    start = perf_counter()
    branch = pickle.loads(pickle.dumps(env, protocol=pickle.HIGHEST_PROTOCOL))
    prefix = dispatches.copy()
    complete = dispatch_r0(branch, prefix, [])
    row = actual_result(branch, case, lots, complete, source, indexed=True)
    if stock_check:
        stock = b0.a4.environment(case)
        stock_dispatches = dispatch_r0(stock, [], dispatches)
        comparison = actual_result(stock, case, lots, stock_dispatches, source, indexed=False)
        if comparison != row:
            keys = [key for key in row if row[key] != comparison.get(key)]
            raise RuntimeError(f"Independent stock replay disagrees with B4: {keys}")
    return {"result": row, "stock_replay_verified": stock_check, "verification_seconds": perf_counter() - start}


def run_arm(case, seed, arm, archived_priority, spec, on_step):
    started = perf_counter()
    lots = catalog(case)
    env = IndexedSetup(case)
    due = {order: row["due_minutes"] for order, row in env.specs.items()}
    if arm == "B3":
        if len(archived_priority) != len(lots) or set(archived_priority) != lots.keys():
            raise RuntimeError("Frozen B3 priority has an invalid catalog")
        rank = {task: index for index, task in enumerate(archived_priority)}
        candidate_key = rank.__getitem__
    else:
        def candidate_key(task):
            return due[lots[task][0]], task

    limit = spec["search_points"]
    budgets = spec["curve_prefix_budgets"]
    dispatches, decisions = [], []
    searched_slots = set()
    rollout_count = 0
    decision_seconds = compute_seconds = 0.0
    source = f"B4_{arm}"
    curve = {0: {"search_points": 0, "rollouts": 0, "search_seconds": 0.0,
                 **record_curve(env, case, lots, dispatches, source, stock_check=True)}}
    expected = case["neutral_reference"]
    baseline = curve[0]["result"]
    if (baseline["schedule_sha256"], baseline["nodes"], baseline["outages"]) != (
        expected["schedule_sha256"], expected["nodes"], expected["outages"]
    ):
        raise RuntimeError(f"B4 R0 continuation differs from the frozen A5 witness {seed}")

    while not env.done:
        env.advance()
        if env.done:
            break
        original = task = env.ready()[0]
        crew = fastest_crew(env, task)
        slot = len(dispatches) * limit // len(lots)
        chosen = None
        if slot not in searched_slots and len(list(islice(env._ready_tasks(), 2))) > 1:
            search_started = perf_counter()
            searched_slots.add(slot)
            candidates = heapq.nsmallest(spec["top_k"], env._ready_tasks(), key=candidate_key)
            if len(candidates) < 2 or len(set(candidates)) != len(candidates):
                raise RuntimeError("B4 candidate enumeration disagrees with ready state")
            snapshot, hidden = forecast_snapshot(pickle.dumps(env, protocol=pickle.HIGHEST_PROTOCOL))
            outcomes = [
                score_action(snapshot, case, candidate, fastest_crew(env, candidate), index)
                for index, candidate in enumerate(candidates, 1)
            ]
            complete = [row for row in outcomes if row["status"] == "complete"]
            if complete:
                chosen = min(complete, key=branch_key)
                task, crew = chosen["task"], chosen["crew"]
            decision_seconds += perf_counter() - search_started
            rollout_count += len(outcomes)
            compute_seconds += sum(row["seconds"] for row in outcomes)
            row = {
                "search_index": len(decisions) + 1,
                "dispatch_index": len(dispatches), "slot": slot, "t": env.t,
                "R0_action": original, "R0_in_top_k": original in candidates,
                "future_outages_excluded": hidden, "selected": task,
                "forecast_fallback_R0": chosen is None, "branches": outcomes,
                "cumulative_rollouts": rollout_count, "cumulative_search_seconds": decision_seconds,
            }
            decisions.append(row)
            on_step(row)
        dispatches.append([env.t, task, crew])
        env.start(task, crew)
        count = len(decisions)
        if count in budgets and count not in curve:
            curve[count] = {"search_points": count, "rollouts": rollout_count, "search_seconds": decision_seconds,
                            **record_curve(env, case, lots, dispatches, source, stock_check=count == limit)}

    final = actual_result(env, case, lots, dispatches, source, indexed=True)
    if limit not in curve:
        stock = b0.a4.environment(case)
        replay = dispatch_r0(stock, [], dispatches)
        if actual_result(stock, case, lots, replay, source, indexed=False) != final:
            raise RuntimeError(f"Stock A5 disagrees with B4 final replay: {seed}/{arm}")
        curve[limit] = {"search_points": len(decisions), "rollouts": rollout_count, "search_seconds": decision_seconds,
                        "result": final, "stock_replay_verified": True}
    if curve[limit]["result"] != final:
        raise RuntimeError("The logged 120-point continuation and actual final schedule differ")
    for budget in budgets:
        if budget not in curve:
            if budget < len(decisions):
                raise RuntimeError("A requested nested budget checkpoint is missing")
            curve[budget] = curve[limit]
    return {
        "seed": seed, "arm": arm, "curve": {str(key): curve[key] for key in budgets},
        "search_points": len(decisions), "rollouts": rollout_count, "search_seconds": decision_seconds,
        "rollout_seconds": compute_seconds, "wall_seconds": perf_counter() - started,
        "actual_dispatch_sha256": fingerprint(dispatches),
        "changed_from_R0": sum(row["selected"] != row["R0_action"] for row in decisions),
        "R0_in_top_k_count": sum(row["R0_in_top_k"] for row in decisions),
        "forecast_fallback_count": sum(row["forecast_fallback_R0"] for row in decisions),
    }
