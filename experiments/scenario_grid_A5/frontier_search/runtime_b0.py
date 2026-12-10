"""Replay B0 priorities with A5 setup physics and an equivalent ranked index."""

from bisect import bisect_left
from dataclasses import dataclass
from heapq import merge
from itertools import islice
from pathlib import Path
import pickle
import sys


ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT.parents[1]
PROJECT = EXPERIMENTS.parent
A4 = EXPERIMENTS / "scenario_grid_A4/sequence_setup"
M9 = EXPERIMENTS / "scenario_grid_M9_20261209"
sys.path[:0] = [str(A4), str(PROJECT)]

import run as a4

sys.path.insert(0, str(M9))
import search_m9 as m9
from list_scheduler import catalog, initial_order, m8, resource_tags
from indexed_runtime import IndexedMixedEnv, install_audit_index
from factory_worker.delivery_objective import score_deliveries
from factory_worker.environment import InfeasibleSchedule
from research_delivery.src.scenario_grid_development import fastest_crew, fingerprint
from research_delivery.src.scenario_grid_setup import SetupMixedEnv, audit_setup_schedule


class StockRankedSetup(SetupMixedEnv):
    def __init__(self, case, priority):
        self.position = {task: index for index, task in enumerate(priority)}
        super().__init__(case["instance"], case["orders"], case["equipment_outages"])

    def ready(self):
        self._cache()
        if self._ready_cache is None:
            first = min(self._ready_tasks(), key=self.position.__getitem__, default=None)
            self._ready_cache = [] if first is None else [first]
        return self._ready_cache.copy()


class IndexedSetup(SetupMixedEnv, IndexedMixedEnv):
    def __init__(self, case):
        self.l1_products = sum(order["quantity"] for order in case["orders"])
        self.l1_homogeneous = all(w.get("duration_factor", 1.) == 1. for w in case["instance"]["workers"])
        self.l1_rank_token = None
        self.l1_ranks = {}
        self.l1_external = None
        self.l1_external_token = None
        super().__init__(case["instance"], case["orders"], case["equipment_outages"])


class FastRankedSetup(IndexedSetup):
    def __init__(self, case, priority, lookahead):
        self.priority_list = priority
        self.position = {task: index for index, task in enumerate(priority)}
        self.lookahead = lookahead
        self.alternatives = ()
        self.dispatch_index = 0
        self.first_enabled_at = {}
        super().__init__(case)

    def _refresh(self, oid):
        rank = self.position[oid]
        enabled = self.enabled[self.operations[oid]["family"]]
        index = bisect_left(enabled, rank)
        present = index < len(enabled) and enabled[index] == rank
        next_unit = self.committed[oid] + 1
        reachable = next_unit <= self.operations[oid]["quantity"] and all(
            self.completed[parent] * ratio.denominator >= next_unit * ratio.numerator
            for parent, ratio, _ in self.edges[oid]
        )
        if reachable and not present:
            enabled.insert(index, rank)
            self.first_enabled_at.setdefault(oid, self.dispatch_index)
        elif present and not reachable:
            enabled.pop(index)

    def ranked_ready(self):
        free = {}
        active_queues = []
        crew_availability = {}
        for family, queue in self.enabled.items():
            if not queue:
                continue
            op = self.templates[family]
            if self.family_active[family] >= self.max_parallel or self.family_daily[self.day,family] >= op["daily_cap"]:
                continue
            for resource in op["equipment"]:
                if resource not in free:
                    free[resource] = self.equipment[resource]-self.equipment_used[resource]-self._parked_capacity(resource)
            if any(n > free[resource] for resource,n in op["equipment"].items()):
                continue
            crew_key = (tuple(op["crews"].items()), op["cycle_minutes"],
                        max(0,self._source_instance["external_per_operation"].get(family,0)-self.family_external[family]))
            if crew_key not in crew_availability:
                crew_availability[crew_key] = bool(self.crew_options(self.priority_list[queue[0]]))
            if crew_availability[crew_key]:
                active_queues.append(queue)
        for rank in merge(*active_queues):
            task = self.priority_list[rank]
            if task not in self.pending_setup:
                yield task

    def ready(self):
        self._cache()
        if self._ready_cache is None:
            tasks = list(islice(self.ranked_ready(), self.lookahead + 1))
            self._ready_cache = tasks[:1]
            self.alternatives = tasks[1:]
        return self._ready_cache.copy()


@dataclass
class RankedReplay:
    clocks: dict
    dispatches: list
    conflicts: list
    enabled: dict
    reused_starts: int

    def branch(self, priority, swap):
        # Before either lot becomes precedence-enabled, both the chosen action
        # and the first five legal ranks (used for proposals) are identical.
        possible_difference = min(self.enabled[task] for task in swap)
        clock = max(i for i in self.clocks if i <= possible_difference)
        snapshot, conflicts_count = self.clocks[clock]
        env = pickle.loads(snapshot)
        old = env.priority_list
        env.priority_list = priority
        env.position = {task: rank for rank, task in enumerate(priority)}
        env.enabled = type(env.enabled)(list, {family: sorted(env.position[old[rank]] for rank in queue)
                                              for family, queue in env.enabled.items()})
        env._cache_token = None
        return env, clock, {k:v for k,v in self.clocks.items() if k <= clock}, self.dispatches[:clock], self.conflicts[:conflicts_count]


def ranked_replay(case, lots, source, priority, previous=None, swap=None):
    if previous is None:
        env = FastRankedSetup(case, priority, lookahead=4)
        reused = 0
        clocks, dispatches, conflicts = {}, [], []
    else:
        env, reused, clocks, dispatches, conflicts = previous.branch(priority, swap)
    tags = resource_tags(case)
    try:
        while not env.done:
            step = len(dispatches)
            env.dispatch_index = step
            if step % 1024 == 0 and step not in clocks:
                clocks[step] = pickle.dumps(env, protocol=pickle.HIGHEST_PROTOCOL), len(conflicts)
            env.advance()
            if env.done:
                break
            task = env.ready()[0]
            for other in env.alternatives:
                if tags[lots[task][3]] & tags[lots[other][3]]:
                    conflicts.append((task, other))
            crew = fastest_crew(env, task)
            dispatches.append([env.t, task, crew])
            env.start(task, crew)
    except InfeasibleSchedule as error:
        return {"valid": False, "source": source, "priority": priority, "audit_errors": [str(error)]}, None
    replay = RankedReplay(clocks, dispatches, conflicts, env.first_enabled_at, reused)
    return result_for(env, case, lots, priority, source, dispatches), replay


def select_rule(env, case, rule):
    if rule == "R0":
        return env.ready()[0]
    if rule == "WSPT":
        weights = {key: row["tardiness_weight"] for key, row in env.specs.items()}
        return min(env.all_ready(), key=lambda task: (env.processing_duration(task, fastest_crew(env, task))
                    / weights[env.operations[task]["order_id"]], task))
    return m8.m7.choose(env, case, {"family": rule, "threshold": 1.0}, {})[0]


def result_for(env, case, lots, priority, source, dispatches):
    score = score_deliveries(case["orders"], env.receipts, env.t)
    audit = audit_setup_schedule(env)
    if not audit["valid"] or not score["all_registered_orders_complete"] or len(env.records) != len(lots):
        return {"valid": False, "source": source, "priority": priority, "audit_errors": audit["errors"]}
    nodes = env.node_metrics(case["nodes"])
    missed = []
    for node in nodes:
        if not node["deficit"]:
            continue
        key = node["model"], node["operation"]
        late = sorted((time, uid) for time, uid in env.node_finishes[key] if time > node["due_minutes"] + 1e-8)
        missed.extend({"unit": uid, "model": key[0], "operation": key[1], "completion": time, "cutoff": node["due_minutes"]}
                      for time, uid in late[:node["deficit"]])
    deficit = sum(n["deficit"] for n in nodes)
    if len(missed) != deficit:
        raise RuntimeError("B0 missed unit accounting disagrees with node deficits")
    twt = score["weighted_tardiness_minutes"]
    return {"valid": True, "source": source, "priority": priority, "twt": twt, "node_deficit": deficit,
            "objective": twt + deficit * m9.PENALTY, "makespan": score["makespan_minutes"],
            "late_orders": score["deadline_violation_count"], "orders": score["orders"], "nodes": nodes,
            "missed_units": missed, "resource_audit": audit, "outages": env.outage_log,
            "schedule_sha256": fingerprint(env.records), "dispatch_sha256": fingerprint(dispatches),
            "setup_sha256": fingerprint(env.setup_intervals), "setup_holds_sha256": fingerprint(env.setup_holds)}


def simulate(case, lots, source, priority=None, fast=False):
    ranked = priority is not None
    if ranked and (len(priority) != len(lots) or set(priority) != lots.keys()):
        raise RuntimeError("B0 priority list does not contain every lot exactly once")
    if ranked:
        env = FastRankedSetup(case, priority, lookahead=4) if fast else StockRankedSetup(case, priority)
    else:
        env = IndexedSetup(case) if fast else a4.environment(case)
    tags = resource_tags(case)
    dispatches, conflicts = [], []
    try:
        while not env.done:
            env.advance()
            if env.done:
                break
            task = env.ready()[0] if ranked else select_rule(env, case, source)
            crew = fastest_crew(env, task)
            if ranked and fast:
                for other in env.alternatives:
                    if tags[lots[task][3]] & tags[lots[other][3]]:
                        conflicts.append((task, other))
            dispatches.append([env.t, task, crew])
            env.start(task, crew)
    except InfeasibleSchedule as error:
        return {"valid": False, "source": source, "priority": priority, "audit_errors": [str(error)]}, []
    actual_priority = priority if ranked else [event[1] for event in dispatches]
    return result_for(env, case, lots, actual_priority, source, dispatches), conflicts
