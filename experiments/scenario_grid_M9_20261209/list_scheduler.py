"""Playback of a complete priority list using the frozen mixed-model simulator."""

from bisect import bisect_left
from collections import defaultdict
from heapq import merge
from itertools import islice
from pathlib import Path
import sys


M8 = Path(__file__).resolve().parents[1] / "scenario_grid_M8_20261209"
sys.path.insert(0, str(M8))
import scan_m8 as m8
from factory_worker.delivery_objective import score_deliveries
from indexed_runtime import IndexedMixedEnv
from research_delivery.src.scenario_grid_a3_environment import MixedModelEnv


bas = m8.bas
PENALTY = 1_000_000


def catalog(case):
    lot_info = {}
    for order in case["orders"]:
        order_id, model = order["id"], order["model"]
        route = case["instance"]["bom"][model]
        for unit in range(1, order["quantity"]+1):
            uid = f"{order_id}/u{unit}"
            for family, job in route.items():
                for repetition in range(1, job["runs_per_product"]+1):
                    lot_info[f"{uid}/{family}:{repetition}"] = (order_id, uid, model, family, repetition)
    return lot_info


def initial_order(case, lots, policy):
    field = {"EDD": "due_minutes", "R0": "neutral_priority"}[policy]
    key = {row["id"]: row[field] for row in case["orders"]}
    return sorted(lots, key=lambda lot: (key[lots[lot][0]], lot))


class StockRankedEnv(MixedModelEnv):
    def __init__(self, case, priority):
        self.position = {task: index for index, task in enumerate(priority)}
        super().__init__(case["instance"], case["orders"], case["equipment_outages"])

    def ready(self):
        self._cache()
        if self._ready_cache is None:
            selected = min(self._ready_tasks(), key=self.position.__getitem__, default=None)
            self._ready_cache = [selected] if selected is not None else []
        return self._ready_cache.copy()


class IndexedRankedEnv(IndexedMixedEnv):
    def __init__(self, case, priority, lookahead):
        self.l1_products = sum(order["quantity"] for order in case["orders"])
        self.l1_homogeneous = all(w.get("duration_factor", 1.) == 1. for w in case["instance"]["workers"])
        self.l1_rank_token = None
        self.l1_ranks = {}
        self.l1_external = None
        self.l1_external_token = None
        self.priority_list = priority
        self.position = {task: index for index, task in enumerate(priority)}
        self.lookahead = lookahead
        self.alternatives = ()
        super().__init__(case["instance"], case["orders"], case["equipment_outages"])

    def _refresh(self, oid):
        rank = self.position[oid]
        enabled = self.enabled[self.operations[oid]["order_id"]]
        index = bisect_left(enabled, rank)
        present = index < len(enabled) and enabled[index] == rank
        next_unit = self.committed[oid] + 1
        reachable = next_unit <= self.operations[oid]["quantity"] and all(
            self.completed[parent] * ratio.denominator >= next_unit * ratio.numerator for parent, ratio, _ in self.edges[oid])
        if reachable and not present:
            enabled.insert(index, rank)
        elif present and not reachable:
            enabled.pop(index)

    def ranked_ready(self):
        self._cache()
        if self._eligibility_key != self._cache_token:
            self._eligibility_key = self._cache_token
            self._family_available = {}
        family_available = self._family_available
        enabled = [queue for queue in self.enabled.values() if queue]
        for rank in merge(*enabled):
            task = self.priority_list[rank]
            if not self._uniform_material_mode:
                if self.structurally_ready(task) and self.crew_options(task):
                    yield task
                continue
            family = self.operations[task]["family"]
            if family not in family_available:
                family_available[family] = self._family_feasible(family) and bool(self.crew_options(task))
            if family_available[family]:
                yield task

    def ready(self):
        self._cache()
        if self._ready_cache is None:
            choices = list(islice(self.ranked_ready(), 1 + self.lookahead))
            self._ready_cache = choices[:1]
            self.alternatives = choices[1:]
        return self._ready_cache.copy()


def resource_tags(case):
    return {op["id"]: {*(f"crew:{name}" for name in op["crews"]), *(f"equipment:{name}" for name in op["equipment"])}
            for op in case["instance"]["operations"]}


def evaluate(case, priority, lots, accelerated=True):
    if len(priority) != len(lots) or set(priority) != lots.keys():
        raise RuntimeError("A list must contain each registered lot exactly once")
    env = IndexedRankedEnv(case, priority, lookahead=4) if accelerated else StockRankedEnv(case, priority)
    tags = resource_tags(case)
    conflicts = []
    while not env.done:
        env.advance()
        if env.done:
            break
        task = env.ready()[0]
        if accelerated:
            for alternative in env.alternatives:
                if tags[lots[task][3]] & tags[lots[alternative][3]]:
                    conflicts.append((task, alternative))
        env.start(task, bas.fastest_crew(env, task))
    score = score_deliveries(case["orders"], env.receipts, env.t)
    audit = bas.audit_mixed_schedule(env)
    if (not audit["valid"] or not score["all_registered_orders_complete"] or len(env.records) != len(lots)):
        raise RuntimeError(f"M9 complete replay failed resource audit: {audit['errors']}")
    nodes = env.node_metrics(case["nodes"])
    missed = []
    for node in nodes:
        if node["deficit"] == 0:
            continue
        key = node["model"], node["operation"]
        late = sorted((time, uid) for time, uid in env.node_finishes[key] if time > node["due_minutes"] + 1e-8)
        for time, uid in late[:node["deficit"]]:
            missed.append({"model": key[0], "operation": key[1], "unit": uid, "completion": time, "cutoff": node["due_minutes"],
                           "delay": time - node["due_minutes"]})
    missed.sort(key=lambda row: (row["cutoff"], row["delay"], row["unit"], row["operation"]))
    deficit = sum(node["deficit"] for node in nodes)
    if len(missed) != deficit:
        raise RuntimeError("M9 missed-unit accounting does not reconcile with node deficit")
    twt = score["weighted_tardiness_minutes"]
    details = {"twt": twt, "node_deficit": deficit, "objective": twt + PENALTY * deficit, "makespan": score["makespan_minutes"],
               "orders": score["orders"], "nodes": nodes, "missed_units": missed, "resource_audit": audit,
               "schedule_sha256": bas.fingerprint(env.records)}
    return details, env.records, conflicts


def prerequisite_lots(case, unit, family, model):
    route = case["instance"]["bom"][model]
    ancestors = set()
    pending = list(route[family]["predecessors"])
    while pending:
        node = pending.pop()
        if node in ancestors:
            continue
        ancestors.add(node)
        pending.extend(route[node]["predecessors"])
    direct = [f"{unit}/{family}:{i}" for i in range(1, route[family]["runs_per_product"]+1)]
    upstream = [f"{unit}/{name}:{i}" for name in sorted(ancestors) for i in range(1, route[name]["runs_per_product"]+1)]
    return direct, upstream


def dependency_ready(task, case, lots, scheduled, releases):
    order, unit, model, family, repetition = lots[task]
    route = case["instance"]["bom"][model]
    previous = ([f"{unit}/{family}:{repetition-1}"] if repetition > 1 else
                [f"{unit}/{parent}:{route[parent]['runs_per_product']}" for parent in route[family]["predecessors"]])
    return max(releases[order], max((scheduled[p]["end"] for p in previous), default=0.))


def repair_moves(case, priority, metrics, records, conflicts, lots):
    ranks = {lot: index for index, lot in enumerate(priority)}
    scheduled = {record["operation"]: record for record in records}
    releases = {order["id"]: order["release_minutes"] for order in case["orders"]}
    tags = resource_tags(case)
    seen = set()
    actual_preemptions = defaultdict(list)
    for blocker, candidate in conflicts:
        actual_preemptions[candidate].append(blocker)

    def moves_for(task, mode):
        row = scheduled[task]
        ready = dependency_ready(task, case, lots, scheduled, releases)
        family = lots[task][3]
        for blocker in actual_preemptions[task]:
            if ranks[blocker] < ranks[task] and (task, blocker) not in seen:
                seen.add((task, blocker))
                yield (task, blocker, mode + "_joint_ready")
        if ready >= row["start"] - 1e-8:
            return
        for blocker, interval in scheduled.items():
            if (ranks[blocker] < ranks[task] and interval["start"] <= row["start"] and interval["end"] > ready
                    and tags[family] & tags[lots[blocker][3]] and (task, blocker) not in seen):
                seen.add((task, blocker))
                yield (task, blocker, mode + "_waiting_resource_window")

    groups = [prerequisite_lots(case, value["unit"], value["operation"], value["model"]) for value in metrics["missed_units"]]
    for direct, _ in groups:
        for task in reversed(direct):
            yield from moves_for(task, "node")
    for _, upstream in groups:
        for task in sorted(upstream, key=lambda oid: (-(scheduled[oid]["start"] - dependency_ready(oid, case, lots, scheduled, releases)), oid)):
            yield from moves_for(task, "same_unit_predecessor")
