"""Exact A5 SA replay that skips a physically unchanged dispatch prefix."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import pickle
import sys


ROOT = Path(__file__).resolve().parent
A5 = ROOT.parent
sys.path.insert(0, str(A5 / "frontier_search"))
import run_b0 as b0
from runtime_b0 import FastRankedSetup, InfeasibleSchedule, fastest_crew, resource_tags, result_for


class TraceEnv(FastRankedSetup):
    def __init__(self, case, priority):
        self.actions = ()
        super().__init__(case, priority, lookahead=4)

    def ready(self):
        self._cache()
        if self._ready_cache is None:
            self.actions = tuple(self.ranked_ready())
            self._ready_cache = list(self.actions[:1])
        return self._ready_cache.copy()


@dataclass
class Trace:
    clocks: dict
    dispatches: list
    ready: list
    top_five: list
    ready_at: dict
    conflicts: list
    reused: int
    mirror_only: bool


def rank_prefix(previous, positions, swap):
    # The swap only changes rank comparisons at dispatch points whose legal
    # candidate sets contain one of its two endpoints.
    left, right = swap
    incident = sorted(set(previous.ready_at.get(left, ())) | set(previous.ready_at.get(right, ())))
    top = previous.top_five.copy()
    for index in incident:
        joined = tuple(sorted(previous.ready[index], key=positions.__getitem__)[:5])
        if joined[0] != previous.top_five[index][0]:
            return index, top
        top[index] = joined
    return len(previous.dispatches), top


def branches_at(previous, divergence, priority, positions):
    clock = max(index for index in previous.clocks if index <= divergence)
    env = pickle.loads(previous.clocks[clock])
    old = env.priority_list
    env.priority_list = priority
    env.position = positions
    env.enabled = type(env.enabled)(list, {
        family: sorted(positions[old[rank]] for rank in queue)
        for family, queue in env.enabled.items()
    })
    env._cache_token = None
    return env, clock, {i: data for i, data in previous.clocks.items() if i <= clock}


def conflict_rows(top, tags):
    return [(first, other) for first, *alternatives in top
            for other in alternatives if not tags[first].isdisjoint(tags[other])]


def replay(case, lots, tags, source, priority, current=None, previous=None, swap=None):
    if previous is None:
        env, prefix, clocks = TraceEnv(case, priority), 0, {}
        dispatches, ready, top = [], [], []
    else:
        positions = {task: rank for rank, task in enumerate(priority)}
        divergence, updated = rank_prefix(previous, positions, swap)
        if divergence == len(previous.dispatches):
            unchanged = updated == previous.top_five
            conflicts = previous.conflicts if unchanged else conflict_rows(updated, tags)
            result = {**current, "source": source, "priority": priority}
            return result, Trace(previous.clocks, previous.dispatches, previous.ready, updated, previous.ready_at,
                                 conflicts, divergence, True)
        env, prefix, clocks = branches_at(previous, divergence, priority, positions)
        dispatches, ready, top = previous.dispatches[:prefix], previous.ready[:prefix], updated[:prefix]
    try:
        while not env.done:
            step = len(dispatches)
            env.dispatch_index = step
            if step % 1024 == 0 and step not in clocks:
                clocks[step] = pickle.dumps(env, protocol=pickle.HIGHEST_PROTOCOL)
            env.advance()
            if env.done:
                break
            task = env.ready()[0]
            crew = fastest_crew(env, task)
            dispatches.append([env.t, task, crew])
            ready.append(env.actions)
            top.append(env.actions[:5])
            env.start(task, crew)
    except InfeasibleSchedule as error:
        return {"valid": False, "source": source, "priority": priority, "audit_errors": [str(error)]}, None
    visited = defaultdict(list)
    for index, legal in enumerate(ready):
        for task in legal:
            visited[task].append(index)
    trace = Trace(clocks, dispatches, ready, top, visited, conflict_rows(top, tags), prefix, False)
    return result_for(env, case, lots, priority, source, dispatches), trace


def tags_for(case, lots):
    by_family = resource_tags(case)
    return {task: by_family[lot[3]] for task, lot in lots.items()}
