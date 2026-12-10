"""L1 exact audit indexing and reuse of homogeneous crew rankings."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from inspect import getsource
import pickle
import sys
from time import perf_counter

import run
from factory_worker import worker_environment
from research_delivery.src.scenario_grid_a3_environment import audit_mixed_schedule
from research_delivery.src.scenario_grid_admission import digest, read_json
from research_delivery.src.scenario_grid_development import finish
from runtime import FastMixedModelEnv


def install_audit_index():
    original = worker_environment.check_schedule
    source = getsource(original)
    scan = ('    for oid,o in env.operations.items():\n'
            '        rows=sorted([r for r in env.records if r["operation"]==oid],key=lambda r:(r["start"],r["unit"]))\n')
    lookup = ('    by_operation=defaultdict(list)\n'
              '    for r in env.records:\n'
              '        by_operation[r["operation"]].append(r)\n'
              '    for oid,o in env.operations.items():\n'
              '        rows=sorted(by_operation.get(oid,()),key=lambda r:(r["start"],r["unit"]))\n')
    if source.count(scan) != 1:
        raise RuntimeError("The frozen independent material audit changed")
    namespace = original.__globals__.copy()
    exec(compile(source.replace(scan, lookup), "<L1 independent audit with indexed operation records>", "exec"), namespace)
    worker_environment.check_schedule = namespace[original.__name__]
    return original


class IndexedMixedEnv(FastMixedModelEnv):
    def crew_options(self, oid):
        cap = self.remaining_external_capacity(oid)
        if not cap or not self.l1_homogeneous:
            return super().crew_options(oid)
        self._cache()
        op = self.operations[oid]
        key = (tuple(sorted(op["crews"].items())), op["cycle_minutes"], cap)
        if key in self._crew_cache:
            return self._crew_cache[key]
        if self.l1_rank_token != self._cache_token:
            self.l1_rank_token = self._cache_token
            self.l1_ranks = {}
            self.l1_external = None
        elif not hasattr(self, "l1_external") or self.l1_external_token != self._cache_token:
            self.l1_external = None
        day = self.day

        def available(w):
            return w not in self.busy_workers and self._available(w, self.t, self.t + 1e-6)

        def until(w):
            return min((a-self.t for a, _ in self.workers[w].get("unavailable", ()) if a >= self.t), default=self.horizon)

        for team in op["crews"]:
            if team not in self.l1_ranks:
                normal = sorted((w for w in self.role_workers.get(team, ()) if available(w)), key=lambda w: (self.worker_load[w], w))
                self.l1_ranks[team] = normal, sorted(normal, key=until)
        if self.l1_external is None:
            external = sorted((w for w in self.external_ids if available(w) and self.workers[w].get("universal_substitute")),
                              key=lambda w: (w not in self.external_daily[day], self.worker_load[w], w))
            calendar = sorted(external, key=lambda w: (w not in self.external_daily[day], until(w)))
            self.l1_external = external, calendar
            self.l1_external_token = self._cache_token
        choices = []
        for index, prefer_external in ((0, False), (1, False), (0, True)):
            teams = [(self.l1_ranks[team][index], count) for team, count in op["crews"].items()]
            used = sum(max(0, count - len(people)) for people, count in teams)
            external = self.l1_external[index]
            if used > len(external):
                continue
            internal = []
            for people, count in teams:
                keep = min(len(people), count)
                take = min(keep, len(external) - used, max(0, cap - used)) if prefer_external else 0
                internal.extend(people[:keep-take])
                used += take
            selected = tuple(sorted(internal + external[:used]))
            if self._crew_feasible(oid, selected) and selected not in choices:
                choices.append(selected)
        self._crew_cache[key] = choices
        return choices


def fast_finish(env):
    env.__class__ = IndexedMixedEnv
    env.l1_products = sum(order["quantity"] for order in env.specs.values())
    env.l1_homogeneous = all(w.get("duration_factor", 1.0) == 1.0 for w in env.workers.values())
    env.l1_rank_token = None
    env.l1_ranks = {}
    env.l1_external = None
    env.l1_external_token = None
    return finish(env)


def init_worker():
    run.finish = fast_finish
    install_audit_index()


def compare(job):
    meta, action = job
    frozen = (run.ROOT / "states" / f"site_{meta['ordinal']:02d}.pickle").read_bytes()
    restored = []
    for driver in (finish, fast_finish):
        env = pickle.loads(frozen)
        env.start(action["task"], action["crew"])
        begin = perf_counter()
        driver(env)
        original = install_audit_index() if driver is fast_finish else None
        try:
            audit = audit_mixed_schedule(env)
        finally:
            if original is not None:
                worker_environment.check_schedule = original
        restored.append((env, audit, perf_counter() - begin))
    (a, a_audit, stock), (b, b_audit, faster) = restored
    if (a_audit != b_audit or not b_audit["valid"] or a.records != b.records or a.receipts != b.receipts
            or a.outage_log != b.outage_log or a.external_minutes != b.external_minutes):
        raise RuntimeError(f"Indexed L1 replay differs at site {meta['ordinal']}, task {action['task']}")
    return {"site": meta["ordinal"], "task": action["task"], "stock_seconds": stock, "indexed_seconds": faster}


def verify():
    metadata = read_json(run.ROOT / "enumeration.json")
    jobs = [(metadata[i], action) for i in (0, 3, 4, 6, 10, 11, 12, 15, 16, 19)
            for action in (metadata[i]["actions"][0], metadata[i]["actions"][-1])]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(compare, jobs))
    run.seal(run.ROOT / "indexed_runtime_equivalence.json", {"verified": True, "sources_sha256": digest(run.ROOT / "indexed_runtime.py"),
             "comparisons": rows, "scope": "exact schedule and independent audit; no changes to frozen code or data"})
    print(sum(r["stock_seconds"] for r in rows), sum(r["indexed_seconds"] for r in rows), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--verify":
        verify()
    else:
        proof = read_json(run.ROOT / "indexed_runtime_equivalence.json")
        if not proof["verified"] or proof["sources_sha256"] != digest(run.ROOT / "indexed_runtime.py"):
            raise RuntimeError("L1 indexed execution lacks valid equivalence evidence")
        run.ProcessPoolExecutor = partial(ProcessPoolExecutor, initializer=init_worker)
        run.main(int(sys.argv[1]) if len(sys.argv) > 1 else 18)
