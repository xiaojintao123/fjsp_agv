"""L1-only exact fast paths for a homogeneous workforce and receipt accounting."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
import pickle
from time import perf_counter

import run
from factory_worker.delivery_objective import score_deliveries
from research_delivery.src.scenario_grid_a3_environment import MixedModelEnv, audit_mixed_schedule
from research_delivery.src.scenario_grid_admission import read_json
from research_delivery.src.scenario_grid_development import finish


class FastMixedModelEnv(MixedModelEnv):
    @property
    def done(self):
        # Each product emits one receipt only after its last BOM execution.
        return len(self._delivered_units) == self.l1_products

    def crew_options(self, oid):
        if self.remaining_external_capacity(oid) or not self.l1_homogeneous:
            return super().crew_options(oid)
        self._cache()
        op = self.operations[oid]
        requirements = tuple(sorted(op["crews"].items()))
        key = (requirements, op["cycle_minutes"], 0)
        if key in self._crew_cache:
            return self._crew_cache[key]
        if self.l1_rank_token != self._cache_token:
            self.l1_rank_token = self._cache_token
            self.l1_ranks = {}
        regular, calendar = [], []
        for team, count in requirements:
            if team not in self.l1_ranks:
                available = [w for w in self.role_workers.get(team, ())
                             if w not in self.busy_workers and self._available(w, self.t, self.t + 1e-6)]
                available.sort(key=lambda w: (self.worker_load[w], w))
                by_availability = sorted(available, key=lambda w: min(
                    (a - self.t for a, _ in self.workers[w].get("unavailable", ()) if a >= self.t), default=self.horizon))
                self.l1_ranks[team] = (available, by_availability)
            normal, absence = self.l1_ranks[team]
            if len(normal) < count:
                self._crew_cache[key] = []
                return []
            regular.extend(normal[:count])
            calendar.extend(absence[:count])
        candidates = dict.fromkeys((tuple(sorted(regular)), tuple(sorted(calendar))))
        choices = [crew for crew in candidates if self._crew_feasible(oid, crew)]
        self._crew_cache[key] = choices
        return choices


def fast_finish(env):
    env.__class__ = FastMixedModelEnv
    env.l1_products = sum(order["quantity"] for order in env.specs.values())
    env.l1_homogeneous = all(w.get("duration_factor", 1.0) == 1.0 for w in env.workers.values())
    env.l1_rank_token = None
    env.l1_ranks = {}
    return finish(env)


def initialize_worker():
    run.finish = fast_finish


def compare_one(case):
    root, ordinal, action = case
    snapshot = (root / "states" / f"site_{ordinal:02d}.pickle").read_bytes()
    times = []
    environments = []
    for driver in (finish, fast_finish):
        env = pickle.loads(snapshot)
        env.start(action["task"], action["crew"])
        start = perf_counter()
        driver(env)
        times.append(perf_counter() - start)
        environments.append(env)
    a, b = environments
    if (a.records != b.records or a.outage_log != b.outage_log or a.receipts != b.receipts or a.external_minutes != b.external_minutes
            or score_deliveries(a._original_orders, a.receipts, a.t) != score_deliveries(b._original_orders, b.receipts, b.t)
            or not all(audit_mixed_schedule(e)["valid"] for e in environments)):
        raise RuntimeError(f"L1 fast path differs at site {ordinal}, action {action}")
    return {"ordinal": ordinal, "task": action["task"], "original_seconds": times[0], "fast_seconds": times[1]}


def verify():
    metadata = read_json(run.ROOT / "enumeration.json")
    jobs = []
    for ordinal in (0, 3, 4, 7, 10, 11, 12, 16, 18, 19):
        meta = metadata[ordinal]
        for action in (meta["actions"][0], meta["actions"][-1]):
            jobs.append((run.ROOT, ordinal, action))
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(compare_one, jobs))
    run.seal(run.ROOT / "runtime_equivalence.json", {"comparisons": results, "verified_identical_full_schedule": True,
                 "match_scope": "records, receipts, outages, external minutes and delivery score; independent resource audit on both"})
    print(sum(row["original_seconds"] for row in results), sum(row["fast_seconds"] for row in results), flush=True)


if __name__ == "__main__":
    if len(run.sys.argv) > 1 and run.sys.argv[1] == "--verify":
        verify()
    else:
        if not read_json(run.ROOT / "runtime_equivalence.json")["verified_identical_full_schedule"]:
            raise RuntimeError("L1 accelerated runner needs an exact equivalence receipt")
        run.ProcessPoolExecutor = partial(ProcessPoolExecutor, initializer=initialize_worker)
        run.main(int(run.sys.argv[1]) if len(run.sys.argv) > 1 else 18)
