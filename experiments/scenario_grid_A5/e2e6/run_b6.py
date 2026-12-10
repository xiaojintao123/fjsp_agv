"""Paired B6 annealing with nested budgets and resumable evidence."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes
import json
from math import exp
from multiprocessing import get_context
from pathlib import Path
from random import Random
import struct
import sys
from time import perf_counter

from engine_b6 import A5, ROOT, b0, replay, tags_for
from runtime_b0 import ranked_replay
from factory_worker.atomic_io import atomic_json
from research_delivery.src.scenario_grid_admission import digest, read_json


B3 = A5 / "e2e3"
B4 = A5 / "e2e4"
SAFE = {"training_episodes": 0, "formal_test_cases_read": 0}
SPEC = ROOT / "protocol.json"
LOCK = ROOT / "lock.json"
_core = None


def set_status(phase, **fields):
    atomic_json(ROOT / "status.json", {"phase": phase, **SAFE, **fields})


def verify_lock():
    for name, expected in read_json(LOCK)["sha256"].items():
        b0.checked(b0.PROJECT / name, expected)
    b0.checked(b0.a4.WORKBOOK, digest(b0.a4.FROZEN))


def register():
    spec = read_json(SPEC)
    old = read_json(B4 / "decision.json")
    b0.checked(B4 / "lock.json", old["lock_sha256"])
    old_lock = read_json(B4 / "lock.json")
    refs = old["references"]
    if (set(spec["cases"]) != set(refs) or tuple(spec["budgets"]) != (50, 100, 200, 300)
        or len(set(spec["paired_seeds"])) != 5 or old["formal_test_cases_read"] or old["training_episodes"]):
        raise RuntimeError("B6 must follow the sealed budgets and three frozen development references")
    if (b0.m9.STEPS, b0.m9.START_TEMP, b0.m9.END_TEMP, b0.m9.PENALTY) != (300, 10000, 100, 1000000):
        raise RuntimeError("B6 requires the B0-fix M9 annealing settings")
    for seed, ref in refs.items():
        path = b0.PROJECT / ref["path"]
        b0.checked(path, ref["sha256"])
        b0.checked(B3 / "scorer" / f"{seed}_priority.json", ref["B3_priority_sha256"])
        if read_json(path)["split"] != "development" or ref["original_R0_deficit"]:
            raise RuntimeError(f"B6 needs a frozen development case and feasible R0: {seed}")
    paths = [SPEC, Path(__file__), ROOT / "engine_b6.py", B4 / "decision.json", B4 / "lock.json",
             *(b0.PROJECT / path for path in old_lock["sha256"])]
    b0.a4.seal(LOCK, {"id": spec["experiment"], **SAFE, "references": refs,
                     "sha256": {p.relative_to(b0.PROJECT).as_posix(): digest(p) for p in paths}})
    verify_lock()
    return spec, refs


def logical_cpus():
    if sys.platform != "win32":
        return [None] * 8
    from ctypes import wintypes

    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    mask, system = ctypes.c_size_t(), ctypes.c_size_t()
    fun = kernel.GetProcessAffinityMask
    fun.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    if not fun(kernel.GetCurrentProcess(), ctypes.byref(mask), ctypes.byref(system)):
        return [None] * 8
    query = kernel.GetSystemCpuSetInformation
    query.argtypes = [wintypes.LPVOID, wintypes.ULONG, ctypes.POINTER(wintypes.ULONG), wintypes.HANDLE, wintypes.ULONG]
    length = wintypes.ULONG()
    query(None, 0, ctypes.byref(length), None, 0)
    if not length.value:
        return [None] * 8
    raw = ctypes.create_string_buffer(length.value)
    if not query(raw, length, ctypes.byref(length), None, 0):
        return [None] * 8
    offset, cores = 0, {}
    while offset < length.value:
        size, kind = struct.unpack_from("<II", raw, offset)
        if kind == 0:
            _, group, logical, core, _, _, efficiency = struct.unpack_from("<IH5B", raw, offset + 8)
            if group == 0 and mask.value & (1 << logical):
                cores.setdefault((efficiency, core), logical)
        offset += size
    return [value for _, value in sorted(cores.items(), key=lambda item: (-item[0][0], item[0][1]))] or [None] * 8


def pin_worker(queue):
    global _core
    _core = queue.get()
    if _core is None:
        return
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), 1 << _core):
        raise RuntimeError(f"B6 worker could not bind to logical CPU {_core}")


def jobs_for(spec, refs):
    jobs = []
    prepared = {}
    for seed in spec["cases"]:
        case = b0.case_for(refs[seed])
        lots = b0.catalog(case)
        b3_path = B3 / "scorer" / f"{seed}_priority.json"
        ranking = read_json(b3_path)["priority"]
        prepared[seed] = (sorted(lots), {"B3": ranking, **{arm: b0.initial_order(case, lots, arm) for arm in ("EDD", "R0")}})
    for rng in spec["paired_seeds"]:
        for seed in ("380400", "380500", "380300"):
            ids, static = prepared[seed]
            permuted = ids.copy()
            Random(f"B6/start/{seed}/{rng}").shuffle(permuted)
            groups = {}
            for arm in spec["starts"]:
                priority = static[arm] if arm != "random" else permuted
                if len(priority) != len(ids) or set(priority) != set(ids):
                    raise RuntimeError(f"B6 initialization is not a full legal lot permutation: {seed}/{arm}")
                groups.setdefault(tuple(priority), []).append(arm)
            jobs.extend((seed, rng, aliases, list(priority), refs[seed], spec["budgets"])
                        for priority, aliases in groups.items())
    return jobs


def register_candidate(archive, candidate, evaluation):
    if not candidate["valid"]:
        return
    bucket = "feasible" if candidate["node_deficit"] == 0 else "deficient"
    old = archive.get(bucket)
    key = candidate["objective"], candidate["makespan"]
    if old is None or key < (old["row"]["objective"], old["row"]["makespan"]):
        archive[bucket] = {"evaluation": evaluation, "row": candidate}


def selected(archive):
    return archive.get("feasible") or archive.get("deficient")


def require_same(result, trace, reference, reference_trace, label):
    if (result != reference or (trace is None) != (reference_trace is None)
        or (trace is not None and (trace.conflicts != reference_trace.conflicts
                                   or trace.dispatches != reference_trace.dispatches))):
        raise RuntimeError(f"B6 accelerated replay changes B0 SA semantics: {label}")


def run_walk(job):
    seed, paired_seed, aliases, initial, ref, budgets = job
    arm = aliases[0]
    label = f"{seed}/{paired_seed}/{arm}"
    directory = ROOT / "runs" / seed / str(paired_seed) / arm
    directory.mkdir(parents=True, exist_ok=True)
    final, progress = directory / "result.json", directory / "progress.json"
    lock = digest(LOCK)
    if final.exists():
        old = read_json(final)
        if old["lock_sha256"] != lock or old["case_sha256"] != ref["sha256"] or old["aliases"] != aliases:
            raise RuntimeError(f"B6 existing walk has different provenance: {label}")
        return old
    case = b0.case_for(ref)
    lots = b0.catalog(case)
    tags = tags_for(case, lots)
    random_state = Random(paired_seed)
    archive, history, curve, witnesses = {}, [], {}, {}
    first_hit = first_feasible = None
    verified_prefix = verified_mirror = False
    accrued = 0.
    start = perf_counter()
    with b0.indexed_audit():
        if progress.exists():
            receipt = read_json(progress)
            if receipt["lock_sha256"] != lock or receipt["case_sha256"] != ref["sha256"] or receipt["aliases"] != aliases:
                raise RuntimeError(f"B6 saved progress has different provenance: {label}")
            current, history, archive = receipt["current"], receipt["history"], receipt["archive"]
            curve, witnesses = receipt["curve"], receipt["witnesses"]
            first_hit, first_feasible = receipt["first_hit"], receipt["first_feasible"]
            accrued = receipt["elapsed"]
            verified_prefix, verified_mirror = receipt["verified_prefix"], receipt["verified_mirror"]
            version, state, gaussian = receipt["rng"]
            random_state.setstate((version, tuple(state), gaussian))
            actual, trace = replay(case, lots, tags, current["source"], current["priority"])
            if actual != current or trace is None:
                raise RuntimeError(f"B6 resumed priority does not reproduce its recorded schedule: {label}")
        else:
            current, trace = replay(case, lots, tags, "initial", initial)
            old, old_trace = ranked_replay(case, lots, "initial", initial)
            require_same(current, trace, old, old_trace, label)
            if not current["valid"] or trace is None:
                raise RuntimeError(f"B6 start is physically invalid for the M9 kernel: {label}")
            if "R0" in aliases and (current["node_deficit"] != 0 or current["twt"] != ref["R0"]
                                     or current["schedule_sha256"] != ref["schedule_sha256"]):
                raise RuntimeError(f"B6 R0 does not match the frozen A5 trace: {label}")
            register_candidate(archive, current, 1)
            if current["node_deficit"] == 0:
                first_feasible = 1
                if current["twt"] <= ref["SA"] * 1.02 + 1e-8:
                    first_hit = 1
            history.append({"evaluation": 1, "mode": "initial", "accepted": True, **b0.compact(current)})

        for count in range(len(history) + 1, max(budgets) + 1):
            proposal_index = count - 1
            priority = current["priority"]
            left, right, mode = b0.m9.proposed_swap(random_state, proposal_index, priority, current, trace.conflicts, lots)
            proposal = priority.copy()
            i, j = priority.index(left), priority.index(right)
            proposal[i], proposal[j] = proposal[j], proposal[i]
            trial, trial_trace = replay(case, lots, tags, f"evaluation_{count:03d}",
                                        proposal, current, trace, (left, right))
            if trial_trace is not None:
                check = (trial_trace.mirror_only and not verified_mirror) or (
                    not trial_trace.mirror_only and trial_trace.reused and not verified_prefix
                )
                if check:
                    full, full_trace = ranked_replay(case, lots, trial["source"], proposal)
                    require_same(trial, trial_trace, full, full_trace, f"{label}/{count}")
                    if trial_trace.mirror_only:
                        verified_mirror = True
                    else:
                        verified_prefix = True
            temperature = b0.m9.temperature(proposal_index)
            accepted = False
            if trial["valid"]:
                delta = trial["objective"] - current["objective"]
                accepted = delta <= 0 or random_state.random() < exp(-delta / temperature)
                if accepted:
                    current, trace = trial, trial_trace
                register_candidate(archive, trial, count)
                if trial["node_deficit"] == 0:
                    if first_feasible is None:
                        first_feasible = count
                    if first_hit is None and trial["twt"] <= ref["SA"] * 1.02 + 1e-8:
                        first_hit = count
            history.append({"evaluation": count, "mode": mode, "swap": [left, right], "temperature": temperature,
                            "accepted": accepted, "resimulated": not bool(trial_trace and trial_trace.mirror_only),
                            "reused_dispatches": trial_trace.reused if trial_trace else 0, **b0.compact(trial)})
            if count in budgets:
                best = selected(archive)
                curve[str(count)] = {"winner_evaluation": best["evaluation"], **b0.compact(best["row"])}
                witnesses[str(best["evaluation"])] = best["row"]
            if count % 10 == 0:
                atomic_json(progress, {"lock_sha256": lock, "case_sha256": ref["sha256"], "aliases": aliases,
                                       "completed": count, "history": history, "current": current, "archive": archive,
                                       "curve": curve, "witnesses": witnesses, "rng": random_state.getstate(),
                                       "first_feasible": first_feasible, "first_hit": first_hit,
                                       "elapsed": accrued + perf_counter() - start, "verified_prefix": verified_prefix,
                                       "verified_mirror": verified_mirror})
            if count % 50 == 0:
                incumbent = selected(archive)["row"]
                print(f"B6 {label} {count}/300  TWT={incumbent['twt']:.2f} deficit={incumbent['node_deficit']}", flush=True)
    verified = []
    for evaluation, witness in witnesses.items():
        physical, _ = b0.simulate(case, lots, witness["source"], witness["priority"])
        if physical != witness:
            raise RuntimeError(f"B6 independent stock A5 witness differs: {label}/{evaluation}")
        verified.append(int(evaluation))
    result = {"lock_sha256": lock, "case_sha256": ref["sha256"], "case": seed, "seed": paired_seed, "arm": arm,
              "aliases": aliases, "initial": initial, "history": history, "curve": curve,
              "first_feasible": first_feasible, "first_target": first_hit, "threshold_TWT": ref["SA"] * 1.02,
              "stock_verified_evaluations": sorted(verified), "cpu_core": _core,
              "elapsed_seconds_including_audits": accrued + perf_counter() - start}
    b0.a4.seal(final, result)
    print(f"B6 {label} complete", flush=True)
    return result


def execute():
    spec, refs = register()
    jobs = jobs_for(spec, refs)
    manifest = [
        {"case": case, "seed": seed, "canonical": aliases[0], "logical_arms": aliases,
         "path": f"runs/{case}/{seed}/{aliases[0]}/result.json"}
        for case, seed, aliases, *_ in jobs
    ]
    b0.a4.seal(ROOT / "walks.json", manifest)
    cores = logical_cpus()
    context = get_context("spawn")
    queue = context.Queue()
    for core in cores:
        queue.put(core)
    complete = 0
    set_status("annealing", actual_walks=len(jobs), logical_walks=60, completed=complete, worker_cpus=cores)
    with ProcessPoolExecutor(max_workers=len(cores), mp_context=context, initializer=pin_worker, initargs=(queue,)) as pool:
        futures = [pool.submit(run_walk, job) for job in jobs]
        for future in as_completed(futures):
            future.result()
            complete += 1
            set_status("annealing", actual_walks=len(jobs), logical_walks=60, completed=complete, worker_cpus=cores)
    queue.close()
    verify_lock()
    set_status("walks_complete", actual_walks=len(jobs), logical_walks=60, completed=complete, worker_cpus=cores)


if __name__ == "__main__":
    if sys.argv[1:]:
        raise SystemExit("B6 only accepts the frozen paired comparison")
    try:
        execute()
    except Exception as error:
        set_status("stopped", error=str(error))
        raise
