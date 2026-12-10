from __future__ import annotations

from typing import Dict, List, Optional, Any, Tuple
import numpy as np
import heapq
import itertools
import traceback

def _resolve_key(d: dict, x: Any, prefix: str = "") -> Any:
    """
    Mengembalikan key yang valid untuk dict d.
    x bisa: 17, "17", "M17", "A3".
    prioritas: exact -> digits -> prefix+digits
    """
    if not isinstance(d, dict):
        return x
    if x in d:
        return x

    s = str(x).strip()
    if s in d:
        return s

    digits = "".join(ch for ch in s if ch.isdigit())
    if digits:
        if digits in d:
            return digits
        if prefix and (prefix + digits) in d:
            return prefix + digits

    return s  # fallback (biar error kalau memang tidak ada)

def _norm_id(x, prefix: str) -> str:
    """
    Normalize id to prefixed string.
    Examples:
      x="M17" -> "M17"
      x="17"  -> "M17"
      x=17    -> "M17"
    """
    if x is None:
        return f"{prefix}0"
    if isinstance(x, str):
        s = x.strip()
        if s.startswith(prefix):
            return s
        # pure digits -> add prefix
        if s.isdigit():
            return f"{prefix}{s}"
        # already some other format -> keep as-is
        return s
    # numeric
    try:
        return f"{prefix}{int(x)}"
    except Exception:
        return f"{prefix}0"


def _norm_machine_id(mid):
    # mid bisa: 17, "17", "M17"
    if mid is None:
        return None
    if isinstance(mid, int):
        return f"M{mid}"
    s = str(mid)
    if s.startswith("M"):
        return s
    # kalau numeric string
    if s.isdigit():
        return f"M{s}"
    return s  # fallback

def _norm_agv_id(aid):
    # aid bisa: 0, "0", "A0"
    if aid is None:
        return None
    if isinstance(aid, int):
        return f"A{aid}"
    s = str(aid)
    if s.startswith("A"):
        return s
    if s.isdigit():
        return f"A{s}"
    return s

def _ensure_transport_map(job: dict) -> dict:
    if "_transport_by_op" not in job or not isinstance(job.get("_transport_by_op"), dict):
        job["_transport_by_op"] = {}
    return job["_transport_by_op"]


def _set_task_transport(job: dict, op_id: int, agv_id, status: str, **kwargs) -> None:
    mp = _ensure_transport_map(job)
    data = {
        "agv_id": _norm_agv_id(agv_id),
        "status": str(status),
    }
    data.update(kwargs)
    mp[int(op_id)] = data


def _get_task_transport(job: dict, op_id: int):
    mp = _ensure_transport_map(job)
    return mp.get(int(op_id), None)


def _clear_task_transport(job: dict, op_id: int) -> None:
    mp = _ensure_transport_map(job)
    mp.pop(int(op_id), None)


def _task_is_being_delivered(job: dict, op_id: int) -> bool:
    tr = _get_task_transport(job, int(op_id))
    if not isinstance(tr, dict):
        return False
    return str(tr.get("status", "")) in {"pickup", "loaded", "delivering"}

def _set_agv_active_transport(
    agv: dict,
    job_id,
    op_id,
    dest_loc,
    eta,
    pickup_loc=None,
    dest_type=None,
    machine_id=None,
    status: str = "loaded",
) -> None:
    """
    Task-level active transport tracker stored directly on AGV.

    This prevents CTA/PUT from relying on job-level _last_transport,
    which can be overwritten when multiple ops of the same job are active.
    """
    agv["_active_transport"] = {
        "job_id": _norm_id(job_id, "J"),
        "op_id": None if op_id is None else int(op_id),
        "pickup_loc": None if pickup_loc is None else int(pickup_loc),
        "dest_loc": int(dest_loc),
        "dest_type": None if dest_type is None else str(dest_type),
        "machine_id": None if machine_id is None else _norm_machine_id(machine_id),
        "eta": float(eta),
        "status": str(status),
    }


def _clear_agv_active_transport_if_match(agv: dict, job_id=None, op_id=None) -> None:
    """
    Clear AGV active transport only if it matches the exact task.
    If job_id/op_id are None, clear defensively.
    """
    active = agv.get("_active_transport", None)
    if not isinstance(active, dict):
        return

    if job_id is None and op_id is None:
        agv.pop("_active_transport", None)
        return

    ok = True

    if job_id is not None:
        ok = ok and (_norm_id(active.get("job_id", None), "J") == _norm_id(job_id, "J"))

    if op_id is not None:
        try:
            ok = ok and (int(active.get("op_id", -999999)) == int(op_id))
        except Exception:
            ok = False

    if ok:
        agv.pop("_active_transport", None)

def _proc_map_contains(proc_map: dict, machine_id: str) -> bool:
    """
    Robust check: does proc_map contain an entry for machine_id?
    Handles key format mismatches e.g. "M0" vs "0" vs 0.
    """
    if not proc_map:
        return False
    if machine_id in proc_map:
        return True
    # try without prefix
    digits = "".join(ch for ch in str(machine_id) if ch.isdigit())
    if digits:
        if digits in proc_map:
            return True
        # try alternate prefixed form
        alt = f"M{digits}" if not str(machine_id).startswith("M") else digits
        if alt in proc_map:
            return True
    return False


def _proc_map_get_pt(proc_map: dict, machine_id: str) -> float:
    """
    Robust get processing time from proc_map for machine_id.
    Returns float if found, else raises KeyError.
    """
    if machine_id in proc_map:
        return float(proc_map[machine_id])
    digits = "".join(ch for ch in str(machine_id) if ch.isdigit())
    if digits:
        if digits in proc_map:
            return float(proc_map[digits])
        alt = f"M{digits}" if not str(machine_id).startswith("M") else digits
        if alt in proc_map:
            return float(proc_map[alt])
    raise KeyError(f"machine_id={machine_id} not found in proc_map keys={list(proc_map.keys())}")


class EventManager:
    """
    Discrete event manager for DFJSP with AGVs.

    Supports 2 types of logistics:
    1) logistics to machine: loc(AGV)->pickup(job)->machine_loc, then processing
    2) logistics to finished product area (FPA): loc(AGV)->pickup(job)->finished_loc, no processing

    Event types:
    - agv_arrive_pickup
    - agv_arrive_machine
    - agv_arrive_finished
    - process_start
    - process_end
    """
    
    def __init__(
        self,
        jobs: Dict[str, Dict],
        machines: Dict[str, Dict],
        agvs: Dict[str, Dict],
        transport_time_matrix: np.ndarray,
        event_queue: List[Dict[str, Any]],
        finished_area_loc: int = 21,
        # disturbance: fuzzy transportation time
        fluctuation_prob: float = 0.0,
        fluctuation_amp_range: Tuple[float, float] = (0.0, 0.0),
        # disturbance: job rework
        rework_prob: float = 0.0,
        rework_max_times: int = 1,
        rework_mode: str = "repeat_last_op",   # repeat_last_op | repeat_first_op | repeat_prev_op
        rework_delay: float = 0.0,
        rng: Optional[np.random.Generator] = None,
        event_counter=None, 
    ):
        self.jobs = jobs
        self.machines = machines
        self.agvs = agvs
        self.TTM = transport_time_matrix
        self.event_queue = event_queue
        self._event_counter = event_counter if event_counter is not None else itertools.count()
        self.finished_area_loc = int(finished_area_loc)

        # --- fuzzy transportation time settings ---
        self.fluctuation_prob = float(fluctuation_prob)
        lo, hi = fluctuation_amp_range
        self.fluctuation_amp_range = (float(lo), float(hi))
        self.rng = rng if rng is not None else np.random.default_rng()

        # --- job rework settings ---
        self.rework_prob = float(rework_prob)
        self.rework_max_times = int(rework_max_times)
        self.rework_mode = str(rework_mode)
        self.rework_delay = float(rework_delay)

        # ======================================================
        # DEBUG REGISTRY: duplicate logistics-only tracking
        # ======================================================
        self._dbg_finish_schedule_calls = {}      # job_id -> count pemanggilan schedule_to_finished_area
        self._dbg_finish_enqueue_count = {}       # job_id -> count task finished masuk task_list
        self._dbg_finish_arrive_count = {}        # job_id -> count agv_arrive_finished

    # ======================================================
    # DEBUG AUDIT: duplicate (job_id, op_id) lifecycle
    # ======================================================
    def _debug_audit_duplicate_op_lifecycle(self, tag: str = ""):
        """
        Detect dangerous duplicate lifecycle only.

        BENIGN / normal transitional overlaps are ignored, e.g.:
        - machine_active + event:process_end
        - event:process_start + event:process_end

        We only report duplicates if an op appears in:
        - machine_queue
        - agv_task_list
        - or multiple queue/task carriers at once
        """
        registry = {}

        def add_hit(jid, opid, source):
            if jid is None or opid is None:
                return
            key = (str(jid), int(opid))
            registry.setdefault(key, []).append(source)

        # --------------------------------------------------
        # 1) machine queues
        # --------------------------------------------------
        for mid, m in self.machines.items():
            for q in list(m.get("queue", []) or []):
                if isinstance(q, dict):
                    jid = q.get("job_id", None)
                    opid = q.get("op_id", None)
                else:
                    jid = q
                    opid = None   # legacy queue entry: do not guess current_op anymore

                add_hit(jid, opid, f"machine_queue:{mid}")

        # --------------------------------------------------
        # 2) agv task lists
        # --------------------------------------------------
        for aid, a in self.agvs.items():
            for task in list(a.get("task_list", []) or []):
                jid = task.get("job_id", None)
                opid = task.get("op_id", None)
                if opid is None:
                    continue
                add_hit(jid, opid, f"agv_task:{aid}")

        # --------------------------------------------------
        # 3) machine active current job
        # --------------------------------------------------
        for mid, m in self.machines.items():
            jid = m.get("current_job_id", None)
            if jid is None:
                continue
            job = self.jobs.get(str(jid), {})
            opid = job.get("_processing_op_id", job.get("current_op", None))
            add_hit(jid, opid, f"machine_active:{mid}")

        # --------------------------------------------------
        # 4) pending process events
        # --------------------------------------------------
        for item in list(self.event_queue):
            ev = item[2] if isinstance(item, tuple) and len(item) >= 3 else item
            if not isinstance(ev, dict):
                continue

            et = ev.get("type", None)
            if et not in ("process_start", "process_end"):
                continue

            jid = ev.get("job_id", None)
            opid = ev.get("op_id", None)
            add_hit(jid, opid, f"event:{et}")

        # --------------------------------------------------
        # report only DANGEROUS duplicates
        # --------------------------------------------------
        found = False

        for key, hits in registry.items():
            uniq = sorted(set(hits))
            if len(uniq) <= 1:
                continue

            has_machine_queue = any(h.startswith("machine_queue:") for h in uniq)
            has_agv_task = any(h.startswith("agv_task:") for h in uniq)

            # Only queue/task related duplicates are dangerous enough to print.
            if not (has_machine_queue or has_agv_task):
                continue

            found = True
            print(
                "[DBG DUPLICATE_OP_LIFECYCLE]",
                "tag=", tag,
                "job_id=", key[0],
                "op_id=", key[1],
                "hits=", uniq,
            )

        return found

    def _debug_exact_task_leaks(self, job_id, op_id, tag="", current_time=0.0):
        jid = _norm_id(job_id, "J")
        op_id = int(op_id)
        leaks = []

        for mid, m in self.machines.items():
            for q in list(m.get("queue", []) or []):
                if isinstance(q, dict):
                    if _norm_id(q.get("job_id", None), "J") == jid and int(q.get("op_id", -999)) == op_id:
                        leaks.append(("machine_queue", mid))

        for aid, agv in self.agvs.items():
            for task in list(agv.get("task_list", []) or []):
                if isinstance(task, dict):
                    if _norm_id(task.get("job_id", None), "J") == jid and int(task.get("op_id", -999)) == op_id:
                        leaks.append(("agv_task", aid, task.get("machine_id", None)))

        for item in list(self.event_queue):
            ev = item[2] if isinstance(item, tuple) and len(item) >= 3 else item
            if not isinstance(ev, dict):
                continue
            if ev.get("type") not in ("agv_arrive_pickup", "agv_arrive_machine", "process_start", "process_end"):
                continue
            if _norm_id(ev.get("job_id", None), "J") == jid and int(ev.get("op_id", -999)) == op_id:
                leaks.append(("event", ev.get("type"), ev.get("machine_id", None), ev.get("time", None)))

        job = self.jobs.get(jid, {})
        if op_id in set(int(x) for x in job.get("_active_task_ops", set())):
            leaks.append(("active_task_ops", jid))
        if op_id in job.get("_assigned_machine_by_op", {}):
            leaks.append(("assigned_machine_by_op", job["_assigned_machine_by_op"].get(op_id)))
        if op_id in job.get("_assigned_agv_by_op", {}):
            leaks.append(("assigned_agv_by_op", job["_assigned_agv_by_op"].get(op_id)))

        if leaks:
            print("[DBG exact_task_leak]", "tag=", tag, "job_id=", jid, "op_id=", op_id, "t=", float(current_time), "leaks=", leaks)

    def _push_event(self, event: dict) -> None:
        t = float(event.get("time", 0.0))
        uid = next(self._event_counter)
        heapq.heappush(self.event_queue, (t, uid, event))
    
    def _mark_machine_state(self, machine_id: str, tag: str, current_time: float, extra: Optional[dict] = None) -> None:
        mid = _norm_machine_id(machine_id)
        if mid not in self.machines:
            return
        m = self.machines[mid]
        m["_dbg_last_state_tag"] = str(tag)
        m["_dbg_last_state_time"] = float(current_time)
        m["_dbg_last_state_extra"] = dict(extra or {})

    def _dbg_trace_enabled(self, job_id=None, machine_id=None) -> bool:
        dbg = getattr(getattr(self, "env", None), "debug", {}) if hasattr(self, "env") else {}
        if not bool(dbg.get("debug_process_event_trace", False)):
            return False

        watch_jobs = dbg.get("debug_trace_jobs", [])
        watch_machines = dbg.get("debug_trace_machines", [])

        j_ok = True
        m_ok = True

        if watch_jobs:
            j_ok = str(job_id) in [str(x) for x in watch_jobs]
        if watch_machines:
            m_ok = str(machine_id) in [str(x) for x in watch_machines]

        return j_ok and m_ok

    def _get_active_processing_mid(self, job_id: str) -> Optional[str]:
        job_id = _norm_id(job_id, "J")
        for mid, m in self.machines.items():
            cur = m.get("current_job_id", None)
            if cur is not None and str(cur) == str(job_id):
                return _norm_machine_id(mid)
        return None

    def _fuzzy_transport_time(self, base_time: float) -> float:
        """Apply random fluctuation to a base transportation time.
        Model: t = base * (1 + U[lo, hi]) with probability p.
        """
        t = float(base_time)
        if t <= 0.0:
            return t
        p = self.fluctuation_prob
        if p <= 0.0:
            return t
        if self.rng.random() >= p:
            return t
        lo, hi = self.fluctuation_amp_range
        lo = max(0.0, lo)
        hi = max(lo, hi)
        amp = float(self.rng.uniform(lo, hi))
        return t * (1.0 + amp)

    # ======================================================
    # Scheduling primitives
    # ======================================================

    def _schedule_two_leg_transport(
        self,
        current_time: float,
        job_id: str,
        agv_id: str,
        pickup_loc: int,
        dest_loc: int,
        dest_type: str,
        machine_id: Optional[str] = None,
        op_id: Optional[int] = None,
        earliest_pickup_time: Optional[float] = None,
    ) -> float:
        """
        Schedule:
            loc(agv) -> pickup_loc -> dest_loc
        Returns: arrival_time at destination (delivery complete).
        """
        agv = self.agvs[agv_id]
        agv_loc = int(agv.get("location", 0))

        # disturbance: fuzzy transportation time (optional)
        t1 = self._fuzzy_transport_time(float(self.TTM[agv_loc, pickup_loc]))
        t2 = self._fuzzy_transport_time(float(self.TTM[pickup_loc, dest_loc]))

        t_pickup_arrive = current_time + t1

        if earliest_pickup_time is None:
            pickup_release_time = t_pickup_arrive
        else:
            pickup_release_time = max(
                float(t_pickup_arrive),
                float(earliest_pickup_time)
            )

        t_wait_at_pickup = max(0.0, pickup_release_time - t_pickup_arrive)
        t_dest_arrive = pickup_release_time + t2

        # arrive pickup
        self._push_event({
            "time": t_pickup_arrive,
            "type": "agv_arrive_pickup",
            "job_id": job_id,
            "agv_id": str(agv_id),
            "loc_to": pickup_loc,
            "dest_type": dest_type,
            "machine_id": str(machine_id),
            "op_id": None if op_id is None else int(op_id),
        })

        # arrive destination
        if dest_type == "machine":
            self._push_event({
                "time": t_dest_arrive,
                "type": "agv_arrive_machine",
                "job_id": job_id,
                "agv_id": str(agv_id),
                "machine_id": str(machine_id),
                "loc_to": dest_loc,
                "op_id": None if op_id is None else int(op_id),

                # event-local transport metadata
                "pickup_loc": int(pickup_loc),
                "dest_loc": int(dest_loc),
                "t_to_pickup": float(t1),
                "t_wait_at_pickup": float(t_wait_at_pickup),
                "t_to_dest": float(t2),
                "transport_total": float(t1 + t_wait_at_pickup + t2),
            })
        elif dest_type == "finished":
            self._push_event({
                "time": t_dest_arrive,
                "type": "agv_arrive_finished",
                "job_id": job_id,
                "agv_id": str(agv_id),
                "loc_to": dest_loc,
                "op_id": None if op_id is None else int(op_id),

                # event-local transport metadata
                "pickup_loc": int(pickup_loc),
                "dest_loc": int(dest_loc),
                "t_to_pickup": float(t1),
                "t_wait_at_pickup": float(t_wait_at_pickup),
                "t_to_dest": float(t2),
                "transport_total": float(t1 + t_wait_at_pickup + t2),
            })

        # store last transport for debug/energy accounting
        self.jobs[job_id]["_last_transport"] = {
            "agv_id": agv_id,
            "agv_loc": agv_loc,
            "pickup_loc": pickup_loc,
            "dest_loc": dest_loc,
            "dest_type": dest_type,
            "machine_id": machine_id,
            "t_to_pickup": t1,
            "t_wait_at_pickup": t_wait_at_pickup,
            "t_to_dest": t2,
            "t_pickup_arrive": t_pickup_arrive,
            "t_pickup_release": pickup_release_time,
            "t_dest_arrive": t_dest_arrive,
            "op_id": None if op_id is None else int(op_id),
        }

        # task-level transport tracker
        # status="loaded" means the transport leg has been committed/scheduled
        # for this exact (job_id, op_id).
        if op_id is not None:
            _set_task_transport(
                self.jobs[job_id],
                int(op_id),
                agv_id=agv_id,
                status="loaded",
                pickup_loc=int(pickup_loc),
                dest_loc=int(dest_loc),
                dest_type=str(dest_type),
                machine_id=None if machine_id is None else _norm_machine_id(machine_id),
                start_time=float(current_time),
                eta=float(t_dest_arrive),
            )
        
        # --------------------------------------------------
        # AGV-level active transport tracker.
        # This is the source of truth for active AGV destination
        # used by CTA/PUT/SCPT real-time attributes.
        # --------------------------------------------------
        _set_agv_active_transport(
            self.agvs[_norm_agv_id(agv_id)],
            job_id=job_id,
            op_id=None if op_id is None else int(op_id),
            pickup_loc=int(pickup_loc),
            dest_loc=int(dest_loc),
            dest_type=str(dest_type),
            machine_id=None if machine_id is None else _norm_machine_id(machine_id),
            eta=float(t_dest_arrive),
            status="loaded",
        )

        return t_dest_arrive

    def _schedule_process(self, job_id: str, machine_id: int, start_time: float, op_id: Optional[int] = None) -> bool:
        """
        Schedule process_start at start_time and process_end at start_time + proc_time.
        proc_time diambil dari job["operations"][current_op]["proc_time"][machine_id]
        """
        job = self.jobs[job_id]
        op_id = int(job.get("current_op", 0) if op_id is None else op_id)
        ops = job.get("operations", [])
        if op_id < 0 or op_id >= len(ops):
            return False

        op = ops[op_id]
        proc_map = op.get("proc_time", {}) or {}
        if not _proc_map_contains(proc_map, machine_id):
            print(f"[DBG invalid assignment cleaned] job={job_id} machine={machine_id} valid={list(proc_map.keys())}")

            # self-heal stale assignment
            if job.get("assigned_machine", None) == machine_id:
                job["assigned_machine"] = None

            # pastikan job tidak dianggap masih nempel di machine ini
            m = self.machines.get(machine_id, None)
            if isinstance(m, dict) and "queue" in m:
                m["queue"] = [
                    q for q in m["queue"]
                    if not (
                        (isinstance(q, dict) and _norm_id(q.get("job_id", None), "J") == job_id)
                        or (_norm_id(q, "J") == job_id)
                    )
                ]

            return False

        p_time = _proc_map_get_pt(proc_map, machine_id)
        if p_time < 0:
            p_time = 0.0

        if self._dbg_trace_enabled(job_id=job_id, machine_id=machine_id):
            print(
                "[TRACE schedule_process]",
                "job_id=", job_id,
                "machine_id=", machine_id,
                "start_time=", float(start_time),
                "p_time=", float(p_time),
                "end_time=", float(start_time + p_time),
            )

        # =====================================================
        # HARD GUARD: prevent duplicate process events
        # =====================================================
        for item in list(self.event_queue):
            ev = item[2] if isinstance(item, tuple) and len(item) >= 3 else item
            if not isinstance(ev, dict):
                continue

            if ev.get("type") not in ("process_start", "process_end"):
                continue

            if (
                str(ev.get("job_id", None)) == str(job_id)
                and str(ev.get("machine_id", None)) == str(machine_id)
                and int(ev.get("op_id", -999)) == int(op_id)
            ):
                print(
                    "[PATCH BLOCK duplicate_process_event]",
                    "job_id=", job_id,
                    "op_id=", int(op_id),
                    "machine=", machine_id,
                    "t=", float(start_time),
                )
                return False

        # process_start
        self._push_event({
            "type": "process_start",
            "time": float(start_time),
            "job_id": job_id,
            "machine_id": str(machine_id),
            "op_id": int(op_id),
        })

        # process_end
        self._push_event({
            "type": "process_end",
            "time": float(start_time + p_time),
            "job_id": job_id,
            "machine_id": str(machine_id),
            "op_id": int(op_id),

            # Store the actual processing duration used to schedule this event.
            # This is needed for paper-faithful FTPT:
            # FTPT should be processing duration completed, not absolute timestamp.
            "p_time": float(p_time),
            "process_start_time": float(start_time),
        })

        return True
    
    def _release_job_for_reschedule(
        self,
        job_id: str,
        machine_id: Optional[str] = None,
        clear_transit: bool = False,
        current_time: float = 0.0,
    ) -> None:
        """
        Paper-faithful release:
        lepaskan job dari reservation lokal agar bisa kembali masuk task_pool.

        Parameters
        ----------
        job_id : str
            Job yang akan dilepas.
        machine_id : Optional[str]
            Kalau diisi, fokus release terkait machine tsb.
        clear_transit : bool
            True hanya kalau memang mau membatalkan transport.
            Untuk breakdown/repair paper, job yang sedang delivering harus di-exclude,
            jadi default False.
        """
        job_id = _norm_id(job_id, "J")
        if job_id not in self.jobs:
            return

        job = self.jobs[job_id]
        mid_norm = _norm_machine_id(machine_id) if machine_id is not None else None

        if self._dbg_trace_enabled(job_id=job_id, machine_id=mid_norm):
            print(
                "[TRACE release_job_for_reschedule_call]",
                "job_id=", job_id,
                "machine_id_arg=", mid_norm,
                "current_time=", float(current_time),
                "assigned_machine=", job.get("assigned_machine", None),
                "assigned_agv=", job.get("assigned_agv", None),
                "in_transit=", bool(job.get("in_transit", False)),
                "current_op=", job.get("current_op", None),
                "released_op=", job.get("released_op", None),
            )
            print("[TRACE release_job_for_reschedule_stack]")
            for line in traceback.format_stack(limit=8):
                print(line.rstrip())

        # --------------------------------------------------
        # 1) purge future process events for this job
        # --------------------------------------------------
        def _pred(e):
            if not isinstance(e, dict):
                return False
            if _norm_id(e.get("job_id", None), "J") != job_id:
                return False

            et = e.get("type")
            if et not in ("process_start", "process_end"):
                return False

            if mid_norm is None:
                return True

            emid = _norm_machine_id(e.get("machine_id", None))
            return emid == mid_norm

        self._purge_events(_pred)

        # --------------------------------------------------
        # 2) remove job from machine queue(s)
        # --------------------------------------------------
        if mid_norm is not None and mid_norm in self.machines:
            m = self.machines[mid_norm]
            m.setdefault("queue", [])
            m["queue"] = [
                q for q in m["queue"]
                if not (
                    (isinstance(q, dict) and _norm_id(q.get("job_id", None), "J") == job_id)
                    or (_norm_id(q, "J") == job_id)
                )
            ]
        else:
            # extra-safe fallback: remove from every machine queue
            for _mid, m in self.machines.items():
                m.setdefault("queue", [])
                m["queue"] = [
                    q for q in m["queue"]
                    if not (
                        (isinstance(q, dict) and _norm_id(q.get("job_id", None), "J") == job_id)
                        or (_norm_id(q, "J") == job_id)
                    )
                ]
        # --------------------------------------------------
        # 3) clear machine reservation HARD
        #    release means job must no longer point to any machine
        # --------------------------------------------------
        job["assigned_machine"] = None

        # --------------------------------------------------
        # 4) clear AGV reservation if job is not actively delivering
        # --------------------------------------------------
        if not bool(job.get("in_transit", False)):
            job["assigned_agv"] = None

        # --------------------------------------------------
        # 5) optional transit cancel (rare; force cancel transport)
        # --------------------------------------------------
        if clear_transit:
            job["assigned_agv"] = None
            job["in_transit"] = False
            job.pop("_last_transport", None)

        # --------------------------------------------------
        # 5b) clear literal target trackers for current frontier
        # because this job is being reopened for rescheduling
        # --------------------------------------------------
        if hasattr(self, "env"):
            cur_op = int(job.get("current_op", 0))
            self.env._clear_target_for_current_frontier(job_id)
            self.env._clear_literal_targets_from_op(job_id, cur_op)
            self.env._populate_literal_targets_from_frontier(job_id)

        # --------------------------------------------------
        # 6) legacy future-reservation cleanup
        # --------------------------------------------------
        # Refactor note:
        # new design no longer uses reserved future ops as core logic.
        # Keep cleanup only for backward compatibility / stale-state safety.
        job.pop("reserved_op", None)
        job.pop("reserved_machine", None)
        job.pop("reserved_agv", None)

        ops_len = int(len(job.get("operations", []) or []))
        cur_op = int(job.get("current_op", 0))
        if cur_op < ops_len:
            min_released_needed = cur_op + 1
            old_released = int(job.get("released_op", 1))
            if old_released < min_released_needed:
                print(
                    "[DBG preserve_frontier_release_after_disruption]",
                    "job_id=", job_id,
                    "current_op=", cur_op,
                    "old_released_op=", old_released,
                    "new_released_op=", min_released_needed,
                    "t=", float(current_time),
                )
                job["released_op"] = min_released_needed

        # --------------------------------------------------
        # 7) remove stale pending logistics tasks for this job
        #    from every AGV task_list
        #
        # NOTE:
        # We intentionally do NOT auto-resume idle AGVs here.
        # This function is cleanup/reschedule logic only.
        # --------------------------------------------------
        for aid, agv in self.agvs.items():
            agv.setdefault("task_list", [])

            agv["task_list"] = [
                t for t in agv["task_list"]
                if _norm_id(t.get("job_id", None), "J") != job_id
            ]

        # --------------------------------------------------
        # 8b) clear active-op bookkeeping for reopened suffix
        # --------------------------------------------------
        cur_op = int(job.get("current_op", 0))

        job.setdefault("_active_task_ops", set())
        job.setdefault("_assigned_machine_by_op", {})
        job.setdefault("_assigned_agv_by_op", {})

        # if releasing from one machine disruption / stale reservation,
        # every suffix op from current frontier onward must be allowed
        # to re-enter task_pool again.
        for opx in list(job["_active_task_ops"]):
            try:
                if int(opx) >= cur_op:
                    job["_active_task_ops"].discard(int(opx))
            except Exception:
                pass

        for opx in list(job["_assigned_machine_by_op"].keys()):
            try:
                if int(opx) >= cur_op:
                    job["_assigned_machine_by_op"].pop(opx, None)
            except Exception:
                pass

        for opx in list(job["_assigned_agv_by_op"].keys()):
            try:
                if int(opx) >= cur_op:
                    job["_assigned_agv_by_op"].pop(opx, None)
            except Exception:
                pass

        if job.get("_processing_op_id", None) is not None:
            try:
                if int(job.get("_processing_op_id")) >= cur_op:
                    job["_processing_op_id"] = None
            except Exception:
                job["_processing_op_id"] = None

        # --------------------------------------------------
        # mark reopened frontier for current frontier release
        # --------------------------------------------------
        if hasattr(self, "env"):
            try:
                self.env._mark_reopened_frontier(job_id)
            except Exception:
                pass

        # --------------------------------------------------
        # 9) job stays unfinished and should re-enter task_pool naturally
        # --------------------------------------------------
        job["interrupted"] = False

        # --------------------------------------------------
        # 10) hard post-condition check
        # --------------------------------------------------
        if job.get("assigned_machine", None) is not None:
            raise RuntimeError(
                f"[BUG] release_job_for_reschedule gagal membersihkan assigned_machine "
                f"job={job_id} assigned_machine={job.get('assigned_machine')}"
            )

        if mid_norm is not None:
            assigned_mid_after = _norm_machine_id(job.get("assigned_machine", None))
            if assigned_mid_after == mid_norm:
                raise RuntimeError(
                    f"[BUG] release_job_for_reschedule job masih assigned ke machine target "
                    f"job={job_id} machine={mid_norm}"
                )

    def _release_task_for_reschedule(
        self,
        job_id: str,
        op_id: int,
        machine_id: Optional[str] = None,
        clear_transit: bool = False,
        current_time: float = 0.0,
        cancel_active_transport: bool = False,
    ) -> None:
        """
        Task-level release for one specific (job_id, op_id).

        Use this when the root cause is tied to one concrete task lifecycle,
        especially for:
        - machine breakdown queue cleanup
        - stale AGV pre-transit task cleanup
        - duplicate lifecycle cleanup for one op

        This is intentionally narrower than _release_job_for_reschedule().
        """
        job_id = _norm_id(job_id, "J")
        if job_id not in self.jobs:
            return

        job = self.jobs[job_id]
        op_id = int(op_id)
        mid_norm = _norm_machine_id(machine_id) if machine_id is not None else None

        # --------------------------------------------------
        # Task-level transport cleanup.
        # Jika task ini direlease/reschedule, maka binding transport
        # untuk exact op ini harus dibersihkan.
        # --------------------------------------------------
        tr_before = _get_task_transport(job, op_id)
        _clear_task_transport(job, op_id)

        # --------------------------------------------------
        # 1) purge stale future events for this exact (job_id, op_id)
        # --------------------------------------------------
        def _pred(e):
            if not isinstance(e, dict):
                return False

            if _norm_id(e.get("job_id", None), "J") != job_id:
                return False

            et = e.get("type")

            # task-level process events
            if et in ("process_start", "process_end"):
                if int(e.get("op_id", -999999)) != op_id:
                    return False

                if mid_norm is None:
                    return True

                emid = _norm_machine_id(e.get("machine_id", None))
                return emid == mid_norm

            # task-level logistics arrival events
            if et in ("agv_arrive_pickup", "agv_arrive_machine"):
                try:
                    eop = int(e.get("op_id", -999999))
                except Exception:
                    eop = -999999

                if eop != op_id:
                    return False

                if mid_norm is None:
                    return True

                emid = _norm_machine_id(e.get("machine_id", None))
                return emid == mid_norm

            return False

        self._purge_events(_pred)

        # --------------------------------------------------
        # 2) remove exact (job_id, op_id) from machine queue(s)
        # --------------------------------------------------
        def _keep_queue_item(q):
            if isinstance(q, dict):
                qj = _norm_id(q.get("job_id", None), "J")
                qo = q.get("op_id", None)
                try:
                    qo = int(qo)
                except Exception:
                    qo = None
                return not (qj == job_id and qo == op_id)
            else:
                # legacy raw-job queue entry: only remove if no op granularity exists
                qj = _norm_id(q, "J")
                return qj != job_id

        if mid_norm is not None and mid_norm in self.machines:
            m = self.machines[mid_norm]
            m.setdefault("queue", [])
            m["queue"] = [q for q in m["queue"] if _keep_queue_item(q)]
        else:
            for _mid, m in self.machines.items():
                m.setdefault("queue", [])
                m["queue"] = [q for q in m["queue"] if _keep_queue_item(q)]

        # --------------------------------------------------
        # 3) remove exact (job_id, op_id) from every AGV task_list
        # --------------------------------------------------
        for aid, agv in self.agvs.items():
            agv.setdefault("task_list", [])
            kept = []

            for task in agv["task_list"]:
                if not isinstance(task, dict):
                    kept.append(task)
                    continue

                tj = _norm_id(task.get("job_id", None), "J")
                to = task.get("op_id", None)
                try:
                    to = int(to)
                except Exception:
                    to = None

                if tj == job_id and to == op_id:
                    continue

                kept.append(task)

            agv["task_list"] = kept

        # --------------------------------------------------
        # 3b) cancel active AGV transport for this exact task
        #     ONLY for breakdown-like release.
        #
        # Repair-mode must not cancel tasks that are already
        # being delivered, because paper explicitly excludes
        # "tasks that are being delivered" during repair handling.
        # --------------------------------------------------
        if cancel_active_transport and isinstance(tr_before, dict):
            owner_agv = _norm_agv_id(tr_before.get("agv_id", None))

            if owner_agv in self.agvs:
                agv_owner = self.agvs[owner_agv]

                # Purge exact task from owner queue defensively.
                agv_owner.setdefault("task_list", [])
                agv_owner["task_list"] = [
                    _task for _task in agv_owner["task_list"]
                    if not (
                        isinstance(_task, dict)
                        and _norm_id(_task.get("job_id", None), "J") == job_id
                        and int(_task.get("op_id", -999999)) == int(op_id)
                    )
                ]

                # If this AGV was busy because of the cancelled task,
                # free it now to prevent stale busy AGV.
                if bool(agv_owner.get("busy", False)):
                    agv_owner["busy"] = False
                    agv_owner["completion_time"] = float(current_time)
                    agv_owner["available_time"] = float(current_time)

                _clear_agv_active_transport_if_match(
                    agv_owner,
                    job_id=job_id,
                    op_id=int(op_id),
                )

                # Legacy tracker cleanup only if it points to same task.
                last_tr = job.get("_last_transport", None)
                last_match = False
                if isinstance(last_tr, dict):
                    try:
                        last_match = (
                            _norm_agv_id(last_tr.get("agv_id", None)) == owner_agv
                            and int(last_tr.get("op_id", -999999)) == int(op_id)
                        )
                    except Exception:
                        last_match = False

                if last_match:
                    job.pop("_last_transport", None)

                # Clear frontier/global binding if it points to this AGV.
                if _norm_agv_id(job.get("assigned_agv", None)) == owner_agv:
                    job["assigned_agv"] = None

                if int(job.get("current_op", 0)) == int(op_id):
                    job["in_transit"] = False

        # --------------------------------------------------
        # 4) clear per-op bookkeeping ONLY for this exact op
        # --------------------------------------------------
        job.setdefault("_active_task_ops", set())
        try:
            job["_active_task_ops"].discard(op_id)
        except Exception:
            pass

        job.setdefault("_assigned_machine_by_op", {})
        job.setdefault("_assigned_agv_by_op", {})
        job["_assigned_machine_by_op"].pop(op_id, None)
        job["_assigned_agv_by_op"].pop(op_id, None)

        # if this exact op was also occupying global frontier fields, clear them
        assigned_mid = _norm_machine_id(job.get("assigned_machine", None))
        if assigned_mid == mid_norm:
            job["assigned_machine"] = None

        # FIX stale frontier transit after task-level release
        cur_op = int(job.get("current_op", 0))
        if int(op_id) == int(cur_op):
            job["in_transit"] = False
            job["assigned_agv"] = None
            job["assigned_machine"] = None
            job.pop("_last_transport", None)

        if not bool(job.get("in_transit", False)):
            # only clear AGV global binding if not actively delivering
            # and this op no longer exists in assigned_agv_by_op
            if op_id not in job.get("_assigned_agv_by_op", {}):
                job["assigned_agv"] = None

        if clear_transit:
            job["assigned_agv"] = None
            job["in_transit"] = False
            job.pop("_last_transport", None)

        # --------------------------------------------------
        # 5) preserve frontier release invariant
        # --------------------------------------------------
        ops_len = int(len(job.get("operations", []) or []))
        cur_op = int(job.get("current_op", 0))
        if cur_op < ops_len:
            min_released_needed = cur_op + 1
            old_released = int(job.get("released_op", 1))
            if old_released < min_released_needed:
                job["released_op"] = min_released_needed

        # --------------------------------------------------
        # 6) literal target cleanup only for reopened suffix if needed
        # --------------------------------------------------
        if hasattr(self, "env"):
            self.env._clear_target_for_current_frontier(job_id)
            self.env._clear_literal_targets_from_op(job_id, cur_op)
            self.env._populate_literal_targets_from_frontier(job_id)

        # --------------------------------------------------
        # 7) mark reopened frontier if this exact released op
        #    is the current frontier
        # --------------------------------------------------
        if hasattr(self, "env"):
            try:
                if int(op_id) == int(cur_op):
                    self.env._mark_reopened_frontier(job_id)
            except Exception:
                pass

        # final state
        job["interrupted"] = False

    def _cascade_release_future_assigned_suffix_tasks(
        self,
        job_id: str,
        disrupted_op_id: int,
        current_time: float,
        released_log: Optional[list] = None,
        cascade_mode: str = "breakdown",
    ) -> None:
        """
        Paper-faithful cascading cleanup for:
            'tasks of the above jobs that are assigned in advance'

        If one disrupted op k of job J must be released due to machine breakdown,
        then every active/assigned suffix op > k of the SAME job must also be
        released, because its predecessor chain is no longer valid.

        This covers suffix tasks that may already exist in:
        - machine queue of some other machine
        - AGV task_list (pre-transit)
        - per-op reservation maps

        It intentionally excludes currently delivering tasks unless the exact
        task-level release function is explicitly asked to clear transit.
        """
        job_id = _norm_id(job_id, "J")
        if job_id not in self.jobs:
            return

        job = self.jobs[job_id]
        base_op = int(disrupted_op_id)

        job.setdefault("_active_task_ops", set())
        job.setdefault("_assigned_machine_by_op", {})
        job.setdefault("_assigned_agv_by_op", {})

        suffix_ops = []
        for opx in list(job.get("_active_task_ops", set())):
            try:
                opx_i = int(opx)
            except Exception:
                continue
            if opx_i > base_op:
                suffix_ops.append(opx_i)

        suffix_ops = sorted(set(suffix_ops))

        for opx in suffix_ops:
            assigned_mid = job.get("_assigned_machine_by_op", {}).get(opx, None)

            # --------------------------------------------------
            # Repair-mode paper filter:
            # "tasks assigned in advance" only.
            #
            # Untuk repair, suffix task hanya boleh direlease kalau
            # task tersebut masih pre-transit di AGV task_list.
            #
            # Jangan release jika:
            # - task sedang being delivered / in transport
            # - task sudah delivered ke machine queue
            #
            # Breakdown tetap agresif karena predecessor chain rusak
            # akibat mesin gagal saat operasi berlangsung.
            # --------------------------------------------------
            if str(cascade_mode) == "repair":
                if self._is_exact_task_in_transit(job, int(opx)):
                    if self._dbg_trace_enabled(job_id=job_id, machine_id=assigned_mid):
                        print(
                            "[TRACE repair_cascade_skip] reason=being_delivered",
                            "job_id=", job_id,
                            "disrupted_op_id=", base_op,
                            "cascade_op_id=", opx,
                            "assigned_machine=", assigned_mid,
                            "t=", float(current_time),
                        )
                    continue

                is_pretransit_in_agv_task_list = False

                for _aid, _agv in self.agvs.items():
                    for _task in list(_agv.get("task_list", []) or []):
                        if not isinstance(_task, dict):
                            continue

                        try:
                            same_task = (
                                _norm_id(_task.get("job_id", None), "J") == job_id
                                and int(_task.get("op_id", -999999)) == int(opx)
                            )
                        except Exception:
                            same_task = False

                        if same_task:
                            is_pretransit_in_agv_task_list = True
                            break

                    if is_pretransit_in_agv_task_list:
                        break

                if not is_pretransit_in_agv_task_list:
                    if self._dbg_trace_enabled(job_id=job_id, machine_id=assigned_mid):
                        print(
                            "[TRACE repair_cascade_skip] reason=not_pretransit_agv_task",
                            "job_id=", job_id,
                            "disrupted_op_id=", base_op,
                            "cascade_op_id=", opx,
                            "assigned_machine=", assigned_mid,
                            "t=", float(current_time),
                        )
                    continue

            if self._dbg_trace_enabled(job_id=job_id, machine_id=assigned_mid):
                print(
                    "[TRACE breakdown_release_reason] reason=cascade_future_suffix",
                    "job_id=", job_id,
                    "disrupted_op_id=", base_op,
                    "cascade_op_id=", opx,
                    "assigned_machine=", assigned_mid,
                    "t=", float(current_time),
                )

            self._release_task_for_reschedule(
                job_id=job_id,
                op_id=int(opx),
                machine_id=assigned_mid,
                clear_transit=False,
                current_time=float(current_time),
                cancel_active_transport=(str(cascade_mode) == "breakdown"),
            )

            if released_log is not None:
                released_log.append(f"{job_id}:{int(opx)}")

    def _has_unresolved_lower_released_op_gap(
        self,
        job_id: str,
        selected_op: int,
    ) -> bool:
        """
        Return True if there exists a lower released op in [current_op, selected_op)
        that is still NOT active / not committed yet.

        Needed for disruption-reopen cases.
        Example:
            current_op = 4
            op5 gets rescheduled first
            op4 is still back in task_pool
        Then op6 must NOT be released yet.

        We treat an op as already committed if it is in _active_task_ops.
        """
        job_id = _norm_id(job_id, "J")
        if job_id not in self.jobs:
            return False

        job = self.jobs[job_id]
        cur_op = int(job.get("current_op", 0))
        selected_op = int(selected_op)

        if selected_op <= cur_op:
            return False

        job.setdefault("_active_task_ops", set())

        active_ops = set()
        for ox in list(job.get("_active_task_ops", set())):
            try:
                active_ops.add(int(ox))
            except Exception:
                pass

        for opx in range(cur_op, selected_op):
            if opx not in active_ops:
                return True

        return False

    def _start_next_valid_job_on_machine(self, machine_id: str, current_time: float) -> bool:
        """
        Start one VALID job from machine queue.

        New behavior:
        - stale/invalid head tasks are dropped
        - future-op entries are NOT dropped, but parked temporarily
        - scanner continues to search later queue items
        - if one current-frontier executable job is found, start it
        - parked future-op entries are restored to the queue front-preserving order

        Return True if one job is started, else False.
        """
        machine_id = _norm_machine_id(machine_id)
        machine = self.machines[machine_id]
        machine.setdefault("queue", [])

        # =====================================================
        # CLEAN duplicate entries inside queue itself
        # =====================================================
        seen = set()
        new_q = []

        for q in machine["queue"]:
            if isinstance(q, dict):
                key = (str(q.get("job_id", None)), int(q.get("op_id", -1)))
            else:
                key = (str(q), -1)

            if key in seen:
                continue

            seen.add(key)
            new_q.append(q)

        machine["queue"] = new_q

        # hard guard: if already reserved/busy, do not schedule again
        if bool(machine.get("busy", False)) or machine.get("current_job_id", None) is not None:
            return False

        parked_future = []
        started = False

        while len(machine["queue"]) > 0:
            head = machine["queue"].pop(0)

            if isinstance(head, dict):
                next_job_id = _norm_id(head.get("job_id", None), "J")
                queued_op_id = int(head.get("op_id", 0))
            else:
                next_job_id = _norm_id(head, "J")
                queued_op_id = int(self.jobs.get(next_job_id, {}).get("current_op", 0))

            job = self.jobs.get(next_job_id, None)

            if not isinstance(job, dict):
                continue

            if bool(job.get("done", False)):
                continue

            op_idx = int(queued_op_id)
            cur_frontier = int(job.get("current_op", 0))
            ops = job.get("operations", []) or []

            # future-op: keep parked, continue scanning next queue item
            if op_idx != cur_frontier:
                parked_future.append(head)
                continue

            if op_idx < 0 or op_idx >= len(ops):
                if job.get("assigned_machine", None) == machine_id:
                    job["assigned_machine"] = None
                continue

            proc_map = ops[op_idx].get("proc_time", {}) or {}
            if not _proc_map_contains(proc_map, machine_id):
                if job.get("assigned_machine", None) == machine_id:
                    job["assigned_machine"] = None
                continue

            # valid -> reserve machine immediately
            machine["busy"] = True
            machine["current_job_id"] = next_job_id
            machine["completion_time"] = float(current_time)

            self._mark_machine_state(
                machine_id,
                tag="reserve_before_schedule_process",
                current_time=float(current_time),
                extra={"job_id": str(next_job_id), "op_id": int(op_idx)}
            )

            print(f"[DBG start_valid_queue_job] machine={machine_id} start_job={next_job_id} op_id={op_idx} t={current_time}")

            ok = self._schedule_process(
                job_id=next_job_id,
                machine_id=machine_id,
                start_time=float(current_time),
                op_id=int(op_idx),
            )

            if not ok:
                machine["busy"] = False
                machine["current_job_id"] = None
                machine["completion_time"] = float(current_time)

                self._mark_machine_state(
                    machine_id,
                    tag="rollback_invalid_machine_reservation",
                    current_time=float(current_time),
                    extra={"job_id": str(next_job_id), "op_id": int(op_idx)}
                )

                print(
                    "[DBG rollback_invalid_machine_reservation]",
                    "machine=", machine_id,
                    "job_id=", next_job_id,
                    "op_id=", int(op_idx),
                    "t=", float(current_time),
                )
                continue

            started = True
            break

        # restore parked future-op entries to the FRONT, preserving their relative order
        if len(parked_future) > 0:
            machine["queue"] = parked_future + machine["queue"]

        return started
    
    def _drain_idle_machine_queues(self, current_time: float) -> None:
        """
        Self-healing:
        Jika ada machine sehat, idle, dan queue tidak kosong,
        langsung start job valid terdepan.
        """
        for mid, m in self.machines.items():
            is_faulty = bool(m.get("faulty", m.get("is_faulty", False)))
            is_busy = bool(m.get("busy", False))
            q = m.get("queue", [])

            if is_faulty or is_busy or len(q) == 0:
                continue

            self._start_next_valid_job_on_machine(mid, current_time)
    
    def _agv_has_pending_arrival_event(self, agv_id: str, current_time: float) -> bool:
        """
        Return True if this AGV still has any pending arrival-type event
        in the event queue at or after current_time.
        """
        agv_id = _norm_agv_id(agv_id)

        for item in list(getattr(self, "event_queue", [])):
            ev = item[2] if (isinstance(item, tuple) and len(item) >= 3) else item
            if not isinstance(ev, dict):
                continue

            et = ev.get("type", None)
            if et not in ("agv_arrive_pickup", "agv_arrive_machine", "agv_arrive_finished"):
                continue

            ev_agv = _norm_agv_id(ev.get("agv_id", None))
            if ev_agv != agv_id:
                continue

            ev_t = float(ev.get("time", -1.0))
            if ev_t >= float(current_time) - 1e-9:
                return True

        return False
    
    def _refresh_stale_agv_if_needed(self, agv_id: str, current_time: float) -> bool:
        """
        Recover AGV if it is stuck busy=True even though:
        - its completion_time is already in the past
        - it has no pending AGV arrival event anymore

        Return True if AGV state was repaired, else False.
        """
        agv_id = _norm_agv_id(agv_id)
        if agv_id not in self.agvs:
            return False

        agv = self.agvs[agv_id]

        busy = bool(agv.get("busy", False))
        comp_t = float(agv.get("completion_time", 0.0))

        if not busy:
            return False

        # still legitimately busy in the future
        if comp_t > float(current_time) + 1e-9:
            return False

        # if arrival event still exists, keep it busy
        if self._agv_has_pending_arrival_event(agv_id, current_time):
            return False

        # stale busy flag -> repair it
        agv["busy"] = False
        agv["completion_time"] = float(current_time)
        agv["available_time"] = float(current_time)

        # print(f"[DBG stale_agv_recovered] agv={agv_id} t={current_time}")
        return True

    def _is_exact_task_in_transit(self, job: Dict[str, Any], op_id: Optional[int]) -> bool:
        if not isinstance(job, dict) or op_id is None:
            return False

        # Prefer task-level tracker.
        if _task_is_being_delivered(job, int(op_id)):
            return True

        # Backward fallback untuk data lama.
        if not bool(job.get("in_transit", False)):
            return False

        last_tr = job.get("_last_transport", None)
        if not isinstance(last_tr, dict):
            return False

        try:
            return int(last_tr.get("op_id", -999999)) == int(op_id)
        except Exception:
            return False
    
    def _try_start_next_agv_task(self, agv_id: str, current_time: float) -> bool:
        """
        FAFS for AGV:
        - if AGV idle and has pending task_list, execute the first VALID assigned task
        - stale/invalid head tasks are dropped, then continue checking next ones
        - return True if one task is started, else False
        """
        agv_id = _norm_agv_id(agv_id)
        if agv_id not in self.agvs:
            return False

        agv = self.agvs[agv_id]
        agv.setdefault("task_list", [])

        # optional stale AGV auto-repair
        dbg = getattr(getattr(self, "env", None), "debug", {}) if hasattr(self, "env") else {}
        if bool(dbg.get("enable_stale_agv_auto_repair", False)):
            self._refresh_stale_agv_if_needed(agv_id, current_time)

        if bool(agv.get("busy", False)):
            try:
                comp_t = float(agv.get("completion_time", 0.0))
            except Exception:
                comp_t = 0.0

            if comp_t < float(current_time) - 1e-9:
                print(
                    "[BUG stale_busy_agv_blocks_task]",
                    "agv_id=", agv_id,
                    "t=", float(current_time),
                    "completion_time=", agv.get("completion_time"),
                    "available_time=", agv.get("available_time"),
                    "location=", agv.get("location"),
                    "task_list_len=", len(agv.get("task_list", [])),
                    "task_head=", agv.get("task_list", [None])[0] if agv.get("task_list") else None,
                )

            return False
        
        while len(agv["task_list"]) > 0:
            if len(agv["task_list"]) > 10000:
                raise RuntimeError(f"AGV task_list exploded agv={agv_id}")
            
            if len(agv["task_list"]) == 0:
                break
            task = agv["task_list"][0]   # peek dulu, jangan pop
            # print(
            #     "[DBG agv_task_pop]",
            #     "agv_id=", agv_id,
            #     "job_id=", task.get("job_id", None),
            #     "dest_type=", task.get("dest_type", None),
            #     "machine_id=", task.get("machine_id", None),
            #     "t=", float(current_time),
            #     "remaining_task_list_len=", len(agv.get("task_list", [])),
            # )

            job_id = _norm_id(task.get("job_id"), "J")
            machine_id_raw = task.get("machine_id", None)
            machine_id = _norm_machine_id(machine_id_raw) if machine_id_raw is not None else None
            dest_type = str(task.get("dest_type", "machine"))
            if dest_type == "machine" and machine_id is None:
                print(
                    "[DBG malformed_agv_task_machine_none]",
                    "agv_id=", agv_id,
                    "job_id=", job_id,
                    "task=", task,
                    "t=", float(current_time),
                )

            # -----------------------------
            # job missing -> skip silently
            # -----------------------------
            if job_id not in self.jobs:
                agv["busy"] = False
                agv["task_list"].pop(0)
                continue

            job = self.jobs[job_id]

            # -----------------------------
            # done job -> clear stale bind if any, then skip
            # -----------------------------
            if bool(job.get("done", False)):
                if job.get("assigned_agv", None) == agv_id and not bool(job.get("in_transit", False)):
                    job["assigned_agv"] = None
                if machine_id is not None and job.get("assigned_machine", None) == machine_id and not bool(job.get("in_transit", False)):
                    job["assigned_machine"] = None

                agv["busy"] = False
                agv["task_list"].pop(0)
                continue

            pickup_loc = int(task.get("pickup_loc", job.get("location", 0)))
            agv_ready = float(max(current_time, float(agv.get("completion_time", current_time))))
            agv["busy"] = True

            if dest_type == "machine":
                # -----------------------------------
                # invalid machine -> release job cleanly
                # -----------------------------------
                if machine_id is None or machine_id not in self.machines:
                    self._release_job_for_reschedule(
                        job_id=job_id,
                        machine_id=machine_id_raw,
                        clear_transit=False,
                        current_time=current_time,
                    )
                    agv["busy"] = False
                    agv["task_list"].pop(0)   # remove only after task really starts
                    continue

                machine = self.machines[machine_id]

                # -----------------------------------
                # faulty machine -> release job cleanly
                # -----------------------------------
                if bool(machine.get("faulty", machine.get("is_faulty", False))):
                    self._release_job_for_reschedule(
                        job_id=job_id,
                        machine_id=machine_id,
                        clear_transit=False,
                        current_time=current_time,
                    )
                    agv["busy"] = False
                    agv["task_list"].pop(0)   # remove only after task really starts
                    continue

                dest_loc = int(machine.get("location", 0))

                earliest_pickup_time = None

                task_op = int(task.get("op_id", job.get("current_op", 0)))
                pred_op = task_op - 1

                if pred_op >= 0:
                    ftpt = job.get("_ftpt_by_op", None)
                    if isinstance(ftpt, list) and pred_op < len(ftpt):
                        try:
                            pred_done = float(ftpt[pred_op])
                            if pred_done > 0.0:
                                earliest_pickup_time = pred_done
                        except Exception:
                            pass

                delivery_arrive = self._schedule_two_leg_transport(
                    current_time=agv_ready,
                    job_id=job_id,
                    agv_id=agv_id,
                    pickup_loc=pickup_loc,
                    dest_loc=dest_loc,
                    dest_type="machine",
                    machine_id=machine_id,
                    op_id=int(task.get("op_id", job.get("current_op", 0))),
                    earliest_pickup_time=earliest_pickup_time,
                )

                agv["completion_time"] = float(delivery_arrive)
                agv["available_time"] = float(delivery_arrive)

                task_op = int(task.get("op_id", job.get("current_op", 0)))
                cur_frontier = int(job.get("current_op", 0))

                # --------------------------------------------------
                # PATCH: task-sentris transit binding
                # Only current frontier op may occupy global job-level
                # assigned_machine / assigned_agv / in_transit flags.
                #
                # Future-op transport must stay per-op only, otherwise
                # current frontier disappears from task_pool incorrectly.
                # --------------------------------------------------
                job.setdefault("_assigned_machine_by_op", {})
                job.setdefault("_assigned_agv_by_op", {})

                job["_assigned_machine_by_op"][int(task_op)] = str(machine_id)
                job["_assigned_agv_by_op"][int(task_op)] = str(agv_id)

                if int(task_op) == int(cur_frontier):
                    job["assigned_agv"] = agv_id
                    job["assigned_machine"] = machine_id
                    job["in_transit"] = True
                else:
                    # future-op transport must NOT hijack frontier-level flags
                    # keep global frontier fields untouched
                    pass

                agv["task_list"].pop(0)   # remove only after task really starts
                return True

            elif dest_type == "finished":
                dest_loc = int(self.finished_area_loc)

                final_leg_idx = int(len(job.get("operations", []) or []))

                delivery_arrive = self._schedule_two_leg_transport(
                    current_time=agv_ready,
                    job_id=job_id,
                    agv_id=agv_id,
                    pickup_loc=pickup_loc,
                    dest_loc=dest_loc,
                    dest_type="finished",
                    machine_id=None,
                    op_id=final_leg_idx,
                )

                agv["completion_time"] = float(delivery_arrive)
                agv["available_time"] = float(delivery_arrive)

                job["assigned_agv"] = agv_id
                job["assigned_machine"] = None
                job["in_transit"] = True

                # final transport has now really started
                job["_finish_transport_scheduled"] = True
                job["_finish_transport_locked"] = True
                agv["task_list"].pop(0)   # remove only after task really starts

                return True

            # unknown dest_type -> release stale bind
            self._release_job_for_reschedule(
                job_id=job_id,
                machine_id=machine_id,
                clear_transit=False,
                current_time=current_time,
            )
            agv["busy"] = False
        return False

    # ======================================================
    # High-level scheduling
    # ======================================================

    def schedule_to_machine(
        self,
        current_time: float,
        job_id: str,
        machine_id: str,
        agv_id: str,
        op_id: Optional[int] = None,
    ) -> None:
        """
        Paper-faithful AGV FAFS version:
        - selected logistics task is ADDED to AGV task_list
        - if AGV is idle, it immediately starts the first assigned task
        """
        job_id = _norm_id(job_id, "J")
        machine_id = _norm_machine_id(machine_id)
        agv_id = _norm_agv_id(agv_id)

        job = self.jobs[job_id]

        # =====================================================
        # ROOT FIX: prevent re-scheduling same op already active/reserved
        # =====================================================
        selected_op = int(job.get("current_op", 0) if op_id is None else op_id)

        job.setdefault("_active_task_ops", set())

        if selected_op in job["_active_task_ops"]:
            print(
                "[ROOT BLOCK already_active_op]",
                "job_id=", job_id,
                "op_id=", selected_op,
                "t=", float(current_time),
            )
            return

        current_op = int(job.get("current_op", 0))
        released_op = int(job.get("released_op", 1))
        selected_op = current_op if op_id is None else int(op_id)

        ops = job.get("operations", [])
        if current_op >= len(ops):
            self.schedule_to_finished_area(current_time=current_time, job_id=job_id, agv_id=agv_id)
            return
        
        # op harus berada dalam window released
        if selected_op < current_op or selected_op >= released_op:
            raise RuntimeError(
                f"schedule_to_machine got invalid/unreleased op. "
                f"job_id={job_id} selected_op={selected_op} current_op={current_op} released_op={released_op}"
            )

        agv = self.agvs[agv_id]
        agv.setdefault("task_list", [])

        # =====================================================
        # HARD GUARD: never bind a job to a machine that is already faulty.
        # =====================================================
        machine = self.machines.get(machine_id, None)
        if machine is None:
            print(
                "[DBG schedule_to_invalid_machine_blocked]",
                "job_id=", job_id,
                "machine_id=", machine_id,
                "agv_id=", agv_id,
                "selected_op=", selected_op,
                "t=", float(current_time),
            )
            return

        if bool(machine.get("faulty", machine.get("is_faulty", False))):
            print(
                "[DBG schedule_to_faulty_machine_blocked]",
                "job_id=", job_id,
                "machine_id=", machine_id,
                "agv_id=", agv_id,
                "selected_op=", selected_op,
                "t=", float(current_time),
            )
            return

        # =====================================================
        # NORMAL current frontier scheduling
        # =====================================================
        if hasattr(self, "env"):
            pickup_loc = int(self.env._task_pool_pickup_location_for_op(job, int(selected_op)))
        else:
            pickup_loc = int(job.get("location", 0))

        machine_loc = int(machine.get("location", 0))
        tdlt_leg = float(self.TTM[pickup_loc, machine_loc])

        # =====================================================
        # HARD GUARD: prevent duplicate same (job,op) in any AGV queue
        # =====================================================
        dup_found = False

        for _aid, _agv in self.agvs.items():
            for _task in list(_agv.get("task_list", []) or []):
                if (
                    str(_task.get("job_id", None)) == str(job_id)
                    and int(_task.get("op_id", -999)) == int(selected_op)
                    and str(_task.get("dest_type", "")) == "machine"
                ):
                    dup_found = True
                    break
            if dup_found:
                break

        if dup_found:
            print(
                "[PATCH BLOCK duplicate_agv_task]",
                "job_id=", job_id,
                "op_id=", int(selected_op),
                "t=", float(current_time),
            )
            return

        agv["task_list"].append({
            "job_id": job_id,
            "op_id": int(selected_op),
            "machine_id": machine_id,
            "dest_type": "machine",
            "pickup_loc": pickup_loc,
            "assign_time": float(current_time),
        })

        # =====================================================
        # PATCH: task-level activation with unresolved-gap guard
        # -----------------------------------------------------
        # Jika selected_op adalah future-op dan masih ada lower
        # released op yang belum committed, jangan langsung
        # tandai active. Simpan assignment saja.
        # =====================================================
        job.setdefault("_active_task_ops", set())
        job.setdefault("_assigned_machine_by_op", {})
        job.setdefault("_assigned_agv_by_op", {})

        allow_activate = True

        if hasattr(self, "env"):
            try:
                gap_exists = self.env._has_unresolved_lower_released_op_gap(
                    job_id=job_id,
                    selected_op=int(selected_op),
                )
                if gap_exists:
                    allow_activate = False
            except Exception:
                allow_activate = True

        if allow_activate:
            job["_active_task_ops"].add(int(selected_op))

        job["_assigned_machine_by_op"][int(selected_op)] = str(machine_id)
        job["_assigned_agv_by_op"][int(selected_op)] = str(agv_id)

        # global fields only for current frontier op
        if int(selected_op) == int(current_op):
            job["assigned_agv"] = agv_id
            job["assigned_machine"] = machine_id

            # frontier has now been successfully re-committed
            if hasattr(self, "env"):
                try:
                    self.env._clear_reopened_frontier_if_match(job_id, int(selected_op))
                except Exception:
                    pass

        # current op literal targets
        if hasattr(self, "env"):
            self.env._set_target_tpt_for_op(job_id, int(selected_op), machine_id)
            self.env._set_target_tdlt_for_leg(job_id, int(selected_op), tdlt_leg)

        # =====================================================
        # Improved task release window refill after assignment.
        #
        # Example:
        # - initially only op0 released
        # - after op0 is assigned, release op1
        # - after op1 is assigned, window is full, no release
        # - after process_end op0, release op2
        # =====================================================
        self._check_and_release_next_op(
            job_id=job_id,
            current_time=float(current_time),
            reason=f"after_assign_op{int(selected_op)}",
            window_size=2,
        )
        # FAFS: if idle, AGV starts the first assigned task
        self._try_start_next_agv_task(agv_id, float(current_time))

        self._debug_audit_duplicate_op_lifecycle(
            tag=f"after_schedule_to_machine t={float(current_time)}"
        )


    def schedule_to_finished_area(
        self,
        current_time: float,
        job_id: str,
        agv_id: str,
    ) -> None:
        """
        Paper-faithful AGV FAFS version for final logistics:
        - add final logistics task to AGV task_list
        - if AGV idle, execute the first task in task_list
        - guard against duplicate final-transport scheduling
        """
        job_id = _norm_id(job_id, "J")
        agv_id = _norm_agv_id(agv_id)

        job = self.jobs[job_id]
        finish_cycle = int(job.get("_finish_cycle", 0))
        dbg_key = f"{job_id}#c{finish_cycle}"

        # ======================================================
        # DEBUG: track every call to schedule_to_finished_area
        # ======================================================
        self._dbg_finish_schedule_calls[dbg_key] = self._dbg_finish_schedule_calls.get(dbg_key, 0) + 1

        # print(
        #     "[DBG schedule_finish_call]",
        #     "job_id=", job_id,
        #     "agv_id=", agv_id,
        #     "t=", float(current_time),
        #     "finish_cycle=", finish_cycle,
        #     "dbg_key=", dbg_key,
        #     "call_count=", self._dbg_finish_schedule_calls[dbg_key],
        #     "ready=", bool(job.get("_ready_to_finish_transport", False)),
        #     "scheduled=", bool(job.get("_finish_transport_scheduled", False)),
        #     "done=", bool(job.get("done", False)),
        #     "location=", job.get("location", None),
        # )

        # already finished physically -> ignore
        if bool(job.get("done", False)):
            return

        # not ready for final transport -> ignore
        if not bool(job.get("_ready_to_finish_transport", False)):
            return

        # duplicate final transport scheduling guard
        if bool(job.get("_finish_transport_scheduled", False)):
            # print(
            #     "[DBG duplicate_finish_guard_blocked]",
            #     "job_id=", job_id,
            #     "agv_id=", agv_id,
            #     "t=", float(current_time),
            #     "finish_cycle=", finish_cycle,
            #     "dbg_key=", dbg_key,
            #     "call_count=", self._dbg_finish_schedule_calls.get(dbg_key, 0),
            # )
            return

        # hard lock guard: once final transport has been enqueued for this completion cycle,
        # never allow duplicate enqueue again unless explicitly unlocked by rework.
        if bool(job.get("_finish_transport_locked", False)):
            return

        agv = self.agvs[agv_id]
        agv.setdefault("task_list", [])

        pickup_loc = int(job.get("location", 0))
        tdlt_leg_final = float(self.TTM[pickup_loc, int(self.finished_area_loc)])

        agv["task_list"].append({
            "job_id": job_id,
            "machine_id": None,
            "dest_type": "finished",
            "pickup_loc": pickup_loc,
            "assign_time": float(current_time),
        })

        # --------------------------------------------------
        # Literal target tracker for final logistics leg
        # leg index = number of operations
        # --------------------------------------------------
        if hasattr(self, "env"):
            ops_len = len(job.get("operations", []) or [])
            self.env._set_target_tdlt_for_leg(job_id, ops_len, tdlt_leg_final)

        self._dbg_finish_enqueue_count[dbg_key] = self._dbg_finish_enqueue_count.get(dbg_key, 0) + 1

        # print(
        #     "[DBG finish_task_enqueued]",
        #     "job_id=", job_id,
        #     "agv_id=", agv_id,
        #     "t=", float(current_time),
        #     "finish_cycle=", finish_cycle,
        #     "dbg_key=", dbg_key,
        #     "enqueue_count=", self._dbg_finish_enqueue_count[dbg_key],
        #     "agv_task_list_len=", len(agv.get("task_list", [])),
        # )

        # cek duplicate task finished untuk job yang sama di task_list AGV ini
        same_job_finished_tasks = 0
        for task in agv.get("task_list", []):
            if (
                str(task.get("job_id", None)) == str(job_id)
                and str(task.get("dest_type", "")) == "finished"
            ):
                same_job_finished_tasks += 1

        # if same_job_finished_tasks > 1:
        #     print(
        #         "[BUG duplicate_finished_task_in_agv_queue]",
        #         "job_id=", job_id,
        #         "agv_id=", agv_id,
        #         "same_job_finished_tasks=", same_job_finished_tasks,
        #         "t=", float(current_time),
        #     )

        job["assigned_agv"] = agv_id
        job["_finish_transport_scheduled"] = True
        job["_finish_transport_locked"] = True

        self._try_start_next_agv_task(agv_id, float(current_time))

    # ======================================================
    # Event handling
    # ======================================================

    def handle_event(self, event: Dict[str, Any]) -> Dict[str, Any]:
        etype = event["type"]
        info = {
            "time": event["time"],
            "event_type": etype,
            "decision": False,
            "need_finish_transport": False,
            "job_id": event.get("job_id"),
        }

        if etype == "agv_arrive_pickup":
            self._handle_agv_arrive_pickup(event)

        elif etype == "agv_arrive_machine":
            self._handle_agv_arrive_machine(event)

        elif etype == "agv_arrive_finished":
            self._handle_agv_arrive_finished(event)
            info["termination_reason"]="arrive_finished"
            print("[DBG agv_arrive_finished]", event.get("job_id"), "t=", event.get("time"))

        elif etype == "process_start":
            self._handle_process_start(event)

        elif etype == "process_end":
            need_finish = self._handle_process_end(event)
            info["need_finish_transport"] = bool(need_finish)
            info["job_id"] = event.get("job_id")
            # DEBUG:
            jid = event.get("job_id")
            j = self.jobs.get(jid, {})
            print("[DBG process_end]", jid,
                "cur_op=", j.get("current_op"),
                "ops_len=", len(j.get("operations", [])),
                "need_finish=", need_finish)
            
        elif etype == "job_arrival":
            self._handle_job_arrival(event)
            j = event.get("job", {})
            info["job_id"] = j.get("id", event.get("job_id"))
        
        elif etype == "machine_breakdown":
            self._handle_machine_breakdown(event)

            info["termination_reason"] = "machine_breakdown"
            info["machine_id"] = event.get("machine_id")

            print(
                "[DBG handle_event_machine_breakdown]",
                "machine_id=", event.get("machine_id", None),
                "t=", event.get("time", None),
            )

        elif etype == "machine_repair_done":
            self._handle_machine_repair_done(event)

            info["termination_reason"] = "machine_repair_done"
            info["machine_id"] = event.get("machine_id")

            print(
                "[DBG handle_event_machine_repair_done]",
                "machine_id=", event.get("machine_id", None),
                "t=", event.get("time", None),
            )

        elif etype == "job_rework":
            self._handle_job_rework(event)
            info["termination_reason"] = "job_rework"
            info["job_id"] = event.get("job_id")

        else:
            raise ValueError(f"Unknown event type: {etype}")

        # === INFORM ENV THAT STATE CHANGED ===
        if hasattr(self, "env"):
            try:
                self.env._need_metric_refresh = True
            except Exception:
                pass

        # ======================================================
        # FINAL DECISION GATE (PAPER-FAITHFUL)
        # ======================================================
        if hasattr(self, "env"):
            try:
                if bool(self.env._paper_decision_ready()):
                    info["decision"] = True
                    if "termination_reason" not in info:
                        info["termination_reason"] = "state_triggered"
            except Exception:
                pass

        return info

    # ======================================================
    # Event types
    # ======================================================

    def _handle_agv_arrive_pickup(self, event: Dict[str, Any]) -> None:
        job_id = event["job_id"]
        agv_id = event["agv_id"]
        loc_to = int(event.get("loc_to", 0))

        agv = self.agvs[agv_id]
        agv["location"] = loc_to
        agv["busy"] = True  # still busy

        # Mark active transport as loaded / after pickup if it matches.
        active = agv.get("_active_transport", None)
        if isinstance(active, dict):
            try:
                same_task = (
                    _norm_id(active.get("job_id", None), "J") == _norm_id(job_id, "J")
                    and int(active.get("op_id", -999999)) == int(event.get("op_id", -999999))
                )
            except Exception:
                same_task = False

            if same_task:
                active["status"] = "loaded"
                active["pickup_arrive_time"] = float(event.get("time", 0.0))

    def _handle_agv_arrive_machine(self, event: Dict[str, Any]) -> None:
        job_id = _norm_id(event.get("job_id"), "J")
        agv_id = _norm_agv_id(event.get("agv_id"))
        machine_id = _norm_machine_id(event.get("machine_id"))
        loc_to = int(event.get("loc_to", 0))
        t_now = float(event.get("time", 0.0))

        if machine_id is None or machine_id not in self.machines:
            print(
                "[DBG invalid_agv_arrive_machine_event]",
                "job_id=", job_id,
                "agv_id=", agv_id,
                "machine_id=", machine_id,
                "loc_to=", loc_to,
                "t=", t_now,
                "event=", event,
            )

            agv = self.agvs[agv_id]
            job = self.jobs[job_id]

            # --------------------------------------------------
            # Fallback recovery:
            # this is most likely a misrouted final transport.
            # Do NOT silently leave job outside task_pool.
            # Restore job so it can re-enter final-transport pool.
            # --------------------------------------------------
            agv["location"] = loc_to
            agv["busy"] = False
            agv["completion_time"] = t_now
            agv["available_time"] = t_now

            job["location"] = loc_to
            job["in_transit"] = False
            job["assigned_agv"] = None
            job["assigned_machine"] = None
            job.pop("_last_transport", None)
            event_op_raw = event.get("op_id", None)
            if event_op_raw is not None:
                _clear_task_transport(job, int(event_op_raw))
                _clear_agv_active_transport_if_match(
                    agv,
                    job_id=job_id,
                    op_id=int(event_op_raw),
                )
            else:
                _clear_agv_active_transport_if_match(agv)

            ops_len = len(job.get("operations", []) or [])
            cur_op = int(job.get("current_op", 0))

            # if job is already beyond all processing ops, reopen final transport properly
            if cur_op >= ops_len or bool(job.get("_ready_to_finish_transport", False)):
                job["done"] = False
                job["_ready_to_finish_transport"] = True
                job["_finish_transport_scheduled"] = False
                job["_finish_transport_locked"] = False

            return

        job = self.jobs[job_id]
        agv = self.agvs[agv_id]
        machine = self.machines[machine_id]

        # pastikan queue ada
        machine.setdefault("queue", [])

        # delivery complete
        agv["location"] = loc_to
        agv["busy"] = False
        agv["completion_time"] = float(event.get("time", 0.0))

        job["location"] = loc_to
        job["_delivered_to"] = machine_id

        # --------------------------------------------------
        # Use event-carried op_id as single source of truth
        # IMPORTANT:
        # _last_transport is job-global and can be overwritten by a later
        # scheduling of another op from the same job.
        # So machine arrival MUST trust event["op_id"], not _last_transport.
        # --------------------------------------------------
        event_op_raw = event.get("op_id", None)
        if event_op_raw is None:
            delivered_op = int(job.get("current_op", 0))
            print(
                "[DBG agv_arrive_machine_missing_op_id_fallback]",
                "job_id=", job_id,
                "machine_id=", machine_id,
                "fallback_op_id=", delivered_op,
                "t=", t_now,
                "event=", event,
            )
        else:
            delivered_op = int(event_op_raw)

        cur_frontier = int(job.get("current_op", 0))

        # only frontier delivery may close global transit binding
        if int(delivered_op) == int(cur_frontier):
            job["in_transit"] = False
            job["assigned_agv"] = None
        else:
            # future-op arrival must not touch global frontier flags
            pass

        # --------------------------------------------------
        # Literal FTDLT update:
        # the finished logistics leg is the delivered_op leg, NOT current_op
        # --------------------------------------------------
        delivered = float(event.get("transport_total", 0.0))
        if delivered <= 0.0:
            delivered = float(event.get("t_to_pickup", 0.0)) + float(event.get("t_to_dest", 0.0))

        ftdlt = job.get("_ftdlt_by_leg", None)
        if isinstance(ftdlt, list) and 0 <= delivered_op < len(ftdlt):
            tgt_tdlt = None
            if hasattr(self, "env"):
                tgt_tdlt = self.env._target_tdlt_of_leg(job, delivered_op)

            if tgt_tdlt is None:
                ftdlt[delivered_op] = float(delivered)
            else:
                # Once the leg physically arrived, the delivery part is fully completed.
                # Paper-literal: TDLT - FTDLT should become 0 for this leg.
                ftdlt[delivered_op] = float(tgt_tdlt)

        # --------------------------------------------------
        # Task-level transport has physically arrived at machine.
        # Clear only this delivered op, not the whole job.
        # --------------------------------------------------
        _clear_task_transport(job, int(delivered_op))

        _clear_agv_active_transport_if_match(
            agv,
            job_id=job_id,
            op_id=int(delivered_op),
        )

        last_tr = job.get("_last_transport", None)
        if isinstance(last_tr, dict):
            try:
                if int(last_tr.get("op_id", -999999)) == int(delivered_op):
                    job.pop("_last_transport", None)
            except Exception:
                pass
                
        # kalau machine ternyata sudah faulty saat AGV tiba,
        # JANGAN masukkan job ke queue machine rusak.
        # Job harus langsung dilepas untuk reallocation dari lokasi machine tersebut.
        is_faulty = bool(machine.get("faulty", machine.get("is_faulty", False)))
        if is_faulty:
            print(
                "[DBG arrive_to_faulty_machine_release]",
                "job_id=", job_id,
                "machine_id=", machine_id,
                "t=", t_now,
                "job_location=", job.get("location", None),
            )
            # pastikan job tidak lagi dianggap terikat ke machine rusak
            self._release_task_for_reschedule(
                job_id=job_id,
                op_id=int(delivered_op),
                machine_id=machine_id,
                clear_transit=False,
                current_time=t_now,
            )

            self._cascade_release_future_assigned_suffix_tasks(
                job_id=job_id,
                disrupted_op_id=int(delivered_op),
                current_time=t_now,
            )

            # FAFS: setelah selesai satu tugas logistics, AGV lanjut task berikutnya
            self._try_start_next_agv_task(agv_id, t_now)
            return

        machine.setdefault("queue", [])

        # =====================================================
        # HARD GUARD: prevent duplicate queue entry
        # =====================================================
        already_in_queue = False

        for q in list(machine.get("queue", []) or []):
            if isinstance(q, dict):
                qj = q.get("job_id", None)
                qo = q.get("op_id", None)
            else:
                qj = q
                qo = None

            if str(qj) == str(job_id) and int(qo) == int(delivered_op):
                already_in_queue = True
                break

        if not already_in_queue:
            print(
                "[DBG machine_queue_append]",
                "machine=", machine_id,
                "job_id=", job_id,
                "delivered_op=", delivered_op,
                "event_op_id=", event.get("op_id", None),
                "current_op_now=", job.get("current_op", None),
                "t=", t_now,
            )
            machine["queue"].append({
                "job_id": str(job_id),
                "op_id": int(delivered_op),
            })
        else:
            print(
                "[PATCH BLOCK duplicate_machine_queue]",
                "job_id=", job_id,
                "op_id=", int(delivered_op),
                "machine=", machine_id,
                "t=", t_now,
            )

        # kalau machine sehat & idle, coba start job valid terdepan
        if not bool(machine.get("busy", False)):
            self._start_next_valid_job_on_machine(machine_id, t_now)

        # FAFS: after finishing one logistics task, AGV continues next assigned task
        self._try_start_next_agv_task(agv_id, t_now)

    def _handle_agv_arrive_finished(self, event: Dict[str, Any]) -> None:
        job_id = _norm_id(event.get("job_id"), "J")
        agv_id = _norm_agv_id(event.get("agv_id"))
        loc_to = int(event.get("loc_to", 0))
        t_now = float(event.get("time", 0.0))

        job = self.jobs[job_id]
        agv = self.agvs[agv_id]

        old_processing_mid = _norm_machine_id(
            job.get("processing_machine", job.get("_last_machine_id", None))
        )

        finish_cycle = int(job.get("_finish_cycle", 0))
        dbg_key = f"{job_id}#c{finish_cycle}"

        self._dbg_finish_arrive_count[dbg_key] = self._dbg_finish_arrive_count.get(dbg_key, 0) + 1

        # print(
        #     "[DBG finish_arrived]",
        #     "job_id=", job_id,
        #     "agv_id=", agv_id,
        #     "t=", t_now,
        #     "finish_cycle=", finish_cycle,
        #     "dbg_key=", dbg_key,
        #     "arrive_count=", self._dbg_finish_arrive_count[dbg_key],
        #     "scheduled_flag_before_reset=", bool(job.get("_finish_transport_scheduled", False)),
        #     "done_before=", bool(job.get("done", False)),
        # )

        # if self._dbg_finish_arrive_count[dbg_key] > 1:
        #     print(
        #         "[BUG duplicate_agv_arrive_finished]",
        #         "job_id=", job_id,
        #         "agv_id=", agv_id,
        #         "finish_cycle=", finish_cycle,
        #         "dbg_key=", dbg_key,
        #         "arrive_count=", self._dbg_finish_arrive_count[dbg_key],
        #         "t=", t_now,
        #     )

        agv["location"] = loc_to
        agv["busy"] = False

        # job is finished physically at FPA (sementara)
        job["location"] = loc_to
        job["done"] = True
        job["_ready_to_finish_transport"] = False
        # keep scheduled flag false after completion, but DO NOT unlock final transport.
        # lock remains True until a future rework explicitly reopens the job.
        job["_finish_transport_scheduled"] = False
        job["_finish_transport_locked"] = True
        job["completion_time"] = t_now
        job["_finished_area_arrive"] = t_now

        job["assigned_agv"] = None
        job["assigned_machine"] = None
        job["in_transit"] = False

        # --------------------------------------------------
        # Literal FTDLT update for final logistics leg
        # final leg index = number of operations
        # --------------------------------------------------
        ops_len = len(job.get("operations", []) or [])

        delivered = float(event.get("transport_total", 0.0))
        if delivered <= 0.0:
            delivered = float(event.get("t_to_pickup", 0.0)) + float(event.get("t_to_dest", 0.0))

        ftdlt = job.get("_ftdlt_by_leg", None)
        if isinstance(ftdlt, list) and 0 <= ops_len < len(ftdlt):
            tgt_tdlt = None
            if hasattr(self, "env"):
                tgt_tdlt = self.env._target_tdlt_of_leg(job, ops_len)

            if tgt_tdlt is None:
                ftdlt[ops_len] = float(delivered)
            else:
                # Once final logistics arrived, the final delivery leg is fully completed.
                # Paper-literal: TDLT_final - FTDLT_final should become 0.
                ftdlt[ops_len] = float(tgt_tdlt)

        # --------------------------------------------------
        # Final logistics leg arrived at finished area.
        # Clear final transport tracker if it exists.
        # Here ops_len is used as final logistics leg index.
        # --------------------------------------------------
        _clear_task_transport(job, int(ops_len))

        _clear_agv_active_transport_if_match(
            agv,
            job_id=job_id,
            op_id=int(ops_len),
        )

        # --------------------------------------------------
        # CLEANUP stale machine-processing binding after final transport
        # --------------------------------------------------
        job["processing_machine"] = None

        if old_processing_mid is not None and old_processing_mid in self.machines:
            m_old = self.machines[old_processing_mid]

            # defensive cleanup in case machine still points to this job
            if str(m_old.get("current_job_id", None)) == str(job_id):
                dbg = getattr(getattr(self, "env", None), "debug", {}) if hasattr(self, "env") else {}
                enable_cleanup = bool(dbg.get("enable_final_transport_machine_cleanup", False))
                warn_only = bool(dbg.get("debug_final_transport_machine_cleanup_warning", False))

                if warn_only:
                    print(
                        "[DBG stale_old_processing_machine_detected]",
                        "job_id=", job_id,
                        "old_processing_mid=", old_processing_mid,
                        "time=", float(t_now),
                        "machine_busy=", bool(m_old.get("busy", False)),
                        "machine_current_job_id=", m_old.get("current_job_id", None),
                    )

                if enable_cleanup:
                    m_old["current_job_id"] = None
                    m_old["busy"] = False
                    m_old["completion_time"] = float(t_now)

                    self._mark_machine_state(
                        old_processing_mid,
                        tag="final_transport_cleanup_set_idle",
                        current_time=float(t_now),
                        extra={"job_id": str(job_id)}
                    )

        # ======================================================
        # Stage-4: close opened rework cycle when the job
        # successfully reaches finished area again.
        # ======================================================
        if bool(job.get("_rework_open", False)):
            job["_rework_open"] = False
            job["_rework_close_time"] = t_now
            job["_rework_completed_cycles"] = int(job.get("_rework_completed_cycles", 0)) + 1
            job["_rework_last_event"] = "rework_refinished"
        else:
            job["_rework_last_event"] = "normal_finished"

        # ======================================================
        # Disturbance trigger only:
        # final transport selesai -> MAY schedule rework event
        # Rework handling itself is fully delegated to _handle_job_rework
        # ======================================================
        prob = float(getattr(self, "rework_prob", 0.0))

        if prob > 0.0:
            cnt = int(job.get("rework_count", 0))
            max_times = int(getattr(self, "rework_max_times", 0))

            # Opsi A:
            # hanya job yang benar-benar finished di FPA yang boleh dirework
            if cnt < max_times:
                if self.rng.random() < prob:
                    self._push_event({
                        "type": "job_rework",
                        "time": t_now + float(getattr(self, "rework_delay", 0.0)),
                        "job_id": job_id,
                        "mode": "restart_from_zero",
                    })
        
        # FAFS: after finishing one logistics task, AGV continues next assigned task
        self._try_start_next_agv_task(agv_id, t_now)

    def _handle_process_start(self, event: Dict[str, Any]) -> None:
        job_id = event["job_id"]
        machine_key = _resolve_key(self.machines, event.get("machine_id"), prefix="M")

        job = self.jobs[job_id]
        machine = self.machines[machine_key]
        now = float(event.get("time", 0.0))

        # ignore duplicate/stale process_start for another job
        cur_j = machine.get("current_job_id", None)
        if cur_j is not None and str(cur_j) != str(job_id):
            return

        # --- GUARD: kalau mesin lagi faulty ---
        # Optional behavior:
        # - research mode: do not auto-delay silently
        # - debug-safe mode: reschedule process_start to repair_done_time
        if bool(machine.get("is_faulty", False)):
            dbg = getattr(getattr(self, "env", None), "debug", {}) if hasattr(self, "env") else {}
            enable_auto_delay = bool(dbg.get("enable_faulty_process_start_auto_delay", False))
            warn_only = bool(dbg.get("debug_faulty_process_start_warning", False))

            rt = machine.get("repair_done_time", None)

            if warn_only:
                print(
                    "[DBG faulty_process_start_detected]",
                    "job_id=", job_id,
                    "machine_id=", machine_key,
                    "time=", float(now),
                    "repair_done_time=", rt,
                )

            if enable_auto_delay and (rt is not None) and float(rt) > now:
                ev2 = dict(event)
                ev2["time"] = float(rt)
                self._push_event(ev2)

            return

        # machine may already be reserved in _start_next_valid_queue_job
        machine["busy"] = True
        machine["current_job_id"] = job_id

        machine["current_op_id"] = int(event.get("op_id", job.get("current_op", 0)))
        job["_processing_op_id"] = int(event.get("op_id", job.get("current_op", 0)))

        self._mark_machine_state(
            machine_key,
            tag="process_start",
            current_time=now,
            extra={"job_id": str(job_id)}
        )

        if machine.get("last_start_time", None) is None:
            machine["last_start_time"] = now

        job["location"] = int(machine.get("location", job.get("location", 0)))

        self._debug_audit_duplicate_op_lifecycle(
            tag=f"after_process_start t={float(event.get('time', 0.0))}"
        )

    def _handle_process_end(self, event: Dict[str, Any]) -> bool:
        """
        Returns True if job completed all operations and needs transport to finished area.
        Implements improved task release rule.
        """

        job_id = event["job_id"]
        machine_key = _resolve_key(self.machines, event.get("machine_id"), prefix="M")

        job = self.jobs[job_id]
        machine = self.machines[machine_key]

        finished_op_idx = int(event.get("op_id", job.get("current_op", 0)))

        # =====================================================
        # record finished processing duration of this operation
        # -----------------------------------------------------
        # Paper formula uses:
        #   TPT_gj - FTPT_gj
        #
        # Therefore FTPT must be a completed processing duration,
        # NOT the absolute simulation timestamp.
        #
        # Once process_end happens, the operation's processing part
        # is fully completed, so FTPT = TPT for this selected machine.
        # =====================================================
        ftpt = job.get("_ftpt_by_op", None)
        if isinstance(ftpt, list):
            if 0 <= int(finished_op_idx) < len(ftpt):
                ftpt_val = None

                # 1) Best source: exact processing duration stored in the event.
                try:
                    if event.get("p_time", None) is not None:
                        ftpt_val = float(event.get("p_time"))
                except Exception:
                    ftpt_val = None

                # 2) Fallback: literal target TPT stored in env tracker.
                if ftpt_val is None or not np.isfinite(float(ftpt_val)):
                    try:
                        if hasattr(self, "env"):
                            ftpt_val = self.env._target_tpt_of_op(job, int(finished_op_idx))
                    except Exception:
                        ftpt_val = None

                # 3) Fallback: processing time from operation proc_map and machine key.
                if ftpt_val is None or not np.isfinite(float(ftpt_val)):
                    try:
                        ops = job.get("operations", []) or []
                        op = ops[int(finished_op_idx)]
                        proc_map = op.get("proc_time", {}) or {}
                        ftpt_val = float(_proc_map_get_pt(proc_map, machine_key))
                    except Exception:
                        ftpt_val = 0.0

                ftpt[int(finished_op_idx)] = max(0.0, float(ftpt_val))

        if self._dbg_trace_enabled(job_id=job_id, machine_id=machine_key):
            print(
                "[TRACE handle_process_end]",
                "job_id=", job_id,
                "machine_id=", machine_key,
                "time=", float(event.get("time", 0.0)),
                "machine_busy_before=", bool(machine.get("busy", False)),
                "current_job_before=", machine.get("current_job_id", None),
            )

        # =====================================================
        # Duplicate/stale awareness:
        # jangan langsung return kalau machine masih memegang job ini,
        # karena machine state tetap harus dibersihkan.
        # =====================================================
        job_already_terminal = bool(job.get("done", False)) or bool(job.get("_ready_to_finish_transport", False))
        machine_holds_same_job = (str(machine.get("current_job_id", None)) == str(job_id))

        if job_already_terminal and (not machine_holds_same_job):
            return False

        # =====================================================
        # Fault-aware handling:
        # jangan langsung ignore hanya karena machine faulty.
        # Kalau current_job_id masih job yang sama, kita tetap harus
        # bersihkan state machine agar tidak busy-stuck.
        # =====================================================
        machine_faulty = bool(machine.get("is_faulty", False))
        current_mid_job = machine.get("current_job_id", None)

        if machine_faulty and (current_mid_job is not None) and str(current_mid_job) != str(job_id):
            # stale event for some old job on a faulty machine
            return False
        
        skip_job_progress_update = job_already_terminal 

        # =====================================================
        # Mark machine idle + update real-time utilization
        # =====================================================
        t_now = float(event["time"])

        # accumulate busy time from last start
        t_start = machine.get("last_start_time", None)
        if t_start is not None:
            busy_dur = max(0.0, t_now - float(t_start))
            machine["busy_time"] = float(machine.get("busy_time", 0.0)) + busy_dur

        machine["last_start_time"] = None
        machine["busy"] = False
        machine["current_job_id"] = None
        machine["completion_time"] = t_now

        self._mark_machine_state(
            machine_key,
            tag="process_end_set_idle",
            current_time=t_now,
            extra={"job_id": str(job_id), "machine_faulty": machine_faulty}
        )

        # real-time utilization = cumulative busy time / current simulation time
        if t_now > 0.0:
            machine["utilization"] = float(machine.get("busy_time", 0.0)) / t_now
        else:
            machine["utilization"] = 0.0

        # =====================================================
        # Auto start next job in queue (if any)
        # =====================================================
        machine.setdefault("queue", [])
        is_faulty = bool(machine.get("faulty", machine.get("is_faulty", False)))

        if (not is_faulty) and (not machine.get("busy", False)) and len(machine["queue"]) > 0:
            self._start_next_valid_job_on_machine(
                machine_key,
                float(event["time"])
            )
            
        if machine_faulty or skip_job_progress_update:
            return False
        
        # clear active bookkeeping for this op
        job.setdefault("_active_task_ops", set())
        try:
            job["_active_task_ops"].discard(int(finished_op_idx))
        except Exception:
            pass

        job.setdefault("_assigned_machine_by_op", {})
        job.setdefault("_assigned_agv_by_op", {})
        job["_assigned_machine_by_op"].pop(int(finished_op_idx), None)
        job["_assigned_agv_by_op"].pop(int(finished_op_idx), None)
        job["_processing_op_id"] = None

        if machine.get("current_op_id", None) is not None:
            machine["current_op_id"] = None

        # =====================================================
        # Mark operation finished
        # =====================================================
        job["finished_op"] = max(int(job.get("finished_op", 0)), int(finished_op_idx) + 1)

        # frontier maju jika op yang selesai memang frontier saat ini
        if int(finished_op_idx) == int(job.get("current_op", 0)):
            job["current_op"] = int(finished_op_idx) + 1
        job["location"] = int(machine.get("location", job.get("location", 0)))

        total_ops = len(job.get("operations", []))
        finished_op = job["finished_op"]

        if int(finished_op_idx) == int(job.get("current_op", finished_op_idx + 1)) - 1:
            job["assigned_machine"] = None
            job["assigned_agv"] = None
            job["in_transit"] = False

        # =====================================================
        # If all operations finished → ready for final transport
        # =====================================================
        if finished_op >= total_ops:
            job["_ready_to_finish_transport"] = True
            job["_finish_transport_scheduled"] = False
            job["_finish_transport_locked"] = False

            if bool(job.get("_rework_open", False)):
                job["_rework_reached_final_ops_time"] = float(event["time"])
                job["_rework_last_event"] = "rework_process_end_final"

            # finish cycle id
            job["_finish_cycle"] = int(job.get("_finish_cycle", 0)) + 1

            job["_last_machine_id"] = machine_key
            job["_after_last_op_time"] = float(event["time"])
            return True

        # =====================================================
        # Frontier-release invariant preservation:
        # after process_end, the new current frontier operation
        # must remain released, even if a future reservation was
        # previously cleared by disruption / repair handling.
        #
        # released_op is COUNT, current_op is INDEX.
        # So current_op = k requires released_op >= k+1
        # =====================================================
        min_released_needed = int(job["current_op"]) + 1
        old_released = int(job.get("released_op", 1))
        if old_released < min_released_needed:
            print(
                "[DBG preserve_frontier_release_after_process_end]",
                "job_id=", job_id,
                "t=", float(event["time"]),
                "old_released_op=", old_released,
                "current_op=", int(job["current_op"]),
                "new_released_op=", min_released_needed,
            )
            job["released_op"] = min_released_needed

        # =====================================================
        # Improved task release window refill after process_end.
        #
        # If op0 and op1 were released, then when op0 ends:
        # - current_op advances to op1
        # - unresolved released ops decreases
        # - release op2 immediately
        # =====================================================
        self._check_and_release_next_op(
            job_id=job_id,
            current_time=float(event["time"]),
            reason=f"after_process_end_op{int(finished_op_idx)}",
            window_size=2,
        )

        # Tier-3:
        # once new frontier is released, populate literal default
        # targets for processing/logistics suffix from that frontier.
        # --------------------------------------------------
        if hasattr(self, "env"):
            self.env._populate_literal_targets_from_frontier(job_id)

        # =====================================================
        # NEW: after frontier advances, some future-op tasks that were
        # already parked in OTHER machine queues may now become valid.
        # We must sweep all healthy idle machine queues again.
        #
        # Example:
        # - J16 op1 was delivered earlier to M12 and parked there
        # - process_end of J16 op0 happens on another machine
        # - current_op becomes 1
        # - M12 must now be given a chance to start J16 op1 immediately
        # =====================================================
        self._drain_idle_machine_queues(float(event["time"]))

        self._debug_audit_duplicate_op_lifecycle(
            tag=f"after_process_end t={float(event.get('time', 0.0))}"
        )

        return False

    def _handle_job_arrival(self, event: Dict[str, Any]) -> None:
        job = event.get("job", None)
        if not isinstance(job, dict):
            return

        jid = job.get("id", None)
        if jid is None:
            return

        # kalau sudah ada, jangan overwrite
        if jid in self.jobs:
            return

        # ===== Improved Task Release init =====
        # finished_op: jumlah operasi yang SUDAH selesai diproses (bukan release)
        # current_op : index operasi yang sedang aktif/menunggu (biasanya = finished_op)
        # released_op: jumlah operasi yang sudah "dirilis" ke task pool (count, bukan index)
        # aturan awal paper: hanya operasi pertama yang dirilis
        job.setdefault("finished_op", 0)
        job.setdefault("current_op", 0)
        job.setdefault("released_op", 1)

        # status assignment/transport
        job.setdefault("in_transit", False)
        job.setdefault("assigned_machine", None)
        job.setdefault("assigned_agv", None)

        # status umum
        job.setdefault("done", False)
        job.setdefault("_ready_to_finish_transport", False)
        job.setdefault("_finish_transport_scheduled", False)

        self.jobs[jid] = job

        # Tier-3: initial released frontier gets literal default targets
        if hasattr(self, "env"):
            self.env._populate_literal_targets_from_frontier(jid)

    def _purge_events(self, predicate):
        kept = []
        for item in self.event_queue:
            ev = item[2] if (isinstance(item, tuple) and len(item) == 3) else item

            should_drop = predicate(ev)
            if should_drop:
                if isinstance(ev, dict):
                    jid = ev.get("job_id", None)
                    mid = ev.get("machine_id", None)
                    if ev.get("type") in ("process_start", "process_end") and self._dbg_trace_enabled(job_id=jid, machine_id=mid):
                        print(
                            "[TRACE purge_event]",
                            "type=", ev.get("type"),
                            "job_id=", jid,
                            "machine_id=", mid,
                            "time=", float(ev.get("time", 0.0)),
                        )
                continue

            kept.append(item)

        self.event_queue[:] = kept
        heapq.heapify(self.event_queue)

    def _handle_job_rework(self, event: Dict[str, Any]) -> None:
        """
        Clean rework logic (Option A):
        Only already-finished jobs may re-enter system.

        Rework semantics:
        - reset progress
        - restart from op0
        - unfinished again
        - unlock final transport cycle
        """

        job_id = _norm_id(event.get("job_id"), "J")
        t_now = float(event.get("time", 0.0))

        if job_id not in self.jobs:
            return

        job = self.jobs[job_id]

        # --------------------------------------------------
        # OPTION A GUARD:
        # only finished jobs can be reworked
        # --------------------------------------------------
        if not bool(job.get("done", False)):
            return

        ops = job.get("operations", []) or []
        n_ops = len(ops)

        if n_ops <= 0:
            return

        # --------------------------------------------------
        # clear progress state
        # --------------------------------------------------
        job["done"] = False
        job["finished_op"] = 0
        job["current_op"] = 0
        job["released_op"] = 1

        # --------------------------------------------------
        # clear assignments / transport state
        # --------------------------------------------------
        job["assigned_machine"] = None
        job["assigned_agv"] = None
        job["in_transit"] = False
        job["processing_machine"] = None
        job["_processing_op_id"] = None

        # --------------------------------------------------
        # reopen final transport flags
        # --------------------------------------------------
        job["_ready_to_finish_transport"] = False
        job["_finish_transport_scheduled"] = False
        job["_finish_transport_locked"] = False

        # --------------------------------------------------
        # bookkeeping
        # --------------------------------------------------
        job["rework_count"] = int(job.get("rework_count", 0)) + 1
        job["_rework_open"] = True
        job["_rework_start_time"] = t_now
        job["_rework_last_event"] = "rework_restart"

        # --------------------------------------------------
        # clear per-op trackers
        # --------------------------------------------------
        job["_active_task_ops"] = set()
        job["_assigned_machine_by_op"] = {}
        job["_assigned_agv_by_op"] = {}

        # --------------------------------------------------
        # reset optional metric arrays if exist
        # --------------------------------------------------
        ftpt = job.get("_ftpt_by_op", None)
        if isinstance(ftpt, list):
            for i in range(len(ftpt)):
                ftpt[i] = 0.0

        ftdlt = job.get("_ftdlt_by_leg", None)
        if isinstance(ftdlt, list):
            for i in range(len(ftdlt)):
                ftdlt[i] = 0.0

        # --------------------------------------------------
        # keep job at finished area as pickup origin for op0
        # scheduler will transport from current location
        # --------------------------------------------------
        job["location"] = int(job.get("location", self.finished_area_loc))

        print(
            "[DBG job_rework_restart]",
            "job_id=", job_id,
            "t=", t_now,
            "rework_count=", job["rework_count"],
        )

    def _handle_machine_breakdown(self, event: Dict[str, Any]) -> None:
        """
        Paper-faithful breakdown handling:
        - current processing job -> release back to pool
        - all jobs in this machine input buffer / queue -> release back to pool
        - all advance-assigned jobs to this machine -> release back to pool
        - EXCLUDE jobs that are still delivering (in_transit=True)
        """
        t = float(event.get("time", 0.0))
        raw_mid = event.get("machine_id", None)
        if raw_mid is None:
            return

        mid = _norm_machine_id(raw_mid)
        if mid not in self.machines:
            return

        m = self.machines[mid]
        if bool(m.get("is_faulty", False)):
            return

        # --------------------------------------------------
        # DEBUG: queue snapshot before breakdown cleanup
        # --------------------------------------------------
        q_before = []
        for q in list(m.get("queue", []) or []):
            if isinstance(q, dict):
                q_before.append((q.get("job_id", None), q.get("op_id", None)))
            else:
                q_before.append((q, None))

        print(
            "[DBG machine_breakdown_before_cleanup]",
            "machine_id=", mid,
            "t=", t,
            "queue_before=", q_before,
            "current_job_id=", m.get("current_job_id", None),
            "current_op_id=", m.get("current_op_id", None),
        )

        m["is_faulty"] = True
        m["faulty"] = True
        m["down_since"] = t
        self._mark_machine_state(
            mid,
            tag="machine_breakdown",
            current_time=t,
            extra={}
        )

        # ======================================================
        # Stage-5: breakdown lifecycle metadata
        # ======================================================
        m["_bd_cycle"] = int(m.get("_bd_cycle", 0)) + 1
        m["_bd_open"] = True
        m["_bd_last_event"] = "machine_breakdown"
        m["_bd_last_breakdown_time"] = t
        m["_bd_released_jobs_at_breakdown"] = []

        mttr_mean = float(m.get("mttr_mean", 0.0))
        repair_dur = float(self.rng.exponential(mttr_mean)) if mttr_mean > 0 else 0.0
        repair_done_t = t + repair_dur
        m["repair_done_time"] = repair_done_t

        # --------------------------------------------------
        # 1) job currently being processed -> release to pool
        # --------------------------------------------------
        jid = m.get("current_job_id", None)
        if jid is not None and jid in self.jobs:
            job = self.jobs[jid]

            # accumulate busy time until breakdown instant
            t_start = m.get("last_start_time", None)
            if t_start is not None:
                busy_dur = max(0.0, t - float(t_start))
                m["busy_time"] = float(m.get("busy_time", 0.0)) + busy_dur
                m["last_start_time"] = None

            if t > 0.0:
                m["utilization"] = float(m.get("busy_time", 0.0)) / t
            else:
                m["utilization"] = 0.0

            m["busy"] = False
            m["current_job_id"] = None
            m["completion_time"] = t

            if self._dbg_trace_enabled(job_id=jid, machine_id=mid):
                print(
                    "[TRACE breakdown_release_reason] reason=current_processing_job",
                    "job_id=", jid,
                    "machine_id=", mid,
                    "op_id=", m.get("current_op_id", None),
                    "t=", t
                )

            # ==================================================
            # TASK-LEVEL release for currently processing task
            # ==================================================
            opid = m.get("current_op_id", None)

            if opid is not None:
                try:
                    opid = int(opid)
                except Exception:
                    opid = None

            if opid is not None:
                self._release_task_for_reschedule(
                    job_id=jid,
                    op_id=opid,
                    machine_id=mid,
                    clear_transit=False,
                    current_time=t,
                    cancel_active_transport=True,
                )
                m["_bd_released_jobs_at_breakdown"].append(f"{jid}:{opid}")

                # ==================================================
                # DEBUG: probe exact state immediately after releasing
                # the currently-processing task due to breakdown
                # ==================================================
                if hasattr(self, "env") and bool(getattr(self.env, "debug", {}).get("debug_breakdown_release_probe", False)):
                    try:
                        self.env._debug_breakdown_released_processing_job(
                            job_id=jid,
                            tag=f"machine={mid}_released_op={opid}_t={float(t)}",
                        )
                    except Exception as e:
                        print(
                            "[DBG breakdown_release_probe_exception]",
                            "job_id=", jid,
                            "machine_id=", mid,
                            "op_id=", opid,
                            "t=", float(t),
                            "err=", repr(e),
                        )

                # ==================================================
                # NEW: cascade-release future assigned suffix tasks
                # of the SAME job, e.g. if J4 op6 is disrupted,
                # then J4 op7, J4 op8, ... that were already active
                # must also be released.
                # ==================================================
                self._cascade_release_future_assigned_suffix_tasks(
                    job_id=jid,
                    disrupted_op_id=int(opid),
                    current_time=t,
                    released_log=m["_bd_released_jobs_at_breakdown"],
                )
            else:
                # fallback legacy kalau op_id belum tercatat
                self._release_job_for_reschedule(
                    job_id=jid,
                    machine_id=mid,
                    clear_transit=False,
                    current_time=t,
                )
                m["_bd_released_jobs_at_breakdown"].append(str(jid))
            
            m["current_op_id"] = None

        # no local interrupted restart anymore
        m["interrupted_job_id"] = None

        # --------------------------------------------------
        # 2) input buffer / queue of this faulty machine -> release to pool
        # --------------------------------------------------
        m.setdefault("queue", [])
        queued_tasks = list(m["queue"])
        m["queue"].clear()

        for qitem in queued_tasks:
            if isinstance(qitem, dict):
                qid = _norm_id(qitem.get("job_id", None), "J")
                qop = qitem.get("op_id", None)
                try:
                    qop = int(qop)
                except Exception:
                    qop = None
            else:
                qid = _norm_id(qitem, "J")
                qop = None

            if qid is None or qid not in self.jobs:
                continue

            qjob = self.jobs[qid]
            if bool(qjob.get("done", False)):
                continue

            # # --------------------------------------------------
            # # EXCLUDE only if THIS EXACT TASK is still delivering.
            # #
            # # IMPORTANT:
            # # job["in_transit"] is job-level/current-frontier state.
            # # A future op of the same job may already be parked in this
            # # faulty machine queue and must still be released.
            # # Example:
            # #   J74 op1 already in M18 queue
            # #   J74 op0 currently in transit to M11
            # # Then op1 must NOT be skipped here.
            # # --------------------------------------------------
            # if (qop is not None) and self._is_exact_task_in_transit(qjob, int(qop)):
            #     continue

            # # legacy fallback only if op granularity is missing
            # if (qop is None) and bool(qjob.get("in_transit", False)):
            #     continue

            if self._dbg_trace_enabled(job_id=qid, machine_id=mid):
                print(
                    "[TRACE breakdown_release_reason] reason=machine_queue_task",
                    "job_id=", qid,
                    "op_id=", qop,
                    "machine_id=", mid,
                    "t=", t
                )

            if qop is not None:
                self._release_task_for_reschedule(
                    job_id=qid,
                    op_id=int(qop),
                    machine_id=mid,
                    clear_transit=False,
                    current_time=t,
                    cancel_active_transport=True,
                )
                m["_bd_released_jobs_at_breakdown"].append(f"{qid}:{int(qop)}")

                # ==================================================
                # NEW: cascade-release future assigned suffix tasks
                # of the SAME queued job.
                # Example:
                # queue has J4 op6 on faulty M7, and J4 op7 already
                # parked/assigned somewhere else -> op7 must also go.
                # ==================================================
                self._cascade_release_future_assigned_suffix_tasks(
                    job_id=qid,
                    disrupted_op_id=int(qop),
                    current_time=t,
                    released_log=m["_bd_released_jobs_at_breakdown"],
                )
            else:
                # legacy fallback
                self._release_job_for_reschedule(
                    job_id=qid,
                    machine_id=mid,
                    clear_transit=False,
                    current_time=t,
                )
                m["_bd_released_jobs_at_breakdown"].append(str(qid))

        # --------------------------------------------------
        # 3) advance-assigned CURRENT FRONTIER task to this machine -> release to pool
        #
        # IMPORTANT:
        # global assigned_machine only belongs to current frontier op.
        # Therefore, when assigned_mid == faulty machine, we must release
        # the EXACT current frontier op (task-level), not whole job-level.
        #
        # Otherwise a future op of the same job that is already parked in
        # another queue/machine can get corrupted and cause duplicate lifecycle.
        # Example:
        #   J23 op1 assigned to M18  (current frontier)
        #   J23 op2 already parked in M1 queue
        #   M18 breakdown
        # Then only J23 op1 must be released here.
        # --------------------------------------------------
        for qid, qjob in self.jobs.items():
            if bool(qjob.get("done", False)):
                continue

            cur_op = int(qjob.get("current_op", 0))
            assigned_mid = _norm_machine_id(qjob.get("assigned_machine", None))

            # if current frontier is actively delivering to this faulty machine,
            # do not release here; arrival handler will handle arrive-to-faulty-machine case.
            # if assigned_mid == mid and self._is_exact_task_in_transit(qjob, cur_op):
            #     continue

            if assigned_mid == mid:
                if self._dbg_trace_enabled(job_id=qid, machine_id=mid):
                    print(
                        "[TRACE breakdown_release_reason] reason=assigned_machine_match_current_frontier",
                        "job_id=", qid,
                        "op_id=", cur_op,
                        "machine_id=", mid,
                        "t=", t,
                    )

                self._release_task_for_reschedule(
                    job_id=qid,
                    op_id=int(cur_op),
                    machine_id=mid,
                    clear_transit=False,
                    current_time=t,
                    cancel_active_transport=True,
                )

                m["_bd_released_jobs_at_breakdown"].append(f"{qid}:{int(cur_op)}")

                # cascade-release future assigned suffix tasks of the SAME job
                self._cascade_release_future_assigned_suffix_tasks(
                    job_id=qid,
                    disrupted_op_id=int(cur_op),
                    current_time=t,
                    released_log=m["_bd_released_jobs_at_breakdown"],
                )

        # --------------------------------------------------
        # 3a-extra) sweep ACTIVE transports targeting faulty machine
        #
        # This catches tasks that already started transport and
        # were popped from AGV task_list, so section 3b cannot see them.
        # --------------------------------------------------
        for qid, qjob in list(self.jobs.items()):
            if bool(qjob.get("done", False)):
                continue

            tr_map = qjob.get("_transport_by_op", {}) or {}
            if not isinstance(tr_map, dict):
                continue

            assigned_map = qjob.get("_assigned_machine_by_op", {}) or {}

            for opx, tr in list(tr_map.items()):
                if not isinstance(tr, dict):
                    continue

                try:
                    opx_i = int(opx)
                except Exception:
                    continue

                assigned_mid = _norm_machine_id(assigned_map.get(opx_i, None))
                tr_mid = _norm_machine_id(tr.get("machine_id", None))

                # Fallback: sometimes transport tracker may not store machine_id,
                # so use assigned_machine_by_op as the source of truth.
                if not (assigned_mid == mid or tr_mid == mid):
                    continue

                if self._dbg_trace_enabled(job_id=qid, machine_id=mid):
                    print(
                        "[TRACE breakdown_release_reason] reason=active_transport_to_faulty_machine",
                        "job_id=", qid,
                        "op_id=", opx_i,
                        "machine_id=", mid,
                        "assigned_mid=", assigned_mid,
                        "tr_mid=", tr_mid,
                        "agv_id=", tr.get("agv_id", None),
                        "t=", t,
                    )

                self._release_task_for_reschedule(
                    job_id=qid,
                    op_id=opx_i,
                    machine_id=mid,
                    clear_transit=False,
                    current_time=t,
                    cancel_active_transport=True,
                )

                rel_key = f"{qid}:{opx_i}"
                if rel_key not in m["_bd_released_jobs_at_breakdown"]:
                    m["_bd_released_jobs_at_breakdown"].append(rel_key)

                self._cascade_release_future_assigned_suffix_tasks(
                    job_id=qid,
                    disrupted_op_id=opx_i,
                    current_time=t,
                    released_log=m["_bd_released_jobs_at_breakdown"],
                    cascade_mode="breakdown",
                )

        # --------------------------------------------------
        # 3b) sweep AGV task_list for pre-transit tasks targeting this faulty machine
        #     This catches jobs that were already assigned to AGV/machine,
        #     but the logistics task was still waiting in AGV queue
        #     (not yet in_transit) when breakdown happened.
        # --------------------------------------------------
        for aid, agv in self.agvs.items():
            agv.setdefault("task_list", [])
            kept_tasks = []

            for task in agv["task_list"]:
                if not isinstance(task, dict):
                    kept_tasks.append(task)
                    continue

                dest_type = str(task.get("dest_type", "machine"))
                task_mid = _norm_machine_id(task.get("machine_id", None))
                qid = _norm_id(task.get("job_id", None), "J")
                qop = task.get("op_id", None)
                try:
                    qop = int(qop) if qop is not None else None
                except Exception:
                    qop = None

                # only care about machine-directed tasks to the faulty machine
                if dest_type != "machine" or task_mid != mid:
                    kept_tasks.append(task)
                    continue

                # unknown job -> just drop stale task
                if qid not in self.jobs:
                    continue

                qjob = self.jobs[qid]

                # if job already done, stale task -> drop it
                if bool(qjob.get("done", False)):
                    continue

                # --------------------------------------------------
                # Keep only if THIS EXACT TASK is already truly delivering.
                #
                # IMPORTANT:
                # job["in_transit"] may refer to another op (usually current
                # frontier), while this AGV task_list entry may be a future op
                # still waiting pre-transit and therefore must be released.
                # --------------------------------------------------
                # if (qop is not None) and self._is_exact_task_in_transit(qjob, int(qop)):
                #     kept_tasks.append(task)
                #     continue

                # # legacy fallback only if task op_id is missing
                # if (qop is None) and bool(qjob.get("in_transit", False)):
                #     kept_tasks.append(task)
                #     continue

                if self._dbg_trace_enabled(job_id=qid, machine_id=mid):
                    print(
                        "[TRACE breakdown_release_reason] reason=agv_pretransit_task",
                        "job_id=", qid,
                        "op_id=", qop,
                        "machine_id=", mid,
                        "agv_id=", aid,
                        "t=", t,
                    )

                if qop is not None:
                    self._release_task_for_reschedule(
                        job_id=qid,
                        op_id=int(qop),
                        machine_id=mid,
                        clear_transit=False,
                        current_time=t,
                        cancel_active_transport=True,
                    )
                    m["_bd_released_jobs_at_breakdown"].append(f"{qid}:{int(qop)}")

                    # cascade suffix of the same job as well
                    self._cascade_release_future_assigned_suffix_tasks(
                        job_id=qid,
                        disrupted_op_id=int(qop),
                        current_time=t,
                        released_log=m["_bd_released_jobs_at_breakdown"],
                    )
                else:
                    self._release_job_for_reschedule(
                        job_id=qid,
                        machine_id=mid,
                        clear_transit=False,
                        current_time=t,
                    )
                    m["_bd_released_jobs_at_breakdown"].append(str(qid))

                # do not keep this stale pre-transit task
                continue

            agv["task_list"] = kept_tasks

        # # --------------------------------------------------
        # # 4) OPTIONAL FINAL SAFETY SWEEP
        # #    If enabled, force-release any remaining non-transit job
        # #    still tied to this faulty machine (assigned / reserved /
        # #    lingering AGV pre-transit task).
        # #
        # # Default should be OFF for research experiments, because this
        # # is a very defensive cleanup layer and can make the simulator
        # # more aggressive than core event logic actually requires.
        # # --------------------------------------------------
        # dbg = getattr(getattr(self, "env", None), "debug", {}) if hasattr(self, "env") else {}
        # enable_final_sweep = bool(dbg.get("enable_breakdown_final_safety_sweep", False))

        # if enable_final_sweep:
        #     lingering_jobs = []

        #     for qid, qjob in self.jobs.items():
        #         if not isinstance(qjob, dict):
        #             continue
        #         if bool(qjob.get("done", False)):
        #             continue
        #         if bool(qjob.get("in_transit", False)):
        #             continue

        #         assigned_mid = _norm_machine_id(qjob.get("assigned_machine", None))

        #         in_agv_queue_to_mid = False
        #         for aid, agv in self.agvs.items():
        #             for task in agv.get("task_list", []) or []:
        #                 if not isinstance(task, dict):
        #                     continue
        #                 if str(task.get("dest_type", "machine")) != "machine":
        #                     continue
        #                 if _norm_machine_id(task.get("machine_id", None)) != mid:
        #                     continue
        #                 if _norm_id(task.get("job_id", None), "J") == str(qid):
        #                     in_agv_queue_to_mid = True
        #                     break
        #             if in_agv_queue_to_mid:
        #                 break

        #         if assigned_mid == mid or in_agv_queue_to_mid:
        #             lingering_jobs.append(str(qid))

        #     for qid in lingering_jobs:
        #         if self._dbg_trace_enabled(job_id=qid, machine_id=mid):
        #             print("[TRACE breakdown_release_reason] reason=final_safety_sweep", "job_id=", qid, "machine_id=", mid, "t=", t)
        #         self._release_job_for_reschedule(
        #             job_id=qid,
        #             machine_id=mid,
        #             clear_transit=False,
        #             current_time=t,
        #         )
        #         m["_bd_released_jobs_at_breakdown"].append(str(qid))

        # --------------------------------------------------
        # TASK-CENTRIC POST CHECK
        # verify no remaining exact task still targets faulty machine
        # --------------------------------------------------
        leaks = []

        # machine queue leak
        for q in list(m.get("queue", []) or []):
            if isinstance(q, dict):
                leaks.append(("machine_queue", q.get("job_id"), q.get("op_id")))

        # agv task leak
        for aid, agv in self.agvs.items():
            for task in agv.get("task_list", []) or []:
                if not isinstance(task, dict):
                    continue
                if str(task.get("dest_type", "")) != "machine":
                    continue
                if _norm_machine_id(task.get("machine_id", None)) != mid:
                    continue

                leaks.append(("agv_task", task.get("job_id"), task.get("op_id")))

        # per-op assigned map leak
        for jid, job in self.jobs.items():
            amap = job.get("_assigned_machine_by_op", {}) or {}
            for opx, mm in list(amap.items()):
                if _norm_machine_id(mm) == mid:
                    leaks.append(("assigned_map", jid, opx))

        if len(leaks) > 0:
            print(
                "[DBG breakdown_postcheck_leaks]",
                "machine_id=", mid,
                "t=", t,
                "leaks=", leaks,
            )
            
        # --------------------------------------------------
        # DEBUG: queue snapshot after breakdown cleanup
        # --------------------------------------------------
        q_after = []
        for q in list(m.get("queue", []) or []):
            if isinstance(q, dict):
                q_after.append((q.get("job_id", None), q.get("op_id", None)))
            else:
                q_after.append((q, None))

        print(
            "[DBG machine_breakdown_after_cleanup]",
            "machine_id=", mid,
            "t=", t,
            "queue_after=", q_after,
            "released_at_breakdown=", list(m.get("_bd_released_jobs_at_breakdown", []) or []),
        )

        # schedule repair done
        self._push_event({
            "type": "machine_repair_done",
            "time": repair_done_t,
            "machine_id": mid,
        })

        # --------------------------------------------------
        # post-breakdown audit for the faulty machine queue
        # --------------------------------------------------
        leaked = []
        for q in list(m.get("queue", []) or []):
            if isinstance(q, dict):
                leaked.append((q.get("job_id", None), q.get("op_id", None)))
            else:
                leaked.append((q, None))

        if len(leaked) > 0:
            print(
                "[DBG breakdown_queue_not_clean_after_release]",
                "machine_id=", mid,
                "t=", t,
                "remaining=", leaked,
            )

    def _handle_machine_repair_done(self, event: Dict[str, Any]) -> None:
        """
        Paper-faithful repair handling:
        - machine becomes healthy again
        - DO NOT auto-put anything into repaired machine queue
        - DO NOT auto-start anything
        - release task-level candidates from input buffers of same-kind healthy machines
        - then cascade-release their advance-assigned suffix tasks
        - exclude tasks that are currently being delivered
        - let scheduler reallocate later via task_pool / decision point
        """
        t = float(event.get("time", 0.0))
        mid = _norm_machine_id(event.get("machine_id", None))
        if mid is None or mid not in self.machines:
            return

        m = self.machines[mid]

        def _skip_if_actively_processing_elsewhere(qid: str) -> bool:
            active_mid = self._get_active_processing_mid(qid)
            if active_mid is None:
                return False

            am = self.machines.get(active_mid, {})
            if not bool(am.get("faulty", am.get("is_faulty", False))):
                if self._dbg_trace_enabled(job_id=qid, machine_id=active_mid):
                    print(
                        "[TRACE repair_skip_active_processing_job]",
                        "job_id=", qid,
                        "repair_machine=", mid,
                        "active_mid=", active_mid,
                        "time=", t,
                    )
                return True
            return False

        # --------------------------------------------------
        # stale repair_done for already healthy machine
        # --------------------------------------------------
        already_faulty = bool(m.get("is_faulty", m.get("faulty", False)))
        if not already_faulty:
            print(
                "[DBG machine_repair_done_stale_ignored]",
                "machine_id=", mid,
                "t=", t,
                "busy=", bool(m.get("busy", False)),
                "current_job_id=", m.get("current_job_id", None),
            )
            return

        # --------------------------------------------------
        # 0) flip health only
        # --------------------------------------------------
        m["is_faulty"] = False
        m["faulty"] = False
        m["down_since"] = None
        m["repair_done_time"] = t

        # repair event must not create fake processing state
        m["busy"] = False
        m["current_job_id"] = None
        m["last_start_time"] = None

        # breakdown lifecycle metadata
        m["_bd_open"] = False
        m["_bd_last_event"] = "machine_repair_done"
        m["_bd_last_repair_time"] = t
        m["_bd_completed_cycles"] = int(m.get("_bd_completed_cycles", 0)) + 1

        self._mark_machine_state(
            mid,
            tag="machine_repair_done",
            current_time=t,
            extra={},
        )

        print(
            "[DBG machine_repair_done_flip_health_only]",
            "machine_id=", mid,
            "t=", t,
            "queue_len=", len(m.get("queue", []) or []),
            "current_job_id=", m.get("current_job_id", None),
        )

        # --------------------------------------------------
        # renew future breakdown schedule
        # --------------------------------------------------
        def _pred_bd(e):
            return (
                isinstance(e, dict)
                and e.get("type") == "machine_breakdown"
                and _norm_machine_id(e.get("machine_id", None)) == mid
                and float(e.get("time", -1)) >= t
            )

        self._purge_events(_pred_bd)

        mtbf_mean = float(m.get("mtbf_mean", 0.0))
        if mtbf_mean > 0:
            dt_bd = 0.0
            for _ in range(100):
                dt_bd = float(self.rng.exponential(mtbf_mean))
                if dt_bd > 0.0:
                    break
            if dt_bd <= 0.0:
                dt_bd = float(np.nextafter(0.0, 1.0))

            next_bd = t + dt_bd
            self._push_event({
                "type": "machine_breakdown",
                "time": next_bd,
                "machine_id": mid,
            })

        # --------------------------------------------------
        # collect same-kind machines
        # --------------------------------------------------
        mtype = m.get("type_id", None)
        if mtype is None:
            print(
                "[DBG machine_repair_done_no_type_id]",
                "machine_id=", mid,
                "t=", t,
            )
            return

        released_at_repair = []
        affected_jobs = set()

        # --------------------------------------------------
        # DEBUG: repair context snapshot
        # --------------------------------------------------
        same_kind_scanned = []

        for dbg_mid, dbg_m in self.machines.items():
            dbg_mid = _norm_machine_id(dbg_mid)

            if dbg_mid == mid:
                continue

            if dbg_m.get("type_id", None) != mtype:
                continue

            same_kind_scanned.append({
                "machine_id": dbg_mid,
                "faulty": bool(dbg_m.get("faulty", dbg_m.get("is_faulty", False))),
                "busy": bool(dbg_m.get("busy", False)),
                "queue_len": len(dbg_m.get("queue", []) or []),
            })

        print(
            "[DBG repair_context]",
            "repair_machine=", mid,
            "machine_type=", mtype,
            "same_kind_count=", len(same_kind_scanned),
            "same_kind=", same_kind_scanned,
            "t=", t,
        )

        # ==================================================
        # BLOCK 1:
        # tasks in the input buffers of same-kind machines
        # ==================================================
        for other_mid, other_m in self.machines.items():
            other_mid = _norm_machine_id(other_mid)

            if other_mid == mid:
                continue

            if other_m.get("type_id", None) != mtype:
                continue

            if bool(other_m.get("faulty", other_m.get("is_faulty", False))):
                continue

            queued_snapshot = list(other_m.get("queue", []) or [])

            for q in queued_snapshot:
                if not isinstance(q, dict):
                    continue

                qid = _norm_id(q.get("job_id", None), "J")
                qop = q.get("op_id", None)

                try:
                    qop = int(qop)
                except Exception:
                    continue

                if qid not in self.jobs:
                    continue

                qjob = self.jobs[qid]

                if bool(qjob.get("done", False)):
                    continue

                # paper note: exclude tasks that are being delivered
                if self._is_exact_task_in_transit(qjob, qop):
                    continue

                if _skip_if_actively_processing_elsewhere(qid):
                    continue

                if self._dbg_trace_enabled(job_id=qid, machine_id=other_mid):
                    print(
                        "[TRACE repair_release_reason] reason=same_kind_input_buffer",
                        "job_id=", qid,
                        "op_id=", qop,
                        "repair_machine=", mid,
                        "source_machine=", other_mid,
                        "time=", t,
                    )

                self._release_task_for_reschedule(
                    job_id=qid,
                    op_id=int(qop),
                    machine_id=other_mid,
                    clear_transit=False,
                    current_time=t,
                )

                released_at_repair.append(f"{qid}:{int(qop)}")
                affected_jobs.add((qid, int(qop)))

        # ==================================================
        # BLOCK 2:
        # tasks of the above jobs that are assigned in advance
        # (exclude tasks that are being delivered)
        # ==================================================
        for qid, qop in sorted(affected_jobs):
            self._cascade_release_future_assigned_suffix_tasks(
                job_id=qid,
                disrupted_op_id=int(qop),
                current_time=t,
                released_log=released_at_repair,
                cascade_mode="repair",
            )

        for item in list(released_at_repair):
            try:
                jid, op = item.split(":")
                self._debug_exact_task_leaks(jid, int(op), tag=f"after_repair_{mid}", current_time=t)
            except Exception:
                pass

        # --------------------------------------------------
        # DEBUG summary after repair handling
        # --------------------------------------------------
        print(
            "[DBG machine_repair_done_after_cleanup]",
            "machine_id=", mid,
            "t=", t,
            "released_at_repair=", released_at_repair,
        )

    def debug_snapshot(self, max_items: int = 30) -> str:
        """
        Ambil snapshot event teratas di queue (tanpa mengubah heap).
        Aman untuk heap tuple: (time, uid, event_dict)
        """
        items = []
        q = getattr(self, "event_queue", [])
        n = min(len(q), int(max_items))
        for i in range(n):
            it = q[i]
            if isinstance(it, tuple) and len(it) >= 3 and isinstance(it[2], dict):
                t, uid, ev = it[0], it[1], it[2]
            elif isinstance(it, dict):
                t, uid, ev = it.get("time"), None, it
            else:
                t, uid, ev = None, None, {"raw": str(it)}
            items.append(
                f"{i:02d} | t={t} uid={uid} type={ev.get('type')} mid={ev.get('machine_id')} jid={ev.get('job_id')}"
            )
        return "\n".join(items)

    def check_breakdown_uniqueness(self) -> dict:
        """
        Cek apakah ada lebih dari 1 breakdown future untuk mesin yang sama.
        Return dict {machine_id: count} hanya untuk yang count>1.
        """
        counts = {}
        for it in getattr(self, "event_queue", []):
            if isinstance(it, tuple) and len(it) >= 3 and isinstance(it[2], dict):
                ev = it[2]
            elif isinstance(it, dict):
                ev = it
            else:
                continue
            if ev.get("type") == "machine_breakdown":
                mid = str(ev.get("machine_id"))
                counts[mid] = counts.get(mid, 0) + 1
        return {k: v for k, v in counts.items() if v > 1}
    
    def _check_and_release_next_op(
        self,
        job_id: str,
        current_time: float = 0.0,
        reason: str = "",
        window_size: int = 2,
    ) -> bool:
        """
        Improved task release using release-window refill.

        Concept:
        - released_op is a COUNT, not an index.
        - current_op is the earliest unfinished processing operation.
        - Keep at most `window_size` unfinished released processing ops.
        - When one op finishes, current_op advances, window has empty slot,
        then release the next processing op.

        Example with window_size=2:
        released: op0
        assign op0      -> release op1
        process_end op0 -> release op2
        process_end op1 -> release op3
        """

        job_id = _norm_id(job_id, "J")
        if job_id not in self.jobs:
            return False

        job = self.jobs[job_id]
        if bool(job.get("done", False)):
            return False

        # final transport is handled by _ready_to_finish_transport logic,
        # not by this processing-op release window.
        if bool(job.get("_ready_to_finish_transport", False)):
            return False

        ops = job.get("operations", []) or []
        total_ops = len(ops)
        if total_ops <= 0:
            return False

        try:
            current_op = int(job.get("current_op", 0))
        except Exception:
            current_op = 0

        try:
            released_op = int(job.get("released_op", 1))
        except Exception:
            released_op = 1

        if current_op < 0:
            current_op = 0
        if current_op > total_ops:
            current_op = total_ops

        if released_op < 0:
            released_op = 0
        if released_op > total_ops:
            released_op = total_ops

        # If all processing ops are already finished/released, nothing to do.
        if current_op >= total_ops:
            return False

        # Preserve current frontier visibility.
        min_released_needed = current_op + 1
        if released_op < min_released_needed:
            released_op = min_released_needed

        # Number of unfinished released processing ops.
        # Example:
        # current_op=1, released_op=2 -> only op1 unresolved -> 1 slot used.
        unresolved_released = max(0, released_op - current_op)

        changed = False

        while unresolved_released < int(window_size) and released_op < total_ops:
            old_released = released_op
            released_op += 1
            unresolved_released += 1
            changed = True

            print(
                "[PATCH improved_release_window]",
                "job_id=", job_id,
                "reason=", str(reason),
                "current_op=", int(current_op),
                "old_released_op=", int(old_released),
                "new_released_op=", int(released_op),
                "unresolved_released=", int(unresolved_released),
                "t=", float(current_time),
            )

        if changed:
            job["released_op"] = int(released_op)

            # Populate literal target defaults for newly released future ops.
            if hasattr(self, "env"):
                try:
                    self.env._populate_literal_targets_from_frontier(job_id)
                except Exception:
                    pass

        return changed

    def _materialize_reserved_frontier_if_ready(self, current_time: float, job_id: str) -> bool:
        # future reservation disabled by design
        return False

    def _proc_time_of_job_on_machine(self, job_id: str, op_idx: int, machine_id: str) -> float:
        job = self.jobs.get(job_id, {})
        ops = job.get("operations", []) or []
        if op_idx < 0 or op_idx >= len(ops):
            return 0.0
        proc_map = ops[op_idx].get("proc_time", {}) or {}
        try:
            return float(_proc_map_get_pt(proc_map, machine_id))
        except Exception:
            return 0.0
