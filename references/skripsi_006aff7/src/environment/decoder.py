# src/environment/decoder.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import math
import numpy as np


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return default


def _argmax(scores: List[float]) -> int:
    if not scores:
        return 0
    best_i = 0
    best_v = scores[0]
    for i, v in enumerate(scores):
        if v > best_v:
            best_v = v
            best_i = i
    return best_i

def _job_index(job_id):
        # job_id bisa "J0", "J12", atau int
        if isinstance(job_id, str):
            s = job_id.strip()
            if len(s) >= 2 and (s[0] in ("J", "j")) and s[1:].isdigit():
                return int(s[1:])
            if s.isdigit():
                return int(s)
            # fallback: ambil digit terakhir/yang ada
            digits = "".join(ch for ch in s if ch.isdigit())
            return int(digits) if digits else 0
        try:
            return int(job_id)
        except Exception:
            return 0

def _to_int_id(x: Any) -> int:
    """
    Robust: terima 17, "17", "M17", "A3", "m_17" -> 17.
    Kalau gagal -> 0.
    """
    if isinstance(x, int):
        return x
    if x is None:
        return 0
    s = str(x).strip()
    if s.isdigit():
        return int(s)
    # ambil semua digit yang ada
    digits = "".join(ch for ch in s if ch.isdigit())
    return int(digits) if digits else 0

def _norm_id(x, prefix: str) -> str:
    if x is None:
        return f"{prefix}0"
    if isinstance(x, str):
        s = x.strip()
        if s.startswith(prefix):
            return s
        if s.isdigit():
            return f"{prefix}{s}"
        return s
    try:
        return f"{prefix}{int(x)}"
    except Exception:
        return f"{prefix}0"

@dataclass
class DecoderConfig:
    # opsional: kalau kamu mau tetap top-k untuk efisiensi
    max_tasks: Optional[int] = None
    max_machines: Optional[int] = None
    max_agvs: Optional[int] = None

    # Opsi A ablation:
    # kalau True, decoder memakai lambda_dec = 1 - lambda_oa
    invert_lambda_for_decoding: bool = True


class ActionDecoder:
    """
    Paper-style action space:
      TS action: pick one rule among 5 (BEWT, LWRK, CR, EDD, SRT)
      MS action: pick one rule among 3 (SURM, SDPT, SCTM)
      AS action: pick one rule among 3 (SPUT, SCTA, SCPT)

    Decoder mengubah rule-id -> keputusan final (task, machine, agv).
    Catatan: implementasi skor di bawah bersifat "practical heuristic"
    memakai field yang umum ada di env/jobs/machines/agvs. Kalau ada field
    spesifik di env kamu (mis. due_date, available_time), ini akan otomatis kepakai.
    """

    def __init__(self, env: Any, config: Optional[Dict[str, Any]] = None):
        self.env = env
        cfg = config or {}
        self.cfg = DecoderConfig(
            max_tasks=cfg.get("max_tasks", None),
            max_machines=cfg.get("max_machines", None),
            max_agvs=cfg.get("max_agvs", None),
            invert_lambda_for_decoding=bool(cfg.get("invert_lambda_for_decoding")),
        )
        # hyperparameter tuning (Supplementary D)
        self.w_adj_ts = 5.0
        self.w_adj_ms = 1.0
        self.w_adj_as = 5.0

    def _get_job_key(self, task: Dict[str, Any]) -> Any:
        """
        Return job key that matches env.jobs keys (could be 'J0', '0', int, etc).
        This must be used when indexing env.jobs[job_key].
        """
        jid = task.get("job_id", None)

        # direct hit
        if jid is not None and jid in self.env.jobs:
            return jid

        # try string/int conversions
        try:
            if isinstance(jid, int):
                if str(jid) in self.env.jobs:
                    return str(jid)
            elif isinstance(jid, str):
                s = jid.strip()
                if s in self.env.jobs:
                    return s
                j_int = _job_index(s)
                if j_int in self.env.jobs:
                    return j_int
                if str(j_int) in self.env.jobs:
                    return str(j_int)
        except Exception:
            pass

        # fallback: pick first available key (avoid crash)
        return next(iter(self.env.jobs.keys()))

    def _get_job_int(self, task: Dict[str, Any]) -> int:
        """Numeric job id for calculations only (not for dict indexing)."""
        return _job_index(task.get("job_id", 0))

    def _get_cur_op(self, task: Dict[str, Any], job_key: Any = None) -> int:
        """Robust current operation index extraction from task or env.jobs[job_key]."""
        for key in ("op_id", "current_op", "op_idx", "operation_id", "cur_op"):
            if key in task:
                try:
                    return int(task[key])
                except Exception:
                    pass

        if job_key is None:
            job_key = self._get_job_key(task)

        try:
            job = self.env.jobs[job_key]
            for key in ("current_op", "op_id", "op_idx", "operation_id", "cur_op"):
                if key in job:
                    return int(job[key])
        except Exception:
            pass

        return 0

    # ---------- helpers untuk estimasi waktu proses ----------
    def _op_proc_time(self, job, op_idx, machine_id=None, *args, **kwargs):
        """
        Backward-compatible:
        - old call: _op_proc_time(job, op_idx)  (ambil min / fallback)
        - new call: _op_proc_time(job, op_idx, machine_id)
        - some legacy code may pass extra args -> ignored by *args/**kwargs
        """
        ops = job.get("operations", [])
        if op_idx < 0 or op_idx >= len(ops):
            return float("inf")

        op = ops[op_idx]
        pt_map = op.get("proc_time", {}) or {}

        # kalau tidak dikasih machine_id -> ambil minimum
        if machine_id is None:
            try:
                return float(min(pt_map.values())) if pt_map else float("inf")
            except Exception:
                return float("inf")

        # normalize machine_id key (bisa "M17" / 17 / "17")
        key = machine_id
        if isinstance(key, int):
            # coba int, lalu "M<int>"
            if key in pt_map:
                return float(pt_map[key])
            mkey = f"M{key}"
            if mkey in pt_map:
                return float(pt_map[mkey])
            skey = str(key)
            if skey in pt_map:
                return float(pt_map[skey])
        else:
            skey = str(key)
            if skey in pt_map:
                return float(pt_map[skey])
            # kalau "17" tapi map pakai "M17"
            if skey.isdigit():
                mkey = f"M{skey}"
                if mkey in pt_map:
                    return float(pt_map[mkey])

        return float("inf")

    def _min_proc_time_over_candidates(self, job: Dict[str, Any], op_idx: int, cand_m: List[int]) -> float:
        if not cand_m:
            return 1.0
        pts = [self._op_proc_time(job, op_idx, mid) for mid in cand_m]
        return float(min(pts)) if pts else 1.0

    def _remaining_work(self, job: Dict[str, Any], cur_op: int, cand_m_for_cur: Optional[List[int]] = None) -> float:
        """
        Robust fallback remaining-work / remaining-time estimate.

        Priority:
        1) kalau env punya estimator standar -> pakai itu
        2) fallback lokal yang lebih realistis:
           - current op: pilih kandidat mesin terbaik
             (wait_machine + travel + proc_time)
           - next ops: pilih mesin dengan (travel + proc_time) minimum
           - tambah final transport ke finished area
        """
        ops = job.get("operations", []) or []
        if not ops or cur_op >= len(ops):
            return 0.0

        # --------------------------------------------------
        # 1) pakai estimator standar dari env kalau tersedia
        # --------------------------------------------------
        try:
            if hasattr(self.env, "estimate_job_remaining_time"):
                jid = job.get("id", None)

                if jid is None:
                    # fallback: cari key job di env.jobs
                    for k, v in getattr(self.env, "jobs", {}).items():
                        if v is job:
                            jid = k
                            break

                if jid is not None:
                    rt_est = float(self.env.estimate_job_remaining_time(jid))
                    if np.isfinite(rt_est):
                        return max(0.0, rt_est)
        except Exception:
            pass

        # --------------------------------------------------
        # 2) fallback lokal yang lebih realistis
        # --------------------------------------------------
        t_now = self._t_now()
        loc_now = int(job.get("location", 0))
        total = 0.0

        def _resolve_machine_obj_local(mid):
            machines = getattr(self.env, "machines", {}) or {}
            candidates = [mid]

            try:
                candidates.append(_norm_id(mid, "M"))
            except Exception:
                pass
            try:
                candidates.append(int(str(mid).replace("M", "")))
            except Exception:
                pass
            try:
                candidates.append(str(mid))
            except Exception:
                pass

            if isinstance(machines, dict):
                for kk in candidates:
                    if kk in machines:
                        return machines[kk]
            elif isinstance(machines, (list, tuple)):
                for kk in candidates:
                    try:
                        idx = int(str(kk).replace("M", ""))
                        if 0 <= idx < len(machines):
                            return machines[idx]
                    except Exception:
                        continue
            return None

        for k in range(cur_op, len(ops)):
            op = ops[k]
            pt_map = op.get("proc_time", {}) or {}
            if not pt_map:
                continue

            # current op: kalau task pool sudah kasih candidate machines, pakai itu
            if k == cur_op and cand_m_for_cur is not None and len(cand_m_for_cur) > 0:
                cand_m = list(cand_m_for_cur)
            else:
                cand_m = list(pt_map.keys())

            best_cost = float("inf")
            best_loc = loc_now

            for mid in cand_m:
                pt = self._op_proc_time(job, k, mid)
                if not np.isfinite(pt):
                    continue

                mobj = _resolve_machine_obj_local(mid)
                if isinstance(mobj, dict):
                    m_loc = int(mobj.get("location", loc_now))

                    # hanya current op yang mempertimbangkan backlog mesin
                    if k == cur_op:
                        ct_raw = _safe_float(
                            mobj.get("completion_time", mobj.get("available_time", t_now)),
                            t_now,
                        )
                        wait = max(0.0, ct_raw - t_now) if bool(mobj.get("busy", mobj.get("is_busy", False))) else 0.0
                    else:
                        wait = 0.0
                else:
                    m_loc = loc_now
                    wait = 0.0

                cost = wait + self._ttm_time(loc_now, m_loc) + float(pt)
                if cost < best_cost:
                    best_cost = cost
                    best_loc = m_loc

            if np.isfinite(best_cost):
                total += float(best_cost)
                loc_now = int(best_loc)

        # final transport ke finished area
        finished_loc = int(getattr(self.env, "finished_area_loc", 21))
        total += self._ttm_time(loc_now, finished_loc)

        return float(max(0.0, total))
    
    # ============================================================
    # Weighted-decoding helpers (paper-style continuous rule weights)
    # ============================================================

    def _t_now(self) -> float:
        return _safe_float(getattr(self.env, "t", getattr(self.env, "current_time", 0.0)), 0.0)

    def _sigmoid_weights(self, a: List[float], n: int) -> np.ndarray:
        x = np.asarray([_safe_float(v, 0.0) for v in (a or [])], dtype=np.float32).reshape(-1)
        if x.size < n:
            x = np.pad(x, (0, n - x.size))
        elif x.size > n:
            x = x[:n]
        return 1.0 / (1.0 + np.exp(-x))

    def _minmax_1d(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return x
        mn = float(np.min(x))
        mx = float(np.max(x))
        if abs(mx - mn) < 1e-12:
            return np.zeros_like(x, dtype=np.float32)
        return (x - mn) / (mx - mn)
    
    def _decoder_lambda(self, lambda_oa: float) -> float:
        """
        Reward side tetap memakai lambda OA asli.
        Decoder side boleh memakai transformed lambda untuk ablation.

        Opsi A:
            lambda_dec = 1 - lambda_oa
        """
        lam = float(max(0.0, min(1.0, _safe_float(lambda_oa, 0.5))))

        if bool(getattr(self.cfg, "invert_lambda_for_decoding")):
            return 1.0 - lam

        return lam
    
    def _ttm_time(self, loc_a, loc_b) -> float:
        ttm = getattr(self.env, "transport_time_matrix", None)
        if ttm is None:
            ttm = getattr(self.env, "TTM", None)
        if ttm is None:
            return 0.0

        try:
            a = int(loc_a)
            b = int(loc_b)
            n = int(ttm.shape[0])

            ia = a - 1 if 1 <= a <= n else a
            ib = b - 1 if 1 <= b <= n else b

            ia = min(max(ia, 0), n - 1)
            ib = min(max(ib, 0), n - 1)

            return float(ttm[ia, ib])
        except Exception:
            return 0.0

    def _task_seat_value(self, task: Dict[str, Any]) -> float:
        """
        TS adjustment term = standardized EATP for the current task/job.
        Smaller is better.
        """
        jobinfo = task.get("job", {}) if isinstance(task.get("job", {}), dict) else {}
        eat = jobinfo.get("EATP", task.get("EATP", None))
        if eat is not None:
            return _safe_float(eat, 0.0)

        job_key = self._get_job_key(task)
        if hasattr(self.env, "estimate_task_eatp"):
            return float(self.env.estimate_task_eatp(job_key))

        return 0.0

    def _resolve_machine_obj(self, machine_id):
        machines = getattr(self.env, "machines", None)
        if machines is None:
            return None

        candidates = []
        candidates.append(machine_id)
        try:
            candidates.append(_norm_id(machine_id, "M"))
        except Exception:
            pass
        try:
            candidates.append(int(str(machine_id).replace("M", "")))
        except Exception:
            pass
        try:
            candidates.append(str(machine_id))
        except Exception:
            pass

        if isinstance(machines, dict):
            for mid in candidates:
                if mid in machines:
                    return machines[mid]
        elif isinstance(machines, (list, tuple)):
            for mid in candidates:
                try:
                    idx = int(str(mid).replace("M", ""))
                    if 0 <= idx < len(machines):
                        return machines[idx]
                except Exception:
                    continue
        return None

    def _machine_run_power(self, machine_id) -> float:
        cfg = getattr(self.env, "config", {}) or {}
        e_cfg = cfg.get("energy", {}) or {}
        m_cfg = e_cfg.get("machines", {}) or {}

        p_run_by_type = m_cfg.get("P_run_by_type_kw", None)
        if isinstance(p_run_by_type, (list, tuple)) and len(p_run_by_type) > 0:
            mobj = self._resolve_machine_obj(machine_id)
            if isinstance(mobj, dict):
                type_id = mobj.get("type_id", None)
                if type_id is not None:
                    try:
                        idx = int(type_id)
                        if 0 <= idx < len(p_run_by_type):
                            return float(p_run_by_type[idx])
                    except Exception:
                        pass
            vals = [float(v) for v in p_run_by_type]
            return float(np.mean(vals)) if vals else 1.0

        return float(m_cfg.get("P_run_kw", 1.0))

    def _agv_move_power(self) -> float:
        cfg = getattr(self.env, "config", {}) or {}
        e_cfg = cfg.get("energy", {}) or {}
        a_cfg = e_cfg.get("agvs", {}) or {}
        return float(a_cfg.get("P_move_kw", 1.0))

    def _expected_agv_energy(self, task: Dict[str, Any], machine_id) -> float:
        """
        Expected AGV energy for a given task-machine pair.
        Dipakai untuk TS dan MS.
        Rata-rata atas semua candidate AGV yang tersedia pada task pool.

        pickup location diprioritaskan dari:
        1) task["pickup_location"]
        2) task["job"]["location"]
        3) env.jobs[job_id]["location"]
        4) RAW area default
        """
        cand_a = task.get("candidate_agvs", []) or []
        if not cand_a:
            return 0.0

        RAW_LOC = int(getattr(self.env, "raw_area_loc", 20))
        FIN_LOC = int(getattr(self.env, "finished_area_loc", 21))
        AGV_LOC_DEFAULT = int(getattr(self.env, "agv_area_loc", 22))
        p_move = self._agv_move_power()

        # --------------------------------------------------
        # resolve pickup location secara lebih robust
        # --------------------------------------------------
        pickup_loc = task.get("pickup_location", None)

        if pickup_loc is None:
            jobinfo = task.get("job", {}) if isinstance(task.get("job", {}), dict) else {}
            pickup_loc = jobinfo.get("location", None)

        if pickup_loc is None:
            try:
                job_key = self._get_job_key(task)
                if job_key in self.env.jobs and isinstance(self.env.jobs[job_key], dict):
                    pickup_loc = self.env.jobs[job_key].get("location", None)
            except Exception:
                pass

        if pickup_loc is None:
            pickup_loc = RAW_LOC

        pickup_loc = int(pickup_loc)

        # --------------------------------------------------
        # resolve destination
        # --------------------------------------------------
        if machine_id is None:
            dest_loc = FIN_LOC
        else:
            mobj = self._resolve_machine_obj(machine_id)
            if isinstance(mobj, dict):
                dest_loc = int(mobj.get("location", pickup_loc))
            else:
                dest_loc = pickup_loc

        vals = []
        for aid in cand_a:
            agv = self.env.agvs.get(aid, None)
            if not isinstance(agv, dict):
                continue

            agv_loc = int(agv.get("location", AGV_LOC_DEFAULT))

            # expected AGV transport duration:
            # current AGV location -> pickup location -> destination
            scpt = self._ttm_time(agv_loc, pickup_loc) + self._ttm_time(pickup_loc, dest_loc)
            vals.append(float(p_move) * float(scpt))

        return float(np.mean(vals)) if vals else 0.0
    
    # ============================================================
    # Final-pass RT attribute accessors from env
    # ============================================================

    def _rt_machine_util(self, machine_id) -> float:
        if hasattr(self.env, "get_machine_utilization_instant"):
            return float(self.env.get_machine_utilization_instant(machine_id))

        mobj = self._resolve_machine_obj(machine_id)
        if not isinstance(mobj, dict):
            return 0.0
        is_faulty = bool(mobj.get("faulty", mobj.get("is_faulty", False)))
        busy = bool(mobj.get("busy", False)) and (not is_faulty)
        return 1.0 if busy else 0.0

    def _rt_machine_ctm(self, machine_id) -> float:
        if hasattr(self.env, "get_machine_ctm"):
            return float(self.env.get_machine_ctm(machine_id))

        mobj = self._resolve_machine_obj(machine_id)
        if not isinstance(mobj, dict):
            return 0.0
        t_now = self._t_now()
        ct = _safe_float(mobj.get("completion_time", t_now), t_now)
        busy = bool(mobj.get("busy", False))
        return max(0.0, ct - t_now) if busy else 0.0

    def _rt_machine_dpt(self, task: Dict[str, Any], machine_id) -> float:
        job_key = self._get_job_key(task)
        cur_op = self._get_cur_op(task, job_key=job_key)
        pickup_loc = int(task.get("pickup_location", 0))

        if hasattr(self.env, "get_machine_dpt"):
            return float(self.env.get_machine_dpt(job_key, cur_op, machine_id, pickup_loc))

        job = self.env.jobs[job_key]
        pt = self._op_proc_time(job, cur_op, machine_id)
        mobj = self._resolve_machine_obj(machine_id)
        if not isinstance(mobj, dict):
            return 0.0
        m_loc = int(mobj.get("location", pickup_loc))
        return float(self._ttm_time(pickup_loc, m_loc) + pt)

    def _rt_agv_cta(self, agv_id) -> float:
        if hasattr(self.env, "get_agv_cta"):
            return float(self.env.get_agv_cta(agv_id))

        agv = self.env.agvs.get(agv_id, None)
        if not isinstance(agv, dict):
            return 0.0
        t_now = self._t_now()
        ct = _safe_float(agv.get("completion_time", t_now), t_now)
        busy = bool(agv.get("busy", False))
        return max(0.0, ct - t_now) if busy else 0.0

    def _rt_agv_put(self, agv_id, pickup_loc: int) -> float:
        if hasattr(self.env, "get_agv_put"):
            return float(self.env.get_agv_put(agv_id, pickup_loc))

        agv = self.env.agvs.get(agv_id, None)
        if not isinstance(agv, dict):
            return 0.0
        agv_loc = int(agv.get("location", pickup_loc))
        return float(self._ttm_time(agv_loc, pickup_loc))

    def _rt_agv_scpt(self, agv_id, pickup_loc: int) -> float:
        if hasattr(self.env, "get_agv_scpt"):
            return float(self.env.get_agv_scpt(agv_id, pickup_loc))
        return float(self._rt_agv_cta(agv_id) + self._rt_agv_put(agv_id, pickup_loc))

    # ---------------- TS weighted decoding ----------------

    def _task_rule_vector(self, task: Dict[str, Any]) -> np.ndarray:
        """
        Return desirability vector (higher = better) for TS rules:
        [BEWT, LWKR, CR, EDD, S/RT]
        """
        job_key = self._get_job_key(task)
        cur_op = self._get_cur_op(task, job_key=job_key)
        job = self.env.jobs[job_key]

        cand_m = task.get("candidate_machines", []) or []
        t_now = self._t_now()

        due = _safe_float(job.get("due_date", t_now + 1e12), t_now + 1e12)
        jobinfo = task.get("job", {}) if isinstance(task.get("job", {}), dict) else {}

        # standardized remaining time
        rem_work = _safe_float(jobinfo.get("remaining_time", None), None)
        if rem_work is None and hasattr(self.env, "estimate_job_remaining_time"):
            rem_work = float(self.env.estimate_job_remaining_time(job_key))
        if rem_work is None:
            rem_work = self._remaining_work(job, cur_op, cand_m_for_cur=cand_m)

        rem_work = max(0.0, float(rem_work))

        # standardized EWTP
        ewt = _safe_float(jobinfo.get("EWTP", task.get("EWTP", None)), None)
        if ewt is None and hasattr(self.env, "estimate_job_ewtp"):
            ewt = float(self.env.estimate_job_ewtp(job_key))
        if ewt is None:
            weight = _safe_float(job.get("weight", 1.0), 1.0)
            ewt = max(0.0, t_now + rem_work - due) * weight

        # CR = (due - now) / remaining_work ; smaller is more urgent
        cr = (due - t_now) / max(rem_work, 1e-9)

        # S/RT = slack / remaining_time ; smaller is more urgent
        slack = (due - t_now) - rem_work
        s_over_rt = slack / max(rem_work, 1e-9)

        # higher is better (so inverse for "smallest ..." rules)
        return np.asarray([
            float(ewt),        # BEWT: biggest EWT first
            -float(rem_work),  # LWKR: least work remaining first
            -float(cr),        # CR: smallest critical ratio first
            -float(due),       # EDD: earliest due date first
            -float(s_over_rt)  # S/RT: smallest slack/RT first
        ], dtype=np.float32)

    def _task_energy_value(self, task: Dict[str, Any]) -> float:
        """
        TS energy surrogate:
        expected machine energy + expected AGV energy.

        TS memilih task, jadi energinya harus berbasis expected value
        atas kandidat mesin (dan AGV yang tersedia), bukan exact satu kandidat.
        """
        job_key = self._get_job_key(task)
        cur_op = self._get_cur_op(task, job_key=job_key)
        job = self.env.jobs[job_key]

        cand_m = task.get("candidate_machines", []) or []
        if not cand_m:
            return 0.0

        machine_vals = []
        agv_vals = []

        for mid in cand_m:
            pt = self._op_proc_time(job, cur_op, mid)
            if not np.isfinite(pt):
                continue

            # machine expected energy: average over candidate machines
            p_run = self._machine_run_power(mid)
            e_machine = float(p_run) * float(pt)
            machine_vals.append(e_machine)

            # AGV expected energy conditioned on this machine
            e_agv = self._expected_agv_energy(task, machine_id=mid)
            agv_vals.append(float(e_agv))

        if not machine_vals:
            return 0.0

        e_machine_exp = float(np.mean(machine_vals))
        e_agv_exp = float(np.mean(agv_vals)) if agv_vals else 0.0

        return float(e_machine_exp + e_agv_exp)
    
    def _is_machine_faulty(self, machine_id) -> bool:
        m = self._resolve_machine_obj(machine_id)
        if not isinstance(m, dict):
            return True
        return bool(m.get("faulty", m.get("is_faulty", False)))


    def _healthy_machine_candidates_of_task(self, task: Dict[str, Any]) -> List[Any]:
        if bool(task.get("is_logistics_only", False)):
            return []

        cand_all = (
            task.get("candidate_machines_all", None)
            or task.get("candidate_machines", None)
            or []
        )

        healthy = []
        seen = set()

        for mid in cand_all:
            if mid is None:
                continue

            if self._is_machine_faulty(mid):
                continue

            key = str(mid)
            if key in seen:
                continue

            healthy.append(mid)
            seen.add(key)

        return healthy


    def _is_task_executable_after_decoding_filter(self, task: Dict[str, Any]) -> bool:
        """
        Paper-style 'remove unavailable tasks' is applied after ranking.

        A task is executable if:
        - logistics-only: has at least one AGV candidate
        - processing task: has at least one healthy machine candidate
        """
        if task is None:
            return False

        if task.get("job_id", None) is None:
            return False

        if bool(task.get("is_logistics_only", False)):
            return len(task.get("candidate_agvs", []) or []) > 0

        return len(self._healthy_machine_candidates_of_task(task)) > 0

    def _filter_executable_tasks(self, task_pool: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Structural filter only.

        IMPORTANT:
        We do NOT remove unavailable tasks here.
        Paper-style action decoding should:
        1) rank all structurally valid released tasks
        2) skip unavailable tasks only after ranking
        3) choose the next valid ranked task
        """
        out = []

        for task in task_pool or []:
            if task is None:
                continue
            if task.get("job_id", None) is None:
                continue

            if bool(task.get("is_logistics_only", False)):
                if len(task.get("candidate_agvs", []) or []) == 0:
                    continue
                out.append(task)
                continue

            cand_all = (
                task.get("candidate_machines_all", None)
                or task.get("candidate_machines", None)
                or []
            )

            # malformed task only: no machine candidate at all
            if len(cand_all) == 0:
                continue

            out.append(task)

        return out

    def _choose_task_weighted(self, task_pool: List[Dict[str, Any]], a_ts: List[float], lambda_t: float):
        executable_pool = self._filter_executable_tasks(task_pool)

        if not executable_pool:
            return None

        pool = executable_pool
        if self.cfg.max_tasks is not None and len(pool) > self.cfg.max_tasks:
            pool = pool[: self.cfg.max_tasks]

        w = self._sigmoid_weights(a_ts, 5)

        # PDR matrix TS
        rule_mat = np.vstack([self._task_rule_vector(task) for task in pool])   # [N,5]
        rule_norm = np.zeros_like(rule_mat, dtype=np.float32)
        for j in range(rule_mat.shape[1]):
            rule_norm[:, j] = self._minmax_1d(rule_mat[:, j])

        # weighted PDR combination
        pv_base = rule_norm @ w
        pv_base = self._minmax_1d(pv_base)

        # adjustment term TS: SEAT / EAT proxy (smaller is better)
        seat_vals = np.asarray([self._task_seat_value(task) for task in pool], dtype=np.float32)
        pv_seat = 1.0 - self._minmax_1d(seat_vals)

        pv_time = self._minmax_1d(pv_base + self.w_adj_ts * pv_seat)

        # energy surrogate TS
        e_vals = np.asarray([self._task_energy_value(task) for task in pool], dtype=np.float32)
        pv_energy = 1.0 - self._minmax_1d(e_vals)

        pv_final = float(lambda_t) * pv_time + (1.0 - float(lambda_t)) * pv_energy

        # --------------------------------------------------
        # Paper-style remove unavailable tasks:
        # Rank all structurally valid tasks first, then skip
        # unavailable tasks in descending priority order.
        # --------------------------------------------------
        ranked_idx = np.argsort(-pv_final)

        for idx in ranked_idx:
            cand_task = pool[int(idx)]
            if self._is_task_executable_after_decoding_filter(cand_task):
                return cand_task

        # If all ranked tasks are unavailable, there is no executable action.
        # In a correct event-driven loop, this should trigger time advance / no-decision.
        return None
    # ---------------- MS weighted decoding ----------------

    def _machine_rule_vector(self, task: Dict[str, Any], machine_id) -> np.ndarray:
        """
        MS rules:
        [SURM, SDPT, SCTM]
        - SURM: smallest utilization
        - SDPT: smallest delivery + processing time
        - SCTM: smallest machine completion time
        """
        job_key = self._get_job_key(task)
        cur_op = self._get_cur_op(task, job_key=job_key)
        job = self.env.jobs[job_key]

        t_now = self._t_now()
        machine = self._resolve_machine_obj(machine_id)
        if not isinstance(machine, dict):
            return np.asarray([-1e9, -1e9, -1e9], dtype=np.float32)

        pt = self._op_proc_time(job, cur_op, machine_id)

        pickup_loc = int(task.get("pickup_location", machine.get("location", 0)))
        machine_loc = int(machine.get("location", pickup_loc))
        dpt = self._ttm_time(pickup_loc, machine_loc) + float(pt)

        try:
            util = float(self.env.get_machine_utilization_instant(machine_id))
        except Exception:
            util = _safe_float(machine.get("utilization", 0.0), 0.0)

        try:
            ctm = float(self.env.get_machine_ctm(machine_id))
        except Exception:
            ctm_raw = _safe_float(
                machine.get("completion_time", machine.get("available_time", t_now)),
                t_now,
            )
            ctm = max(0.0, ctm_raw - t_now)

        return np.asarray([
            -float(util),   # SURM
            -float(dpt),    # SDPT
            -float(ctm),    # SCTM
        ], dtype=np.float32)

    def _machine_energy_value(self, task: Dict[str, Any], machine_id) -> float:
        """
        MS energy surrogate:
        exact machine energy + expected AGV energy.
        """
        job_key = self._get_job_key(task)
        cur_op = self._get_cur_op(task, job_key=job_key)
        job = self.env.jobs[job_key]

        pt = self._op_proc_time(job, cur_op, machine_id)
        if not np.isfinite(pt):
            return 0.0

        # machine exact energy
        p_run = self._machine_run_power(machine_id)
        e_machine_exact = float(p_run) * float(pt)

        # AGV expected energy (karena AGV belum dipilih di stage MS)
        e_agv_expected = self._expected_agv_energy(task, machine_id=machine_id)

        return float(e_machine_exact + e_agv_expected)

    def _choose_machine_weighted(self, task: Dict[str, Any], a_ms: List[float], lambda_t: float):
        cand_all = (
            task.get("candidate_machines_all", None)
            or task.get("candidate_machines", None)
            or []
        )

        if not cand_all:
            raise RuntimeError("candidate_machines kosong saat decoding MS.")

        pool = list(cand_all)
        if self.cfg.max_machines is not None and len(pool) > self.cfg.max_machines:
            pool = pool[: self.cfg.max_machines]

        w = self._sigmoid_weights(a_ms, 3)

        # Rank ALL machine candidates first, including faulty machines.
        rule_mat = np.vstack([self._machine_rule_vector(task, mid) for mid in pool])  # [N,3]
        rule_norm = np.zeros_like(rule_mat, dtype=np.float32)
        for j in range(rule_mat.shape[1]):
            rule_norm[:, j] = self._minmax_1d(rule_mat[:, j])

        # weighted combination
        pv_base = rule_norm @ w
        pv_base = self._minmax_1d(pv_base)

        # adjustment term MS: SCTM
        pv_sctm = rule_norm[:, 2]
        pv_time = self._minmax_1d(pv_base + self.w_adj_ms * pv_sctm)

        # machine energy
        e_vals = np.asarray([self._machine_energy_value(task, mid) for mid in pool], dtype=np.float32)
        pv_energy = 1.0 - self._minmax_1d(e_vals)

        pv_final = float(lambda_t) * pv_time + (1.0 - float(lambda_t)) * pv_energy

        # --------------------------------------------------
        # Paper-style remove failed machines:
        # Rank all machines first, then skip faulty machines
        # in descending priority order.
        # --------------------------------------------------
        ranked_idx = np.argsort(-pv_final)

        for idx in ranked_idx:
            mid = pool[int(idx)]
            if self._is_machine_faulty(mid):
                continue
            return mid

        raise RuntimeError(
            f"No healthy machine after MS decoding filter. "
            f"job_id={task.get('job_id')} op_id={task.get('op_id')} "
            f"candidate_machines={cand_all}"
        )

    # ---------------- AS weighted decoding ----------------

    def _agv_metrics(self, task: Dict[str, Any], machine_id, agv_id):
        """
        Return:
          PUT   = pickup time (agv current loc -> pickup loc)
          CTA   = current AGV completion time remaining
          SCPT  = pickup + loaded transport time for selected task

        IMPORTANT:
        - CTA is taken from reserved completion_time / available_time
        - pickup location resolved robustly from task/job/env
        """
        t_now = self._t_now()

        RAW_LOC = int(getattr(self.env, "raw_area_loc", 20))
        FIN_LOC = int(getattr(self.env, "finished_area_loc", 21))
        AGV_LOC_DEFAULT = int(getattr(self.env, "agv_area_loc", 22))

        agv = self.env.agvs[agv_id]

        # --------------------------------------------------
        # resolve pickup location robustly
        # --------------------------------------------------
        pickup_loc = task.get("pickup_location", None)

        if pickup_loc is None:
            jobinfo = task.get("job", {}) if isinstance(task.get("job", {}), dict) else {}
            pickup_loc = jobinfo.get("location", None)

        if pickup_loc is None:
            try:
                job_key = self._get_job_key(task)
                if job_key in self.env.jobs and isinstance(self.env.jobs[job_key], dict):
                    pickup_loc = self.env.jobs[job_key].get("location", None)
            except Exception:
                pass

        if pickup_loc is None:
            pickup_loc = RAW_LOC

        pickup_loc = int(pickup_loc)

        # --------------------------------------------------
        # AGV real-time attributes
        # --------------------------------------------------
        agv_loc = int(agv.get("location", AGV_LOC_DEFAULT))

        try:
            cta = float(self.env.get_agv_cta(agv_id))
        except Exception:
            ct_raw = _safe_float(
                agv.get("completion_time", agv.get("available_time", t_now)),
                t_now,
            )
            cta = max(0.0, ct_raw - t_now)

        # --------------------------------------------------
        # destination
        # --------------------------------------------------
        if machine_id is None:
            dest_loc = FIN_LOC
        else:
            mobj = self._resolve_machine_obj(machine_id)
            if isinstance(mobj, dict):
                dest_loc = int(mobj.get("location", pickup_loc))
            else:
                dest_loc = pickup_loc

        try:
            put = float(self.env.get_agv_put(agv_id, pickup_loc))
        except Exception:
            put = self._ttm_time(agv_loc, pickup_loc)

        loaded_travel = self._ttm_time(pickup_loc, dest_loc)

        try:
            scpt = float(self.env.get_agv_scpt(agv_id, pickup_loc))
        except Exception:
            scpt = cta + put + loaded_travel

        return float(put), float(cta), float(scpt)

    def _agv_rule_vector(self, task: Dict[str, Any], machine_id, agv_id) -> np.ndarray:
        put, cta, scpt = self._agv_metrics(task, machine_id, agv_id)
        return np.asarray([
            -put,   # SPUT: smallest pickup time
            -cta,   # SCTA: smallest completion transport time
            -scpt,  # SCPT: smallest pickup+transport time
        ], dtype=np.float32)

    def _agv_energy_value(self, task: Dict[str, Any], machine_id, agv_id) -> float:
        """
        AS energy surrogate:
        exact AGV energy for the selected AGV candidate.
        """
        _, _, scpt = self._agv_metrics(task, machine_id, agv_id)
        p_move = self._agv_move_power()
        return float(p_move) * float(scpt)

    def _choose_agv_weighted(self, task: Dict[str, Any], machine_id, a_as: List[float], lambda_t: float):
        cand_a = task.get("candidate_agvs", []) or []
        if not cand_a:
            return None

        pool = cand_a
        if self.cfg.max_agvs is not None and len(pool) > self.cfg.max_agvs:
            pool = pool[: self.cfg.max_agvs]

        w = self._sigmoid_weights(a_as, 3)

        rule_mat = np.vstack([self._agv_rule_vector(task, machine_id, aid) for aid in pool])  # [N,3]
        rule_norm = np.zeros_like(rule_mat, dtype=np.float32)
        for j in range(rule_mat.shape[1]):
            rule_norm[:, j] = self._minmax_1d(rule_mat[:, j])

        # weighted combination
        pv_base = rule_norm @ w
        pv_base = self._minmax_1d(pv_base)

        # adjustment term AS: SCTA (kolom ke-2)
        pv_scta = rule_norm[:, 1]
        pv_time = self._minmax_1d(pv_base + self.w_adj_as * pv_scta)

        # exact AGV energy
        e_vals = np.asarray([self._agv_energy_value(task, machine_id, aid) for aid in pool], dtype=np.float32)
        pv_energy = 1.0 - self._minmax_1d(e_vals)

        pv_final = float(lambda_t) * pv_time + (1.0 - float(lambda_t)) * pv_energy
        idx = _argmax(pv_final.tolist())
        return pool[idx]
    
    def decode(
        self,
        env: Any,
        lambda_t: float,
        a_ts: List[float],
        a_ms: List[float],
        a_as: List[float],
        task_pool: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Paper-style weighted decoding:
        - TS/MS/AS actions are continuous weight vectors
        - positivity mapping via sigmoid
        - candidate priority = lambda * time_score + (1-lambda) * energy_score
        """
        self.env = env
        lambda_t = float(max(0.0, min(1.0, _safe_float(lambda_t, 0.5))))
        lambda_dec = self._decoder_lambda(lambda_t)

        chosen_task = self._choose_task_weighted(task_pool, a_ts=a_ts, lambda_t=lambda_dec)

        if chosen_task is None:
            return {"type": "WAIT"}

        if bool(chosen_task.get("is_logistics_only", False)):
            machine_id = None
            agv_id = self._choose_agv_weighted(chosen_task, machine_id=None, a_as=a_as, lambda_t=lambda_dec)
        else:
            machine_id = self._choose_machine_weighted(chosen_task, a_ms=a_ms, lambda_t=lambda_dec)
            agv_id = self._choose_agv_weighted(chosen_task, machine_id=machine_id, a_as=a_as, lambda_t=lambda_dec)

        # kalau AGV kosong / semua busy -> WAIT
        if agv_id is None:
            return {"type": "WAIT"}

        return {
            "job_id": chosen_task["job_id"],
            "op_id": int(chosen_task.get("op_id", chosen_task.get("current_op", 0))),
            "machine_id": machine_id,
            "agv_id": agv_id,
            "is_logistics_only": bool(chosen_task.get("is_logistics_only", False)),
            "lambda": float(lambda_t),
        }
