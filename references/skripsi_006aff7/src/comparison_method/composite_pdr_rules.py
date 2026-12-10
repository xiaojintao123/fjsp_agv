from __future__ import annotations
from typing import Dict, Any, List, Tuple, Optional
import math


# ============================================================
# Basic PDR sets
# ============================================================

TASK_PDRS = ("BEWT", "LWKR", "CR", "EDD", "WSPT", "SRT")
MACHINE_PDRS = ("SURM", "SDPT", "SCTM")
AGV_PDRS = ("SPUT", "SCTA", "SCPT")


# ============================================================
# Composite PDR registry (Supplementary E1)
# ============================================================

COMPOSITE_PDR_METHODS: Dict[int, Dict[str, Any]] = {
    1: {"name": "BEWT+SCTM+SCTA", "ts_rule": "BEWT", "ms_rule": "SCTM", "as_rule": "SCTA"},
    2: {"name": "BEWT+SCTM+SCPT", "ts_rule": "BEWT", "ms_rule": "SCTM", "as_rule": "SCPT"},
    3: {"name": "LWKR+SCTM+SCPT", "ts_rule": "LWKR", "ms_rule": "SCTM", "as_rule": "SCPT"},
    4: {"name": "CR+SCTM+SCTA", "ts_rule": "CR", "ms_rule": "SCTM", "as_rule": "SCTA"},
    5: {"name": "CR+SCTM+SCPT", "ts_rule": "CR", "ms_rule": "SCTM", "as_rule": "SCPT"},
    6: {"name": "EDD+SCTM+SCTA", "ts_rule": "EDD", "ms_rule": "SCTM", "as_rule": "SCTA"},
    7: {"name": "EDD+SCTM+SCPT", "ts_rule": "EDD", "ms_rule": "SCTM", "as_rule": "SCPT"},
    8: {"name": "WSPT+SCTM+SCPT", "ts_rule": "WSPT", "ms_rule": "SCTM", "as_rule": "SCPT"},
    9: {"name": "S/RT+SCTM+SCTA", "ts_rule": "SRT", "ms_rule": "SCTM", "as_rule": "SCTA"},
    10: {"name": "S/RT+SCTM+SCPT", "ts_rule": "SRT", "ms_rule": "SCTM", "as_rule": "SCPT"},
}


# ============================================================
# Registry helpers
# ============================================================

def get_composite_pdr_method(method_id: int) -> Dict[str, Any]:
    method_id = int(method_id)
    if method_id not in COMPOSITE_PDR_METHODS:
        raise KeyError(
            f"Unknown composite PDR method_id={method_id}. "
            f"Available={list(COMPOSITE_PDR_METHODS.keys())}"
        )
    return COMPOSITE_PDR_METHODS[method_id]


def list_composite_pdr_method_ids() -> List[int]:
    return sorted(COMPOSITE_PDR_METHODS.keys())


def list_composite_pdr_method_names() -> List[str]:
    return [COMPOSITE_PDR_METHODS[k]["name"] for k in sorted(COMPOSITE_PDR_METHODS.keys())]


def composite_pdr_method_to_name(method_id: int) -> str:
    return str(get_composite_pdr_method(method_id)["name"])


def composite_pdr_method_to_rules(method_id: int) -> Tuple[str, str, str]:
    m = get_composite_pdr_method(method_id)
    return str(m["ts_rule"]), str(m["ms_rule"]), str(m["as_rule"])


def composite_pdr_method_to_onehot(method_id: int) -> Tuple[List[float], List[float], List[float]]:
    ts_rule, ms_rule, as_rule = composite_pdr_method_to_rules(method_id)

    ts_w = [0.0] * len(TASK_PDRS)
    ms_w = [0.0] * len(MACHINE_PDRS)
    as_w = [0.0] * len(AGV_PDRS)

    ts_w[TASK_PDRS.index(ts_rule)] = 1.0
    ms_w[MACHINE_PDRS.index(ms_rule)] = 1.0
    as_w[AGV_PDRS.index(as_rule)] = 1.0
    return ts_w, ms_w, as_w


# ============================================================
# Shared helpers (sync with decoder / env semantics)
# ============================================================

def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return default


def _safe_now(t: float) -> float:
    return _safe_float(t, 0.0)


def _safe_due(job: Dict[str, Any]) -> float:
    return _safe_float(job.get("due_date", math.inf), math.inf)


def _job_weight(job: Dict[str, Any]) -> float:
    # sync with env standardization
    if "weight" in job:
        return _safe_float(job["weight"], 1.0)
    if "w" in job:
        return _safe_float(job["w"], 1.0)
    if "wi" in job:
        return _safe_float(job["wi"], 1.0)
    return 1.0

def _resolve_job_id(job: Dict[str, Any], task: Optional[Dict[str, Any]] = None) -> Optional[Any]:
    if isinstance(task, dict):
        jid = task.get("job_id", None)
        if jid is not None:
            return jid
    if isinstance(job, dict):
        jid = job.get("id", None)
        if jid is not None:
            return jid
    return None


def _decoder_like_remaining_time(
    t: float,
    job: Dict[str, Any],
    env: Optional[Any] = None,
    task: Optional[Dict[str, Any]] = None,
) -> float:
    """
    Match decoder._task_rule_vector():
    1) task["job"]["remaining_time"]
    2) env.estimate_job_remaining_time(job_id)
    3) error if unavailable
    """
    if isinstance(task, dict):
        jobinfo = task.get("job", {})
        if isinstance(jobinfo, dict):
            v = jobinfo.get("remaining_time", None)
            if v is not None:
                return max(0.0, _safe_float(v, 0.0))

    jid = _resolve_job_id(job, task=task)
    if env is not None and hasattr(env, "estimate_job_remaining_time") and jid is not None:
        return max(0.0, float(env.estimate_job_remaining_time(jid)))

    raise RuntimeError(
        "Decoder-like remaining_time unavailable. "
        "Expected task['job']['remaining_time'] or env.estimate_job_remaining_time(job_id)."
    )


def _decoder_like_ewtp(
    t: float,
    job: Dict[str, Any],
    env: Optional[Any] = None,
    task: Optional[Dict[str, Any]] = None,
) -> float:
    """
    Match decoder._task_rule_vector():
    1) task["job"]["EWTP"]
    2) task["EWTP"]
    3) env.estimate_job_ewtp(job_id)
    4) local fallback formula exactly like decoder
    """
    if isinstance(task, dict):
        jobinfo = task.get("job", {})
        if isinstance(jobinfo, dict):
            v = jobinfo.get("EWTP", None)
            if v is not None:
                return max(0.0, _safe_float(v, 0.0))

        v2 = task.get("EWTP", None)
        if v2 is not None:
            return max(0.0, _safe_float(v2, 0.0))

    jid = _resolve_job_id(job, task=task)
    if env is not None and hasattr(env, "estimate_job_ewtp") and jid is not None:
        return max(0.0, float(env.estimate_job_ewtp(jid)))

    due = _safe_due(job)
    w = _job_weight(job)
    rt = _decoder_like_remaining_time(t, job, env=env, task=task)
    return max(0.0, _safe_now(t) + rt - due) * w


def remaining_processing_time_min(job: Dict[str, Any]) -> float:
    """
    Fallback only:
    processing-only remaining time (tanpa logistics / backlog).
    """
    ops: List[Dict[str, Any]] = job.get("operations", []) or []
    cur = int(job.get("current_op", 0))
    rem = 0.0
    for op in ops[cur:]:
        pt_map = op.get("proc_time", {}) or {}
        if not pt_map:
            continue
        rem += float(min(pt_map.values()))
    return rem

def get_standard_remaining_time(
    t: float,
    job: Dict[str, Any],
    env: Optional[Any] = None,
    task: Optional[Dict[str, Any]] = None,
) -> float:
    return _decoder_like_remaining_time(t, job, env=env, task=task)


def estimated_weighted_tardiness(
    t: float,
    job: Dict[str, Any],
    env: Optional[Any] = None,
    task: Optional[Dict[str, Any]] = None,
) -> float:
    return _decoder_like_ewtp(t, job, env=env, task=task)


def remaining_completion_time(entity: Dict[str, Any], t: float) -> float:
    """
    Sync with decoder:
      max(0, completion_time - t)
    """
    ct_raw = _safe_float(entity.get("completion_time", entity.get("available_time", t)), t)
    return max(0.0, ct_raw - _safe_now(t))

def _env_machine_util(machine: Dict[str, Any], env: Optional[Any] = None) -> float:
    if env is not None and hasattr(env, "get_machine_utilization_instant"):
        mid = machine.get("id", None)
        if mid is not None:
            return float(env.get_machine_utilization_instant(mid))
    util = _safe_float(machine.get("utilization", 0.0), 0.0)
    return float(util)

def _env_machine_ctm(machine: Dict[str, Any], t: float = 0.0, env: Optional[Any] = None) -> float:
    if env is not None and hasattr(env, "get_machine_ctm"):
        mid = machine.get("id", None)
        if mid is not None:
            return float(env.get_machine_ctm(mid))
    return float(remaining_completion_time(machine, t))

def _env_agv_cta(agv: Dict[str, Any], t: float = 0.0, env: Optional[Any] = None) -> float:
    if env is not None and hasattr(env, "get_agv_cta"):
        aid = agv.get("id", None)
        if aid is not None:
            return float(env.get_agv_cta(aid))
    return float(remaining_completion_time(agv, t))

def _env_agv_put(agv: Dict[str, Any], put_yg: float, pickup_loc: Optional[int] = None, env: Optional[Any] = None) -> float:
    if env is not None and hasattr(env, "get_agv_put") and pickup_loc is not None:
        aid = agv.get("id", None)
        if aid is not None:
            return float(env.get_agv_put(aid, int(pickup_loc)))
    return float(put_yg)


# ============================================================
# Task PDRs (sync with decoder/env semantics)
# ============================================================

def pdr_task_BEWT(
    t: float,
    job: Dict[str, Any],
    env: Optional[Any] = None,
    task: Optional[Dict[str, Any]] = None,
) -> float:
    # decoder: float(ewt) where ewt = standardized EWTP
    return float(_decoder_like_ewtp(t, job, env=env, task=task))


def pdr_task_LWKR(
    t: float,
    job: Dict[str, Any],
    env: Optional[Any] = None,
    task: Optional[Dict[str, Any]] = None,
) -> float:
    rem_work = _decoder_like_remaining_time(t, job, env=env, task=task)
    return -float(rem_work)


def pdr_task_CR(
    t: float,
    job: Dict[str, Any],
    env: Optional[Any] = None,
    task: Optional[Dict[str, Any]] = None,
) -> float:
    due = _safe_due(job)
    rem_work = max(1e-9, _decoder_like_remaining_time(t, job, env=env, task=task))
    cr = (due - _safe_now(t)) / rem_work
    return -float(cr)


def pdr_task_EDD(
    t: float,
    job: Dict[str, Any],
    env: Optional[Any] = None,
    task: Optional[Dict[str, Any]] = None,
) -> float:
    due = _safe_due(job)
    return -float(due)


def pdr_task_S_over_RT(
    t: float,
    job: Dict[str, Any],
    env: Optional[Any] = None,
    task: Optional[Dict[str, Any]] = None,
) -> float:
    due = _safe_due(job)
    rem_work = max(1e-9, _decoder_like_remaining_time(t, job, env=env, task=task))
    slack = (due - _safe_now(t)) - rem_work
    s_over_rt = slack / rem_work
    return -float(s_over_rt)


def _task_op_index(job: Dict[str, Any], task: Optional[Dict[str, Any]] = None) -> int:
    if isinstance(task, dict):
        try:
            return int(task.get("op_id", task.get("current_op", job.get("current_op", 0))))
        except Exception:
            pass

    try:
        return int(job.get("current_op", 0))
    except Exception:
        return 0

def pdr_task_WSPT(
    t: float,
    job: Dict[str, Any],
    env: Optional[Any] = None,
    task: Optional[Dict[str, Any]] = None,
) -> float:
    """
    Additional comparison rule for E1 method 8.
    Use task['op_id'] when available, not only job['current_op'].
    This is important after improved task release because task_pool may
    contain future released ops.
    """
    w = _job_weight(job)
    ops = job.get("operations", []) or []
    op_idx = _task_op_index(job, task=task)

    if op_idx < 0 or op_idx >= len(ops):
        return 0.0

    pt_map = ops[op_idx].get("proc_time", {}) or {}
    if not pt_map:
        return 0.0

    min_pt = max(1e-9, float(min(pt_map.values())))
    return float(w / min_pt)

def compute_task_pdr_vector(
    t: float,
    job: Dict[str, Any],
    env: Optional[Any] = None,
    task: Optional[Dict[str, Any]] = None,
) -> Dict[str, float]:
    return {
        "BEWT": pdr_task_BEWT(t, job, env=env, task=task),
        "LWKR": pdr_task_LWKR(t, job, env=env, task=task),
        "CR": pdr_task_CR(t, job, env=env, task=task),
        "EDD": pdr_task_EDD(t, job, env=env, task=task),
        "WSPT": pdr_task_WSPT(t, job, env=env, task=task),
        "SRT": pdr_task_S_over_RT(t, job, env=env, task=task),
    }


# ============================================================
# Machine PDRs (sync with decoder semantics)
# ============================================================

def pdr_machine_SURM(machine: Dict[str, Any], t: float = 0.0, env: Optional[Any] = None) -> float:
    util = _env_machine_util(machine, env=env)
    return -float(util)


def pdr_machine_SCTM(machine: Dict[str, Any], t: float = 0.0, env: Optional[Any] = None) -> float:
    ctm = _env_machine_ctm(machine, t=t, env=env)
    return -float(ctm)


def pdr_machine_SDPT(dpt_gxk: float, t: float = 0.0) -> float:
    return -float(dpt_gxk)


def compute_machine_pdr_vector(
    machine: Dict[str, Any],
    dpt_gxk: float,
    t: float = 0.0,
    env: Optional[Any] = None,
) -> Dict[str, float]:
    return {
        "SURM": pdr_machine_SURM(machine, t=t, env=env),
        "SDPT": pdr_machine_SDPT(dpt_gxk, t=t),
        "SCTM": pdr_machine_SCTM(machine, t=t, env=env),
    }


# ============================================================
# AGV PDRs (sync with decoder semantics)
# ============================================================

def pdr_agv_SPUT(agv: Dict[str, Any], put_yg: float, pickup_loc: Optional[int] = None, env: Optional[Any] = None, t: float = 0.0) -> float:
    put = _env_agv_put(agv, put_yg, pickup_loc=pickup_loc, env=env)
    return -float(put)

def pdr_agv_SCTA(agv: Dict[str, Any], t: float = 0.0, env: Optional[Any] = None) -> float:
    cta = _env_agv_cta(agv, t=t, env=env)
    return -float(cta)

def pdr_agv_SCPT(agv: Dict[str, Any], put_yg: float, pickup_loc: Optional[int] = None, env: Optional[Any] = None, t: float = 0.0) -> float:
    put = _env_agv_put(agv, put_yg, pickup_loc=pickup_loc, env=env)
    cta = _env_agv_cta(agv, t=t, env=env)
    return -float(cta + put)


def compute_agv_pdr_vector(
    agv: Dict[str, Any],
    put_yg: float,
    t: float = 0.0,
    scpt_yg: Optional[float] = None,
    pickup_loc: Optional[int] = None,
    env: Optional[Any] = None,
) -> Dict[str, float]:
    return {
        "SPUT": pdr_agv_SPUT(
            agv,
            put_yg,
            t=t,
            pickup_loc=pickup_loc,
            env=env,
        ),
        "SCTA": pdr_agv_SCTA(
            agv,
            t=t,
            env=env,
        ),
        "SCPT": pdr_agv_SCPT(
            agv,
            put_yg,
            t=t,
            pickup_loc=pickup_loc,
            env=env,
        ),
    }


# ============================================================
# Utility
# ============================================================

def weighted_sum_score(pdr_vec: Dict[str, float], weights: Dict[str, float]) -> float:
    s = 0.0
    for k, v in pdr_vec.items():
        s += float(weights.get(k, 0.0)) * float(v)
    return s
