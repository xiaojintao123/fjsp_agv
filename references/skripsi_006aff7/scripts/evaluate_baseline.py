# scripts/evaluate_baseline.py
from __future__ import annotations

import os
import sys
import json
import time
import argparse
from typing import Any, Dict, Optional, List, Tuple
from pathlib import Path

import numpy as np
import torch
from copy import deepcopy

# ------------------------------------------------------------
# Path wiring: supaya "import src...." bekerja saat run .py
# ------------------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# ------------------------------------------------------------
# Imports dari project kamu
# ------------------------------------------------------------
from src.environment.instance_generator import generate_instance
from src.environment.dfjsp_env import DFJSPEnv
from src.environment.decoder import ActionDecoder

from src.agents.objective_agent import ObjectiveAgent, ObjectiveAgentConfig
from src.agents.task_agent import TaskAgent, TaskAgentConfig
from src.agents.machine_agent import MachineAgent, MachineAgentConfig
from src.agents.agv_agent import AGVAgent, AGVAgentConfig
from src.utils.normalization import ObsNormalizer
from src.comparison_method.composite_pdr_rules import (
    TASK_PDRS,
    MACHINE_PDRS,
    AGV_PDRS,
    list_composite_pdr_method_ids,
    composite_pdr_method_to_name,
    composite_pdr_method_to_rules,
    compute_task_pdr_vector,
    compute_machine_pdr_vector,
    compute_agv_pdr_vector,
    weighted_sum_score,
)

from src.comparison_method.gp_derived_rules import (
    list_gp_derived_method_ids,
    gp_derived_method_to_name,
    gp_derived_method_to_metadata,
    compute_gp_derived_task_score,
)

# =========================
# Utilities
# =========================
def load_yaml(path: str) -> dict:
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def _append_jsonl(path: str, rec: dict):
    if not path:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    rec = dict(rec)
    rec["timestamp"] = time.time()
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

def get_action_dim_from_agent(agent: Any, fallback: int) -> int:
    """
    Ambil action_dim dari agent (kalau ada), fallback kalau tidak ada.
    Support beberapa gaya implementasi:
    - agent.cfg.action_dim
    - agent.action_dim
    """
    if hasattr(agent, "cfg") and getattr(agent.cfg, "action_dim", None) is not None:
        return int(agent.cfg.action_dim)
    if getattr(agent, "action_dim", None) is not None:
        return int(agent.action_dim)
    return int(fallback)

def _parse_seed_list(seeds_arg: str, base_seed: int, episodes: int) -> List[int]:
    """
    Kalau --seeds diisi: pakai itu persis.
    Kalau kosong: pakai base_seed + i (repeatable).
    """
    if seeds_arg and str(seeds_arg).strip():
        parts = [p.strip() for p in str(seeds_arg).split(",") if p.strip()]
        return [int(p) for p in parts]
    return [int(base_seed) + int(i) for i in range(int(episodes))]

def _ckpt_sort_key(path: str):
    """
    Natural-ish sort for checkpoint names like iter_00001.pt, iter_00150.pt.
    """
    import re

    p = Path(path)
    nums = re.findall(r"\d+", p.stem)
    if nums:
        return (str(p.parent), int(nums[-1]), p.name)
    return (str(p.parent), 10**18, p.name)


def _ckpt_tag(path: str) -> str:
    if not path:
        return "random_agents"
    p = Path(path)
    if p.is_dir():
        return p.name
    return p.stem


def _resolve_ckpt_file_from_folder(folder: str) -> str:
    """
    Resolve one checkpoint file from a folder.
    Used when --ckpt points to a folder.
    """
    d = Path(folder)
    if not d.exists() or not d.is_dir():
        return folder

    preferred = [
        d / "ckpt_latest.pt",
        d / "latest.pt",
        d / "checkpoint_latest.pt",
        d / "best.pt",
    ]
    for p in preferred:
        if p.exists() and p.is_file():
            return str(p)

    candidates = []
    for pat in ("iter_*.pt", "ckpt_*.pt", "*.pt", "*.pth"):
        candidates.extend([str(x) for x in d.glob(pat) if x.is_file()])

    candidates = sorted(set(candidates), key=_ckpt_sort_key)
    if not candidates:
        raise FileNotFoundError(f"No checkpoint .pt/.pth found inside folder: {folder}")

    return candidates[-1]


def _discover_ckpts_from_dir(folder: str) -> List[str]:
    """
    Discover multiple checkpoint files from --ckpt_dir.
    """
    if not folder:
        return []

    d = Path(folder)
    if not d.exists():
        raise FileNotFoundError(f"--ckpt_dir not found: {folder}")
    if d.is_file():
        return [str(d)]

    candidates = []
    for pat in ("iter_*.pt", "ckpt_*.pt", "*.pt", "*.pth"):
        candidates.extend([str(x) for x in d.glob(pat) if x.is_file()])

    # Also support subfolders that contain ckpt_latest.pt
    for sub in d.iterdir():
        if sub.is_dir():
            for name in ("ckpt_latest.pt", "latest.pt", "best.pt"):
                p = sub / name
                if p.exists() and p.is_file():
                    candidates.append(str(p))

    candidates = sorted(set(candidates), key=_ckpt_sort_key)
    return candidates


def _resolve_eval_ckpt_paths(args) -> List[str]:
    """
    Priority:
    1) --ckpt_list comma-separated
    2) --ckpt single file/folder
    3) --ckpt_dir discover all ckpt files
    4) empty list, meaning random PPO agents if --run_ppo is used
    """
    if getattr(args, "ckpt_list", "") and str(args.ckpt_list).strip():
        parts = [p.strip() for p in str(args.ckpt_list).split(",") if p.strip()]
        out = []
        for p in parts:
            pp = Path(p)
            if pp.is_dir():
                out.append(_resolve_ckpt_file_from_folder(str(pp)))
            else:
                out.append(str(pp))
        return sorted(list(dict.fromkeys(out)), key=_ckpt_sort_key)

    if getattr(args, "ckpt", "") and str(args.ckpt).strip():
        return [_resolve_ckpt_file_from_folder(str(args.ckpt))]

    if getattr(args, "ckpt_dir", "") and str(args.ckpt_dir).strip():
        out = _discover_ckpts_from_dir(str(args.ckpt_dir))
        if not out:
            raise FileNotFoundError(f"No checkpoint files found from --ckpt_dir: {args.ckpt_dir}")
        return out

    return []

def _jsonl_append(path: str, obj: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")

def _now_iso() -> str:
    # timestamp untuk record
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_state_dict(reset_out: Any) -> Dict[str, Any]:
    """
    env.reset() kadang return (state, info). Kita normalize jadi state dict.
    """
    if isinstance(reset_out, tuple) and len(reset_out) == 2 and isinstance(reset_out[0], dict):
        return reset_out[0]
    if isinstance(reset_out, dict):
        return reset_out
    raise TypeError(f"env.reset() output tidak dikenali: {type(reset_out)}")

def _state_vec(state: dict, key: str, dim: int) -> np.ndarray:
    """
    Ambil state vector dari dict.
    Kalau None / missing, fallback ke zeros(dimension).
    """
    x = state.get(key, None)
    if x is None:
        return np.zeros((dim,), dtype=np.float32)
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    if a.size != dim:
        # fallback aman: paksa ke dim yang diharapkan
        b = np.zeros((dim,), dtype=np.float32)
        n = min(dim, a.size)
        if n > 0:
            b[:n] = a[:n]
        return b
    return a

def _ensure_weight_vector(x, expected_len: int, name: str):
    """
    Pastikan output agent jadi vector float length expected_len.
    """
    if torch.is_tensor(x):
        x = x.detach().cpu().numpy()
    x = np.asarray(x, dtype=np.float32).squeeze()
    if x.ndim == 0:
        x = x.reshape(1)
    x = x.reshape(-1)
    if x.shape[0] != expected_len:
        raise ValueError(f"{name} weight dim must be {expected_len}, got {x.shape[0]} (shape={x.shape})")
    return x.tolist()

def infer_dims_from_state(env) -> Tuple[Dict[str, int], Dict[str, int]]:
    """
    OBS dim diambil dari state vector (OA/TS) dan/atau state_builder (MS/AS).
    ACTION dim harus FIX sesuai jumlah PDR weights:
      TS=5, MS=3, AS=3
    """

    state = ensure_state_dict(env.reset())

    # --- obs dims ---
    def _vec_len(x) -> int:
        if x is None:
            return 0
        a = np.asarray(x, dtype=np.float32).reshape(-1)
        return int(a.shape[0])

    dims: Dict[str, int] = {
        "OA": _vec_len(state.get("oa")),
        "TS": _vec_len(state.get("ts")),
    }

    # MS/AS kadang belum ada di state => probe via state_builder
    sb = getattr(env, "state_builder", None)
    if _vec_len(state.get("ms")) > 0:
        dims["MS"] = _vec_len(state.get("ms"))
    elif sb is not None and hasattr(sb, "state_machine_agent"):
        task_pool = getattr(env, "task_pool", None) or []
        if len(task_pool) > 0:
            dims["MS"] = _vec_len(sb.state_machine_agent(task_pool[0]))
        else:
            dims["MS"] = 0
    else:
        dims["MS"] = 0

    if _vec_len(state.get("as")) > 0:
        dims["AS"] = _vec_len(state.get("as"))
    elif sb is not None and hasattr(sb, "state_agv_agent"):
        task_pool = getattr(env, "task_pool", None) or []
        if len(task_pool) > 0:
            # butuh machine_obj; ambil salah satu machine yang ada
            machines = getattr(env, "machines", None)
            machine_obj = None
            if isinstance(machines, dict) and len(machines) > 0:
                machine_obj = next(iter(machines.values()))
            elif isinstance(machines, list) and len(machines) > 0:
                machine_obj = machines[0]

            if machine_obj is not None:
                dims["AS"] = _vec_len(sb.state_agv_agent(task_pool[0], machine_obj))
            else:
                dims["AS"] = 0
        else:
            dims["AS"] = 0
    else:
        dims["AS"] = 0

    # --- action dims (FIX: PDR weights count) ---
    action_dims = {"TS": 5, "MS": 3, "AS": 3}

    return dims, action_dims

def build_env_from_cfg(env_cfg: dict, energy_cfg: Optional[dict], seed: int) -> DFJSPEnv:
    """
    Build instance dan env sesuai gaya kamu di rollout.py / train.py.
    """
    jobs, machines, agvs, ttm, cfg = generate_instance(env_cfg, seed=seed)

    # IMPORTANT:
    # DFJSPEnv di repo kamu TIDAK menerima `energy_cfg` sebagai argumen terpisah.
    # Supaya E_cum tidak 0, energy.yaml harus di-merge ke `cfg` sebelum dikirim ke DFJSPEnv.
    cfg = dict(cfg) if cfg is not None else {}
    if energy_cfg:
        # energy_cfg bisa berbentuk {"energy": {...}, "power_unit":..., ...}
        if isinstance(energy_cfg, dict) and "energy" in energy_cfg:
            cfg["energy"] = energy_cfg.get("energy")
            for k in ("power_unit", "energy_report_unit", "units"):
                if k in energy_cfg:
                    cfg[k] = energy_cfg[k]
        else:
            # fallback: treat seluruh dict sebagai energy block
            cfg["energy"] = energy_cfg

    env = DFJSPEnv(jobs, machines, agvs, ttm, cfg)
    _ = env.reset()
    return env

def _get_eval_decoder(env: DFJSPEnv) -> ActionDecoder:
    """
    Cache decoder untuk evaluation agar representative state MS/AS
    mengikuti flow decoder yang sama dengan env.
    """
    dec = getattr(env, "_eval_decoder", None)
    if dec is None:
        cfg = getattr(env, "config", {}) or {}
        dec = ActionDecoder(env, config=cfg)
        env._eval_decoder = dec
    else:
        dec.env = env
    return dec

def load_agent_ckpt(agent: Any, ckpt_path: str, device: torch.device):
    """
    Load checkpoint per-agent. Support: state_dict langsung atau dict {"state_dict": ...}
    """
    obj = torch.load(ckpt_path, map_location=device)
    if isinstance(obj, dict) and "state_dict" in obj:
        sd = obj["state_dict"]
    else:
        sd = obj
    agent.load_state_dict(sd, strict=False)


def build_agents(dims: Dict[str, int], action_dims: Dict[str, int], device: torch.device):
    oa = ObjectiveAgent(ObjectiveAgentConfig(obs_dim=dims["OA"]))
    ts = TaskAgent(TaskAgentConfig(obs_dim=dims["TS"], action_dim=action_dims["TS"]))
    ms = MachineAgent(MachineAgentConfig(obs_dim=dims["MS"], action_dim=action_dims["MS"]))
    ag = AGVAgent(AGVAgentConfig(obs_dim=dims["AS"], action_dim=action_dims["AS"]))

    # pindahin ke device kalau agent kamu support .to()
    for a in (oa, ts, ms, ag):
        if hasattr(a, "to"):
            a.to(device)

    return {"OA": oa, "TS": ts, "MS": ms, "AS": ag}


def act_agent(agent: Any, obs_t: torch.Tensor, mask_t: Optional[torch.Tensor], deterministic: bool):
    """
    Standardize output act() untuk berbagai implementasi agent:
    - Bisa return (a, logp, v, info)
    - atau (a, logp, ent, v)
    - atau dict
    """
    out = agent.act(obs_t, mask=mask_t, deterministic=deterministic) if mask_t is not None else agent.act(obs_t, deterministic=deterministic)

    # populer: (a, logp, v, info)
    if isinstance(out, tuple) and len(out) == 4:
        a, logp, v, info = out
        ent = float(info.get("entropy", 0.0)) if isinstance(info, dict) else 0.0
        return a, logp, ent, v

    # alternatif: (a, logp, ent, v)
    if isinstance(out, tuple) and len(out) == 4:
        a, logp, ent, v = out
        ent = float(ent) if not torch.is_tensor(ent) else float(ent.detach().cpu().item())
        return a, logp, ent, v

    raise TypeError(f"Format output agent.act() tidak dikenali: {type(out)} / {out}")


def to_mask(valid_n: int, max_n: int, device: torch.device) -> torch.Tensor:
    """
    mask bentuk [max_n], 1 untuk valid, 0 untuk invalid
    """
    valid_n = int(valid_n)
    max_n = int(max_n)
    m = torch.zeros((max_n,), dtype=torch.float32, device=device)
    if valid_n > 0:
        m[: min(valid_n, max_n)] = 1.0
    return m

def _get_action_dim(agent: Any, fallback: int) -> int:
    """Ambil action_dim dari agent config kalau ada, supaya panjang mask = panjang logits."""
    for attr in ("cfg", "config"):
        c = getattr(agent, attr, None)
        if c is not None and hasattr(c, "action_dim"):
            try:
                return int(getattr(c, "action_dim"))
            except Exception:
                pass
    return int(fallback)


def _count_done_jobs(env: Any) -> int:
    """Hitung jumlah job selesai secara defensif (karena env.step() tidak selalu return done_jobs)."""
    jobs = getattr(env, "jobs", None)
    if isinstance(jobs, dict) and jobs:
        cnt = 0
        for j in jobs.values():
            if not isinstance(j, dict):
                continue
            if bool(j.get("done", False) or j.get("is_done", False) or j.get("finished", False)):
                cnt += 1
                continue
            # fallback: cur_op >= total ops
            cur_op = j.get("cur_op", None)
            if cur_op is not None:
                ops = j.get("operations", None)
                n_ops = j.get("num_ops", len(ops) if isinstance(ops, (list, tuple)) else None)
                if n_ops is not None and int(cur_op) >= int(n_ops):
                    cnt += 1
        return int(cnt)
    return int(getattr(env, "done_jobs", 0) or 0)

def compute_ttc_final(env) -> float:
    """
    TTC_final = total weighted tardiness exact:
      sum_i w_i * max(0, C_i - D_i)

    Exact only if episode is finished / all relevant completion_time already final.
    """
    jobs = getattr(env, "jobs", None) or {}
    total = 0.0

    for _, job in jobs.items():
        if not isinstance(job, dict):
            continue

        D = float(job.get("due_date"))
        w = float(job.get("weight", job.get("w", job.get("wi"))))
        C = float(job.get("completion_time", getattr(env, "t")))

        total += w * max(0.0, C - D)

    return float(total)

def _to_np_action(a):
    """Convert torch/np/list to numpy array or python float, without forcing scalar."""
    import numpy as np
    try:
        import torch
        is_torch = torch.is_tensor(a)
    except Exception:
        is_torch = False

    if is_torch:
        a = a.detach().cpu().numpy()

    # numpy scalar -> python float
    if isinstance(a, np.generic):
        return float(a)

    # list/tuple -> np.array
    if isinstance(a, (list, tuple)):
        a = np.asarray(a)

    # np.ndarray: keep as-is (vector actions are valid)
    return a

def _get_obs_dim(agent, fallback: int = 1) -> int:
    # coba beberapa nama atribut yang umum
    for k in ("obs_dim", "obs_size", "state_dim", "input_dim"):
        if hasattr(agent, k) and isinstance(getattr(agent, k), int):
            return int(getattr(agent, k))
    cfg = getattr(agent, "cfg", None)
    if cfg is not None:
        for k in ("obs_dim", "state_dim", "input_dim"):
            v = getattr(cfg, k, None)
            if isinstance(v, int):
                return int(v)
    return int(fallback)

def _safe_state_vec(state: dict, key: str, dim: int):
    """
    Ambil state[key] kalau ada & bukan None, kalau None -> vector zeros.
    """
    import numpy as np
    x = state.get(key, None)
    if x is None:
        return np.zeros((dim,), dtype=np.float32)
    # kalau list/np array sudah ada
    arr = np.asarray(x, dtype=np.float32).reshape(-1)
    # jaga-jaga kalau dimensinya beda, truncate/pad
    if arr.size < dim:
        pad = np.zeros((dim - arr.size,), dtype=np.float32)
        arr = np.concatenate([arr, pad], axis=0)
    elif arr.size > dim:
        arr = arr[:dim]
    return arr

def _len_or_zero(x) -> int:
    if x is None:
        return 0
    try:
        return int(len(x))
    except Exception:
        return 0

def _as_1d_vec(x, expected_len: int, name: str):
    """
    Convert tensor/np/list/scalar -> 1D np.float32 vector of expected_len.
    Fix common case: shape (1, K) becomes (K,).
    """
    if x is None:
        raise ValueError(f"{name} action is None")

    # torch tensor -> numpy
    try:
        import torch
        if torch.is_tensor(x):
            x = x.detach().cpu().numpy()
    except Exception:
        pass

    x = np.asarray(x, dtype=np.float32)

    # squeeze batch dims like (1,K) -> (K,)
    x = x.squeeze()

    # if still 0-d scalar, make it (1,)
    if x.ndim == 0:
        x = x.reshape(1)

    # final flatten
    x = x.reshape(-1)

    if x.shape[0] != expected_len:
        raise ValueError(f"{name} weight dim must be {expected_len}, got {x.shape[0]} (shape={x.shape})")

    return x

def _to_scalar(x) -> float:
    # untuk OA lambda
    if torch.is_tensor(x):
        return float(x.detach().cpu().view(-1)[0].item())
    x = np.asarray(x).reshape(-1)
    return float(x[0])

def _decoder_lambda_from_oa(lambda_t: float, invert: bool = True) -> float:
    lam = float(max(0.0, min(1.0, float(lambda_t))))
    return (1.0 - lam) if bool(invert) else lam

def _to_index(x, n: int) -> int:
        """
        Robust converter:
        - kalau output sudah scalar -> int(scalar)
        - kalau output vector (mis. logits/prob/weights) -> argmax
        """
        if torch.is_tensor(x):
            x = x.detach().cpu().numpy()
        x = np.asarray(x)

        if x.size == 0:
            return 0
        if x.size == 1:
            idx = int(x.reshape(-1)[0])
        else:
            idx = int(np.argmax(x.reshape(-1)))

        if n <= 0:
            return 0
        return max(0, min(idx, n - 1))

def reward_to_components(reward):
    """
    Return (r_oa, r_op_sum, r_op_mean) sebagai float untuk logging.
    - r_oa: reward untuk OA (objective agent)
    - r_op_sum: total reward untuk agent operasional (TS+MS+AS)
    - r_op_mean: rata-rata reward operasional (TS/MS/AS) yang tersedia
    """
    r_oa = 0.0
    r_op_sum = 0.0
    r_op_mean = 0.0

    try:
        if isinstance(reward, dict):
            # OA
            if "OA" in reward and reward["OA"] is not None:
                r_oa = float(reward["OA"])

            # Operasional
            ops = []
            for k in ("TS", "MS", "AS"):
                if k in reward and reward[k] is not None:
                    v = float(reward[k])
                    ops.append(v)
                    r_op_sum += v

            r_op_mean = float(r_op_sum / len(ops)) if len(ops) > 0 else 0.0
            return r_oa, r_op_sum, r_op_mean

        # Kalau reward scalar (fallback), anggap itu reward OA saja
        r_oa = float(reward)
        return r_oa, 0.0, 0.0

    except Exception:
        return 0.0, 0.0, 0.0
    
@torch.no_grad()
def eval_oa_fixed_action(oa, obs, lambda_fixed: float):
    lam = float(max(0.0, min(1.0, lambda_fixed)))

    lp_t, ent_t, v_t, extra = oa.evaluate_actions(
        obs,
        np.asarray([lam], dtype=np.float32),
    )

    logp = float(lp_t.mean().item()) if torch.is_tensor(lp_t) else float(lp_t)
    ent = float(ent_t.mean().item()) if torch.is_tensor(ent_t) else float(ent_t)
    val = float(v_t.mean().item()) if torch.is_tensor(v_t) else float(v_t)

    info = {"entropy": ent, "reused": True}
    return lam, logp, val, info

# =========================
# Comparison-method helpers
# =========================

def _parse_int_list(s: str) -> List[int]:
    if not s or not str(s).strip():
        return []
    out = []
    for p in str(s).split(","):
        p = p.strip()
        if not p:
            continue
        out.append(int(p))
    return out


def _build_method_plan(
    composite_ids: List[int],
    gp_ids: List[int],
    run_all_composite: bool,
    run_all_gp: bool,
    run_ppo: bool,
) -> List[Dict[str, Any]]:
    """
    PPO selalu jalan.
    Setelah itu jalankan comparison methods sesuai pilihan user.
    """
    plan: List[Dict[str, Any]] = []

    if bool(run_ppo):
        plan.append({"kind": "ppo", "name": "ppo"})

    # composite
    if run_all_composite:
        composite_ids = list_composite_pdr_method_ids()
    composite_ids = [int(x) for x in composite_ids]
    for mid in composite_ids:
        plan.append({
            "kind": "composite",
            "method_id": int(mid),
            "name": f"composite_{mid}_{composite_pdr_method_to_name(mid)}",
        })

    # gp-derived
    if run_all_gp:
        gp_ids = list_gp_derived_method_ids()
    gp_ids = [int(x) for x in gp_ids]
    for mid in gp_ids:
        plan.append({
            "kind": "gp",
            "method_id": int(mid),
            "name": f"gp_{mid}_{gp_derived_method_to_name(mid)}",
        })

    return plan

def _ttm_lookup(env, loc1: int, loc2: int) -> float:
    ttm = getattr(env, "transport_time_matrix", None)
    if ttm is None:
        ttm = getattr(env, "TTM", None)
    return float(ttm[int(loc1), int(loc2)])

def _resolve_machine_obj(env, mid):
    try:
        mid_norm = env._norm_machine_id(mid)
    except Exception:
        mid_norm = mid

    m = env.machines.get(mid_norm, None)
    if m is None:
        m = env.machines.get(mid, None) or env.machines.get(str(mid), None)

    return m


def _machine_is_healthy(env, mid) -> bool:
    m = _resolve_machine_obj(env, mid)
    if not isinstance(m, dict):
        return False

    return not bool(m.get("faulty", m.get("is_faulty", False)))


def _healthy_machine_candidates(env, task: Dict[str, Any]) -> List[str]:
    cand_all = (
        task.get("candidate_machines_all", None)
        or task.get("candidate_machines", None)
        or []
    )

    out = []
    seen = set()

    for mid in cand_all:
        if not _machine_is_healthy(env, mid):
            continue

        key = str(mid)
        if key in seen:
            continue

        out.append(str(mid))
        seen.add(key)

    return out


def _is_task_executable_for_heuristic(env, task: Dict[str, Any]) -> bool:
    if not isinstance(task, dict):
        return False

    if task.get("job_id", None) is None:
        return False

    if bool(task.get("future_visible_only", False)):
        return False

    if bool(task.get("is_logistics_only", False)):
        return len(task.get("candidate_agvs", []) or []) > 0

    return len(_healthy_machine_candidates(env, task)) > 0

def _decision_task_pool(task_pool: List[Dict[str, Any]], env=None) -> List[Dict[str, Any]]:
    """
    Heuristic comparators rank raw task_pool, but final decision candidates
    must be executable.
    """
    out = []

    for task in task_pool or []:
        if not isinstance(task, dict):
            continue

        if bool(task.get("future_visible_only", False)):
            continue

        if env is not None:
            if not _is_task_executable_for_heuristic(env, task):
                continue

        out.append(task)

    return out


def _composite_pick_task(env, task_pool: List[Dict[str, Any]], ts_rule: str) -> Dict[str, Any]:
    t_now = float(getattr(env, "t", 0.0))
    w_task = {k: 0.0 for k in TASK_PDRS}
    w_task[ts_rule] = 1.0

    scores = []
    for task in task_pool:
        job_id = str(task["job_id"])
        job = env.jobs[job_id]
        pdr_vec = compute_task_pdr_vector(t_now, job, env=env, task=task)
        score = weighted_sum_score(pdr_vec, w_task)
        scores.append(float(score))

    idx = int(np.argmax(scores))
    return task_pool[idx]


def _composite_pick_machine(env, task: Dict[str, Any], ms_rule: str) -> Optional[str]:
    cand = _healthy_machine_candidates(env, task)
    if not cand:
        return None

    job_id = str(task["job_id"])
    op_id = int(task["op_id"])
    pickup_loc = int(task.get("pickup_location", env.jobs[job_id].get("location", 0)))
    t_now = float(getattr(env, "t", 0.0))

    job = env.jobs[job_id]

    w_machine = {k: 0.0 for k in MACHINE_PDRS}
    w_machine[ms_rule] = 1.0

    scores = []
    for mid in cand:
        m = _resolve_machine_obj(env, mid)
        if not isinstance(m, dict):
            continue
        machine_loc = int(m.get("location", 0))

        # IMPORTANT: use env's robust proc-time resolver
        pt = float(env._proc_time_on_machine(job, op_id, mid))
        dpt = _ttm_lookup(env, pickup_loc, machine_loc) + pt

        pdr_vec = compute_machine_pdr_vector(m, dpt, t=t_now, env=env)
        score = weighted_sum_score(pdr_vec, w_machine)
        scores.append(float(score))

    idx = int(np.argmax(scores))
    return cand[idx]


def _composite_pick_agv(env, task: Dict[str, Any], machine_id: Optional[str], as_rule: str) -> Optional[str]:
    cand = list(task.get("candidate_agvs", []) or [])
    if not cand:
        return None

    t_now = float(getattr(env, "t", 0.0))
    pickup_loc = int(task.get("pickup_location", 0))

    if machine_id is None:
        dest_loc = int(getattr(env, "finished_area_loc", 21))
    else:
        mobj = env.machines[machine_id]
        dest_loc = int(mobj.get("location", pickup_loc))

    w_agv = {k: 0.0 for k in AGV_PDRS}
    w_agv[as_rule] = 1.0

    scores = []
    for aid in cand:
        a = env.agvs[aid]

        try:
            put = float(env.get_agv_put(aid, pickup_loc))
        except Exception:
            agv_loc = int(a.get("location", 0))
            put = _ttm_lookup(env, agv_loc, pickup_loc)

        try:
            scpt = float(env.get_agv_scpt(aid, pickup_loc))
        except Exception:
            scpt = put
        pdr_vec = compute_agv_pdr_vector(
            a,
            put,
            t=t_now,
            scpt_yg=scpt,
            pickup_loc=pickup_loc,
            env=env,
        )
        score = weighted_sum_score(pdr_vec, w_agv)
        scores.append(float(score))

    idx = int(np.argmax(scores))
    return cand[idx]


def _machine_ct(env, machine_id: str) -> float:
    m = env.machines[machine_id]
    t_now = float(getattr(env, "t", 0.0))
    ct_raw = float(m.get("completion_time", m.get("available_time", t_now)))
    return max(0.0, ct_raw - t_now)


def _agv_ct(env, agv_id: str) -> float:
    a = env.agvs[agv_id]
    t_now = float(getattr(env, "t", 0.0))
    ct_raw = float(a.get("completion_time", a.get("available_time", t_now)))
    return max(0.0, ct_raw - t_now)


def _choose_machine_sctm(env, task: Dict[str, Any]) -> Optional[str]:
    return _composite_pick_machine(env, task, ms_rule="SCTM")


def _choose_agv_scta(env, task: Dict[str, Any], machine_id: Optional[str]) -> Optional[str]:
    return _composite_pick_agv(env, task, machine_id=machine_id, as_rule="SCTA")


@torch.no_grad()
def run_episode_composite_pdr(
    env: Any,
    method_id: int,
    lambda_fixed: float,
    max_steps: int,
) -> Dict[str, Any]:
    """
    Composite-PDR comparison:
    - OA lambda fixed
    - TS/MS/AS dipilih langsung via composite_pdr_rules
    - TIDAK lewat env decoder one-hot, supaya tidak bentrok dengan dim TS PPO
    """
    state = ensure_state_dict(env.reset())
    steps = 0
    done = False
    info = {}
    lam = float(max(0.0, min(1.0, float(lambda_fixed))))

    ts_rule, ms_rule, as_rule = composite_pdr_method_to_rules(method_id)

    for _ in range(int(max_steps)):
        steps += 1

        task_pool = env.build_task_pool()
        env.task_pool = task_pool

        decision_pool = _decision_task_pool(task_pool, env=env)

        # kalau task_pool kosong, pakai dummy action agar env advance time sendiri
        if len(decision_pool) == 0:
            dummy_action = {
                "oa": lam,
                "ts": [1.0, 0.0, 0.0, 0.0, 0.0],  # dummy 5-dim
                "ms": [0.0, 0.0, 1.0],
                "as": [0.0, 1.0, 0.0],
            }
            next_state, reward, done, info = env.step(dummy_action)
            state = ensure_state_dict(next_state) if not isinstance(next_state, dict) else next_state
            if bool(done):
                break
            continue

        chosen_task = _composite_pick_task(env, decision_pool, ts_rule=ts_rule)

        if bool(chosen_task.get("is_logistics_only", False)):
            chosen_machine_id = None
        else:
            chosen_machine_id = _composite_pick_machine(env, chosen_task, ms_rule=ms_rule)

        chosen_agv_id = _composite_pick_agv(env, chosen_task, chosen_machine_id, as_rule=as_rule)

        final_action = {
            "job_id": str(chosen_task["job_id"]),
            "op_id": int(chosen_task.get("op_id", chosen_task.get("current_op", 0))),
            "machine_id": None if chosen_machine_id is None else str(chosen_machine_id),
            "agv_id": None if chosen_agv_id is None else str(chosen_agv_id),
            "is_logistics_only": bool(chosen_task.get("is_logistics_only", False)),
            "lambda": lam,
        }

        next_state, reward, done, info = env.step(final_action)
        state = ensure_state_dict(next_state) if not isinstance(next_state, dict) else next_state
        if bool(done):
            break

    info_final = info if isinstance(info, dict) else {}
    res = {
        "steps": int(steps),
        "final_t": float(info_final.get("t", info_final.get("final_t", getattr(env, "t", 0.0)))),
        "final_E_cum": float(info_final.get("E_cum", info_final.get("final_E_cum", getattr(env, "E_cum", 0.0)))),
        "done_jobs": int(info_final.get("done_jobs", info_final.get("final_done_jobs", _count_done_jobs(env)))),
        "done": bool(info_final.get("done", done)),
        "method_id": int(method_id),
        "method_name": composite_pdr_method_to_name(method_id),
        "ts_rule": str(ts_rule),
        "ms_rule": str(ms_rule),
        "as_rule": str(as_rule),
        "ttc_final": float(compute_ttc_final(env)),
    }
    return res


@torch.no_grad()
def run_episode_gp_derived(
    env: Any,
    method_id: int,
    lambda_fixed: float,
    max_steps: int,
) -> Dict[str, Any]:
    """
    GP-derived comparison:
    - OA lambda fixed
    - TS: pilih task via GP-derived expression
    - MS: fixed SCTM
    - AS: fixed SCTA

    Catatan:
    Saat task_pool kosong, kita pakai dummy weighted action supaya env
    masuk ke mekanisme WAIT/advance_time internalnya sendiri.
    """
    state = ensure_state_dict(env.reset())
    steps = 0
    done = False
    info = {}
    lam = float(max(0.0, min(1.0, float(lambda_fixed))))

    meta = gp_derived_method_to_metadata(method_id)

    for _ in range(int(max_steps)):
        steps += 1

        task_pool = env.build_task_pool()
        env.task_pool = task_pool

        decision_pool = _decision_task_pool(task_pool, env=env)

        # kalau task_pool kosong, pakai dummy action agar env advance time sendiri
        if len(decision_pool) == 0:
            dummy_action = {
                "oa": lam,
                "ts": [1.0, 0.0, 0.0, 0.0, 0.0],
                "ms": [0.0, 0.0, 1.0],  # SCTM
                "as": [0.0, 1.0, 0.0],  # SCTA
            }
            next_state, reward, done, info = env.step(dummy_action)
            state = ensure_state_dict(next_state) if not isinstance(next_state, dict) else next_state
            if bool(done):
                break
            continue

        t_now = float(getattr(env, "t", 0.0))

        # choose task by GP-derived TS expression
        task_scores = []
        for task in decision_pool:
            job_id = str(task["job_id"])
            job = env.jobs[job_id]
            score = compute_gp_derived_task_score(
                method_id,
                t_now,
                job,
                env=env,
                task=task,
            )
            task_scores.append(float(score))

        ts_idx = int(np.argmax(task_scores))
        chosen_task = decision_pool[ts_idx]

        # fixed machine rule = SCTM (unless logistics-only)
        if bool(chosen_task.get("is_logistics_only", False)):
            chosen_machine_id = None
        else:
            chosen_machine_id = _choose_machine_sctm(env, chosen_task)

        # fixed AGV rule = SCTA
        chosen_agv_id = _choose_agv_scta(env, chosen_task, chosen_machine_id)

        final_action = {
            "job_id": str(chosen_task["job_id"]),
            "op_id": int(chosen_task.get("op_id", chosen_task.get("current_op", 0))),
            "machine_id": None if chosen_machine_id is None else str(chosen_machine_id),
            "agv_id": None if chosen_agv_id is None else str(chosen_agv_id),
            "is_logistics_only": bool(chosen_task.get("is_logistics_only", False)),
            "lambda": lam,
        }

        next_state, reward, done, info = env.step(final_action)
        state = ensure_state_dict(next_state) if not isinstance(next_state, dict) else next_state
        if bool(done):
            break

    info_final = info if isinstance(info, dict) else {}
    res = {
        "steps": int(steps),
        "final_t": float(info_final.get("t", info_final.get("final_t", getattr(env, "t", 0.0)))),
        "final_E_cum": float(info_final.get("E_cum", info_final.get("final_E_cum", getattr(env, "E_cum", 0.0)))),
        "done_jobs": int(info_final.get("done_jobs", info_final.get("final_done_jobs", _count_done_jobs(env)))),
        "done": bool(info_final.get("done", done)),
        "method_id": int(method_id),
        "method_name": str(meta["name"]),
        "expression": str(meta["expression"]),
        "ms_rule": str(meta["ms_rule"]),
        "as_rule": str(meta["as_rule"]),
        "ttc_final": float(compute_ttc_final(env)),
    }
    return res

@torch.no_grad()
def run_episode(
    env: DFJSPEnv,
    agents: Dict[str, Any],
    device: torch.device,
    deterministic: bool,
    max_steps: int,
    obs_norm=None,
    oa_update_period: int = 10,
) -> Dict[str, Any]:
    """
    PPO evaluation yang KONSISTEN dengan train.py:
    - OA output lambda (scalar)
    - TS/MS/AS output PDR weight vectors (ts=5, ms=3, as=3)
    - MS/AS representative state dibangun dari task & machine aktual
      yang dipilih flow decoder, bukan dari state['ms']/state['as'] mentah.
    """
    state = ensure_state_dict(env.reset())
    steps = 0
    lambdas = []
    ep_ret_oa = 0.0
    ep_ret_op_sum = 0.0
    ep_ret_op_mean = 0.0

    TS_K, MS_K, AS_K = 5, 3, 3

    last_info = {}
    done = False
    oa_cache = {"lambda": None}

    dims, action_dims = infer_dims_from_state(env)
    decoder = _get_eval_decoder(env)

    for _ in range(int(max_steps)):
        steps += 1

        # ---------- OA ----------
        raw_oa = _state_vec(state, "oa", dims["OA"])
        if obs_norm is not None:
            raw_oa = obs_norm.normalize("oa", raw_oa, update=False)
        s_oa = torch.tensor(raw_oa, dtype=torch.float32, device=device)

        period = max(1, int(oa_update_period))
        need_resample = (oa_cache.get("lambda", None) is None) or (steps % period == 1)

        if need_resample:
            a_oa, _, _, _ = act_agent(agents["OA"], s_oa, None, deterministic)
            lambda_t = float(max(0.0, min(1.0, _to_scalar(a_oa))))
            oa_cache["lambda"] = lambda_t
        else:
            lambda_t, _, _, _ = eval_oa_fixed_action(agents["OA"], s_oa, float(oa_cache["lambda"]))

        lambda_dec = _decoder_lambda_from_oa(lambda_t, invert=True)
        lambdas.append(lambda_t)

        # ---------- TS ----------
        raw_ts = _state_vec(state, "ts", dims["TS"])
        if obs_norm is not None:
            raw_ts = obs_norm.normalize("ts", raw_ts, update=False)
        s_ts = torch.tensor(raw_ts, dtype=torch.float32, device=device)

        a_ts, _, _, _ = act_agent(agents["TS"], s_ts, None, deterministic)
        a_ts = np.asarray(a_ts, dtype=np.float32).reshape(-1)
        if a_ts.shape[0] != TS_K:
            raise ValueError(f"TaskAgent must output {TS_K}-d weights, got {a_ts.shape}")

        task_pool = getattr(env, "task_pool", None) or []

        # ---------- Representative MS state from actual chosen task ----------
        chosen_task = None
        chosen_machine_id = None

        if len(task_pool) > 0:
            chosen_task = decoder._choose_task_weighted(
                task_pool,
                a_ts=a_ts.tolist(),
                lambda_t=float(lambda_dec),
            )

            if chosen_task is not None:
                s_ms_np = env.state_builder.state_machine_agent(chosen_task)
            else:
                s_ms_np = _state_vec(state, "ms", dims["MS"])
        else:
            s_ms_np = _state_vec(state, "ms", dims["MS"])

        if obs_norm is not None:
            s_ms_np = obs_norm.normalize("ms", s_ms_np, update=False)
        s_ms = torch.tensor(s_ms_np, dtype=torch.float32, device=device)

        # ---------- MS ----------
        # Paper-style MS do-nothing for final logistics task:
        #     a_MS(t) = delta_0 = [0, 0, 0]
        is_ms_do_nothing = bool(
            chosen_task is not None
            and chosen_task.get("is_logistics_only", False)
        )

        if is_ms_do_nothing:
            a_ms = np.zeros((MS_K,), dtype=np.float32)
        else:
            a_ms, _, _, _ = act_agent(agents["MS"], s_ms, None, deterministic)
            a_ms = np.asarray(a_ms, dtype=np.float32).reshape(-1)

        if a_ms.shape[0] != MS_K:
            raise ValueError(f"MachineAgent must output {MS_K}-d weights, got {a_ms.shape}")

        # ---------- Representative AS state from actual chosen task + chosen machine ----------
        if chosen_task is not None:
            if bool(chosen_task.get("is_logistics_only", False)):
                t_now = float(getattr(env, "t", 0.0))
                pseudo_machine = {
                    "id": "__finished_area__",
                    "location": int(getattr(env, "finished_area_loc", 21)),
                    "completion_time": t_now,
                    "available_time": t_now,
                    "utilization": 0.0,
                    "busy": False,
                    "current_job_id": None,
                }
                s_as_np = env.state_builder.state_agv_agent(chosen_task, pseudo_machine)
                chosen_machine_id = None
            else:
                chosen_machine_id = decoder._choose_machine_weighted(
                    chosen_task,
                    a_ms=a_ms.tolist(),
                    lambda_t=float(lambda_dec),
                )
                s_as_np = env.state_builder.state_agv_agent(chosen_task, env.machines[chosen_machine_id])
        else:
            raw_as = _state_vec(state, "as", dims["AS"])
            s_as_np = raw_as

        if obs_norm is not None:
            s_as_np = obs_norm.normalize("as", s_as_np, update=False)
        s_as = torch.tensor(s_as_np, dtype=torch.float32, device=device)

        # ---------- AS ----------
        a_as, _, _, _ = act_agent(agents["AS"], s_as, None, deterministic)
        a_as = np.asarray(a_as, dtype=np.float32).reshape(-1)
        if a_as.shape[0] != AS_K:
            raise ValueError(f"AGVAgent must output {AS_K}-d weights, got {a_as.shape}")

        if chosen_task is not None:
            chosen_agv_id = decoder._choose_agv_weighted(
                chosen_task,
                chosen_machine_id,
                a_as=a_as.tolist(),
                lambda_t=float(lambda_dec),
            )

            action = {
                "job_id": str(chosen_task["job_id"]),
                "op_id": int(chosen_task.get("op_id", chosen_task.get("current_op", 0))),
                "machine_id": None if chosen_machine_id is None else str(chosen_machine_id),
                "agv_id": None if chosen_agv_id is None else str(chosen_agv_id),
                "lambda": float(lambda_t),   # reward side tetap pakai lambda asli
            }
        else:
            action = {
                "job_id": None,
                "op_id": None,
                "machine_id": None,
                "agv_id": None,
                "lambda": float(lambda_t),
            }

        next_state, reward, done, info = env.step(action)
        r_oa, r_op_sum, r_op_mean = reward_to_components(reward)
        ep_ret_oa += r_oa
        ep_ret_op_sum += r_op_sum
        ep_ret_op_mean += r_op_mean
        last_info = info if isinstance(info, dict) else {}
        state = ensure_state_dict(next_state) if not isinstance(next_state, dict) else next_state

        if bool(done):
            break

    info_final = last_info if isinstance(last_info, dict) else {}
    res = {
        "steps": int(steps),
        "final_t": float(info_final.get("t", info_final.get("final_t", getattr(env, "t", 0.0)))),
        "final_E_cum": float(info_final.get("E_cum", info_final.get("final_E_cum", getattr(env, "E_cum", 0.0)))),
        "done_jobs": int(info_final.get("done_jobs", info_final.get("final_done_jobs", _count_done_jobs(env)))),
        "done": bool(info_final.get("done", done)),
        "lambda_min": float(min(lambdas)) if lambdas else 0.0,
        "lambda_mean": float(sum(lambdas) / len(lambdas)) if lambdas else 0.0,
        "lambda_max": float(max(lambdas)) if lambdas else 0.0,
        "ep_ret_oa": float(ep_ret_oa),
        "ep_ret_op_sum": float(ep_ret_op_sum),
        "ep_ret_op_mean": float(ep_ret_op_mean),
        "ep_ret_oa_per_step": float(ep_ret_oa) / float(max(1, steps)),
        "ep_ret_op_sum_per_step": float(ep_ret_op_sum) / float(max(1, steps)),
        "ep_ret_op_mean_per_step": float(ep_ret_op_mean) / float(max(1, steps)),
        "ttc_final": float(compute_ttc_final(env)),
    }
    return res

def summarize(results: List[Dict[str, Any]], jsonl_path: str = None, meta: dict = None) -> Dict[str, Any]:
    def arr(key: str):
        return np.array([r.get(key, 0.0) for r in results], dtype=np.float64)

    def stat_block(key: str, prefix: str):
        if not results:
            return {
                f"{prefix}_mean": 0.0,
                f"{prefix}_std": 0.0,
                f"{prefix}_min": 0.0,
                f"{prefix}_max": 0.0,
            }
        a = arr(key)
        return {
            f"{prefix}_mean": float(a.mean()),
            f"{prefix}_std": float(a.std(ddof=0)),
            f"{prefix}_min": float(a.min()),
            f"{prefix}_max": float(a.max()),
        }

    out = {
        "episodes": len(results),
        "success_rate": float(np.mean([1.0 if r.get("done") else 0.0 for r in results])) if results else 0.0,
    }

    out.update(stat_block("final_t", "final_t"))
    out.update(stat_block("final_E_cum", "E_cum"))
    out.update(stat_block("done_jobs", "done_jobs"))
    out.update(stat_block("steps", "steps"))

    if results and ("ttc_final" in results[0]):
        out.update(stat_block("ttc_final", "ttc_final"))

    if results and ("lambda_mean" in results[0]):
        out.update(stat_block("lambda_mean", "lambda_mean"))
    if results and ("lambda_min" in results[0]):
        out.update(stat_block("lambda_min", "lambda_min"))
    if results and ("lambda_max" in results[0]):
        out.update(stat_block("lambda_max", "lambda_max"))

    if results and ("ep_ret_oa" in results[0]):
        out.update(stat_block("ep_ret_oa", "ep_ret_oa"))
        out.update(stat_block("ep_ret_op_sum", "ep_ret_op_sum"))
        out.update(stat_block("ep_ret_op_mean", "ep_ret_op_mean"))
        out.update(stat_block("ep_ret_oa_per_step", "ep_ret_oa_per_step"))
        out.update(stat_block("ep_ret_op_sum_per_step", "ep_ret_op_sum_per_step"))
        out.update(stat_block("ep_ret_op_mean_per_step", "ep_ret_op_mean_per_step"))

    if jsonl_path:
        rec = {"type": "eval_summary"}
        if meta:
            rec.update(meta)
        rec.update(out)
        _append_jsonl(jsonl_path, rec)

    return out


def save_csv(path: str, rows: List[Dict[str, Any]]):
    import csv

    if not rows:
        return
    keys = sorted(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)

def _is_probably_state_dict(d: Any) -> bool:
    if not isinstance(d, dict):
        return False
    if len(d) == 0:
        return False
    # Heuristik sederhana: state_dict biasanya key string dan sering ada "weight"/"bias"
    keys = list(d.keys())
    if not all(isinstance(k, str) for k in keys):
        return False
    return any(("weight" in k) or ("bias" in k) for k in keys) or any("." in k for k in keys)

def _try_load_module(module: Any, state: Any, strict: bool = False) -> bool:
    if module is None:
        return False
    if not hasattr(module, "load_state_dict"):
        return False
    if not isinstance(state, dict):
        return False
    try:
        module.load_state_dict(state, strict=strict)
        return True
    except Exception:
        return False

def _try_load_agent_from_blob(agent: Any, blob: Any, strict: bool = False) -> Tuple[bool, str]:
    """
    blob bisa bermacam bentuk:
    1) state_dict langsung (jarang)
    2) dict dengan key: actor/critic/policy/net/model...
    3) dict nested: {"state_dict": ...} atau {"actor_state_dict": ...}
    4) tuple/list: (actor_sd, critic_sd)
    """
    if blob is None:
        return (False, "blob is None")

    # Case: blob adalah state_dict langsung -> coba ke agent kalau agent nn.Module, else coba ke actor
    if _is_probably_state_dict(blob):
        if hasattr(agent, "load_state_dict"):
            try:
                agent.load_state_dict(blob, strict=strict)
                return (True, "loaded into agent.load_state_dict")
            except Exception:
                pass
        # fallback: actor
        if hasattr(agent, "actor") and _try_load_module(getattr(agent, "actor", None), blob, strict=strict):
            return (True, "loaded into agent.actor")
        return (False, "state_dict-like blob but no compatible target")

    # Case: tuple/list (actor_sd, critic_sd)
    if isinstance(blob, (tuple, list)) and len(blob) in (1, 2):
        ok_any = False
        msgs = []
        if len(blob) >= 1 and hasattr(agent, "actor"):
            ok = _try_load_module(getattr(agent, "actor", None), blob[0], strict=strict)
            ok_any |= ok
            msgs.append(f"actor={ok}")
        if len(blob) == 2 and hasattr(agent, "critic"):
            ok = _try_load_module(getattr(agent, "critic", None), blob[1], strict=strict)
            ok_any |= ok
            msgs.append(f"critic={ok}")
        return (ok_any, "tuple/list load " + ", ".join(msgs))

    # Case: dict container
    if isinstance(blob, dict):
        # unwrap "state_dict"
        if "state_dict" in blob and _is_probably_state_dict(blob["state_dict"]):
            return _try_load_agent_from_blob(agent, blob["state_dict"], strict=strict)

        # key variasi umum
        key_map = [
            ("actor", "actor"),
            ("critic", "critic"),
            ("policy", "policy"),
            ("net", "net"),
            ("network", "network"),
            ("model", "model"),
        ]
        # juga dukung naming gaya torch: actor_state_dict, critic_state_dict
        alias_map = [
            ("actor_state_dict", "actor"),
            ("critic_state_dict", "critic"),
            ("policy_state_dict", "policy"),
        ]

        ok_any = False
        msgs = []

        for k_blob, k_attr in key_map + alias_map:
            if k_blob in blob and hasattr(agent, k_attr):
                ok = _try_load_module(getattr(agent, k_attr, None), blob[k_blob], strict=strict)
                ok_any |= ok
                msgs.append(f"{k_attr}<{k_blob}>={ok}")

        # Kadang disimpan flat per-parameter tetapi masih bukan state_dict-like (misal meta)
        if ok_any:
            return (True, "dict submodules loaded: " + ", ".join(msgs))

        return (False, f"dict blob but no known submodule keys found: {list(blob.keys())[:8]}")

    return (False, f"unsupported blob type: {type(blob)}")

def load_agents_checkpoint_any(
    agents: Dict[str, Any],
    ckpt_path: str,
    device: Optional[str] = None,
    strict: bool = False,
) -> Dict[str, str]:
    """
    Support ckpt formats:
    A) ckpt = {"agents": { "OA": {...}, "TS": {...}, ... }, "trainer_cfg":..., "meta":...}
    B) ckpt = { "OA": {...}, "TS": {...}, ... }  (langsung)
    """
    ckpt = torch.load(ckpt_path, map_location=(device or "cpu"))
    meta = ckpt.get("meta", {}) or {}
    obs_norm_state = meta.get("obs_norm", None)
    use_obs_norm = bool(meta.get("use_obs_norm", False))
    blob_agents = ckpt.get("agents", ckpt)

    # alias key umum (kalau di ckpt pakai lowercase)
    def _candidates(name: str):
        return [
            name, name.upper(), name.lower(),
            {"OA":"oa","TS":"ts","MS":"ms","AS":"as"}.get(name, name.lower()),
            {"oa":"OA","ts":"TS","ms":"MS","as":"AS"}.get(name, name.upper()),
        ]

    logs: Dict[str, str] = {}

    for name, agent in agents.items():
        blob = None
        for cand in _candidates(name):
            if isinstance(blob_agents, dict) and cand in blob_agents:
                blob = blob_agents[cand]
                break

        ok, msg = _try_load_agent_from_blob(agent, blob, strict=strict)

        # optional: pindahkan module ke device kalau agent punya .to()
        if ok and device is not None:
            if hasattr(agent, "to"):
                try:
                    agent.to(device)
                except Exception:
                    pass
            for sub in ("actor", "critic", "policy", "net", "network", "model"):
                if hasattr(agent, sub) and hasattr(getattr(agent, sub), "to"):
                    try:
                        getattr(agent, sub).to(device)
                    except Exception:
                        pass

        if not ok:
            raise KeyError(
                f"Gagal load agent '{name}' dari checkpoint.\n"
                f"- kandidat keys dicoba: { _candidates(name) }\n"
                f"- keys tersedia di ckpt['agents']: {list(blob_agents.keys()) if isinstance(blob_agents, dict) else type(blob_agents)}\n"
                f"- alasan: {msg}\n"
                f"Path: {ckpt_path}"
            )

        logs[name] = msg

    return logs, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", type=str, default=os.path.join(PROJECT_ROOT, "config", "env.yaml"))
    ap.add_argument("--energy", type=str, default=os.path.join(PROJECT_ROOT, "config", "energy.yaml"))
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_steps", type=int, default=5000)

    ap.add_argument(
        "--ckpt",
        type=str,
        default="",
        help="Single checkpoint path. Bisa file .pt/.pth atau folder yang berisi ckpt_latest.pt/latest.pt/best.pt/iter_*.pt.",
    )
    ap.add_argument(
        "--ckpt_list",
        type=str,
        default="",
        help="Comma-separated checkpoint paths. Contoh: path/iter_00021.pt,path/iter_00034.pt",
    )
    ap.add_argument(
        "--ckpt_dir",
        type=str,
        default="",
        help="Folder checkpoint. Jika --ckpt_list dan --ckpt kosong, semua .pt/.pth di folder ini akan dievaluasi.",
    )
    ap.add_argument("--deterministic", action="store_true", help="Kalau true: ambil aksi greedy/mode. Default: sampling (stochastic).")

    ap.add_argument("--out_json", type=str, default="", help="Path untuk simpan hasil episode (list dict) ke JSON.")
    ap.add_argument("--out_csv", type=str, default="", help="Path untuk simpan hasil episode (list dict) ke CSV.")
    ap.add_argument(
        "--jsonl",
        type=str,
        default="",
        help="Path output JSONL untuk menyimpan eval summary (append mode)."
    )

    ap.add_argument("--seeds", type=str, default="", help="Comma-separated seed list. Contoh: 10,11,12,13,14. Kalau kosong, pakai seed+ep.")
    ap.add_argument("--jsonl_path", type=str, default="", help="Append logs ke JSONL (per-episode + summary).")
    ap.add_argument("--run_name", type=str, default="eval", help="Nama run untuk ditulis ke JSONL.")
    ap.add_argument("--overwrite_jsonl", action="store_true", help="Kalau true, hapus jsonl_path dulu sebelum append.")
    # comparison-method selection
    ap.add_argument(
        "--composite_ids",
        type=str,
        default="",
        help="Comma-separated composite method ids. Contoh: 1,2,3",
    )
    ap.add_argument(
        "--gp_ids",
        type=str,
        default="",
        help="Comma-separated GP-derived method ids. Contoh: 1,4",
    )
    ap.add_argument(
        "--run_all_composite",
        action="store_true",
        help="Jalankan semua composite methods (E1).",
    )
    ap.add_argument(
        "--run_all_gp",
        action="store_true",
        help="Jalankan semua GP-derived methods (E2).",
    )
    ap.add_argument(
        "--run_ppo",
        action="store_true",
        help="Kalau diaktifkan, jalankan PPO evaluation. Default: PPO tidak dijalankan.",
    )

    # legacy arg (biar tidak error kalau masih dipakai)
    ap.add_argument(
        "--baseline_list",
        type=str,
        default="",
        help="(legacy) tidak dipakai lagi. PPO selalu dijalankan.",
    )
    ap.add_argument(
        "--lambda_fixed",
        type=float,
        default=0.5,
        help="Lambda untuk baseline non-PPO (fixed). Range [0,1]. Default 0.5",
    )
    ap.add_argument(
        "--oa_update_period",
        type=int,
        default=10,
        help="Sample/update PPO OA lambda every C steps; reused in between. Default 10.",
    )
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    env_cfg = load_yaml(args.env)
    energy_cfg = load_yaml(args.energy) if args.energy and os.path.exists(args.energy) else None

    # build env sekali untuk infer dims
    set_seed(args.seed)
    env0 = build_env_from_cfg(env_cfg, energy_cfg, seed=args.seed)
    state0 = ensure_state_dict(env0.reset())
    dims, action_dims = infer_dims_from_state(env0)
    print("dims:", dims)
    print("action_dims:", action_dims)

    # =========================
    # Method execution plan
    # PPO selalu jalan
    # =========================
    composite_ids = _parse_int_list(args.composite_ids)
    gp_ids = _parse_int_list(args.gp_ids)

    method_plan = _build_method_plan(
        composite_ids=composite_ids,
        gp_ids=gp_ids,
        run_all_composite=bool(args.run_all_composite),
        run_all_gp=bool(args.run_all_gp),
        run_ppo=bool(args.run_ppo),
    )

    if len(method_plan) == 0:
        raise ValueError(
            "Tidak ada method yang dipilih. "
            "Aktifkan --run_ppo, atau pilih --composite_ids / --run_all_composite, "
            "atau --gp_ids / --run_all_gp."
        )

    # ============================================================
    # Checkpoint plan
    # ============================================================
    ckpt_paths = _resolve_eval_ckpt_paths(args)

    if bool(args.run_ppo):
        # Empty ckpt_paths means PPO random agents.
        if not ckpt_paths:
            ckpt_paths = [""]
    else:
        # If PPO is not run, checkpoint is irrelevant.
        ckpt_paths = [""]

    print("[CKPT PLAN]", json.dumps(ckpt_paths, indent=2))

    # fixed jsonl handling
    if args.jsonl_path and args.overwrite_jsonl:
        try:
            os.remove(args.jsonl_path)
        except FileNotFoundError:
            pass

    seeds = _parse_seed_list(args.seeds, args.seed, args.episodes)

    all_results: List[Dict[str, Any]] = []
    t0_global = time.time()

    # kumpulkan hasil per method/checkpoint
    method_results_map: Dict[str, List[Dict[str, Any]]] = {}
    method_meta_map: Dict[str, Dict[str, Any]] = {}
    method_time_map: Dict[str, float] = {}


    def _ensure_method_bucket(method_key: str, meta: Dict[str, Any]) -> None:
        if method_key not in method_results_map:
            method_results_map[method_key] = []
            method_meta_map[method_key] = dict(meta)
            method_time_map[method_key] = 0.0


    def _load_ppo_for_checkpoint(ckpt_src: str):
        agents_local = build_agents(dims, action_dims, device=device)
        obs_norm_local = ObsNormalizer(obs_dims=dims, per_agent=True, clip=10.0)
        ckpt_meta_local = {}
        use_obs_norm_local = False

        if ckpt_src:
            try:
                ckpt_obj = torch.load(ckpt_src, map_location=device)
                if isinstance(ckpt_obj, dict):
                    ckpt_meta_local = ckpt_obj.get("meta", {}) or {}
                else:
                    ckpt_meta_local = {}
            except Exception:
                ckpt_meta_local = {}

            if isinstance(ckpt_meta_local, dict) and obs_norm_local is not None:
                st = (
                    ckpt_meta_local.get("obs_norm")
                    or ckpt_meta_local.get("obs_norm_state")
                    or ckpt_meta_local.get("obs_norm_rms")
                )
                if isinstance(st, dict):
                    try:
                        obs_norm_local.load_state_dict(st)
                        use_obs_norm_local = True
                        print(f"[OBS_NORM] loaded from checkpoint: {ckpt_src}")
                    except Exception as e:
                        use_obs_norm_local = False
                        print(f"[OBS_NORM] failed to load state from {ckpt_src}: {e}")

            logs, _ = load_agents_checkpoint_any(
                agents_local,
                ckpt_src,
                device=str(device),
                strict=False,
            )
            print("[CKPT] Loaded agents:", ckpt_src, logs)
        else:
            print("[CKPT] No checkpoint provided: PPO uses random agents.")

        return agents_local, obs_norm_local, ckpt_meta_local, use_obs_norm_local


    # ============================================================
    # Execution order:
    # for each checkpoint -> for each seed -> for each method
    # ============================================================
    for ckpt_src in ckpt_paths:
        ckpt_src = str(ckpt_src or "")
        ckpt_tag = _ckpt_tag(ckpt_src)

        print("\n" + "=" * 80)
        print(f"[CKPT START] tag={ckpt_tag} path={ckpt_src}")
        print("=" * 80)

        agents = None
        obs_norm = None
        ckpt_meta = {}
        use_obs_norm = False

        if bool(args.run_ppo):
            agents, obs_norm, ckpt_meta, use_obs_norm = _load_ppo_for_checkpoint(ckpt_src)

        for ep, ep_seed in enumerate(seeds):
            print(f"\n=== CKPT {ckpt_tag} | SEED {ep_seed} (episode {ep}) ===")

            for spec in method_plan:
                kind = str(spec["kind"])
                base_method_name = str(spec["name"])
                method_id = spec.get("method_id", None)

                # With multiple checkpoints, separate result buckets by checkpoint.
                if len(ckpt_paths) > 1:
                    method_name = f"{base_method_name}__{ckpt_tag}"
                else:
                    method_name = base_method_name

                run_tag = f"{args.run_name}/{method_name}"

                _ensure_method_bucket(
                    method_name,
                    {
                        "kind": kind,
                        "method_id": method_id,
                        "run_tag": run_tag,
                        "base_method_name": base_method_name,
                        "ckpt": ckpt_src,
                        "ckpt_tag": ckpt_tag,
                        "use_obs_norm": bool(use_obs_norm),
                    },
                )

                t0 = time.time()

                set_seed(int(ep_seed))
                env = build_env_from_cfg(env_cfg, energy_cfg, seed=int(ep_seed))

                if kind == "ppo":
                    if agents is None:
                        raise RuntimeError("PPO method requested but agents are not initialized.")

                    res = run_episode(
                        env,
                        agents,
                        device=device,
                        deterministic=bool(args.deterministic),
                        max_steps=args.max_steps,
                        obs_norm=obs_norm,
                        oa_update_period=args.oa_update_period,
                    )

                elif kind == "composite":
                    res = run_episode_composite_pdr(
                        env,
                        method_id=int(method_id),
                        lambda_fixed=float(args.lambda_fixed),
                        max_steps=args.max_steps,
                    )

                elif kind == "gp":
                    res = run_episode_gp_derived(
                        env,
                        method_id=int(method_id),
                        lambda_fixed=float(args.lambda_fixed),
                        max_steps=args.max_steps,
                    )

                else:
                    raise ValueError(f"Unknown method kind: {kind}")

                dt = time.time() - t0
                method_time_map[method_name] += float(dt)

                # enrich record
                res["episode"] = int(ep)
                res["seed"] = int(ep_seed)
                res["deterministic"] = bool(args.deterministic)
                res["ckpt"] = str(ckpt_src or "")
                res["ckpt_tag"] = str(ckpt_tag)
                res["run_name"] = str(run_tag)
                res["baseline"] = str(method_name)
                res["method_base_name"] = str(base_method_name)
                res["method_kind"] = str(kind)
                if method_id is not None:
                    res["method_id"] = int(method_id)
                res["ts"] = _now_iso()

                method_results_map[method_name].append(res)
                all_results.append(res)

                print(
                    f"[ckpt {ckpt_tag} | seed {ep_seed} | {method_name}] "
                    f"steps={res['steps']} final_t={res['final_t']:.2f} "
                    f"E_cum={res['final_E_cum']:.3f} "
                    f"done_jobs={res['done_jobs']} done={res['done']} "
                    f"ttc={res.get('ttc_final', 0.0):.3f}"
                )

                if args.jsonl_path:
                    _jsonl_append(args.jsonl_path, {"type": "episode", **res})

    # ============================================================
    # summary per method/checkpoint bucket
    # ============================================================
    for method_name, results in method_results_map.items():
        meta0 = method_meta_map.get(method_name, {}) or {}
        kind = str(meta0.get("kind", "unknown"))
        method_id = meta0.get("method_id", None)
        run_tag = str(meta0.get("run_tag", f"{args.run_name}/{method_name}"))
        ckpt_src = str(meta0.get("ckpt", ""))
        ckpt_tag = str(meta0.get("ckpt_tag", ""))

        dt = float(method_time_map.get(method_name, 0.0))
        summ = summarize(results)

        summ_rec = {
            "type": "summary",
            "run_name": str(run_tag),
            "baseline": str(method_name),
            "method_base_name": str(meta0.get("base_method_name", method_name)),
            "method_kind": str(kind),
            "method_id": (None if method_id is None else int(method_id)),
            "episodes": int(len(results)),
            "seed_base": int(args.seed),
            "seeds": [int(s) for s in seeds],
            "deterministic": bool(args.deterministic),
            "ckpt": str(ckpt_src or ""),
            "ckpt_tag": str(ckpt_tag or ""),
            "use_obs_norm": bool(meta0.get("use_obs_norm", False)),
            "elapsed_sec": float(dt),
            "ts": _now_iso(),
            "lambda_fixed": float(args.lambda_fixed) if kind != "ppo" else None,
            **summ,
        }

        print("\n=== SUMMARY:", method_name, "===")
        print(json.dumps(summ, indent=2))

        if args.jsonl_path:
            _jsonl_append(args.jsonl_path, summ_rec)
            print(f"[INFO] appended jsonl: {args.jsonl_path}")

    dt_global = time.time() - t0_global
    print(f"\n[DONE] all baselines finished in {dt_global:.2f}s")

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2)
        print(f"[INFO] saved json: {args.out_json}")

    if args.out_csv:
        save_csv(args.out_csv, all_results)
        print(f"[INFO] saved csv: {args.out_csv}")


if __name__ == "__main__":
    main()

