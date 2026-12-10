import numpy as np
import copy
import heapq
import itertools
import time
from typing import Dict, Tuple, Any, List, Optional

# from utils import metrics
from .event_manager import EventManager
from .reward_builder import RewardBuilder, RewardConfig
from .decoder import ActionDecoder
from .state_builder import StateBuilder


def _get_layout_loc(cfg: dict, key: str, default: int) -> int:
    layout = cfg.get("layout", {}) if isinstance(cfg, dict) else {}
    v = layout.get(key, default)
    try:
        return int(v)
    except Exception:
        return int(default)

class DFJSPEnv:
    """
    Dynamic Flexible Job Shop Scheduling Environment with AGVs
    Event-driven simulation environment
    """

    def __init__(
        self,
        jobs: Dict,
        machines: Dict,
        agvs: Dict,
        transport_time_matrix: np.ndarray,
        config: Dict
    ):
        """
        Parameters
        ----------
        jobs : dict
            Job & operation definitions
        machines : dict
            Machine definitions
        agvs : dict
            AGV definitions
        transport_time_matrix : np.ndarray
            Transportation time between locations
        config : dict
            Global parameters (energy coeff, normalization stats, etc.)
        """

        self.jobs = jobs
        self.machines = machines
        self.agvs = agvs
        self.TTM = transport_time_matrix
        self.transport_time_matrix = transport_time_matrix 
        self.config = config
        self.debug = self.config.get("debug", {})
        self.debug.setdefault("enable_breakdown_final_safety_sweep", False)
        self.debug.setdefault("enable_final_transport_machine_cleanup", False)
        self.debug.setdefault("enable_stale_agv_auto_repair", False)
        self.debug.setdefault("enable_faulty_process_start_auto_delay", False)
        self.debug.setdefault("debug_faulty_process_start_warning", False)
        self.debug.setdefault("debug_breakdown_release_probe", False)

        # ==========================================================
        # NORMALIZATION CONSTANT FOR DELTA EWT
        # ==========================================================

        self.total_processing_time = 0.0

        for job in self.jobs.values():
            for op in job["operations"]:
                pt_map = op["proc_time"]

                if len(pt_map) > 0:
                    # gunakan mean processing time kandidat mesin
                    self.total_processing_time += sum(pt_map.values()) / len(pt_map)

        # denominator untuk normalisasi delta EWT
        self.ewt_norm_denom = float(self.total_processing_time + 1e-6)

        # RNG untuk disturbance (breakdown/repair, fuzzy transport, dll)
        seed = None
        try:
            seed = int((self.config or {}).get("seed", 0))
        except Exception:
            seed = 0
        self.rng = np.random.default_rng(seed)

        # breakdown params (diisi saat reset)
        self._bd_Ag = 0.0
        self._bd_MTTR = 0.0
        self._bd_MTBF = 0.0

        self.event_queue = []
        self._event_counter = itertools.count()  # untuk tie-breaking di heapq
        self._evt_seq = 0 
        # time unit (optional)
        sim_cfg = self.config.get("simulation", {}) if isinstance(self.config, dict) else {}
        self.time_unit = sim_cfg.get("time_unit", "sec")
        
        # ambil lokasi dari layout (env.yaml)
        self.finished_area_loc = int(self.config.get("finished_area_loc", 21))
        self.raw_area_loc      = int(self.config.get("raw_area_loc", 20))
        self.agv_area_loc      = int(self.config.get("agv_area_loc", 22))

        # disturbance config (optional) - from env.yaml: transport.fluctuation_*
        tr_cfg = self.config.get("transport", {}) if isinstance(self.config, dict) else {}
        fluct_prob = float(tr_cfg.get("fluctuation_prob", 0.1)) if isinstance(tr_cfg, dict) else 0.0

        amp = (0.0, 0.0)
        if isinstance(tr_cfg, dict):
            v = tr_cfg.get("fluctuation_amp_range", (0.0, 0.1))
            if isinstance(v, (list, tuple)) and len(v) >= 2:
                amp = (float(v[0]), float(v[1]))

        seed0 = self.config.get("seed", None) if isinstance(self.config, dict) else None

        # ---------------- Disturbance: job rework (optional) ----------------
        dist_cfg = self.config.get("disturbance", {}) if isinstance(self.config, dict) else {}
        # allow both nested and flat keys
        rework_prob_raw = dist_cfg.get(
            "job_rework_prob",
            dist_cfg.get("job_rework_prob_choices", self.config.get("job_rework_prob_choices", []))
        )

        if isinstance(rework_prob_raw, (list, tuple)):
            rework_prob = float(rework_prob_raw[0]) if len(rework_prob_raw) > 0 else 0.0
        else:
            rework_prob = float(rework_prob_raw)
        rework_max_times = int(dist_cfg.get("rework_max_times", self.config.get("rework_max_times", 1)))
        rework_mode = str(dist_cfg.get("rework_mode", self.config.get("rework_mode", "repeat_last_op")))
        rework_delay = float(dist_cfg.get("rework_delay", self.config.get("rework_delay", 0.0)))

        self.event_manager = EventManager(
            jobs=self.jobs,
            machines=self.machines,
            agvs=self.agvs,
            transport_time_matrix=self.transport_time_matrix,
            event_queue=self.event_queue,
            finished_area_loc=self.finished_area_loc,
            fluctuation_prob=fluct_prob,
            fluctuation_amp_range=amp,

            # rework disturbance
            rework_prob=rework_prob,
            rework_max_times=rework_max_times,
            rework_mode=rework_mode,
            rework_delay=rework_delay,

            rng=self.rng,
            event_counter=self._event_counter,
        )

        # ---------------- Reward / objective config ----------------
        # Robust reading:
        # - prefer nested config["reward"]
        # - fallback to flat keys in self.config
        reward_cfg_src = {}
        if isinstance(self.config, dict):
            reward_cfg_src.update(self.config)
            reward_nested = self.config.get("reward", {})
            if isinstance(reward_nested, dict):
                reward_cfg_src.update(reward_nested)

        # Robust energy normalization reference:
        # priority:
        # 1) explicit E_ref
        # 2) normalization.energy_baseline_expected
        # 3) energy.normalization.energy_baseline_expected
        norm_cfg = self.config.get("normalization", {}) if isinstance(self.config, dict) else {}
        if not isinstance(norm_cfg, dict):
            norm_cfg = {}

        energy_cfg_top = self.config.get("energy", {}) if isinstance(self.config, dict) else {}
        if not isinstance(energy_cfg_top, dict):
            energy_cfg_top = {}

        energy_norm_cfg = energy_cfg_top.get("normalization", {})
        if not isinstance(energy_norm_cfg, dict):
            energy_norm_cfg = {}

        self.energy_baseline_expected = float(
            reward_cfg_src.get(
                "E_ref",
                norm_cfg.get(
                    "energy_baseline_expected",
                    energy_norm_cfg.get("energy_baseline_expected", 10000.0),
                ),
            )
        )
        if self.energy_baseline_expected <= 0:
            self.energy_baseline_expected = 10000.0

        self.reward_builder = RewardBuilder(
            RewardConfig(
                eps=float(reward_cfg_src.get("eps", 1e-8)),

                # OA scaling
                oa_ttc_scale=float(reward_cfg_src.get("oa_ttc_scale", 5.0)),
                oa_energy_scale=float(reward_cfg_src.get("oa_energy_scale", 1.0)),
                oa_reward_clip=float(reward_cfg_src.get("oa_reward_clip", 0.0)),

                # shared reward scaling
                shared_ttc_scale=float(reward_cfg_src.get("shared_ttc_scale", 5.0)),
                shared_itm_scale=float(reward_cfg_src.get("shared_itm_scale", 10.0)),
                shared_energy_scale=float(reward_cfg_src.get("shared_energy_scale", 1.0)),
                shared_reward_clip=float(reward_cfg_src.get("shared_reward_clip", 0.0)),
            )
        )

        if bool(reward_cfg_src.get("debug_reward_scale", False)):
            print(
                "[DBG] RewardConfig:",
                "oa_ttc_scale=", self.reward_builder.cfg.oa_ttc_scale,
                "oa_energy_scale=", self.reward_builder.cfg.oa_energy_scale,
                "shared_ttc_scale=", self.reward_builder.cfg.shared_ttc_scale,
                "shared_itm_scale=", self.reward_builder.cfg.shared_itm_scale,
                "shared_energy_scale=", self.reward_builder.cfg.shared_energy_scale,
                "energy_baseline_expected=", self.energy_baseline_expected,
            )
        
        # decoder (kompatibel untuk versi lama/baru)
        try:
            # versi lama: ActionDecoder(env, config)
            self.decoder = ActionDecoder(env=self, config=self.config)
        except TypeError:
            try:
                # versi baru: ActionDecoder(config)
                self.decoder = ActionDecoder(self.config)
            except TypeError:
                # versi baru alternatif: ActionDecoder(config=...)
                self.decoder = ActionDecoder(config=self.config)
        self.state_builder = StateBuilder(self)

        # --- simulation clock ---
        self.t = 0.0

        # --- bookkeeping ---
        self.done = False

        # reward bookkeeping
        self.prev_total_EWT = 0.0      # untuk TS/MS/AS (shared reward)
        self.prev_total_ETWT = 0.0     # untuk OA
        self.prev_TTC = 0.0
        self.prev_E_norm = 0.0

        # energy
        self.E_cum = 0.0

        # paper-style cumulative ITM for dense action-step reward
        self.ITM_cum = 0.0

        # reward baselines for action-step delta reward
        self.prev_E_cum_reward = 0.0
        self.prev_ITM_cum_reward = 0.0

        # ---- energy breakdown (cumulative) ----
        self.E_breakdown_cum = {
            "machine_run": 0.0,
            "machine_idle": 0.0,
            "agv_move": 0.0,
            "agv_idle": 0.0,
        }

        self.energy_step_log = []

        # state cache
        self.state = None

        self._jobs_init = copy.deepcopy(jobs)
        self._machines_init = copy.deepcopy(machines)
        self._agvs_init = copy.deepcopy(agvs)

        self.strict_action_index = bool(self.config.get("strict_action_index", False))
        # === CACHE FLAG FOR SURROGATE METRICS ===
        self._need_metric_refresh = True
        self.event_manager.env = self

        # sanity check TTM size
        if hasattr(self.transport_time_matrix, "shape"):
            n = self.transport_time_matrix.shape[0]
            if self.transport_time_matrix.shape[0] != self.transport_time_matrix.shape[1]:
                raise ValueError(f"TTM must be square, got {self.transport_time_matrix.shape}")
            if n < 1:
                raise ValueError("TTM invalid shape.")

    # ============================================================
    # Core API (Gym-like)
    # ============================================================

    def reset(self) -> Dict[str, Any]:
        """
        Reset environment to initial state.

        Notes:
        - Ensures bookkeeping metrics (prev_*) are computed AFTER resetting state.
        - Supports optional regeneration if self.config["_instance_generator"] is provided (callable).
        """

        # -----------------------
        # 0) optional regenerate
        # -----------------------
        gen = self.config.get("_instance_generator", None)
        if callable(gen):
            # gen() must return: jobs, machines, agvs, TTM, cfg
            # cfg can be merged config; we'll keep self.config as returned cfg
            jobs, machines, agvs, TTM, cfg = gen()
            self._jobs_init = copy.deepcopy(jobs)
            self._machines_init = copy.deepcopy(machines)
            self._agvs_init = copy.deepcopy(agvs)
            self.TTM = TTM
            self.transport_time_matrix = TTM
            self.config = cfg

            # update event manager static refs
            self.event_manager.TTM = self.TTM
            self.finished_area_loc = int(self.config.get("finished_area_loc", 21))
            self.raw_area_loc      = int(self.config.get("raw_area_loc", 20))
            self.agv_area_loc      = int(self.config.get("agv_area_loc", 22))
            self.event_manager.finished_area_loc = self.finished_area_loc

            # update decoder config reference (kalau decoder butuh config)
            self.decoder.config = self.config

        # -----------------------
        # 1) reset clocks & flags
        # -----------------------
        self.t = 0.0
        self.done = False

        # -----------------------
        # 2) reset energy counters
        # -----------------------
        self.E_cum = 0.0
        self.ITM_cum = 0.0

        self.prev_E_cum_reward = 0.0
        self.prev_ITM_cum_reward = 0.0

        self.E_breakdown_cum = {
            "machine_run": 0.0,
            "machine_idle": 0.0,
            "agv_move": 0.0,
            "agv_idle": 0.0,
        }
        self.energy_step_log = []

        # -----------------------
        # 3) reset state (deepcopy)
        # -----------------------
        self.event_queue.clear()
        self._evt_seq = 0

        self.jobs = copy.deepcopy(self._jobs_init)
        self.machines = copy.deepcopy(self._machines_init)
        self.agvs = copy.deepcopy(self._agvs_init)

        # relink event manager refs
        self.event_manager.jobs = self.jobs
        self.event_manager.machines = self.machines
        self.event_manager.agvs = self.agvs
        self.event_manager.event_queue = self.event_queue

        # --------------------------------------------------
        # Literal paper trackers for RTP reconstruction
        # FTPT: finished processing time per operation
        # FTDLT: finished delivery time per logistics leg
        # leg count = N_ops + 1
        # --------------------------------------------------
        for jid, job in self.jobs.items():
            ops = job.get("operations", []) or []
            n_ops = len(ops)

            # finished trackers (literal paper progress)
            job["_ftpt_by_op"] = [0.0 for _ in range(n_ops)]
            job["_ftdlt_by_leg"] = [0.0 for _ in range(n_ops + 1)]

            # target trackers (literal paper totals)
            job["_tpt_by_op"] = [None for _ in range(n_ops)]
            job["_tdlt_by_leg"] = [None for _ in range(n_ops + 1)]

            # --------------------------------------------------
            # NEW: per-op activation bookkeeping
            # --------------------------------------------------
            job["_active_task_ops"] = set()              # op yang sudah dipilih & belum selesai
            job["_assigned_machine_by_op"] = {}          # op_id -> machine_id
            job["_assigned_agv_by_op"] = {}              # op_id -> agv_id
            job["_processing_op_id"] = None              # op yang sedang diproses sekarang
            job["_reopened_frontier_op"] = None

            # actual chosen machine per op (if decided)
            job["_machine_of_op"] = [None for _ in range(n_ops)]

        # --- PATCH: init real-time machine utilization tracking ---
        for m in self.machines.values():
            m["busy_time"] = 0.0
            m["last_start_time"] = None
            m["utilization"] = 0.0
        
        for a in self.agvs.values():
            a.setdefault("task_list", [])
            a["task_list"] = []

        sim_cfg = self.config.get("simulation", {}) if isinstance(self.config, dict) else {}
        self.time_unit = sim_cfg.get("time_unit", "sec")

        # safety: clamp current_op
        for jid, job in self.jobs.items():
            ops = job.get("operations", [])
            if len(ops) == 0:
                job["done"] = True
                job["current_op"] = 0
                continue

            job["current_op"] = int(job.get("current_op", 0))
            if job["current_op"] < 0:
                job["current_op"] = 0
            if job["current_op"] >= len(ops):
                job["current_op"] = len(ops)

            # ensure required keys exist (robustness)
            job.setdefault("done", False)
            job.setdefault("completion_time", 0.0)
            job.setdefault("in_transit", False)

        self._init_machine_breakdown_schedule()

        # ------------------------------------------------------------
        # schedule new job arrivals (future_jobs dibuat oleh instance_generator)
        # ------------------------------------------------------------
        # pastikan queue bersih untuk episode baru (kalau belum ada di reset kamu, aman tetap)
        # self.event_queue.clear()

        self.future_jobs = copy.deepcopy(self.config.get("future_jobs", [])) if isinstance(self.config, dict) else []
        for j in self.future_jobs:
            if not isinstance(j, dict):
                continue
            t_arr = float(j.get("arrival_time", 0.0))

            # event job_arrival membawa payload job
            self._push_event({
                "time": t_arr,
                "type": "job_arrival",
                "job": j,
            })

        # rapikan urutan event berdasarkan time
        def _event_time(e) -> float:
            # support dict event: {"time": ...}
            if isinstance(e, dict):
                return float(e.get("time", 0.0))
            # support tuple event: (t, event_dict) OR (t, ..., event_dict)
            if isinstance(e, (tuple, list)) and len(e) > 0:
                # kalau bentuk (t, dict)
                if len(e) >= 2 and isinstance(e[1], dict):
                    return float(e[0])
                # kalau dict ada di elemen terakhir
                if isinstance(e[-1], dict) and "time" in e[-1]:
                    return float(e[-1].get("time", 0.0))
                # fallback: elemen pertama dianggap time
                try:
                    return float(e[0])
                except Exception:
                    return 0.0
            return 0.0

        # ... di dalam reset()
        self.event_queue.sort(key=_event_time)

        # safety: pastikan event_manager menunjuk dict jobs yang sama
        self.event_manager.jobs = self.jobs

        # -----------------------
        # 4) refresh standardized surrogate metrics + build pools & state
        # -----------------------
        self.refresh_surrogate_metrics()
        self.task_pool = self.build_task_pool()
        self.state = self._build_state()

        # -----------------------
        # 5) set reward baselines (AFTER reset)
        # -----------------------
        self.prev_total_EWT = self._compute_total_EWT()
        self.prev_total_ETWT = self._compute_total_ETWT()
        self.prev_TTC = self._compute_TTC()
        self.prev_E_norm = 0.0
        self.prev_E_cum_reward = float(self.E_cum)
        self.prev_ITM_cum_reward = float(self.ITM_cum)

        # force refresh setelah reset
        self._need_metric_refresh = True

        self._prev_E_cum_audit = float(self.E_cum)
        self._last_info_metrics_audit = {
            "num_done_jobs": int(sum(1 for j in self.jobs.values() if j.get("done", False)))
        }

        return self.state

    def _zero_rewards(self) -> Dict[str, float]:
        return {"OA": 0.0, "TS": 0.0, "MS": 0.0, "AS": 0.0}

    def _compute_action_step_rewards(
        self,
        prev_EWT: float,
        prev_ETWT: float,
        prev_TTC: float,
        prev_E_cum_reward: float,
        prev_ITM_cum_reward: float,
        lambda_t: float,
    ):
        """
        Dense action-step reward.

        Reward is computed from metric deltas between:
            before env.step(action)
        and
            after env.step(action)

        This works both for:
        - same timestamp decision drain
        - normal time advance

        Important:
        - EWT can change even when simulation time is unchanged.
        - ITM and energy are treated using the same delta mechanism.
        They naturally become zero during same timestamp if cumulative
        ITM/Energy does not change.
        """

        curr_EWT = float(self._compute_total_EWT())
        curr_ETWT = float(self._compute_total_ETWT())
        curr_TTC = float(self._compute_TTC())

        curr_E_cum_reward = float(getattr(self, "E_cum", 0.0))
        curr_ITM_cum_reward = float(getattr(self, "ITM_cum", 0.0))

        # Shared reward: positive if estimated weighted tardiness improves.
        delta_EWT = float(prev_EWT) - float(curr_EWT)

        # Kept for bookkeeping/audit. Current reward builder still uses EWT.
        delta_ETWT = float(curr_ETWT) - float(prev_ETWT)

        delta_TTC = float(curr_TTC) - float(prev_TTC)

        # Treat energy and ITM exactly like dense deltas.
        # For same timestamp, these usually become zero naturally.
        delta_E_raw = float(curr_E_cum_reward) - float(prev_E_cum_reward)
        delta_ITM = float(curr_ITM_cum_reward) - float(prev_ITM_cum_reward)

        delta_E_norm = self._normalize_energy(float(delta_E_raw))

        # Keep current convention: EWT is not divided by ewt_norm_denom.
        delta_ewt_norm = float(delta_EWT)

        rewards = self.reward_builder.compute_all_rewards(
            delta_ewt_norm=delta_ewt_norm,
            delta_energy_norm=float(delta_E_norm),
            lambda_t=float(lambda_t),
            itm_penalty=float(delta_ITM),
        )

        # Update reward baselines every action step to avoid double count.
        self.prev_total_EWT = float(curr_EWT)
        self.prev_total_ETWT = float(curr_ETWT)
        self.prev_TTC = float(curr_TTC)
        self.prev_E_norm += float(delta_E_norm)
        self.prev_E_cum_reward = float(curr_E_cum_reward)
        self.prev_ITM_cum_reward = float(curr_ITM_cum_reward)

        reward_info = {
            "curr_EWT": float(curr_EWT),
            "curr_ETWT": float(curr_ETWT),
            "curr_TTC": float(curr_TTC),
            "delta_EWT": float(delta_EWT),
            "delta_ETWT": float(delta_ETWT),
            "delta_TTC": float(delta_TTC),
            "delta_E": float(delta_E_raw),
            "delta_E_norm": float(delta_E_norm),
            "delta_ITM": float(delta_ITM),
        }

        return rewards, reward_info

    def _same_timestamp_decision_ready_after_apply(self, t_prev: float) -> bool:
        """
        Same-timestamp drain rule:
        after ONE dispatch is applied, if time has not advanced yet and
        paper decision predicate is still true, then current timestamp is
        still a valid decision point.

        We intentionally keep this as a pure re-check of state predicate,
        not an event advance.
        """
        try:
            if float(self.t) != float(t_prev):
                return False
        except Exception:
            return False

        return bool(self._paper_decision_ready())

    def _run_decision_point_audits(self, tag_prefix: str = "decision_point") -> None:
        """
        Run all decision-point audits in one place.
        This is used both for:
        - same-timestamp drain decision point
        - post-advance external decision point
        """

        # ============================================================
        # Stage-2 audit: lifecycle state audit at decision point only
        # ============================================================
        if bool(self.debug.get("audit_lifecycle_decision", False)):
            lifecycle_rep = self._audit_lifecycle_states()
            if lifecycle_rep["total_issues"] > 0:
                self._print_lifecycle_audit(tag=f"{tag_prefix}:lifecycle_decision")
                if bool(self.debug.get("raise_on_lifecycle_error", False)):
                    raise RuntimeError(
                        f"Lifecycle audit failed at decision point t={self.t} "
                        f"issues={lifecycle_rep['problems']}"
                    )
            elif bool(self.debug.get("debug_lifecycle_summary", False)):
                self._print_lifecycle_audit(tag=f"{tag_prefix}:lifecycle_decision")

        # ============================================================
        # Stage-3 audit: task_pool correctness / eligibility audit
        # ============================================================
        if bool(self.debug.get("audit_task_pool_eligibility", False)):
            tp_rep = self._audit_task_pool_eligibility()
            if tp_rep["total_issues"] > 0:
                self._print_task_pool_eligibility_audit(tag=f"{tag_prefix}:task_pool_eligibility")
                if bool(self.debug.get("raise_on_task_pool_eligibility_error", False)):
                    raise RuntimeError(
                        f"Task-pool eligibility audit failed at decision point t={self.t} "
                        f"issues={tp_rep['problems']}"
                    )
            elif bool(self.debug.get("debug_task_pool_eligibility_summary", False)):
                self._print_task_pool_eligibility_audit(tag=f"{tag_prefix}:task_pool_eligibility")

        # ============================================================
        # Stage-4 audit: rework lifecycle audit
        # ============================================================
        if bool(self.debug.get("audit_rework_lifecycle", False)):
            rw_rep = self._audit_rework_lifecycle()
            if rw_rep["total_issues"] > 0:
                self._print_rework_lifecycle_audit(tag=f"{tag_prefix}:rework_lifecycle")
                if bool(self.debug.get("raise_on_rework_lifecycle_error", False)):
                    raise RuntimeError(
                        f"Rework lifecycle audit failed at decision point t={self.t} "
                        f"issues={rw_rep['problems']}"
                    )
            elif bool(self.debug.get("debug_rework_lifecycle_summary", False)):
                self._print_rework_lifecycle_audit(tag=f"{tag_prefix}:rework_lifecycle")

        # ============================================================
        # Stage-5 audit: breakdown / repair lifecycle audit
        # ============================================================
        if bool(self.debug.get("audit_breakdown_repair_lifecycle", False)):
            bd_rep = self._audit_breakdown_repair_lifecycle()
            if bd_rep["total_issues"] > 0:
                self._print_breakdown_repair_audit(tag=f"{tag_prefix}:breakdown_repair")
                if bool(self.debug.get("raise_on_breakdown_repair_error", False)):
                    raise RuntimeError(
                        f"Breakdown/repair lifecycle audit failed at decision point t={self.t} "
                        f"issues={bd_rep['problems']}"
                    )
            elif bool(self.debug.get("debug_breakdown_repair_summary", False)):
                self._print_breakdown_repair_audit(tag=f"{tag_prefix}:breakdown_repair")

        # ============================================================
        # Stage-6 audit: healthy machine queue stall / real-time attrs
        # ============================================================
        if bool(self.debug.get("audit_machine_queue_stall", False)):
            mq_rep = self._audit_machine_queue_stall()

            # ============================================================
            # Self-heal impossible machine state:
            # healthy busy machine without any process event.
            # ============================================================
            repaired_any = False
            for item in mq_rep["problems"].get("healthy_busy_machine_without_process_event", []):
                mid = self._norm_machine_id(item.get("machine_id", None))
                if mid is None:
                    continue
                try:
                    repaired = self._repair_busy_machine_without_process_event(
                        machine_id=mid,
                        current_time=float(self.t),
                    )
                    repaired_any = repaired_any or repaired
                except Exception as e:
                    print(
                        "[DBG repair_busy_machine_without_process_event_exception]",
                        "machine_id=", mid,
                        "err=", repr(e),
                    )

            # re-audit after repair
            if repaired_any:
                mq_rep = self._audit_machine_queue_stall()

            if mq_rep["total_issues"] > 0:
                self._print_machine_queue_stall_audit(tag=f"{tag_prefix}:machine_queue_stall")
                if bool(self.debug.get("raise_on_machine_queue_stall_error", False)):
                    raise RuntimeError(
                        f"Machine queue stall audit failed at decision point t={self.t} "
                        f"issues={mq_rep['problems']}"
                    )
            elif bool(self.debug.get("debug_machine_queue_stall_summary", False)):
                self._print_machine_queue_stall_audit(tag=f"{tag_prefix}:machine_queue_stall")

        # ============================================================
        # Stage-7 audit: metrics / objective consistency
        # ============================================================
        if bool(self.debug.get("audit_metrics_objective_consistency", False)):
            mo_rep = self._audit_metrics_objective_consistency()
            if mo_rep["total_issues"] > 0:
                self._print_metrics_objective_audit(tag=f"{tag_prefix}:metrics_objective")
                if bool(self.debug.get("raise_on_metrics_objective_error", False)):
                    raise RuntimeError(
                        f"Metrics/objective audit failed at decision point t={self.t} "
                        f"issues={mo_rep['problems']}"
                    )
            elif bool(self.debug.get("debug_metrics_objective_summary", False)):
                self._print_metrics_objective_audit(tag=f"{tag_prefix}:metrics_objective")

    def step(self, action: Dict):
        assert not self.done

        # decision-point start time (untuk ITM aktual)
        t_step0 = time.time()
        t_decision_prev = float(getattr(self, "t", 0.0))

        required_keys = {"job_id", "op_id", "machine_id", "agv_id"}

        missing = [k for k in required_keys if k not in action]
        if missing:
            raise RuntimeError(
                f"env.step() expects final decoded action only. "
                f"Missing keys={missing}. Got keys={list(action.keys())}."
            )

        if action.get("job_id") is None:
            raise RuntimeError("job_id cannot be None for final decoded action.")

        if action.get("op_id") is None:
            raise RuntimeError("op_id cannot be None for final decoded action.")

        if action.get("agv_id") is None:
            raise RuntimeError("agv_id cannot be None for final decoded action.")

        decoded = action

        # ensure format konsisten
        decoded["job_id"] = None if decoded.get("job_id") is None else str(decoded["job_id"])
        decoded["op_id"] = None if decoded.get("op_id") is None else int(decoded["op_id"])
        decoded["machine_id"] = None if decoded.get("machine_id") is None else str(decoded["machine_id"])
        decoded["agv_id"] = None if decoded.get("agv_id") is None else str(decoded["agv_id"])
        decoded["lambda"] = float(decoded.get("lambda", 0.5))

        action = decoded

        # ------------------------------------------------------------
        # After this point: action is final decoded action
        # ------------------------------------------------------------
        lambda_t = float(action.get("lambda", 0.5))

        # simpan nilai lama untuk dense action-step reward
        prev_EWT = float(self.prev_total_EWT)
        prev_ETWT = float(self.prev_total_ETWT)
        prev_TTC = float(self.prev_TTC)
        prev_E_norm = float(self.prev_E_norm)

        prev_E_cum_reward = float(getattr(self, "prev_E_cum_reward", self.E_cum))
        prev_ITM_cum_reward = float(getattr(self, "prev_ITM_cum_reward", getattr(self, "ITM_cum", 0.0)))

        # apply decision
        if action.get("agv_id", None) is None:
            raise RuntimeError(
                f"Decoder produced invalid action with agv_id=None at decision point. "
                f"t={self.t} action={action}"
            )

        decision = self._apply_action(action)
        if bool(self.debug.get("audit_after_action", False)):
            rep = self._audit_consistency()
            if rep["total_issues"] > 0:
                self._print_consistency_audit(tag="after_action")
                if bool(self.debug.get("raise_on_consistency_error", False)):
                    raise RuntimeError(f"Consistency audit failed after action at t={self.t}")
        self._need_metric_refresh = True

        # --- guard: kalau tidak ada event terjadwal ---
        if not self.event_queue:
            if all(j.get("done", False) for j in self.jobs.values()):
                self.done = True
                info = {
                    "reason": "all_jobs_done_no_events",
                    "t": float(self.t),
                    "E_cum": float(self.E_cum),
                }
                return self._build_state(), {"OA": 0.0, "TS": 0.0, "MS": 0.0, "AS": 0.0}, True, info

            raise RuntimeError(
                "Event queue empty after apply_action. Decision did not schedule any event "
                f"(t={self.t}, action={action})."
            )
        
        t_after_apply = time.time()

        # ============================================================
        # SAME-TIMESTAMP DECISION DRAIN
        # ------------------------------------------------------------
        # After ONE dispatch is applied, if the paper predicate still holds
        # at the SAME timestamp, do NOT advance time yet.
        #
        # This keeps PPO semantics clean:
        #   1 env.step() = 1 dispatch
        # while allowing multiple dispatches to happen on the same time point.
        #
        # Reward is intentionally zero here; delayed reward will be realized
        # when time actually advances to the next external decision point.
        # ============================================================
        self.task_pool = self.build_task_pool()
        self.state = self._build_state()

        same_timestamp_reopen = self._same_timestamp_decision_ready_after_apply(
            t_decision_prev
        )

        if self.debug.get("debug_decision_point", False):
            print(
                "[DBG decision_reopen_check]",
                "t_prev=", float(t_decision_prev),
                "t_now=", float(self.t),
                "same_timestamp_reopen=", bool(same_timestamp_reopen),
                "task_pool=", len(self.task_pool),
                "idle_agv=", sum(
                    1 for a in self.agvs.values()
                    if (not a.get("busy", False))
                ),
                "decision_type=", decision.get("type", None),
                "machine_id=", decision.get("machine_id", None),
            )

        if same_timestamp_reopen:
            self.done = self._check_done()

            self._run_decision_point_audits(tag_prefix="same_timestamp_drain")

            # ============================================================
            # DEBUG ONLY: same-timestamp reward probe
            # ------------------------------------------------------------
            # This does NOT change reward.
            # It only checks whether EWT changes after each dispatch action
            # even when simulation time does not advance.
            #
            # Two deltas are printed:
            # 1) delta_EWT_from_reward_base:
            #    prev_total_EWT at the beginning of env.step minus current EWT.
            #    This is what would be used by current reward baseline.
            #
            # 2) delta_EWT_step:
            #    previous same-timestamp probe EWT minus current EWT.
            #    This tells whether each action at the same timestamp gives
            #    an incremental EWT change.
            # ============================================================
            if bool(self.debug.get("debug_same_ts_reward_probe", False)):
                try:
                    curr_EWT_probe = float(self._compute_total_EWT())
                except Exception:
                    curr_EWT_probe = float("nan")

                try:
                    prev_EWT_base = float(prev_EWT)
                except Exception:
                    prev_EWT_base = float("nan")

                probe_time = getattr(self, "_same_ts_reward_probe_time", None)
                probe_prev_EWT = getattr(self, "_same_ts_reward_probe_prev_EWT", None)

                # reset probe when entering a new timestamp
                if probe_time is None or abs(float(probe_time) - float(self.t)) > 1e-9:
                    probe_prev_EWT = prev_EWT_base
                    self._same_ts_reward_probe_time = float(self.t)

                try:
                    delta_EWT_from_reward_base = float(prev_EWT_base) - float(curr_EWT_probe)
                except Exception:
                    delta_EWT_from_reward_base = float("nan")

                try:
                    delta_EWT_step = float(probe_prev_EWT) - float(curr_EWT_probe)
                except Exception:
                    delta_EWT_step = float("nan")

                # hypothetical dense reward component only for inspection
                # energy and ITM are zero because time does not advance.
                try:
                    hypothetical_rewards = self.reward_builder.compute_all_rewards(
                        delta_ewt_norm=float(delta_EWT_step),
                        delta_energy_norm=0.0,
                        lambda_t=float(lambda_t),
                        itm_penalty=0.0,
                    )
                except Exception:
                    hypothetical_rewards = {}

                print(
                    "[DBG same_ts_reward_probe]",
                    "t=", float(self.t),
                    "action=", {
                        "job_id": action.get("job_id"),
                        "op_id": action.get("op_id"),
                        "machine_id": action.get("machine_id"),
                        "agv_id": action.get("agv_id"),
                        "lambda": float(lambda_t),
                    },
                    "prev_EWT_base=", prev_EWT_base,
                    "probe_prev_EWT=", probe_prev_EWT,
                    "curr_EWT=", curr_EWT_probe,
                    "delta_EWT_from_reward_base=", delta_EWT_from_reward_base,
                    "delta_EWT_step=", delta_EWT_step,
                    "delta_E=", 0.0,
                    "itm=", 0.0,
                    "hyp_r_TS=", hypothetical_rewards.get("TS", None),
                    "hyp_r_MS=", hypothetical_rewards.get("MS", None),
                    "hyp_r_AS=", hypothetical_rewards.get("AS", None),
                    "task_pool=", len(self.task_pool),
                    "idle_agv=", sum(1 for a in self.agvs.values() if not bool(a.get("busy", False))),
                )

                # update probe-only baseline, NOT reward baseline
                self._same_ts_reward_probe_prev_EWT = float(curr_EWT_probe)

            # Dense action-step reward.
            # ITM and energy are not hard-coded to zero; they are computed
            # as cumulative deltas. In same timestamp, they naturally remain zero.
            rewards, rinfo = self._compute_action_step_rewards(
                prev_EWT=prev_EWT,
                prev_ETWT=prev_ETWT,
                prev_TTC=prev_TTC,
                prev_E_cum_reward=prev_E_cum_reward,
                prev_ITM_cum_reward=prev_ITM_cum_reward,
                lambda_t=lambda_t,
            )

            info = {
                "time": float(self.t),
                "E_cum": float(self.E_cum),
                "decision": decision,
                "last_event_type": None,
                "delta_E": 0.0,
                "itm": 0.0,
                "num_done_jobs": int(sum(1 for j in self.jobs.values() if j.get("done", False))),
                "decision_mode": "same_timestamp_drain",
                "same_timestamp_decision": True,
                "time_advanced": False,
            }

            self._last_info_metrics_audit = dict(info)
            self._prev_E_cum_audit = float(self.E_cum)

            if bool(self.debug.get("debug_dense_reward", False)):
                print(
                    "[DBG dense_reward]",
                    "mode=same_ts",
                    "t=", float(self.t),
                    "delta_EWT=", float(rinfo.get("delta_EWT", 0.0)),
                    "delta_E=", float(rinfo.get("delta_E", 0.0)),
                    "delta_ITM=", float(rinfo.get("delta_ITM", 0.0)),
                    "r_TS=", rewards.get("TS", None),
                    "r_OA=", rewards.get("OA", None),
                )

            return self.state, rewards, bool(self.done), info

        # reset debug-only same timestamp probe when time is about to advance
        if hasattr(self, "_same_ts_reward_probe_prev_EWT"):
            self._same_ts_reward_probe_prev_EWT = None
        if hasattr(self, "_same_ts_reward_probe_time"):
            self._same_ts_reward_probe_time = None

        event_info, delta_E, bd, delta_itm = self._advance_time()
        # === METRIC INVALIDATION (EVENT-BASED) ===
        self._need_metric_refresh = True
        assert event_info is not None

        self._run_decision_point_audits(tag_prefix="post_advance_decision")

        # guard: system only has background machine events left
        if event_info.get("termination_reason", None) == "background_only_idle":
            num_done = int(sum(1 for j in self.jobs.values() if j.get("done", False)))
            num_total = int(len(self.jobs))

            if num_done < num_total:
                self._print_background_only_idle_debug()

                if bool(self.debug.get("raise_on_premature_background_idle", False)):
                    raise RuntimeError(
                        f"Premature background_only_idle termination detected: "
                        f"done_jobs={num_done}/{num_total}, t={self.t}"
                    )

            self.done = True
            info = {
                "time": self.t,
                "E_cum": self.E_cum,
                "decision": decision,
                "last_event_type": event_info.get("event_type", None),
                "delta_E": float(delta_E),
                "itm": float(delta_itm),
                "num_done_jobs": num_done,
                "termination_reason": "background_only_idle",
                "background_idle_diag": self._diagnose_unfinished_jobs() if num_done < num_total else None,
            }
            rewards = {"OA": 0.0, "TS": 0.0, "MS": 0.0, "AS": 0.0}
            return self.state if self.state is not None else self._build_state(), rewards, True, info

        t_after_advance = time.time()

        # energy accumulated during time advance (decision-to-decision)
        self.E_cum += float(delta_E)
        self.ITM_cum = float(getattr(self, "ITM_cum", 0.0)) + float(delta_itm)

        for k in self.E_breakdown_cum:
            self.E_breakdown_cum[k] += float(bd.get(k, 0.0))

        # Dense action-step reward after time advance.
        # Energy and ITM are computed from cumulative deltas, same mechanism
        # as same-timestamp reward.
        rewards, rinfo = self._compute_action_step_rewards(
            prev_EWT=prev_EWT,
            prev_ETWT=prev_ETWT,
            prev_TTC=prev_TTC,
            prev_E_cum_reward=prev_E_cum_reward,
            prev_ITM_cum_reward=prev_ITM_cum_reward,
            lambda_t=lambda_t,
        )

        t_after_reward = time.time()

        if bool(self.debug.get("debug_dense_reward", False)):
            print(
                "[DBG dense_reward]",
                "mode=time_advance",
                "t=", float(self.t),
                "event=", event_info.get("event_type", None),
                "delta_EWT=", float(rinfo.get("delta_EWT", 0.0)),
                "delta_E=", float(rinfo.get("delta_E", 0.0)),
                "delta_ITM=", float(rinfo.get("delta_ITM", 0.0)),
                "r_TS=", rewards.get("TS", None),
                "r_OA=", rewards.get("OA", None),
            )

        # state
        self.task_pool = self.build_task_pool()

        t_after_pool = time.time()
        # # --- DEADLOCK GUARD: no feasible decision and no future events ---
        # if (not getattr(self, "task_pool", None)) and (len(getattr(self, "event_queue", [])) == 0):
        #     self.done = True
        #     info = info if isinstance(info, dict) else {}
        #     info["done"] = True
        #     info["termination_reason"] = "deadlock_no_task_no_event"
        #     # optional: keep current t as final time
        #     info["t"] = float(getattr(self, "t", 0.0))
        #     return self._build_state(), 0.0, True, info

        self.state = self._build_state()
        self.done = self._check_done()

        t_step1 = time.time()
        dt_total = t_step1 - t_step0

        # if dt_total > 0.2:
        #     print(
        #         "[DBG step timing]",
        #         f"total={dt_total:.3f}s",
        #         f"apply={t_after_apply - t_step0:.3f}s",
        #         f"advance={t_after_advance - t_after_apply:.3f}s",
        #         f"reward={t_after_reward - t_after_advance:.3f}s",
        #         f"build_pool={t_after_pool - t_after_reward:.3f}s",
        #     )
        info = {
            "time": self.t,
            "E_cum": self.E_cum,
            "decision": decision,
            "last_event_type": event_info.get("event_type", None),
            "delta_E": float(rinfo.get("delta_E", 0.0)),
            "itm": float(rinfo.get("delta_ITM", 0.0)),
            "delta_EWT": float(rinfo.get("delta_EWT", 0.0)),
            "num_done_jobs": int(sum(1 for j in self.jobs.values() if j.get("done", False))),
        }
        self._last_info_metrics_audit = dict(info)

        if bool(self.debug.get("audit_before_step_return", False)):
            rep = self._audit_consistency()
            if rep["total_issues"] > 0:
                self._print_consistency_audit(tag="before_step_return")
                if bool(self.debug.get("raise_on_consistency_error", False)):
                    raise RuntimeError(f"Consistency audit failed before step return at t={self.t}")
                
        self._prev_E_cum_audit = float(self.E_cum)

        return self.state, rewards, bool(self.done), info

    def _norm_id(self, prefix: str, v):
        """
        Normalize id to string with prefix.
        - None / -1 / "-1" => None (means NO-OP / WAIT)
        - int(0..)-> f"{prefix}{v}"
        - "A0"/"M17"/"J3" -> keep
        """
        if v is None:
            return None
        if v == -1 or v == "-1":
            return None
        if isinstance(v, int):
            return f"{prefix}{v}"
        if isinstance(v, str):
            s = v.strip()
            if s == "" or s == "-1":
                return None
            # kalau sudah ada prefix (A/M/J), biarkan
            if s[0].upper() == prefix.upper():
                return s
            # kalau string angka "0" -> jadi "A0"
            if s.isdigit():
                return f"{prefix}{int(s)}"
            return s
        return None

    def transport_time(self, loc_from: int, loc_to: int) -> float:
        return float(self.TTM[loc_from, loc_to])

    # ============================================================
    # Standardized surrogate metrics: EATP / EWTP / EWT / RT_est
    # ============================================================

    def _resolve_job_key(self, jid: Any):
        s = str(jid).strip()
        if s in self.jobs:
            return s
        digits = "".join(ch for ch in s if ch.isdigit())
        if digits:
            if digits in self.jobs:
                return digits
            jkey = f"J{digits}"
            if jkey in self.jobs:
                return jkey
        return s

    def _resolve_machine_obj_metric(self, mid: Any):
        key = self._norm_machine_id(mid)
        return self.machines.get(key, None) or self.machines.get(mid, None) or self.machines.get(str(mid), None)

    def _resolve_agv_obj_metric(self, aid: Any):
        key = self._norm_agv_id(aid)
        return self.agvs.get(key, None) or self.agvs.get(aid, None) or self.agvs.get(str(aid), None)

    def _proc_time_on_machine(self, job: Dict, op_idx: int, mid: Any) -> float:
        ops = job.get("operations", []) or []
        if op_idx < 0 or op_idx >= len(ops):
            return float("inf")
        pt_map = ops[op_idx].get("proc_time", {}) or {}

        if mid in pt_map:
            return float(pt_map[mid])

        smid = str(mid)
        if smid in pt_map:
            return float(pt_map[smid])

        nmid = self._norm_machine_id(mid)
        if nmid in pt_map:
            return float(pt_map[nmid])

        digits = "".join(ch for ch in smid if ch.isdigit())
        if digits in pt_map:
            return float(pt_map[digits])
        if f"M{digits}" in pt_map:
            return float(pt_map[f"M{digits}"])

        return float("inf")

    def _candidate_machine_keys_for_op(self, job: Dict, op_idx: int, healthy_only: bool = True):
        ops = job.get("operations", []) or []
        if op_idx < 0 or op_idx >= len(ops):
            return []

        pt_map = ops[op_idx].get("proc_time", {}) or {}
        mids = []
        for raw_mid in pt_map.keys():
            mid = self._norm_machine_id(raw_mid)
            mobj = self._resolve_machine_obj_metric(mid)
            if not isinstance(mobj, dict):
                continue
            if healthy_only and bool(mobj.get("faulty", mobj.get("is_faulty", False))):
                continue
            mids.append(mid)

        # fallback: kalau semua healthy candidate kosong, izinkan semua candidate valid
        if (not mids) and healthy_only:
            return self._candidate_machine_keys_for_op(job, op_idx, healthy_only=False)

        return mids

    def _best_final_transport_duration(self, pickup_loc: int) -> float:
        """
        Estimasi durasi minimum untuk final transport ke finished area dari kondisi sekarang.
        """
        finished_loc = int(getattr(self, "finished_area_loc", 21))
        t_now = float(getattr(self, "t", 0.0))

        best = float("inf")
        for aid, a in self.agvs.items():
            a_loc = int(a.get("location", pickup_loc))
            ct_raw = float(a.get("completion_time", t_now))
            wait = max(0.0, ct_raw - t_now) if bool(a.get("busy", False)) else 0.0
            dur = wait + self.transport_time(a_loc, pickup_loc) + self.transport_time(pickup_loc, finished_loc)
            if dur < best:
                best = dur

        if not np.isfinite(best):
            return float(self.transport_time(pickup_loc, finished_loc))
        return float(best)
    
    def _best_delivery_duration_to_machine(self, pickup_loc: int, machine_loc: int) -> float:
        """
        Estimate minimum delivery duration for CURRENT operation:
            min_agv [ wait_agv + agv_to_pickup + pickup_to_machine ]

        Returns duration measured from current env time self.t.
        """
        t_now = float(getattr(self, "t", 0.0))
        best = float("inf")

        for aid, a in self.agvs.items():
            a_loc = int(a.get("location", pickup_loc))

            # use reserved AGV availability if any
            a_ct = float(a.get("completion_time", t_now))
            agv_ready = max(t_now, a_ct)

            dur = (
                (agv_ready - t_now)
                + self.transport_time(a_loc, pickup_loc)
                + self.transport_time(pickup_loc, machine_loc)
            )
            if dur < best:
                best = dur

        if not np.isfinite(best):
            # fallback: assume instant AGV availability, only geometric travel
            return float(self.transport_time(pickup_loc, machine_loc))

        return float(best)
    
    def _agv_cta_put_start_to_pickup(self, agv_id: Any, pickup_loc: int) -> float:
        """
        Time until AGV can start the delivery-part of the selected task:
            CTA_y + PUT_yg

        CTA_y : remaining logistics workload on AGV y
        PUT_yg: travel time from destination of AGV's last task to pickup location of selected task

        This helper is used for task-level EATP reconstruction.
        """
        aid = self._norm_agv_id(agv_id)
        a = self._resolve_agv_obj_metric(aid)
        if not isinstance(a, dict):
            return 0.0

        t_now = float(getattr(self, "t", 0.0))

        # remaining ongoing logistics part
        ct_raw = float(a.get("completion_time", t_now))
        rting = max(0.0, ct_raw - t_now) if bool(a.get("busy", False)) else 0.0

        # destination of AGV's active task
        # Prefer AGV-level task tracker. This is task-level and does not suffer
        # from job-level _last_transport overwrite.
        if bool(a.get("busy", False)):
            last_dest = int(a.get("location", 0))

            active = a.get("_active_transport", None)
            if isinstance(active, dict):
                try:
                    last_dest = int(active.get("dest_loc", last_dest))
                except Exception:
                    pass
            else:
                # Legacy fallback
                for jid2, job2 in self.jobs.items():
                    if not isinstance(job2, dict):
                        continue
                    if not bool(job2.get("in_transit", False)):
                        continue
                    if self._norm_agv_id(job2.get("assigned_agv", None)) != aid:
                        continue
                    last = job2.get("_last_transport", None)
                    if isinstance(last, dict):
                        last_dest = int(last.get("dest_loc", last_dest))
                        break
        else:
            last_dest = int(a.get("location", 0))

        # queued logistics tasks on AGV
        task_list = list(a.get("task_list", []) or [])
        cursor = last_dest
        queued = 0.0

        for task in task_list:
            if not isinstance(task, dict):
                continue

            pu = int(task.get("pickup_loc", task.get("pickup_location", 0)))
            dest_type = str(task.get("dest_type", "machine"))

            if dest_type == "finished":
                dst = int(self.finished_area_loc)
            else:
                mid = self._norm_machine_id(task.get("machine_id", None))
                mobj = self._resolve_machine_obj_metric(mid)
                dst = int(mobj.get("location", 0)) if isinstance(mobj, dict) else 0

            queued += float(self.transport_time(cursor, pu))
            queued += float(self.transport_time(pu, dst))
            cursor = dst

        put = float(self.transport_time(cursor, pickup_loc))
        return float(rting + queued + put)

    def _best_task_service_time_eatp(self, job: Dict, op_idx: int, pickup_loc: int) -> float:
        """
        Paper-literal task-level EATP fallback using average candidate estimate.

        For a processing task not yet concretely assigned:
            EATP_fallback = mean_xk [ TDLT_gxk + TPT_gxk ]

        where:
            TDLT_gxk = loaded delivery time from pickup location to candidate machine xk
            TPT_gxk  = processing time of operation g on machine xk

        Important:
        - This is only a fallback when target machine/leg is not fixed yet.
        - If TDLT/TPT are already fixed, estimate_task_eatp_components()
        should use the fixed literal target values directly.
        - Do NOT include CTA_y or PUT_yg here.
        CTA/PUT belong to AGV real-time attributes, not paper-literal EATP.
        """
        cand_m = self._candidate_machine_keys_for_op(job, op_idx, healthy_only=True)
        if not cand_m:
            cand_m = self._candidate_machine_keys_for_op(job, op_idx, healthy_only=False)

        if not cand_m:
            return 0.0

        vals = []

        for mid in cand_m:
            mobj = self._resolve_machine_obj_metric(mid)
            if not isinstance(mobj, dict):
                continue

            m_loc = int(mobj.get("location", pickup_loc))

            pt = float(self._proc_time_on_machine(job, op_idx, mid))
            if not np.isfinite(pt):
                continue

            delivery = float(self.transport_time(pickup_loc, m_loc))
            val = delivery + pt

            if np.isfinite(val):
                vals.append(float(val))

        if not vals:
            return 0.0

        return float(np.mean(vals))

    def _best_final_task_service_time_eatp(self, pickup_loc: int) -> float:
        """
        Paper-literal EATP fallback for final logistics-only task.

        Final transport has no processing part, so:
            EATP_final = TDLT_final
                    = travel time from pickup location to finished area

        Important:
        - Do NOT include CTA_y or PUT_yg here.
        - The final AGV selection pressure is represented separately by AS attributes.
        """
        finished_loc = int(self.finished_area_loc)
        return float(self.transport_time(int(pickup_loc), finished_loc))

    def _agv_active_dest_loc_metric(self, agv_id) -> int:
        """
        Destination of AGV's currently active logistics task.

        Priority:
        1) AGV-level _active_transport tracker
        2) task-level job["_transport_by_op"] fallback
        3) legacy job["_last_transport"] fallback
        4) current AGV location
        """
        aid = self._norm_agv_id(agv_id)
        a = self._resolve_agv_obj_metric(aid)

        if isinstance(a, dict):
            active = a.get("_active_transport", None)
            if isinstance(active, dict):
                try:
                    return int(active.get("dest_loc", a.get("location", 0)))
                except Exception:
                    pass

        # task-level fallback
        for jid, job in self.jobs.items():
            if not isinstance(job, dict):
                continue

            tr_map = job.get("_transport_by_op", {}) or {}
            if isinstance(tr_map, dict):
                for _, tr in tr_map.items():
                    if not isinstance(tr, dict):
                        continue

                    if self._norm_agv_id(tr.get("agv_id", None)) != aid:
                        continue

                    status = str(tr.get("status", ""))
                    if status not in {"pickup", "loaded", "delivering"}:
                        continue

                    try:
                        return int(tr.get("dest_loc", 0))
                    except Exception:
                        pass

        # legacy fallback
        for jid, job in self.jobs.items():
            if not isinstance(job, dict):
                continue
            if not bool(job.get("in_transit", False)):
                continue
            if self._norm_agv_id(job.get("assigned_agv", None)) != aid:
                continue

            last = job.get("_last_transport", None)
            if isinstance(last, dict):
                try:
                    return int(last.get("dest_loc", job.get("location", 0)))
                except Exception:
                    pass

        if isinstance(a, dict):
            return int(a.get("location", 0))

        return 0

    def _agv_future_tasklist_total_tlt_and_last_dest_metric(self, agv_id) -> Tuple[float, int]:
        """
        Return:
        - total logistics time of queued tasks in AGV task_list
        - destination of last queued logistics task
        """
        a = self._resolve_agv_obj_metric(agv_id)
        if not isinstance(a, dict):
            return 0.0, 0

        busy = bool(a.get("busy", False))
        if busy:
            cursor_loc = self._agv_active_dest_loc_metric(agv_id)
        else:
            cursor_loc = int(a.get("location", 0))

        total = 0.0
        task_list = list(a.get("task_list", []) or [])

        for task in task_list:
            if not isinstance(task, dict):
                continue

            pickup_loc = int(task.get("pickup_loc", task.get("pickup_location", 0)))
            dest_type = str(task.get("dest_type", "machine"))

            if dest_type == "finished":
                dest_loc = int(self.finished_area_loc)
            else:
                mid = self._norm_machine_id(task.get("machine_id", None))
                mobj = self._resolve_machine_obj_metric(mid)
                dest_loc = int(mobj.get("location", 0)) if isinstance(mobj, dict) else 0

            total += float(self.transport_time(cursor_loc, pickup_loc))
            total += float(self.transport_time(pickup_loc, dest_loc))
            cursor_loc = dest_loc

        return float(total), int(cursor_loc)

    def _agv_cta_metric(self, agv_id) -> float:
        """
        Paper-like CTA_y = RTINGA_y + sum queued TLT_ye
        """
        a = self._resolve_agv_obj_metric(agv_id)
        if not isinstance(a, dict):
            return 0.0

        t_now = float(getattr(self, "t", 0.0))
        busy = bool(a.get("busy", False))
        ct_raw = float(a.get("completion_time", t_now))
        rting = max(0.0, ct_raw - t_now) if busy else 0.0

        queued_sum, _ = self._agv_future_tasklist_total_tlt_and_last_dest_metric(agv_id)
        return float(rting + queued_sum)

    def _agv_put_metric(self, agv_id, pickup_loc: int) -> float:
        """
        Paper-like PUT_yg = t(L1, L2)
        L1 = destination of AGV's last logistics task
        L2 = pickup location of selected task
        """
        a = self._resolve_agv_obj_metric(agv_id)
        if not isinstance(a, dict):
            return 0.0

        busy = bool(a.get("busy", False))
        task_list = list(a.get("task_list", []) or [])

        if busy or len(task_list) > 0:
            _, last_dest = self._agv_future_tasklist_total_tlt_and_last_dest_metric(agv_id)
            if busy and len(task_list) == 0:
                last_dest = self._agv_active_dest_loc_metric(agv_id)
            return float(self.transport_time(last_dest, pickup_loc))

        cur_loc = int(a.get("location", 0))
        return float(self.transport_time(cur_loc, pickup_loc))

    def _machine_ctm_metric(self, machine_id) -> float:
        """
        Paper-like CTM_xk = RTINGM_xk + sum queued TPT_xkw
        """
        mobj = self._resolve_machine_obj_metric(machine_id)
        if not isinstance(mobj, dict):
            return 0.0

        t_now = float(getattr(self, "t", 0.0))
        is_faulty = bool(mobj.get("faulty", mobj.get("is_faulty", False)))
        busy = bool(mobj.get("busy", False)) and (not is_faulty)
        ct_raw = float(mobj.get("completion_time", t_now))
        rting = max(0.0, ct_raw - t_now) if busy else 0.0

        q_total = 0.0
        for qitem in list(mobj.get("queue", []) or []):
            if isinstance(qitem, dict):
                jid = str(qitem.get("job_id", None))
                op_idx = int(qitem.get("op_id", 0))
            else:
                jid = str(qitem)
                job_tmp = self.jobs.get(jid, None)
                if not isinstance(job_tmp, dict):
                    continue
                op_idx = int(job_tmp.get("current_op", 0))

            job = self.jobs.get(jid, None)
            if not isinstance(job, dict):
                continue
            if bool(job.get("done", False)):
                continue

            q_total += float(self._proc_time_on_machine(job, op_idx, machine_id))

        return float(rting + q_total)

    # ============================================================
    # Public paper-style RT attribute API
    # Used by decoder / comparison methods / audits
    # ============================================================

    def get_machine_ctm(self, machine_id: Any) -> float:
        """
        Public CTM accessor:
        CTM_xk = RTINGM_xk + sum queued TPT_xkw
        """
        return float(self._machine_ctm_metric(machine_id))

    def get_machine_utilization_instant(self, machine_id: Any) -> float:
        """
        Public instantaneous utilization proxy used consistently with state_builder:
        busy & healthy -> 1.0, else 0.0
        """
        mobj = self._resolve_machine_obj_metric(machine_id)
        if not isinstance(mobj, dict):
            return 0.0
        is_faulty = bool(mobj.get("faulty", mobj.get("is_faulty", False)))
        busy = bool(mobj.get("busy", False)) and (not is_faulty)
        return 1.0 if busy else 0.0

    def get_machine_dpt(self, job_id: Any, op_idx: int, machine_id: Any, pickup_loc: int) -> float:
        """
        Public DPT accessor:
        DPT_gxk = t(L1, L2) + TPT_gxk
        """
        jid = self._resolve_job_key(job_id)
        if jid not in self.jobs:
            return 0.0
        job = self.jobs[jid]

        mobj = self._resolve_machine_obj_metric(machine_id)
        if not isinstance(mobj, dict):
            return 0.0

        m_loc = int(mobj.get("location", pickup_loc))
        pt = float(self._proc_time_on_machine(job, op_idx, machine_id))
        if not np.isfinite(pt):
            return 0.0

        return float(self.transport_time(int(pickup_loc), m_loc) + pt)

    def get_agv_cta(self, agv_id: Any) -> float:
        """
        Public CTA accessor:
        CTA_y = RTINGA_y + sum queued TLT_ye
        """
        return float(self._agv_cta_metric(agv_id))

    def get_agv_put(self, agv_id: Any, pickup_loc: int) -> float:
        """
        Public PUT accessor:
        PUT_yg = t(L1, L2)
        """
        return float(self._agv_put_metric(agv_id, int(pickup_loc)))

    def get_agv_scpt(self, agv_id: Any, pickup_loc: int) -> float:
        """
        Public SCPT accessor:
        CTA_y + PUT_yg
        """
        return float(self.get_agv_cta(agv_id) + self.get_agv_put(agv_id, pickup_loc))

    def _best_processing_task_duration_paper(self, job: Dict, op_idx: int, pickup_loc: int) -> float:
        """
        Paper-like task duration proxy for SF4 processing_time:
            min_xk [ t(pickup, machine_xk) + TPT_gxk ]
        """
        cand_m = self._candidate_machine_keys_for_op(job, op_idx, healthy_only=True)
        if not cand_m:
            return 0.0

        best = float("inf")
        for mid in cand_m:
            mobj = self._resolve_machine_obj_metric(mid)
            if not isinstance(mobj, dict):
                continue
            m_loc = int(mobj.get("location", pickup_loc))
            pt = float(self._proc_time_on_machine(job, op_idx, mid))
            dur = float(self.transport_time(pickup_loc, m_loc)) + pt
            if dur < best:
                best = dur

        return 0.0 if not np.isfinite(best) else float(best)

    def _best_structural_delivery_to_machine(self, pickup_loc: int, machine_loc: int) -> float:
        """
        Structural delivery time only:
        pickup -> machine
        No AGV queue / waiting term.
        """
        return float(self.transport_time(pickup_loc, machine_loc))

    def _best_structural_final_delivery(self, pickup_loc: int) -> float:
        """
        Structural final delivery only:
        pickup/current location -> finished area
        No AGV queue / waiting term.
        """
        finished_loc = int(self.finished_area_loc)
        return float(self.transport_time(pickup_loc, finished_loc))
    
    def _set_target_tpt_for_op(self, job_id: Any, op_idx: int, machine_id: Any) -> None:
        jid = self._resolve_job_key(job_id)
        if jid not in self.jobs:
            return
        job = self.jobs[jid]

        arr = job.get("_tpt_by_op", None)
        ops = job.get("operations", []) or []
        if not isinstance(arr, list):
            return
        if op_idx < 0 or op_idx >= len(ops) or op_idx >= len(arr):
            return

        pt = self._proc_time_on_machine(job, op_idx, machine_id)
        if np.isfinite(pt):
            arr[op_idx] = float(pt)

        mop = job.get("_machine_of_op", None)
        if isinstance(mop, list) and 0 <= op_idx < len(mop):
            mop[op_idx] = self._norm_machine_id(machine_id)

    def _set_target_tdlt_for_leg(self, job_id: Any, leg_idx: int, delivery_time: float) -> None:
        jid = self._resolve_job_key(job_id)
        if jid not in self.jobs:
            return
        job = self.jobs[jid]

        arr = job.get("_tdlt_by_leg", None)
        if not isinstance(arr, list):
            return
        if leg_idx < 0 or leg_idx >= len(arr):
            return

        if delivery_time is not None and np.isfinite(float(delivery_time)):
            arr[leg_idx] = float(delivery_time)

    def _clear_target_for_current_frontier(self, job_id: Any) -> None:
        """
        Clear target trackers for the current frontier task/leg.
        Use this when a scheduled task is released for reschedule due to
        machine breakdown / repair / stale assignment cleanup.
        """
        jid = self._resolve_job_key(job_id)
        if jid not in self.jobs:
            return
        job = self.jobs[jid]

        ops = job.get("operations", []) or []
        cur = int(job.get("current_op", 0))
        n_ops = len(ops)

        tpt = job.get("_tpt_by_op", None)
        mop = job.get("_machine_of_op", None)
        tdlt = job.get("_tdlt_by_leg", None)

        if isinstance(tpt, list) and 0 <= cur < len(tpt):
            tpt[cur] = None
        if isinstance(mop, list) and 0 <= cur < len(mop):
            mop[cur] = None
        if isinstance(tdlt, list) and 0 <= cur < len(tdlt):
            tdlt[cur] = None

        # if already in final transport stage, clear final leg target
        if cur >= n_ops and isinstance(tdlt, list) and 0 <= n_ops < len(tdlt):
            tdlt[n_ops] = None

    def _target_tpt_of_op(self, job: Dict, op_idx: int) -> Optional[float]:
        arr = job.get("_tpt_by_op", None)
        if not isinstance(arr, list):
            return None
        if op_idx < 0 or op_idx >= len(arr):
            return None
        v = arr[op_idx]
        if v is None:
            return None
        try:
            v = float(v)
            return v if np.isfinite(v) else None
        except Exception:
            return None

    def _target_tdlt_of_leg(self, job: Dict, leg_idx: int) -> Optional[float]:
        arr = job.get("_tdlt_by_leg", None)
        if not isinstance(arr, list):
            return None
        if leg_idx < 0 or leg_idx >= len(arr):
            return None
        v = arr[leg_idx]
        if v is None:
            return None
        try:
            v = float(v)
            return v if np.isfinite(v) else None
        except Exception:
            return None

    def _task_pool_pickup_location_for_op(self, job: Dict, op_idx: int) -> int:
        """
        Pickup location estimate for a released task in task_pool.

        Rules:
        - current_op      -> use actual job current location
        - future released -> use destination of previous op chosen machine if known
                            else fallback to actual job current location
        """
        cur = int(job.get("current_op", 0))
        loc_now = int(job.get("location", 0))

        if op_idx <= cur:
            return loc_now

        prev_op = op_idx - 1
        mop = job.get("_machine_of_op", None)
        if isinstance(mop, list) and 0 <= prev_op < len(mop):
            prev_mid = mop[prev_op]
            if prev_mid is not None:
                mobj = self._resolve_machine_obj_metric(prev_mid)
                if isinstance(mobj, dict):
                    return int(mobj.get("location", loc_now))

        return loc_now


    def _task_pool_processing_time_for_op(self, job: Dict, op_idx: int, pickup_loc: int) -> float:
        """
        Task-level service estimate for one released op in task_pool.

        Priority:
        1) exact literal target if already available
        2) fallback to paper-aligned task estimate for that op
        """
        tgt_tdlt = self._target_tdlt_of_leg(job, op_idx)
        tgt_tpt = self._target_tpt_of_op(job, op_idx)

        if (tgt_tdlt is not None) and (tgt_tpt is not None):
            return float(tgt_tdlt) + float(tgt_tpt)

        return float(self._best_task_service_time_eatp(job, op_idx, pickup_loc))
    
    # ============================================================
    # Tier-3 helper split:
    # PAPER-LITERAL TARGET HELPERS
    # ============================================================

    def _literal_default_tpt_for_op(self, job: Dict, op_idx: int) -> float:
        """
        Default literal TPT target for a released-but-not-yet-selected operation.
        We use the structural minimum processing time among feasible candidates
        as the default target value.
        """
        cand_m = self._candidate_machine_keys_for_op(job, op_idx, healthy_only=True)
        if not cand_m:
            cand_m = self._candidate_machine_keys_for_op(job, op_idx, healthy_only=False)

        best_pt = float("inf")
        for mid in cand_m:
            pt = float(self._proc_time_on_machine(job, op_idx, mid))
            if np.isfinite(pt) and pt < best_pt:
                best_pt = pt

        return 0.0 if not np.isfinite(best_pt) else float(best_pt)

    def _literal_default_tdlt_for_leg(self, job: Dict, leg_idx: int, from_loc: int) -> Tuple[float, int]:
        """
        Default literal TDLT target for a released-but-not-yet-selected logistics leg.

        For leg_idx < n_ops:
            min pickup/current location -> candidate machine location
        For leg_idx == n_ops:
            pickup/current location -> finished area
        """
        ops = job.get("operations", []) or []
        n_ops = len(ops)

        if leg_idx >= n_ops:
            val = float(self._best_structural_final_delivery(from_loc))
            return float(val), int(self.finished_area_loc)

        cand_m = self._candidate_machine_keys_for_op(job, leg_idx, healthy_only=True)
        if not cand_m:
            cand_m = self._candidate_machine_keys_for_op(job, leg_idx, healthy_only=False)

        best_leg = float("inf")
        best_loc = int(from_loc)

        for mid in cand_m:
            mobj = self._resolve_machine_obj_metric(mid)
            if not isinstance(mobj, dict):
                continue
            m_loc = int(mobj.get("location", from_loc))
            leg = float(self.transport_time(from_loc, m_loc))
            if leg < best_leg:
                best_leg = leg
                best_loc = m_loc

        if not np.isfinite(best_leg):
            return 0.0, int(from_loc)

        return float(best_leg), int(best_loc)

    def _literal_default_pair_for_op(self, job: Dict, op_idx: int, from_loc: int) -> Tuple[float, float, int, Any]:
        """
        Consistent fallback pair for one processing operation.

        Instead of taking:
            min(TDLT) from one machine
            min(TPT)  from another machine

        this helper chooses ONE representative candidate machine and returns:
            TDLT(from_loc -> chosen_machine),
            TPT(op_idx on chosen_machine),
            chosen_machine_location,
            chosen_machine_id

        To avoid being too optimistic, the representative machine is chosen
        as the candidate whose (TDLT + TPT) is closest to the mean candidate
        total. This is more neutral than pure min-total.
        """
        cand_m = self._candidate_machine_keys_for_op(job, op_idx, healthy_only=True)
        if not cand_m:
            cand_m = self._candidate_machine_keys_for_op(job, op_idx, healthy_only=False)

        vals = []

        for mid in cand_m:
            mobj = self._resolve_machine_obj_metric(mid)
            if not isinstance(mobj, dict):
                continue

            m_loc = int(mobj.get("location", from_loc))

            pt = float(self._proc_time_on_machine(job, op_idx, mid))
            if not np.isfinite(pt):
                continue

            tdlt = float(self.transport_time(int(from_loc), int(m_loc)))
            total = float(tdlt + pt)

            if np.isfinite(total):
                vals.append((mid, float(tdlt), float(pt), int(m_loc), float(total)))

        if not vals:
            return 0.0, 0.0, int(from_loc), None

        mean_total = float(np.mean([v[4] for v in vals]))

        # choose candidate closest to mean total; tie-breaker: smaller total
        vals.sort(key=lambda x: (abs(x[4] - mean_total), x[4]))

        mid, tdlt, pt, m_loc, _ = vals[0]
        return float(tdlt), float(pt), int(m_loc), mid

    def _populate_literal_targets_from_frontier(self, job_id: Any) -> None:
        """
        Populate default literal targets from the CURRENT frontier onward.

        Philosophy:
        - once an operation is released into the schedulable frontier,
          it should already have a literal target baseline
        - later final action may refine/override the current frontier target
        """
        jid = self._resolve_job_key(job_id)
        if jid not in self.jobs:
            return

        job = self.jobs[jid]
        if bool(job.get("done", False)):
            return

        ops = job.get("operations", []) or []
        n_ops = len(ops)
        cur = int(job.get("current_op", 0))
        loc = int(job.get("location", 0))

        tpt = job.get("_tpt_by_op", None)
        tdlt = job.get("_tdlt_by_leg", None)

        if not isinstance(tpt, list) or not isinstance(tdlt, list):
            return

        # processing frontier and suffix
        for j in range(cur, n_ops):
            if j < len(tpt) and tpt[j] is None:
                tpt[j] = float(self._literal_default_tpt_for_op(job, j))

        # logistics frontier and suffix
        cursor = int(loc)
        for a in range(cur, n_ops + 1):
            if a < len(tdlt) and tdlt[a] is None:
                val, next_loc = self._literal_default_tdlt_for_leg(job, a, cursor)
                tdlt[a] = float(val)
                cursor = int(next_loc)
            else:
                # advance cursor using existing target's structural destination if possible
                if a < n_ops:
                    cand_m = self._candidate_machine_keys_for_op(job, a, healthy_only=True)
                    if not cand_m:
                        cand_m = self._candidate_machine_keys_for_op(job, a, healthy_only=False)
                    best_leg = float("inf")
                    best_loc = cursor
                    for mid in cand_m:
                        mobj = self._resolve_machine_obj_metric(mid)
                        if not isinstance(mobj, dict):
                            continue
                        m_loc = int(mobj.get("location", cursor))
                        leg = float(self.transport_time(cursor, m_loc))
                        if leg < best_leg:
                            best_leg = leg
                            best_loc = m_loc
                    cursor = int(best_loc)
                else:
                    cursor = int(self.finished_area_loc)

    def _clear_literal_targets_from_op(self, job_id: Any, op_idx: int) -> None:
        """
        Clear literal targets from op_idx onward.
        Used when suffix assumptions become invalid due to rework/disruption.
        """
        jid = self._resolve_job_key(job_id)
        if jid not in self.jobs:
            return
        job = self.jobs[jid]

        tpt = job.get("_tpt_by_op", None)
        tdlt = job.get("_tdlt_by_leg", None)
        mop = job.get("_machine_of_op", None)

        if isinstance(tpt, list):
            for k in range(max(0, int(op_idx)), len(tpt)):
                tpt[k] = None
        if isinstance(mop, list):
            for k in range(max(0, int(op_idx)), len(mop)):
                if k < len(job.get("_ftpt_by_op", [])) and float(job["_ftpt_by_op"][k]) <= 0.0:
                    mop[k] = None
        if isinstance(tdlt, list):
            for a in range(max(0, int(op_idx)), len(tdlt)):
                tdlt[a] = None

    # ============================================================
    # Tier-3 helper split:
    # DECISION / ESTIMATION HELPERS
    # ============================================================

    def _estimate_task_service_for_unreleased_frontier(self, job: Dict, op_idx: int, pickup_loc: int) -> float:
        """
        Decision-estimation helper only.
        Used when literal targets have not been populated yet.
        """
        return float(self._best_task_service_time_eatp(job, op_idx, pickup_loc))

    def _best_proc_time_for_op(self, job: Dict, op_idx: int) -> float:
        """
        Structural fallback for processing target of one operation:
        min feasible processing time over candidate machines.
        """
        cand_m = self._candidate_machine_keys_for_op(job, op_idx, healthy_only=True)
        if not cand_m:
            cand_m = self._candidate_machine_keys_for_op(job, op_idx, healthy_only=False)

        best_pt = float("inf")
        for mid in cand_m:
            pt = float(self._proc_time_on_machine(job, op_idx, mid))
            if np.isfinite(pt) and pt < best_pt:
                best_pt = pt

        if not np.isfinite(best_pt):
            return 0.0
        return float(best_pt)

    def estimate_task_eatp_components(self, job_id: Any) -> Dict[str, Any]:
        """
        Centralized task-level unfinished service reconstruction.

        Returns a dict:
        {
            "total": float,
            "delivery": float,
            "processing": float,
            "mode": str,
            "job_id": str,
            "op_idx": int,
        }

        Priority:
        1) exact remaining active-part if already in transit / processing
        2) literal targets from tier-1 trackers (_tdlt_by_leg / _tpt_by_op)
        3) structural fallback if current frontier task has not been concretely assigned yet
        """
        jid = self._resolve_job_key(job_id)
        if jid not in self.jobs:
            return {
                "total": 0.0,
                "delivery": 0.0,
                "processing": 0.0,
                "mode": "missing_job",
                "job_id": str(job_id),
                "op_idx": -1,
            }

        job = self.jobs[jid]
        if bool(job.get("done", False)):
            return {
                "total": 0.0,
                "delivery": 0.0,
                "processing": 0.0,
                "mode": "done",
                "job_id": jid,
                "op_idx": int(job.get("current_op", 0)),
            }

        ops = job.get("operations", []) or []
        n_ops = len(ops)
        cur = int(job.get("current_op", 0))
        pickup_loc = int(job.get("location", 0))

        # Paper-literal finished portions:
        # EATP uses (TDLT - FTDLT) + (TPT - FTPT), not raw TDLT + TPT.
        ftpt_arr = job.get("_ftpt_by_op", []) or []
        ftdlt_arr = job.get("_ftdlt_by_leg", []) or []

        def _ftpt_of_op(op_idx: int) -> float:
            try:
                if isinstance(ftpt_arr, list) and 0 <= int(op_idx) < len(ftpt_arr):
                    v = ftpt_arr[int(op_idx)]
                    if v is None:
                        return 0.0
                    v = float(v)
                    return v if np.isfinite(v) else 0.0
            except Exception:
                pass
            return 0.0

        def _ftdlt_of_leg(leg_idx: int) -> float:
            try:
                if isinstance(ftdlt_arr, list) and 0 <= int(leg_idx) < len(ftdlt_arr):
                    v = ftdlt_arr[int(leg_idx)]
                    if v is None:
                        return 0.0
                    v = float(v)
                    return v if np.isfinite(v) else 0.0
            except Exception:
                pass
            return 0.0

        # --------------------------------------------------
        # CASE A: final logistics-only task
        # --------------------------------------------------
        if bool(job.get("_ready_to_finish_transport", False)) or cur >= n_ops:
            # exact remaining active delivery
            if bool(job.get("in_transit", False)):
                rem_delivery = float(self._remaining_delivery_time_if_in_transit(jid, op_id=int(n_ops)))
                return {
                    "total": rem_delivery,
                    "delivery": rem_delivery,
                    "processing": 0.0,
                    "mode": "final_in_transit_exact",
                    "job_id": jid,
                    "op_idx": n_ops,
                }

            # literal target if already fixed
            # Paper-literal:
            #   EATP_final = max(0, TDLT_final - FTDLT_final)
            tgt_tdlt = self._target_tdlt_of_leg(job, n_ops)
            if tgt_tdlt is not None:
                fd = _ftdlt_of_leg(n_ops)
                delivery_part = max(0.0, float(tgt_tdlt) - float(fd))

                return {
                    "total": float(delivery_part),
                    "delivery": float(delivery_part),
                    "processing": 0.0,
                    "mode": "final_not_started_literal_target_minus_finished",
                    "job_id": jid,
                    "op_idx": n_ops,
                }

            # fallback estimate when final leg not yet assigned
            est = float(self._best_final_task_service_time_eatp(pickup_loc))
            return {
                "total": est,
                "delivery": est,
                "processing": 0.0,
                "mode": "final_not_started_estimated",
                "job_id": jid,
                "op_idx": n_ops,
            }

        # --------------------------------------------------
        # CASE B1: current normal task already processing
        # --------------------------------------------------
        rem_proc = float(self._remaining_processing_time_if_running(jid))
        if rem_proc > 0.0:
            return {
                "total": rem_proc,
                "delivery": 0.0,
                "processing": rem_proc,
                "mode": "processing_exact",
                "job_id": jid,
                "op_idx": cur,
            }

        # --------------------------------------------------
        # CASE B2: current normal task already in transit
        # --------------------------------------------------
        if bool(job.get("in_transit", False)):
            rem_delivery = float(self._remaining_delivery_time_if_in_transit(jid, op_id=int(cur)))

            tgt_tpt = self._target_tpt_of_op(job, cur)
            if tgt_tpt is None:
                assigned_mid = job.get("assigned_machine", None)
                if assigned_mid is not None:
                    pt = float(self._proc_time_on_machine(job, cur, assigned_mid))
                    if np.isfinite(pt):
                        tgt_tpt = float(pt)

            if tgt_tpt is None:
                tgt_tpt = float(self._best_proc_time_for_op(job, cur))

            # Paper-literal processing remainder:
            #   max(0, TPT_cur - FTPT_cur)
            if tgt_tpt is not None:
                ft = _ftpt_of_op(cur)
                proc_part = max(0.0, float(tgt_tpt) - float(ft))
            else:
                proc_part = 0.0

            return {
                "total": float(rem_delivery + proc_part),
                "delivery": float(rem_delivery),
                "processing": float(proc_part),
                "mode": "in_transit_exact_plus_target_proc_minus_finished",
                "job_id": jid,
                "op_idx": cur,
            }

        # --------------------------------------------------
        # CASE B3: current normal task not started yet
        # --------------------------------------------------
        tgt_tdlt = self._target_tdlt_of_leg(job, cur)
        tgt_tpt = self._target_tpt_of_op(job, cur)

        if (tgt_tdlt is not None) and (tgt_tpt is not None):
            # Paper-literal:
            #   EATP_cur = max(0, TDLT_cur - FTDLT_cur)
            #            + max(0, TPT_cur  - FTPT_cur)
            fd = _ftdlt_of_leg(cur)
            ft = _ftpt_of_op(cur)

            delivery_part = max(0.0, float(tgt_tdlt) - float(fd))
            processing_part = max(0.0, float(tgt_tpt) - float(ft))

            return {
                "total": float(delivery_part + processing_part),
                "delivery": float(delivery_part),
                "processing": float(processing_part),
                "mode": "not_started_literal_target_minus_finished",
                "job_id": jid,
                "op_idx": cur,
            }

        # fallback if frontier task has not been concretely assigned
        est = float(self._best_task_service_time_eatp(job, cur, pickup_loc))
        return {
            "total": est,
            "delivery": 0.0,
            "processing": 0.0,
            "mode": "not_started_estimated",
            "job_id": jid,
            "op_idx": cur,
        }

    def _best_structural_current_op_cost(self, job: Dict, op_idx: int, pickup_loc: int) -> Tuple[float, int]:
        """
        Structural service cost for a not-yet-started current op:
            min_xk [ pickup->machine_xk + proc_time_xk ]

        Returns:
            (best_cost, best_machine_loc)
        """
        cand_m = self._candidate_machine_keys_for_op(job, op_idx, healthy_only=True)
        if not cand_m:
            cand_m = self._candidate_machine_keys_for_op(job, op_idx, healthy_only=False)

        if not cand_m:
            return 0.0, int(pickup_loc)

        best = float("inf")
        best_loc = int(pickup_loc)

        for mid in cand_m:
            mobj = self._resolve_machine_obj_metric(mid)
            if not isinstance(mobj, dict):
                continue

            m_loc = int(mobj.get("location", pickup_loc))
            pt = float(self._proc_time_on_machine(job, op_idx, mid))
            if not np.isfinite(pt):
                continue

            cost = float(self.transport_time(pickup_loc, m_loc)) + pt
            if cost < best:
                best = cost
                best_loc = m_loc

        if not np.isfinite(best):
            return 0.0, int(pickup_loc)

        return float(best), int(best_loc)

    def _estimate_future_op_cost_structural(self, from_loc: int, job: Dict, op_idx: int) -> Tuple[float, int]:
        """
        Structural future-op cost:
            min_xk [ from_loc -> machine_xk + proc_time_xk ]

        No queue wait, no AGV ready wait, no machine pressure proxy.
        This is closer to paper RTP definition.
        """
        cand_m = self._candidate_machine_keys_for_op(job, op_idx, healthy_only=True)
        if not cand_m:
            cand_m = self._candidate_machine_keys_for_op(job, op_idx, healthy_only=False)

        if not cand_m:
            return 0.0, int(from_loc)

        best = float("inf")
        best_loc = int(from_loc)

        for mid in cand_m:
            mobj = self._resolve_machine_obj_metric(mid)
            if not isinstance(mobj, dict):
                continue

            m_loc = int(mobj.get("location", from_loc))
            pt = float(self._proc_time_on_machine(job, op_idx, mid))
            if not np.isfinite(pt):
                continue

            cost = float(self.transport_time(from_loc, m_loc)) + pt
            if cost < best:
                best = cost
                best_loc = m_loc

        if not np.isfinite(best):
            return 0.0, int(from_loc)

        return float(best), int(best_loc)


    def _estimate_current_op_cost(self, job: Dict, op_idx: int, mid: Any, pickup_loc: int) -> float:
        """
        Estimate CURRENT operation cost including:
        - AGV waiting + transport to pickup + delivery to machine
        - machine availability waiting
        - processing time

        This is the main priority-1 patch: current-op RT should consider AGV availability.
        """
        t_now = float(getattr(self, "t", 0.0))
        mobj = self._resolve_machine_obj_metric(mid)
        if not isinstance(mobj, dict):
            return float("inf")

        m_loc = int(mobj.get("location", pickup_loc))
        pt = self._proc_time_on_machine(job, op_idx, mid)
        if not np.isfinite(pt):
            return float("inf")

        # estimated delivery completion time to machine
        delivery_dur = self._best_delivery_duration_to_machine(pickup_loc, m_loc)
        delivery_abs = t_now + float(delivery_dur)

        # machine ready time
        m_ct = float(mobj.get("completion_time", t_now))
        machine_ready_abs = max(t_now, m_ct)

        # processing can only start after both delivery and machine are ready
        proc_start_abs = max(delivery_abs, machine_ready_abs)

        return float((proc_start_abs - t_now) + pt)

    def _remaining_processing_time_if_running(self, job_id: str) -> float:
        """
        If the job is currently being processed on some machine, return remaining processing time.
        Otherwise return 0.
        """
        t_now = float(getattr(self, "t", 0.0))
        for _, m in self.machines.items():
            if str(m.get("current_job_id", None)) == str(job_id) and bool(m.get("busy", False)):
                ct = float(m.get("completion_time", t_now))
                return max(0.0, ct - t_now)
        return 0.0


    def _remaining_delivery_time_if_in_transit(self, job_id: str, op_id: Optional[int] = None) -> float:
        """
        Task-level remaining delivery time.

        Paper RTP uses:
            TDLT_ga - FTDLT_ga

        If a logistics leg is currently being delivered, the most accurate
        remaining delivery time is:
            ETA_destination - current_time

        Priority:
        1) job["_transport_by_op"][op_id] when op_id is provided
        2) current frontier transport map when op_id is None
        3) AGV-level "_active_transport" fallback
        4) legacy job["_last_transport"] fallback

        Notes:
        - op_id for processing operation delivery is 0..n_ops-1
        - op_id for final delivery to finished area is n_ops
        """
        jid = self._resolve_job_key(job_id)
        if jid not in self.jobs:
            return 0.0

        job = self.jobs[jid]
        t_now = float(getattr(self, "t", 0.0))

        active_status = {"pickup", "loaded", "delivering"}

        def _rem_from_transport_dict(tr: dict) -> float:
            if not isinstance(tr, dict):
                return 0.0

            status = str(tr.get("status", ""))
            if status and status not in active_status:
                return 0.0

            eta = (
                tr.get("eta", None)
                if tr.get("eta", None) is not None
                else tr.get("t_dest_arrive", None)
            )

            if eta is None:
                return 0.0

            try:
                return max(0.0, float(eta) - t_now)
            except Exception:
                return 0.0

        def _rem_from_agv_active(target_op: Optional[int]) -> float:
            for _, agv in self.agvs.items():
                if not isinstance(agv, dict):
                    continue

                active = agv.get("_active_transport", None)
                if not isinstance(active, dict):
                    continue

                try:
                    active_jid = self._resolve_job_key(active.get("job_id", None))
                except Exception:
                    active_jid = str(active.get("job_id", None))

                try:
                    target_jid = self._resolve_job_key(jid)
                except Exception:
                    target_jid = str(jid)

                if str(active_jid) != str(target_jid):
                    continue

                if target_op is not None:
                    try:
                        if int(active.get("op_id", -999999)) != int(target_op):
                            continue
                    except Exception:
                        continue

                return _rem_from_transport_dict(active)

            return 0.0

        tr_map = job.get("_transport_by_op", {}) or {}
        if not isinstance(tr_map, dict):
            tr_map = {}

        # --------------------------------------------------
        # Case 1: exact task/leg requested
        # --------------------------------------------------
        if op_id is not None:
            try:
                op_key = int(op_id)
            except Exception:
                return 0.0

            tr = tr_map.get(op_key, None)
            rem = _rem_from_transport_dict(tr)
            if rem > 0.0:
                return float(rem)

            rem = _rem_from_agv_active(op_key)
            if rem > 0.0:
                return float(rem)

            # Legacy fallback only if _last_transport points to same op.
            last = job.get("_last_transport", None)
            if isinstance(last, dict):
                try:
                    same_op = int(last.get("op_id", -999999)) == int(op_key)
                except Exception:
                    same_op = False

                if same_op:
                    return float(_rem_from_transport_dict(last))

            return 0.0

        # --------------------------------------------------
        # Case 2: no op_id requested.
        # Prefer current frontier leg.
        # --------------------------------------------------
        ops = job.get("operations", []) or []
        n_ops = len(ops)

        try:
            cur = int(job.get("current_op", 0))
        except Exception:
            cur = 0

        frontier_leg = n_ops if cur >= n_ops else cur

        tr = tr_map.get(int(frontier_leg), None)
        rem = _rem_from_transport_dict(tr)
        if rem > 0.0:
            return float(rem)

        rem = _rem_from_agv_active(int(frontier_leg))
        if rem > 0.0:
            return float(rem)

        # Fallback: any active transport of this job.
        # This is only for legacy callers; exact RTP loop should pass op_id.
        best_rem = 0.0
        for raw_k, tr in tr_map.items():
            rem = _rem_from_transport_dict(tr)
            if rem > 0.0:
                if best_rem <= 0.0 or rem < best_rem:
                    best_rem = rem

        if best_rem > 0.0:
            return float(best_rem)

        # Legacy fallback
        last = job.get("_last_transport", None)
        if isinstance(last, dict):
            return float(_rem_from_transport_dict(last))

        return 0.0


    def _estimate_future_op_cost_paper(self, from_loc: int, job: Dict, op_idx: int) -> Tuple[float, int]:
        """
        Paper-structural approximation for FUTURE operation:
        - choose best feasible machine
        - include a delivery task + processing task
        - future machine/AGV waiting is approximated conservatively (not exact event rollout)

        Returns:
            (best_cost, best_machine_loc)
        """
        cand_m = self._candidate_machine_keys_for_op(job, op_idx, healthy_only=False)
        if not cand_m:
            return 0.0, int(from_loc)

        best_cost = float("inf")
        best_loc = int(from_loc)

        # lightweight future resource-pressure estimates
        t_now = float(getattr(self, "t", 0.0))
        agv_ready_list = []
        for _, a in self.agvs.items():
            a_ct = float(a.get("completion_time", t_now))
            agv_ready_list.append(max(0.0, a_ct - t_now))
        avg_agv_wait = float(np.mean(agv_ready_list)) if len(agv_ready_list) > 0 else 0.0

        for mid in cand_m:
            mobj = self._resolve_machine_obj_metric(mid)
            if not isinstance(mobj, dict):
                continue

            m_loc = int(mobj.get("location", from_loc))
            pt = self._proc_time_on_machine(job, op_idx, mid)
            if not np.isfinite(pt):
                continue

            # future delivery task
            delivery_time = self.transport_time(from_loc, m_loc)

            # conservative machine queue proxy
            m_ct = float(mobj.get("completion_time", t_now))
            machine_wait_proxy = max(0.0, m_ct - t_now)

            # for future ops, do not use full current queue pressure;
            # soften it so estimate is not too pessimistic
            machine_wait_proxy *= 0.5
            agv_wait_proxy = avg_agv_wait * 0.5

            cost = agv_wait_proxy + delivery_time + machine_wait_proxy + float(pt)
            if cost < best_cost:
                best_cost = cost
                best_loc = m_loc

        if not np.isfinite(best_cost):
            return 0.0, int(from_loc)

        return float(best_cost), int(best_loc)

    def estimate_task_eatp(self, job_id: Any) -> float:
        """
        Thin wrapper over centralized task-service reconstruction.
        """
        comp = self.estimate_task_eatp_components(job_id)
        return float(comp.get("total", 0.0))

    def estimate_job_remaining_time(self, job_id: Any) -> float:
        """
        Tier-1 refactor:
        RTP uses explicit target trackers as the primary source of truth.

        RTP_g = sum_j (TPT_gj - FTPT_gj) + sum_a (TDLT_ga - FTDLT_ga)

        Priority:
        1) use literal target arrays: _tpt_by_op / _tdlt_by_leg
        2) if target missing for a future unfinished part, fallback to structural estimate
        """
        jid = self._resolve_job_key(job_id)
        if jid not in self.jobs:
            return 0.0

        job = self.jobs[jid]
        if bool(job.get("done", False)):
            return 0.0

        ops = job.get("operations", []) or []
        n_ops = len(ops)
        cur = int(job.get("current_op", 0))
        loc_now = int(job.get("location", 0))

        ftpt = list(job.get("_ftpt_by_op", [0.0] * n_ops))
        ftdlt = list(job.get("_ftdlt_by_leg", [0.0] * (n_ops + 1)))
        total = 0.0

        # --------------------------------------------------
        # Consistent structural fallback map
        # --------------------------------------------------
        # If TPT/TDLT targets are missing, use a paired fallback:
        #   one candidate machine determines BOTH delivery and processing.
        #
        # This avoids inconsistent fallback such as:
        #   TDLT from nearest machine + TPT from fastest different machine.
        # --------------------------------------------------
        fallback_tpt_by_op = {}
        fallback_tdlt_by_leg = {}
        fallback_next_loc_by_leg = {}

        machine_of_op = job.get("_machine_of_op", None)
        prev_struct_loc = int(loc_now)

        try:
            start_leg = max(0, min(int(cur), int(n_ops)))
        except Exception:
            start_leg = 0

        for a in range(start_leg, n_ops):
            fixed_mid = None

            if isinstance(machine_of_op, list) and 0 <= a < len(machine_of_op):
                fixed_mid = machine_of_op[a]

            if fixed_mid is not None:
                mobj = self._resolve_machine_obj_metric(fixed_mid)
                if isinstance(mobj, dict):
                    m_loc = int(mobj.get("location", prev_struct_loc))
                    tdlt_val = float(self.transport_time(prev_struct_loc, m_loc))
                    pt_val = float(self._proc_time_on_machine(job, a, fixed_mid))
                    if not np.isfinite(pt_val):
                        pt_val = float(self._literal_default_tpt_for_op(job, a))
                else:
                    tdlt_val, pt_val, m_loc, fixed_mid = self._literal_default_pair_for_op(
                        job, a, prev_struct_loc
                    )
            else:
                tdlt_val, pt_val, m_loc, fixed_mid = self._literal_default_pair_for_op(
                    job, a, prev_struct_loc
                )

            fallback_tdlt_by_leg[int(a)] = float(tdlt_val)
            fallback_tpt_by_op[int(a)] = float(pt_val)
            fallback_next_loc_by_leg[int(a)] = int(m_loc)

            prev_struct_loc = int(m_loc)

        # final delivery fallback from last structural machine/location
        fallback_tdlt_by_leg[int(n_ops)] = float(
            self.transport_time(int(prev_struct_loc), int(self.finished_area_loc))
        )
        fallback_next_loc_by_leg[int(n_ops)] = int(self.finished_area_loc)

        # --------------------------------------------------
        # Processing part: TPT - FTPT
        # --------------------------------------------------
        for j in range(n_ops):
            ft = float(ftpt[j]) if j < len(ftpt) else 0.0

            # current op currently processing -> exact remaining processing
            if j == cur:
                rem_proc = float(self._remaining_processing_time_if_running(jid))
                if rem_proc > 0.0:
                    total += rem_proc
                    continue

            tgt = self._target_tpt_of_op(job, j)
            if tgt is None:
                # local fallback only.
                # Prefer consistent pair fallback so TPT and TDLT come from the same
                # representative candidate machine.
                if j == cur and job.get("assigned_machine", None) is not None:
                    pt = float(self._proc_time_on_machine(job, j, job.get("assigned_machine")))
                    tgt = pt if np.isfinite(pt) else None

                if tgt is None:
                    if int(j) in fallback_tpt_by_op:
                        tgt = float(fallback_tpt_by_op[int(j)])
                    else:
                        tgt = float(self._literal_default_tpt_for_op(job, j))

            if tgt is not None:
                total += max(0.0, float(tgt) - ft)

        # --------------------------------------------------
        # Logistics part: TDLT - FTDLT
        # leg 0..n_ops-1 = delivery to each op machine
        # leg n_ops      = final delivery to finished area
        #
        # Refactor-3:
        # - pure estimator, no target mutation
        # - exact active delivery is task-level by leg index
        # - missing target uses local fallback only, not written to job dict
        # --------------------------------------------------
        prev_loc = loc_now

        for a in range(n_ops + 1):
            fd = float(ftdlt[a]) if a < len(ftdlt) else 0.0

            # Ignore already-past logistics legs for cursor purposes.
            # Their contribution should be zero or near-zero via TDLT-FTDLT.
            if a < cur:
                tgt_past = self._target_tdlt_of_leg(job, a)
                if tgt_past is not None:
                    total += max(0.0, float(tgt_past) - fd)
                continue

            # active in-transit leg -> exact task-level remaining delivery
            rem_delivery = float(self._remaining_delivery_time_if_in_transit(jid, op_id=int(a)))
            if rem_delivery > 0.0:
                total += rem_delivery

                # Advance structural cursor for later fallback legs.
                if a < n_ops:
                    machine_of_op = job.get("_machine_of_op", None)
                    next_loc = None
                    if isinstance(machine_of_op, list) and 0 <= a < len(machine_of_op):
                        mid = machine_of_op[a]
                        if mid is not None:
                            mobj = self._resolve_machine_obj_metric(mid)
                            if isinstance(mobj, dict):
                                next_loc = int(mobj.get("location", prev_loc))

                    if next_loc is None:
                        _, next_loc = self._literal_default_tdlt_for_leg(job, a, prev_loc)

                    prev_loc = int(next_loc)
                else:
                    prev_loc = int(self.finished_area_loc)

                continue

            tgt = self._target_tdlt_of_leg(job, a)

            if tgt is None:
                # local fallback only; do NOT write back to _tdlt_by_leg.
                # Prefer consistent pair fallback so TDLT and TPT are based on
                # the same representative candidate machine.
                if int(a) in fallback_tdlt_by_leg:
                    tgt = float(fallback_tdlt_by_leg[int(a)])
                    next_loc = int(fallback_next_loc_by_leg.get(int(a), prev_loc))
                elif a == n_ops:
                    tgt = float(self._best_structural_final_delivery(prev_loc))
                    next_loc = int(self.finished_area_loc)
                else:
                    val_leg, next_loc = self._literal_default_tdlt_for_leg(job, a, prev_loc)
                    tgt = float(val_leg)
            else:
                # target exists, but we still need a structural cursor for future legs
                if a == n_ops:
                    next_loc = int(self.finished_area_loc)
                else:
                    machine_of_op = job.get("_machine_of_op", None)
                    next_loc = None

                    if isinstance(machine_of_op, list) and 0 <= a < len(machine_of_op):
                        mid = machine_of_op[a]
                        if mid is not None:
                            mobj = self._resolve_machine_obj_metric(mid)
                            if isinstance(mobj, dict):
                                next_loc = int(mobj.get("location", prev_loc))

                    if next_loc is None:
                        if int(a) in fallback_next_loc_by_leg:
                            next_loc = int(fallback_next_loc_by_leg[int(a)])
                        else:
                            _, next_loc = self._literal_default_tdlt_for_leg(job, a, prev_loc)

            if tgt is not None:
                total += max(0.0, float(tgt) - fd)

            prev_loc = int(next_loc)

        return float(total)

    def estimate_job_ewtp(self, job_id: Any) -> float:
        """
        Standardized EWTP = max(0, t + RT_est - D) * w
        """
        jid = self._resolve_job_key(job_id)
        if jid not in self.jobs:
            return 0.0

        job = self.jobs[jid]
        if bool(job.get("done", False)):
            return 0.0

        t_now = float(getattr(self, "t", 0.0))
        due = float(job.get("due_date", 0.0))
        w = float(job.get("weight", job.get("w", job.get("wi", 1.0))))

        rt = float(self.estimate_job_remaining_time(jid))
        if bool(self.debug.get("debug_rt_paper", False)):
            print(
                "[DBG RT paper]",
                "job_id=", jid,
                "t=", t_now,
                "rt_est=", rt,
                "due=", due,
                "ewtp=", float(max(0.0, t_now + rt - due) * w),
            )
        return float(max(0.0, t_now + rt - due) * w)

    def realized_job_ewt(self, job_id: Any) -> float:
        jid = self._resolve_job_key(job_id)
        if jid not in self.jobs:
            return 0.0

        job = self.jobs[jid]
        due = float(job.get("due_date", 0.0))
        w = float(job.get("weight", job.get("w", job.get("wi", 1.0))))

        if bool(job.get("done", False)):
            c = float(job.get("completion_time", 0.0))
            return float(max(0.0, c - due) * w)

        return float(self.estimate_job_ewtp(jid))

    def refresh_surrogate_metrics(self) -> None:
        """
        Update standardized surrogate metrics on every job dict:
          - RT_est
          - EATP
          - EWTP
          - EWT
        """
        for jid, job in self.jobs.items():
            if bool(job.get("done", False)):
                job["RT_est"] = 0.0
                job["EATP"] = 0.0
                job["EWTP"] = 0.0
                job["EWT"] = float(self.realized_job_ewt(jid))

                job["_task_service_est"] = 0.0
                job["_task_service_delivery_est"] = 0.0
                job["_task_service_processing_est"] = 0.0
                job["_task_service_mode"] = "done"
            else:
                rt = float(self.estimate_job_remaining_time(jid))
                eatp_comp = self.estimate_task_eatp_components(jid)
                eatp = float(eatp_comp.get("total", 0.0))
                ewtp = float(self.estimate_job_ewtp(jid))

                job["RT_est"] = rt
                job["EATP"] = eatp
                job["EWTP"] = ewtp
                job["EWT"] = ewtp

                # centralized task-service cache for task-pool / SF4
                job["_task_service_est"] = float(eatp_comp.get("total", 0.0))
                job["_task_service_delivery_est"] = float(eatp_comp.get("delivery", 0.0))
                job["_task_service_processing_est"] = float(eatp_comp.get("processing", 0.0))
                job["_task_service_mode"] = str(eatp_comp.get("mode", "unknown"))

    def _job_is_currently_processing(self, job_id: str) -> bool:
        for m in self.machines.values():
            if bool(m.get("busy", False)) and str(m.get("current_job_id", None)) == str(job_id):
                return True
        return False

    def _debug_breakdown_released_processing_job(self, job_id: str, tag: str = "after_breakdown_release") -> None:
        """
        Compact debug for one job that was being processed and then released due to machine breakdown.

        Prints only the minimum signals needed to diagnose why frontier op
        may disappear from task_pool after breakdown.
        """
        jid = str(job_id)
        job = self.jobs.get(jid, None)
        if not isinstance(job, dict):
            print(
                "[DBG breakdown_release_probe]",
                "tag=", tag,
                "job_id=", jid,
                "status=missing_job",
            )
            return

        cur_op = int(job.get("current_op", 0))
        released_op = int(job.get("released_op", 1))
        proc_op_id = job.get("_processing_op_id", None)

        processing_now = bool(self._job_is_currently_processing(jid))

        active_ops = set()
        for ox in list(job.get("_active_task_ops", set())):
            try:
                active_ops.add(int(ox))
            except Exception:
                pass

        frontier_in_active = int(cur_op) in active_ops

        # exact frontier in task_pool?
        task_pool = self.build_task_pool()
        frontier_in_pool = False
        frontier_pool_entry = None

        for t in task_pool:
            tj = str(t.get("job_id", None))
            to = int(t.get("op_id", -999999))
            if tj == jid and to == int(cur_op):
                frontier_in_pool = True
                frontier_pool_entry = {
                    "is_logistics_only": bool(t.get("is_logistics_only", False)),
                    "candidate_machines": list(t.get("candidate_machines", []) or []),
                    "candidate_agvs": list(t.get("candidate_agvs", []) or []),
                }
                break

        # queue heads carrying this same job
        queue_hits = []
        for mid, m in self.machines.items():
            for q in list(m.get("queue", []) or []):
                if not isinstance(q, dict):
                    continue
                if str(q.get("job_id", None)) != jid:
                    continue
                try:
                    qop = int(q.get("op_id", -999999))
                except Exception:
                    qop = None
                queue_hits.append((str(mid), qop))

        print(
            "[DBG breakdown_release_probe]",
            "tag=", tag,
            "job_id=", jid,
            "cur_op=", cur_op,
            "released_op=", released_op,
            "processing_op_id=", proc_op_id,
            "processing_now=", processing_now,
            "frontier_in_active=", frontier_in_active,
            "frontier_in_pool=", frontier_in_pool,
            "assigned_machine=", job.get("assigned_machine", None),
            "assigned_agv=", job.get("assigned_agv", None),
            "in_transit=", bool(job.get("in_transit", False)),
            "queue_hits=", queue_hits[:4],
            "pool_entry=", frontier_pool_entry,
        )

    def _op_is_active(self, job: Dict[str, Any], op_id: int) -> bool:
        active = job.get("_active_task_ops", set())
        try:
            return int(op_id) in set(int(x) for x in active)
        except Exception:
            return False

    def _is_reopened_frontier(self, job: Dict[str, Any]) -> bool:
        """
        Return True if current frontier op is explicitly reopened due to disruption
        and should be allowed to reappear in task_pool.
        """
        try:
            cur = int(job.get("current_op", 0))
            rop = job.get("_reopened_frontier_op", None)
            return (rop is not None) and (int(rop) == int(cur))
        except Exception:
            return False

    def _mark_reopened_frontier(self, job_id: Any) -> None:
        jid = self._resolve_job_key(job_id)
        if jid not in self.jobs:
            return
        job = self.jobs[jid]
        try:
            job["_reopened_frontier_op"] = int(job.get("current_op", 0))
        except Exception:
            job["_reopened_frontier_op"] = None

    def _clear_reopened_frontier_if_match(self, job_id: Any, op_id: int) -> None:
        jid = self._resolve_job_key(job_id)
        if jid not in self.jobs:
            return
        job = self.jobs[jid]
        rop = job.get("_reopened_frontier_op", None)
        try:
            if (rop is not None) and (int(rop) == int(op_id)):
                job["_reopened_frontier_op"] = None
        except Exception:
            pass

    def _reconcile_stale_agv_flags(self) -> int:
        """
        Repair stale AGV busy flags in one dedicated reconciliation step.

        This is intentionally separated from _has_idle_agv() so that
        _has_idle_agv() remains a pure query function.
        """
        repaired = 0
        t_now = float(self.t)

        for aid in list(self.agvs.keys()):
            try:
                if self.event_manager._refresh_stale_agv_if_needed(aid, t_now):
                    repaired += 1
            except Exception:
                pass

        return repaired

    def _has_idle_agv(self) -> bool:
        """
        Pure query: return True if at least one AGV is currently idle.

        IMPORTANT:
        - This function must NOT mutate AGV state.
        - Stale AGV recovery is handled separately by
          _reconcile_stale_agv_flags().
        """
        for _, a in self.agvs.items():
            if not bool(a.get("busy", False)):
                return True
        return False

    def _machine_is_healthy_for_decision(self, mid) -> bool:
        try:
            mid_norm = self._norm_machine_id(mid)
        except Exception:
            mid_norm = mid

        m = self.machines.get(mid_norm, None)
        if m is None:
            m = self.machines.get(mid, None) or self.machines.get(str(mid), None)

        if not isinstance(m, dict):
            return False

        return not bool(m.get("faulty", m.get("is_faulty", False)))


    def _task_has_healthy_machine_candidate(self, task: dict) -> bool:
        cand_all = (
            task.get("candidate_machines_all", None)
            or task.get("candidate_machines", None)
            or []
        )

        for mid in cand_all:
            if self._machine_is_healthy_for_decision(mid):
                return True

        return False


    def _has_decoder_executable_task(self, task_pool=None) -> bool:
        pool = task_pool if task_pool is not None else self.build_task_pool()

        for task in pool or []:
            if not isinstance(task, dict):
                continue

            if task.get("job_id", None) is None:
                continue

            if bool(task.get("is_logistics_only", False)):
                if len(task.get("candidate_agvs", []) or []) > 0:
                    return True
                continue

            if self._task_has_healthy_machine_candidate(task):
                return True

        return False
    
    def _paper_decision_ready(self) -> bool:
        """
        Paper-faithful decision point rule:
        state/task_pool may contain raw unavailable tasks,
        but decision point is opened only when at least one
        decoder-executable task exists and at least one AGV is idle.
        """
        pool = self.build_task_pool()
        has_executable_task = self._has_decoder_executable_task(pool)
        has_idle_agv = self._has_idle_agv()
        return bool(has_executable_task and has_idle_agv)

    def _has_pending_productive_event(self) -> bool:
        unfinished_exists = any(not bool(j.get("done", False)) for j in self.jobs.values())

        for item in list(getattr(self, "event_queue", [])):
            ev = item[2] if (isinstance(item, tuple) and len(item) >= 3) else item
            if not isinstance(ev, dict):
                continue
            et = ev.get("type", None)
            if et == "machine_breakdown":
                continue
            if et == "machine_repair_done":
                if unfinished_exists:
                    return True
                continue
            return True

        # SAFETY NET: jobs di machine queue tidak punya pending event,
        # tapi mereka adalah productive work — _drain akan start mereka.
        if unfinished_exists:
            for _, m in self.machines.items():
                is_faulty = bool(m.get("faulty", m.get("is_faulty", False)))
                if is_faulty:
                    continue
                if len(m.get("queue", [])) > 0:
                    return True
            # AGV task list pending juga productive
            for _, a in self.agvs.items():
                if len(a.get("task_list", [])) > 0:
                    return True

        return False
        
    def _has_active_work_in_system(self) -> bool:
        """
        Return True if there is still meaningful production work in progress:
        - unfinished jobs
        - jobs in transit
        - jobs being processed
        - jobs waiting in machine queue
        - AGV task list still non-empty
        """
        # unfinished jobs
        for _, j in self.jobs.items():
            if not bool(j.get("done", False)):
                return True

        # machine queues / processing
        for _, m in self.machines.items():
            if bool(m.get("busy", False)):
                return True
            if len(m.get("queue", [])) > 0:
                return True

        # agv task lists / movement
        for _, a in self.agvs.items():
            if bool(a.get("busy", False)):
                return True
            if len(a.get("task_list", [])) > 0:
                return True

        return False
    
    def _extract_event_dict(self, item):
        if isinstance(item, tuple) and len(item) >= 3:
            return item[2]
        return item


    def _job_in_any_machine_queue(self, job_id: str) -> bool:
        jid = str(job_id)
        for _, m in self.machines.items():
            for q in list(m.get("queue", []) or []):
                if isinstance(q, dict):
                    qid = str(q.get("job_id", None))
                else:
                    qid = str(q)
                if qid == jid:
                    return True
        return False


    def _job_processing_machine(self, job_id: str):
        for mid, m in self.machines.items():
            if bool(m.get("busy", False)) and str(m.get("current_job_id", None)) == str(job_id):
                return mid
        return None


    def _job_has_pending_event(self, job_id: str) -> bool:
        for item in list(getattr(self, "event_queue", [])):
            ev = self._extract_event_dict(item)
            if not isinstance(ev, dict):
                continue
            if str(ev.get("job_id", None)) == str(job_id):
                return True
        return False

    def _job_in_any_agv_task_list(self, job_id: str) -> bool:
        for _, a in self.agvs.items():
            for task in a.get("task_list", []) or []:
                if str(task.get("job_id", None)) == str(job_id):
                    return True
        return False


    def _job_assigned_agv_id_in_task_list(self, job_id: str, agv_id: str) -> bool:
        agv_id = self._norm_agv_id(agv_id)
        if agv_id is None or agv_id not in self.agvs:
            return False

        for task in self.agvs[agv_id].get("task_list", []) or []:
            if str(task.get("job_id", None)) == str(job_id):
                return True
        return False

    def _pending_event_type_counts(self) -> Dict[str, int]:
        counts = {}
        for item in list(getattr(self, "event_queue", [])):
            ev = self._extract_event_dict(item)
            if not isinstance(ev, dict):
                continue
            et = str(ev.get("type", "UNKNOWN"))
            counts[et] = counts.get(et, 0) + 1
        return counts


    def _diagnose_unfinished_jobs(self) -> Dict[str, Any]:
        task_pool = self.build_task_pool()
        task_pool_ids = set()

        for t in task_pool:
            jid = str(t.get("job_id"))
            op_id = int(t.get("op_id", -1))
            is_logistics_only = bool(t.get("is_logistics_only", False))
            task_pool_ids.add((jid, op_id, is_logistics_only))

        unfinished = []
        categories = {
            "orphan_jobs": [],
            "waiting_final_transport": [],
            "in_transit": [],
            "processing": [],
            "machine_queue": [],
            "stale_assigned_machine": [],
            "stale_assigned_agv": [],
            "not_released_yet": [],
            "in_task_pool": [],
            "no_healthy_machine_candidate": [],
        }

        for jid, job in self.jobs.items():
            if bool(job.get("done", False)):
                continue

            cur_op = int(job.get("current_op", 0))
            released_op = int(job.get("released_op", 1))
            ops_len = len(job.get("operations", []))
            assigned_machine = job.get("assigned_machine", None)
            assigned_agv = job.get("assigned_agv", None)
            in_transit = bool(job.get("in_transit", False))
            ready_finish = bool(job.get("_ready_to_finish_transport", False))

            processing_mid = self._job_processing_machine(jid)
            in_queue = self._job_in_any_machine_queue(jid)
            has_pending_event = self._job_has_pending_event(jid)
            in_pool = (
                ((jid, cur_op, False) in task_pool_ids)
                or ((jid, cur_op, True) in task_pool_ids)
            )
            healthy_candidates = []
            if cur_op < ops_len:
                op = job["operations"][cur_op]
                proc_map = op.get("proc_time", {}) or {}
                for raw_mid in proc_map.keys():
                    mid = self._norm_machine_id(raw_mid)
                    mob = self.machines.get(mid, None)
                    if mob is None:
                        continue
                    is_faulty = bool(mob.get("faulty", mob.get("is_faulty", False)))
                    if not is_faulty:
                        healthy_candidates.append(mid)

            rec = {
                "job_id": jid,
                "current_op": cur_op,
                "released_op": released_op,
                "ops_len": ops_len,
                "assigned_machine": assigned_machine,
                "assigned_agv": assigned_agv,
                "in_transit": in_transit,
                "ready_to_finish_transport": ready_finish,
                "location": job.get("location", None),
                "processing_machine": processing_mid,
                "in_machine_queue": in_queue,
                "has_pending_event": has_pending_event,
                "in_task_pool": in_pool,
                "healthy_candidates": healthy_candidates,
            }
            unfinished.append(rec)

            if ready_finish:
                categories["waiting_final_transport"].append(jid)
            if in_transit:
                categories["in_transit"].append(jid)
            if processing_mid is not None:
                categories["processing"].append(jid)
            if in_queue:
                categories["machine_queue"].append(jid)
            if cur_op >= released_op and cur_op < ops_len:
                categories["not_released_yet"].append(jid)
            if in_pool:
                categories["in_task_pool"].append(jid)
            if cur_op < ops_len and len(healthy_candidates) == 0:
                categories["no_healthy_machine_candidate"].append(jid)

            stale_machine = (
                assigned_machine is not None
                and not in_transit
                and processing_mid is None
                and not in_queue
            )
            if stale_machine:
                categories["stale_assigned_machine"].append(jid)

            stale_agv = (
                assigned_agv is not None
                and not in_transit
                and processing_mid is None
                and not in_queue
            )
            if stale_agv:
                categories["stale_assigned_agv"].append(jid)

            orphan = (
                (not ready_finish)
                and (not in_transit)
                and (processing_mid is None)
                and (not in_queue)
                and (not in_pool)
                and (not has_pending_event)
            )
            if orphan:
                categories["orphan_jobs"].append(jid)

        summary = {
            "t": float(self.t),
            "num_total_jobs": int(len(self.jobs)),
            "num_done_jobs": int(sum(1 for j in self.jobs.values() if j.get("done", False))),
            "num_unfinished_jobs": int(len(unfinished)),
            "task_pool_size": int(len(task_pool)),
            "idle_agv_count": int(sum(1 for a in self.agvs.values() if not bool(a.get("busy", False)))),
            "pending_event_type_counts": self._pending_event_type_counts(),
            "categories": categories,
            "unfinished_jobs": unfinished,
        }
        return summary

    def _classify_job_lifecycle_state(self, job_id: str, job: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        """
        Classify one job into exactly one dominant lifecycle state.

        States:
        - done
        - ready_final_transport
        - in_transit
        - processing
        - machine_queue
        - agv_task_queue
        - schedulable_now
        - future_not_released
        - blocked_no_healthy_machine
        - orphan
        """
        jid = str(job_id)
        ops = job.get("operations", []) or []
        cur_op = int(job.get("current_op", 0))
        released_op = int(job.get("released_op", 1))

        done = bool(job.get("done", False))
        in_transit = bool(job.get("in_transit", False))
        ready_finish = bool(job.get("_ready_to_finish_transport", False))
        assigned_machine = job.get("assigned_machine", None)
        assigned_agv = job.get("assigned_agv", None)

        processing_mid = self._job_processing_machine(jid)
        in_queue = self._job_in_any_machine_queue(jid)
        in_agv_task_list = self._job_in_any_agv_task_list(jid)
        has_pending_event = self._job_has_pending_event(jid)

        healthy_candidates = []
        if cur_op < len(ops):
            op = ops[cur_op]
            proc_map = op.get("proc_time", {}) or {}
            for raw_mid in proc_map.keys():
                mid = self._norm_machine_id(raw_mid)
                mob = self.machines.get(mid, None)
                if mob is None:
                    continue
                is_faulty = bool(mob.get("faulty", mob.get("is_faulty", False)))
                if not is_faulty:
                    healthy_candidates.append(mid)

        schedulable_now = (
            (not done)
            and (not ready_finish)
            and (not in_transit)
            and (processing_mid is None)
            and (not in_queue)
            and (not in_agv_task_list)
            and (cur_op < len(ops))
            and (cur_op < released_op)
            and (len(healthy_candidates) > 0)
        )

        future_not_released = (
            (not done)
            and (not ready_finish)
            and (not in_transit)
            and (processing_mid is None)
            and (not in_queue)
            and (not in_agv_task_list)
            and (cur_op < len(ops))
            and (cur_op >= released_op)
        )

        blocked_no_healthy_machine = (
            (not done)
            and (not ready_finish)
            and (not in_transit)
            and (processing_mid is None)
            and (not in_queue)
            and (not in_agv_task_list)
            and (cur_op < len(ops))
            and (cur_op < released_op)
            and (len(healthy_candidates) == 0)
        )

        if done:
            state = "done"
        elif in_transit:
            state = "in_transit"
        elif ready_finish:
            state = "ready_final_transport"
        elif processing_mid is not None:
            state = "processing"
        elif in_queue:
            state = "machine_queue"
        elif in_agv_task_list:
            state = "agv_task_queue"
        elif schedulable_now:
            state = "schedulable_now"
        elif future_not_released:
            state = "future_not_released"
        elif blocked_no_healthy_machine:
            state = "blocked_no_healthy_machine"
        else:
            state = "orphan"

        detail = {
            "job_id": jid,
            "state": state,
            "current_op": cur_op,
            "released_op": released_op,
            "ops_len": len(ops),
            "done": done,
            "ready_final_transport": ready_finish,
            "in_transit": in_transit,
            "assigned_machine": assigned_machine,
            "assigned_agv": assigned_agv,
            "processing_machine": processing_mid,
            "in_machine_queue": in_queue,
            "in_agv_task_list": in_agv_task_list,
            "has_pending_event": has_pending_event,
            "healthy_candidates": healthy_candidates,
            "location": job.get("location", None),
        }
        return state, detail
    
    def _audit_lifecycle_states(self) -> Dict[str, Any]:
        """
        Audit lifecycle state per decision point.

        Checks:
        1. each unfinished job can be classified into one dominant lifecycle state
        2. some combinations are illegal / suspicious
        3. task_pool consistency for schedulable_now / ready_final_transport jobs

        Returns:
            {
                "t": ...,
                "total_issues": int,
                "problems": {...},
                "state_counts": {...},
                "job_details": [...]
            }
        """
        task_pool = self.build_task_pool()
        task_pool_pairs = set()
        task_pool_jobs = set()
        for t in task_pool:
            jid = str(t.get("job_id", None))
            op_id = int(t.get("op_id", -1))
            is_logistics_only = bool(t.get("is_logistics_only", False))
            task_pool_pairs.add((jid, op_id, is_logistics_only))
            task_pool_jobs.add(jid)

        problems = {
            "orphan_jobs": [],
            "done_but_active": [],
            "ready_final_transport_missing_pool": [],
            "ready_final_transport_but_busy_flags_inconsistent": [],
            "in_transit_without_assigned_agv": [],
            "processing_without_assigned_machine": [],
            "machine_queue_with_assigned_agv": [],
            "agv_task_queue_without_assigned_agv": [],
            "schedulable_now_missing_pool": [],
            "future_not_released_but_in_pool": [],
            "blocked_no_healthy_machine_but_in_pool": [],
        }

        state_counts = {}
        job_details = []

        for jid, job in self.jobs.items():
            state, detail = self._classify_job_lifecycle_state(jid, job)
            job_details.append(detail)
            state_counts[state] = state_counts.get(state, 0) + 1

            cur_op = int(detail["current_op"])
            released_op = int(detail["released_op"])
            ops_len = int(detail["ops_len"])

            in_pool_now = (
                (str(jid) in task_pool_jobs)
                or ((str(jid), cur_op, False) in task_pool_pairs)
                or ((str(jid), cur_op, True) in task_pool_pairs)
            )

            if state == "orphan":
                problems["orphan_jobs"].append(str(jid))

            if bool(job.get("done", False)):
                if (
                    bool(job.get("in_transit", False))
                    or self._job_processing_machine(jid) is not None
                    or self._job_in_any_machine_queue(jid)
                    or self._job_in_any_agv_task_list(jid)
                    or job.get("assigned_machine", None) is not None
                    or job.get("assigned_agv", None) is not None
                ):
                    problems["done_but_active"].append(str(jid))

            if state == "ready_final_transport":
                ready_finish_task_in_pool = False
                for t in task_pool:
                    if str(t.get("job_id", None)) == str(jid) and bool(t.get("is_logistics_only", False)):
                        ready_finish_task_in_pool = True
                        break

                finish_scheduled = bool(job.get("_finish_transport_scheduled", False))
                finish_locked = bool(job.get("_finish_transport_locked", False))
                in_transit = bool(job.get("in_transit", False))
                assigned_agv = job.get("assigned_agv", None)

                if (not finish_scheduled) and (not finish_locked) and (not in_transit) and (assigned_agv is None):
                    if not ready_finish_task_in_pool:
                        problems["ready_final_transport_missing_pool"].append(str(jid))

                if in_transit and assigned_agv is None:
                    problems["ready_final_transport_but_busy_flags_inconsistent"].append(str(jid))

            if state == "in_transit":
                if job.get("assigned_agv", None) is None:
                    problems["in_transit_without_assigned_agv"].append(str(jid))

            if state == "processing":
                if job.get("assigned_machine", None) is None:
                    problems["processing_without_assigned_machine"].append(str(jid))

            if state == "machine_queue":
                if job.get("assigned_agv", None) is not None and not bool(job.get("in_transit", False)):
                    problems["machine_queue_with_assigned_agv"].append(str(jid))

            if state == "agv_task_queue":
                if job.get("assigned_agv", None) is None:
                    problems["agv_task_queue_without_assigned_agv"].append(str(jid))

            if state == "schedulable_now":
                if not in_pool_now:
                    problems["schedulable_now_missing_pool"].append(str(jid))

            if state == "future_not_released":
                if in_pool_now:
                    problems["future_not_released_but_in_pool"].append(str(jid))

            if state == "blocked_no_healthy_machine":
                if in_pool_now:
                    problems["blocked_no_healthy_machine_but_in_pool"].append(str(jid))

        total_issues = sum(len(v) for v in problems.values())
        return {
            "t": float(self.t),
            "total_issues": int(total_issues),
            "problems": problems,
            "state_counts": state_counts,
            "job_details": job_details,
            "task_pool_size": int(len(task_pool)),
        }

    def _print_lifecycle_audit(self, tag: str = "LIFECYCLE_AUDIT") -> None:
        rep = self._audit_lifecycle_states()
        if rep["total_issues"] <= 0 and (not bool(self.debug.get("debug_lifecycle_summary", False))):
            return

        print(f"\n[DBG {tag}] t={rep['t']} total_issues={rep['total_issues']} task_pool_size={rep['task_pool_size']}")
        print("  state_counts =", rep["state_counts"])

        for k, v in rep["problems"].items():
            if len(v) > 0:
                print(f"  {k}: {v}")
    
    def _task_pool_entry_key(self, task: Dict[str, Any]) -> Tuple[str, int, bool]:
        """
        Unique structural key for one task_pool entry:
        (job_id, op_id, is_logistics_only)

        is_future_release sengaja dihapus dari key karena desain baru
        tidak lagi memakai future task sebagai kandidat aktif.
        """
        return (
            str(task.get("job_id", None)),
            int(task.get("op_id", -1)),
            bool(task.get("is_logistics_only", False)),
        )
    
    def _expected_task_pool_entries(self) -> Dict[Tuple[str, int, bool], Dict[str, Any]]:
        """
        Reconstruct which task entries SHOULD appear in task_pool
        based on the NEW design:

        Only two valid active task types:
        1) current frontier processing task (to_machine)
        2) final logistics-only task (finish_transport)

        No future released task, no reserved future op.
        """
        expected: Dict[Tuple[str, int, bool], Dict[str, Any]] = {}
        all_agvs = list(self.agvs.keys())

        for job_id, job in self.jobs.items():
            if bool(job.get("done", False)):
                continue

            ops = job.get("operations", []) or []
            current_op = int(job.get("current_op", 0))
            released_op = int(job.get("released_op", 1))

            # ============================================================
            # CASE A: final transport logistics-only
            # ============================================================
            if current_op >= len(ops):
                ready_finish = bool(job.get("_ready_to_finish_transport", False))
                finish_scheduled = bool(job.get("_finish_transport_scheduled", False))
                finish_locked = bool(job.get("_finish_transport_locked", False))
                in_transit = bool(job.get("in_transit", False))
                assigned_agv = job.get("assigned_agv", None)

                if ready_finish and (not finish_scheduled) and (not finish_locked) and (not in_transit) and (assigned_agv is None):
                    key = (str(job_id), int(current_op), True)
                    expected[key] = {
                        "reason": "final_transport_ready",
                        "pickup_location": int(job.get("location", 0)),
                        "candidate_machines": [],
                        "candidate_agvs": list(all_agvs),
                    }
                continue

            # ============================================================
            # CASE B: only CURRENT frontier op may appear
            # ============================================================
            if current_op >= released_op:
                continue

            frontier_live = False

            if self._op_is_active(job, current_op):
                frontier_live = True

            if (not frontier_live) and bool(job.get("in_transit", False)):
                last_tr = job.get("_last_transport", None)
                tr_op = current_op
                if isinstance(last_tr, dict):
                    try:
                        tr_op = int(last_tr.get("op_id", current_op))
                    except Exception:
                        tr_op = current_op

                if int(tr_op) == int(current_op):
                    frontier_live = True

            if (not frontier_live):
                proc_op = job.get("_processing_op_id", None)
                try:
                    if (proc_op is not None) and (int(proc_op) == int(current_op)):
                        frontier_live = True
                except Exception:
                    pass

            frontier_reopened = self._is_reopened_frontier(job)
            current_frontier_active = bool(frontier_live and (not frontier_reopened))

            if current_frontier_active:
                continue

            op_id = current_op
            if op_id < 0 or op_id >= len(ops):
                continue

            op = ops[op_id]
            proc_map = op.get("proc_time", None)
            if not isinstance(proc_map, dict) or len(proc_map) == 0:
                continue

            machine_candidates_all = []
            machine_candidates_healthy = []

            for raw_mid in proc_map.keys():
                mid = self._norm_machine_id(raw_mid)
                mob = self.machines.get(mid, None)
                if mob is None:
                    mob = self.machines.get(raw_mid, None) or self.machines.get(str(raw_mid), None)
                    if mob is None:
                        continue
                    mid = raw_mid if raw_mid in self.machines else str(raw_mid)

                machine_candidates_all.append(mid)

                is_faulty = bool(mob.get("faulty", mob.get("is_faulty", False)))
                if not is_faulty:
                    machine_candidates_healthy.append(mid)

            if len(machine_candidates_all) == 0:
                continue

            is_unavailable = (len(machine_candidates_healthy) == 0)

            # hard-lock per-op:
            # even if op is released, once this exact op becomes active/assigned,
            # it must not stay in task_pool.
            if self._op_is_active(job, op_id):
                continue
            key = (str(job_id), int(op_id), False)
            expected[key] = {
                "reason": "current_frontier_schedulable",
                "pickup_location": int(job.get("location", 0)),
                "candidate_machines": list(machine_candidates_all),
                "candidate_machines_all": list(machine_candidates_all),
                "candidate_machines_healthy": list(machine_candidates_healthy),
                "is_unavailable": bool(is_unavailable),
                "candidate_agvs": list(all_agvs),
            }

        return expected

    def _audit_task_pool_eligibility(self) -> Dict[str, Any]:
        """
        Audit correctness of task_pool against NEW active-task rules.

        Checks:
        1. missing expected task entries
        2. unexpected task entries
        3. duplicate task entries
        4. malformed candidate sets
        5. no future/non-frontier processing task may appear
        """
        task_pool = self.build_task_pool()
        expected = self._expected_task_pool_entries()

        actual_map: Dict[Tuple[str, int, bool], List[Dict[str, Any]]] = {}
        for task in task_pool:
            k = self._task_pool_entry_key(task)
            actual_map.setdefault(k, []).append(task)

        problems = {
            "missing_expected_tasks": [],
            "unexpected_tasks": [],
            "duplicate_task_entries": [],
            "non_logistics_empty_machine_candidates": [],
            "logistics_has_machine_candidates": [],
            "invalid_candidate_machines_in_task": [],
            "candidate_agvs_not_all_agvs": [],
            "pickup_location_mismatch": [],
            "done_job_in_task_pool": [],
            "non_frontier_op_in_task_pool": [],
            "active_job_still_in_task_pool": [],
        }

        all_agvs = set(str(aid) for aid in self.agvs.keys())

        # missing expected
        for k, meta in expected.items():
            if k not in actual_map:
                problems["missing_expected_tasks"].append({
                    "key": k,
                    "reason": meta.get("reason", None),
                })

        # inspect actual pool
        for k, tasks in actual_map.items():
            jid, op_id, is_logistics_only = k

            if k not in expected:
                problems["unexpected_tasks"].append({
                    "key": k,
                    "count": len(tasks),
                })

            if len(tasks) > 1:
                problems["duplicate_task_entries"].append({
                    "key": k,
                    "count": len(tasks),
                })

            for task in tasks:
                job = self.jobs.get(jid, None)

                if isinstance(job, dict) and bool(job.get("done", False)):
                    problems["done_job_in_task_pool"].append({"key": k})

                cand_m = list(task.get("candidate_machines", []) or [])
                cand_a = list(task.get("candidate_agvs", []) or [])
                pickup_loc = int(task.get("pickup_location", -999))

                if is_logistics_only:
                    if len(cand_m) > 0:
                        problems["logistics_has_machine_candidates"].append({
                            "key": k,
                            "candidate_machines": cand_m,
                        })
                else:
                    if len(cand_m) == 0:
                        problems["non_logistics_empty_machine_candidates"].append({
                            "key": k,
                        })

                if set(str(x) for x in cand_a) != all_agvs:
                    problems["candidate_agvs_not_all_agvs"].append({
                        "key": k,
                        "candidate_agvs": cand_a,
                    })

                if isinstance(job, dict):
                    cur_op = int(job.get("current_op", 0))

                    # processing task must be exactly current frontier op
                    if (not is_logistics_only) and int(op_id) != int(cur_op):
                        problems["non_frontier_op_in_task_pool"].append({
                            "key": k,
                            "current_op": cur_op,
                        })

                    # active job must not still appear in pool
                    if (
                        self._op_is_active(job, int(op_id))
                        or bool(job.get("in_transit", False))
                        or job.get("assigned_machine", None) is not None
                        or job.get("assigned_agv", None) is not None
                        or self._job_is_currently_processing(jid)
                        or self._job_in_any_machine_queue(jid)
                        or self._job_in_any_agv_task_list(jid)
                    ):
                        problems["active_job_still_in_task_pool"].append({
                            "key": k,
                            "in_transit": bool(job.get("in_transit", False)),
                            "assigned_machine": job.get("assigned_machine", None),
                            "assigned_agv": job.get("assigned_agv", None),
                        })

                    # valid healthy machine candidates
                    ops = job.get("operations", []) or []
                    if 0 <= int(op_id) < len(ops) and not is_logistics_only:
                        proc_map = ops[int(op_id)].get("proc_time", {}) or {}
                        valid_healthy = set()

                        for raw_mid in proc_map.keys():
                            mid = self._norm_machine_id(raw_mid)
                            mob = self.machines.get(mid, None)
                            if mob is None:
                                mob = self.machines.get(raw_mid, None) or self.machines.get(str(raw_mid), None)
                                if mob is None:
                                    continue
                                mid = raw_mid if raw_mid in self.machines else str(raw_mid)

                            is_faulty = bool(mob.get("faulty", mob.get("is_faulty", False)))
                            if not is_faulty:
                                valid_healthy.add(str(mid))

                        bad = [str(x) for x in cand_m if str(x) not in valid_healthy]
                        if len(bad) > 0:
                            problems["invalid_candidate_machines_in_task"].append({
                                "key": k,
                                "bad_candidates": bad,
                                "valid_healthy": sorted(valid_healthy),
                            })

                if k in expected:
                    exp_pickup = int(expected[k].get("pickup_location", pickup_loc))
                    if int(pickup_loc) != exp_pickup:
                        problems["pickup_location_mismatch"].append({
                            "key": k,
                            "actual_pickup": int(pickup_loc),
                            "expected_pickup": int(exp_pickup),
                        })

        total_issues = sum(len(v) for v in problems.values())
        return {
            "t": float(self.t),
            "total_issues": int(total_issues),
            "task_pool_size": int(len(task_pool)),
            "expected_size": int(len(expected)),
            "actual_keys": sorted([str(k) for k in actual_map.keys()]),
            "expected_keys": sorted([str(k) for k in expected.keys()]),
            "problems": problems,
        }
    
    def _print_task_pool_eligibility_audit(self, tag: str = "TASK_POOL_ELIGIBILITY") -> None:
        rep = self._audit_task_pool_eligibility()
        if rep["total_issues"] <= 0 and (not bool(self.debug.get("debug_task_pool_eligibility_summary", False))):
            return

        print(
            f"\n[DBG {tag}] "
            f"t={rep['t']} total_issues={rep['total_issues']} "
            f"task_pool_size={rep['task_pool_size']} expected_size={rep['expected_size']}"
        )

        for k, v in rep["problems"].items():
            if len(v) > 0:
                print(f"  {k}: {v}")
    
    def _audit_rework_lifecycle(self) -> Dict[str, Any]:
        """
        Audit rework lifecycle at decision point.

        Focus:
        - rework counters vs max_times
        - whether a rework cycle is properly opened/closed
        - whether reopened jobs stay in valid states
        - whether reopened jobs disappear silently
        """
        dist_cfg = self.config.get("disturbance", {}) if isinstance(self.config, dict) else {}
        max_times = int(dist_cfg.get("rework_max_times", self.config.get("rework_max_times", 1)))

        problems = {
            "rework_count_exceeds_max": [],
            "rework_completed_exceeds_count": [],
            "rework_open_without_counter": [],
            "rework_open_but_done": [],
            "rework_target_op_invalid": [],
            "rework_open_orphan_state": [],
            "rework_open_idle_but_not_in_finished_area": [],
            "rework_pending_but_not_open": [],
            "rework_missing_enter_time": [],
            "rework_close_before_enter": [],
            "rework_ready_final_transport_inconsistent": [],
        }

        state_counts = {}
        rework_details = []

        for jid, job in self.jobs.items():
            rework_count = int(job.get("rework_count", 0))
            rework_cycle = int(job.get("_rework_cycle", 0))
            rework_completed = int(job.get("_rework_completed_cycles", 0))
            rework_open = bool(job.get("_rework_open", False))
            target_op = job.get("_rework_target_op", None)
            enter_t = job.get("_rework_enter_time", None)
            close_t = job.get("_rework_close_time", None)

            if rework_count <= 0 and rework_cycle <= 0 and rework_completed <= 0 and (not rework_open):
                continue

            state, detail = self._classify_job_lifecycle_state(jid, job)
            state_counts[state] = state_counts.get(state, 0) + 1

            rec = {
                "job_id": str(jid),
                "state": state,
                "rework_count": rework_count,
                "rework_cycle": rework_cycle,
                "rework_completed_cycles": rework_completed,
                "rework_open": rework_open,
                "rework_target_op": target_op,
                "rework_enter_time": enter_t,
                "rework_close_time": close_t,
                "current_op": int(job.get("current_op", 0)),
                "ops_len": int(len(job.get("operations", []) or [])),
                "done": bool(job.get("done", False)),
                "location": job.get("location", None),
                "assigned_machine": job.get("assigned_machine", None),
                "assigned_agv": job.get("assigned_agv", None),
                "last_event": job.get("_rework_last_event", None),
            }
            rework_details.append(rec)

            ops_len = int(len(job.get("operations", []) or []))
            cur_op = int(job.get("current_op", 0))
            location = int(job.get("location", -999))
            finished_loc = int(getattr(self, "finished_area_loc", 21))

            if rework_count > max_times:
                problems["rework_count_exceeds_max"].append(str(jid))

            if rework_completed > rework_count:
                problems["rework_completed_exceeds_count"].append(str(jid))

            if rework_open and rework_count <= 0:
                problems["rework_open_without_counter"].append(str(jid))

            if rework_open and bool(job.get("done", False)):
                problems["rework_open_but_done"].append(str(jid))

            if rework_open:
                if (target_op is None) or (int(target_op) < 0) or (int(target_op) >= max(ops_len, 1)):
                    problems["rework_target_op_invalid"].append(str(jid))
                elif cur_op < int(target_op):
                    problems["rework_target_op_invalid"].append(str(jid))

                if enter_t is None:
                    problems["rework_missing_enter_time"].append(str(jid))

                if state == "orphan":
                    problems["rework_open_orphan_state"].append(str(jid))

                # Valid nuance:
                # - for early rework idle states (schedulable / waiting release / blocked),
                #   job should still be at finished area because rework is reopened from there.
                # - but once rework has completed all ops again, state can become
                #   ready_final_transport at the LAST MACHINE location, which is valid.
                idle_like_strict = (
                    state in ("schedulable_now", "future_not_released", "blocked_no_healthy_machine")
                )
                if idle_like_strict and location != finished_loc and not bool(job.get("in_transit", False)):
                    problems["rework_open_idle_but_not_in_finished_area"].append(str(jid))

            if state == "ready_final_transport" and (rework_open or rework_completed > 0):
                finish_scheduled = bool(job.get("_finish_transport_scheduled", False))
                finish_locked = bool(job.get("_finish_transport_locked", False))
                assigned_agv = job.get("assigned_agv", None)

                if bool(job.get("done", False)):
                    problems["rework_ready_final_transport_inconsistent"].append(str(jid))

                if bool(job.get("in_transit", False)):
                    problems["rework_ready_final_transport_inconsistent"].append(str(jid))

            # suspicious: a rework cycle has been started but somehow no longer open,
            # yet it has not been completed either.
            if (rework_count > rework_completed) and (not rework_open) and (not bool(job.get("done", False))):
                problems["rework_pending_but_not_open"].append(str(jid))

            if (enter_t is not None) and (close_t is not None):
                if float(close_t) + 1e-9 < float(enter_t):
                    problems["rework_close_before_enter"].append(str(jid))

        total_issues = sum(len(v) for v in problems.values())
        return {
            "t": float(self.t),
            "total_issues": int(total_issues),
            "problems": problems,
            "state_counts": state_counts,
            "rework_details": rework_details,
        }
    
    def _print_rework_lifecycle_audit(self, tag: str = "REWORK_LIFECYCLE") -> None:
        rep = self._audit_rework_lifecycle()
        if rep["total_issues"] <= 0 and (not bool(self.debug.get("debug_rework_lifecycle_summary", False))):
            return

        print(f"\n[DBG {tag}] t={rep['t']} total_issues={rep['total_issues']}")
        print("  state_counts =", rep["state_counts"])

        for k, v in rep["problems"].items():
            if len(v) > 0:
                print(f"  {k}: {v}")
    
    def _audit_breakdown_repair_lifecycle(self) -> Dict[str, Any]:
        """
        Audit breakdown / repair lifecycle at decision point.

        Focus:
        - faulty machine flags vs repair scheduling
        - healthy machine flags after repair
        - interrupted/released jobs consistency
        - no impossible state for faulty machine
        """
        problems = {
            "faulty_machine_without_repair_time": [],
            "faulty_machine_without_pending_repair_event": [],
            "healthy_machine_with_future_repair_time": [],
            "healthy_machine_with_open_breakdown_cycle": [],
            "faulty_machine_busy": [],
            "faulty_machine_with_current_job": [],
            "faulty_machine_with_invalid_queue_jobs": [],
            "released_job_still_assigned_to_faulty_machine": [],
            "released_job_still_processing_on_faulty_machine": [],
            "breakdown_cycle_count_mismatch": [],
            "repair_timestamp_in_open_breakdown_cycle": [],
        }

        machine_details = []
        state_counts = {
            "faulty": 0,
            "healthy": 0,
            "open_cycles": 0,
        }

        # helper: check pending repair event
        def _has_pending_repair_event(mid: str, t_now: float) -> bool:
            for item in list(getattr(self, "event_queue", [])):
                ev = self._extract_event_dict(item)
                if not isinstance(ev, dict):
                    continue
                if ev.get("type") != "machine_repair_done":
                    continue
                ev_mid = self._norm_machine_id(ev.get("machine_id", None))
                if ev_mid != self._norm_machine_id(mid):
                    continue
                if float(ev.get("time", -1.0)) >= float(t_now) - 1e-9:
                    return True
            return False

        for mid, m in self.machines.items():
            mid_norm = self._norm_machine_id(mid)
            t_now = float(self.t)

            is_faulty = bool(m.get("faulty", m.get("is_faulty", False)))
            repair_done_time = m.get("repair_done_time", None)
            busy = bool(m.get("busy", False))
            cur_job = m.get("current_job_id", None)
            q = list(m.get("queue", []) or [])

            bd_cycle = int(m.get("_bd_cycle", 0))
            bd_completed = int(m.get("_bd_completed_cycles", 0))
            bd_open = bool(m.get("_bd_open", False))
            bd_last_breakdown_time = m.get("_bd_last_breakdown_time", None)
            bd_last_repair_time = m.get("_bd_last_repair_time", None)

            if is_faulty:
                state_counts["faulty"] += 1
            else:
                state_counts["healthy"] += 1
            if bd_open:
                state_counts["open_cycles"] += 1

            machine_details.append({
                "machine_id": str(mid_norm),
                "is_faulty": is_faulty,
                "busy": busy,
                "current_job_id": cur_job,
                "queue_len": len(q),
                "repair_done_time": repair_done_time,
                "bd_cycle": bd_cycle,
                "bd_completed_cycles": bd_completed,
                "bd_open": bd_open,
                "bd_last_breakdown_time": bd_last_breakdown_time,
                "bd_last_repair_time": bd_last_repair_time,
            })

            if is_faulty and repair_done_time is None:
                problems["faulty_machine_without_repair_time"].append(str(mid_norm))

            if is_faulty and (not _has_pending_repair_event(mid_norm, t_now)):
                problems["faulty_machine_without_pending_repair_event"].append(str(mid_norm))

            if (not is_faulty) and (repair_done_time is not None) and float(repair_done_time) > t_now + 1e-9:
                problems["healthy_machine_with_future_repair_time"].append(str(mid_norm))

            if (not is_faulty) and bd_open:
                problems["healthy_machine_with_open_breakdown_cycle"].append(str(mid_norm))

            if is_faulty and busy:
                problems["faulty_machine_busy"].append(str(mid_norm))

            if is_faulty and (cur_job is not None):
                problems["faulty_machine_with_current_job"].append(str(mid_norm))

            if is_faulty and len(q) > 0:
                bad_q = []
                for jid in q:
                    if jid not in self.jobs:
                        bad_q.append(str(jid))
                        continue
                    job = self.jobs[jid]
                    if not bool(job.get("in_transit", False)):
                        bad_q.append(str(jid))
                if len(bad_q) > 0:
                    problems["faulty_machine_with_invalid_queue_jobs"].append({
                        "machine_id": str(mid_norm),
                        "jobs": bad_q,
                    })

            if bd_cycle < bd_completed:
                problems["breakdown_cycle_count_mismatch"].append(str(mid_norm))

            if (bd_last_breakdown_time is not None) and (bd_last_repair_time is not None):
                if bool(m.get("_bd_open", False)) and float(bd_last_repair_time) > float(bd_last_breakdown_time) + 1e-9:
                    problems["repair_timestamp_in_open_breakdown_cycle"].append(str(mid_norm))

        # released jobs must not remain stuck on faulty machine
        for jid, job in self.jobs.items():
            assigned_mid = self._norm_machine_id(job.get("assigned_machine", None))
            processing_mid = self._job_processing_machine(jid)

            if assigned_mid is not None and assigned_mid in self.machines:
                m = self.machines[assigned_mid]
                if bool(m.get("faulty", m.get("is_faulty", False))) and (not bool(job.get("in_transit", False))):
                    problems["released_job_still_assigned_to_faulty_machine"].append({
                        "job_id": str(jid),
                        "assigned_machine": str(assigned_mid),
                    })

            if processing_mid is not None and processing_mid in self.machines:
                m = self.machines[processing_mid]
                if bool(m.get("faulty", m.get("is_faulty", False))):
                    problems["released_job_still_processing_on_faulty_machine"].append(str(jid))

        total_issues = sum(len(v) for v in problems.values())
        return {
            "t": float(self.t),
            "total_issues": int(total_issues),
            "state_counts": state_counts,
            "problems": problems,
            "machine_details": machine_details,
        }

    def _print_breakdown_repair_audit(self, tag: str = "BREAKDOWN_REPAIR") -> None:
        rep = self._audit_breakdown_repair_lifecycle()
        if rep["total_issues"] <= 0 and (not bool(self.debug.get("debug_breakdown_repair_summary", False))):
            return

        print(f"\n[DBG {tag}] t={rep['t']} total_issues={rep['total_issues']}")
        print("  state_counts =", rep["state_counts"])

        for k, v in rep["problems"].items():
            if len(v) > 0:
                print(f"  {k}: {v}")
    
    def _machine_has_pending_process_event(self, machine_id: str) -> bool:
        mid = self._norm_machine_id(machine_id)
        for item in list(getattr(self, "event_queue", [])):
            ev = self._extract_event_dict(item)
            if not isinstance(ev, dict):
                continue
            if ev.get("type") not in ("process_start", "process_end"):
                continue
            ev_mid = self._norm_machine_id(ev.get("machine_id", None))
            if ev_mid == mid:
                return True
        return False
    
    def _debug_events_for_machine(self, machine_id: str) -> List[Dict[str, Any]]:
        out = []
        mid = self._norm_machine_id(machine_id)
        for item in list(getattr(self, "event_queue", [])):
            ev = self._extract_event_dict(item)
            if not isinstance(ev, dict):
                continue
            ev_mid = self._norm_machine_id(ev.get("machine_id", None))
            if ev_mid == mid:
                out.append({
                    "type": ev.get("type", None),
                    "time": float(ev.get("time", 0.0)),
                    "job_id": ev.get("job_id", None),
                    "machine_id": ev.get("machine_id", None),
                })
        return out

    def _repair_busy_machine_without_process_event(self, machine_id: str, current_time: float) -> bool:
        """
        Self-heal for impossible state:
        healthy machine is busy, has current_job_id, but no pending process event.

        Action:
        - release the bound job back to task pool
        - clear machine busy/current_job state
        - try starting next valid queued job

        Returns True if repair was applied.
        """
        mid = self._norm_machine_id(machine_id)
        if mid is None or mid not in self.machines:
            return False

        m = self.machines[mid]
        is_faulty = bool(m.get("faulty", m.get("is_faulty", False)))
        if is_faulty:
            return False

        busy = bool(m.get("busy", False))
        cur_job = m.get("current_job_id", None)
        has_proc_event = self._machine_has_pending_process_event(mid)

        if (not busy) or cur_job is None or has_proc_event:
            return False

        jid = str(cur_job)

        print(
            "[DBG repair_busy_machine_without_process_event]",
            "machine_id=", mid,
            "job_id=", jid,
            "t=", float(current_time),
            "queue_len=", len(m.get("queue", []) or []),
            "dbg_last_state_tag=", m.get("_dbg_last_state_tag", None),
            "dbg_last_state_time=", m.get("_dbg_last_state_time", None),
        )

        # release stuck job back to task pool
        try:
            self.event_manager._release_job_for_reschedule(
                job_id=jid,
                machine_id=mid,
                clear_transit=False,
                current_time=float(current_time),
            )
        except Exception as e:
            print(
                "[DBG repair_busy_machine_without_process_event_release_failed]",
                "machine_id=", mid,
                "job_id=", jid,
                "err=", repr(e),
            )

        # hard reset machine state
        m["busy"] = False
        m["current_job_id"] = None
        m["completion_time"] = float(current_time)
        m["last_start_time"] = None
        if "current_op_id" in m:
            m["current_op_id"] = None

        m["_dbg_last_state_tag"] = "repair_busy_machine_without_process_event"
        m["_dbg_last_state_time"] = float(current_time)
        m["_dbg_last_state_extra"] = {"released_job_id": jid}

        # try continue production if queue still has valid head later
        try:
            self.event_manager._start_next_valid_job_on_machine(mid, float(current_time))
        except Exception as e:
            print(
                "[DBG repair_busy_machine_without_process_event_restart_failed]",
                "machine_id=", mid,
                "err=", repr(e),
            )

        return True

    def _audit_machine_queue_stall(self) -> Dict[str, Any]:
        problems = {
            "healthy_idle_machine_with_queue_but_no_start": [],
            "healthy_busy_machine_without_process_event": [],
            "healthy_busy_machine_without_current_job": [],
            "healthy_machine_current_job_not_processing_and_no_event": [],
            "healthy_idle_machine_waiting_future_op": [],
        }

        def _scan_queue_state(machine_queue) -> Tuple[str, Dict[str, Any]]:
            """
            Return:
              - "future_wait" if all visible entries are future-op parked entries
              - "has_startable_current" if there exists at least one current-frontier executable op
              - "stale_or_unknown" otherwise
            """
            if not isinstance(machine_queue, list) or len(machine_queue) == 0:
                return "empty", {}

            future_items = []
            startable_items = []
            stale_items = []

            for item in machine_queue:
                if item is None:
                    continue

                if not isinstance(item, dict):
                    stale_items.append(str(item))
                    continue

                jid = str(item.get("job_id", None))
                qop = int(item.get("op_id", -1))

                if jid not in self.jobs:
                    stale_items.append(str(item))
                    continue

                job = self.jobs[jid]
                cur = int(job.get("current_op", 0))
                ops = job.get("operations", []) or []

                if qop > cur:
                    future_items.append({
                        "job_id": jid,
                        "queued_op_id": qop,
                        "current_op": cur,
                    })
                    continue

                if qop < 0 or qop >= len(ops):
                    stale_items.append({
                        "job_id": jid,
                        "queued_op_id": qop,
                        "reason": "invalid_op_index",
                    })
                    continue

                proc_map = ops[qop].get("proc_time", {}) or {}
                if not self._proc_time_on_machine(job, qop, mid_norm) < float("inf"):
                    stale_items.append({
                        "job_id": jid,
                        "queued_op_id": qop,
                        "reason": "machine_not_valid_for_op",
                    })
                    continue

                if qop == cur:
                    startable_items.append({
                        "job_id": jid,
                        "queued_op_id": qop,
                        "current_op": cur,
                    })
                else:
                    stale_items.append({
                        "job_id": jid,
                        "queued_op_id": qop,
                        "current_op": cur,
                        "reason": "past_or_misaligned_op",
                    })

            if len(startable_items) > 0:
                return "has_startable_current", {"startable_items": startable_items[:10]}
            if len(future_items) > 0 and len(stale_items) == 0:
                return "future_wait", {"future_items": future_items[:10]}
            return "stale_or_unknown", {
                "future_items": future_items[:10],
                "stale_items": stale_items[:10],
            }
        
        machine_details = []
        state_counts = {
            "healthy_with_queue": 0,
            "healthy_busy": 0,
            "healthy_idle": 0,
        }

        for mid, m in self.machines.items():
            mid_norm = self._norm_machine_id(mid)
            is_faulty = bool(m.get("faulty", m.get("is_faulty", False)))
            busy = bool(m.get("busy", False))
            cur = m.get("current_job_id", None)
            q = list(m.get("queue", []) or [])
            has_proc_event = self._machine_has_pending_process_event(mid_norm)

            if is_faulty:
                continue

            if len(q) > 0:
                state_counts["healthy_with_queue"] += 1
            if busy:
                state_counts["healthy_busy"] += 1
            else:
                state_counts["healthy_idle"] += 1

            machine_details.append({
                "machine_id": str(mid_norm),
                "busy": busy,
                "current_job_id": cur,
                "queue_len": len(q),
                "completion_time": float(m.get("completion_time", 0.0)),
                "last_start_time": m.get("last_start_time", None),
                "has_pending_process_event": has_proc_event,
            })

            real_q = [x for x in list(q) if x is not None]

            # stall 1: sehat, idle, queue ada, tapi belum ada process event
            if (not busy) and len(real_q) > 0 and (not has_proc_event):
                q_state, q_detail = _scan_queue_state(real_q)

                if q_state == "future_wait":
                    problems["healthy_idle_machine_waiting_future_op"].append({
                        "machine_id": str(mid_norm),
                        "queue_jobs": [str(x) for x in real_q[:10]],
                        "future_detail": q_detail,
                    })
                elif q_state == "has_startable_current":
                    problems["healthy_idle_machine_with_queue_but_no_start"].append({
                        "machine_id": str(mid_norm),
                        "queue_jobs": [str(x) for x in real_q[:10]],
                        "startable_detail": q_detail,
                    })
                else:
                    # stale queue entries are not a real machine-stall;
                    # they indicate queue-cleanup inconsistency instead.
                    problems["healthy_idle_machine_waiting_future_op"].append({
                        "machine_id": str(mid_norm),
                        "queue_jobs": [str(x) for x in real_q[:10]],
                        "future_detail": q_detail,
                    })

            # stall 2: sehat, busy, tapi tidak ada process event
            if busy and (not has_proc_event):
                problems["healthy_busy_machine_without_process_event"].append({
                    "machine_id": str(mid_norm),
                    "current_job_id": cur,
                    "queue_len": len(q),
                    "completion_time": float(m.get("completion_time", 0.0)),
                    "last_start_time": m.get("last_start_time", None),
                    "dbg_last_state_tag": m.get("_dbg_last_state_tag", None),
                    "dbg_last_state_time": m.get("_dbg_last_state_time", None),
                    "dbg_last_state_extra": m.get("_dbg_last_state_extra", None),
                })

            # stall 3: sehat, busy, tapi current job kosong
            if busy and cur is None:
                problems["healthy_busy_machine_without_current_job"].append(str(mid_norm))

            # stall 4: sehat, current_job_id ada, tapi job itu tidak sedang processing
            if cur is not None:
                proc_mid = self._job_processing_machine(str(cur))
                if (proc_mid is None) and (not has_proc_event):
                    problems["healthy_machine_current_job_not_processing_and_no_event"].append({
                        "machine_id": str(mid_norm),
                        "job_id": str(cur),
                    })

        hard_issue_keys = [
            "healthy_idle_machine_with_queue_but_no_start",
            "healthy_busy_machine_without_process_event",
            "healthy_busy_machine_without_current_job",
            "healthy_machine_current_job_not_processing_and_no_event",
        ]

        total_issues = sum(len(problems[k]) for k in hard_issue_keys)

        return {
            "t": float(self.t),
            "total_issues": int(total_issues),
            "problems": problems,
            "state_counts": state_counts,
            "machine_details": machine_details,
        }

    def _print_machine_queue_stall_audit(self, tag: str = "MACHINE_QUEUE_STALL") -> None:
        rep = self._audit_machine_queue_stall()
        if rep["total_issues"] <= 0 and (not bool(self.debug.get("debug_machine_queue_stall_summary", False))):
            return

        print(f"\n[DBG {tag}] t={rep['t']} total_issues={rep['total_issues']}")
        print("  state_counts =", rep["state_counts"])

        for k, v in rep["problems"].items():
            if len(v) > 0:
                print(f"  {k}: {v}")

        for item in rep["problems"].get("healthy_busy_machine_without_process_event", []):
            if isinstance(item, dict):
                mid = item.get("machine_id", None)
                if mid is not None:
                    print(f"  pending_events_for_{mid} =", self._debug_events_for_machine(mid))

    def _audit_metrics_objective_consistency(self) -> Dict[str, Any]:
        """
        Audit consistency of metrics / objective signals at decision point.

        Focus:
        - TTC monotonicity
        - cumulative energy monotonicity
        - done/completion_time consistency
        - reward input finiteness
        - completion_time should not exceed current env time for done jobs
        """
        eps = 1e-9

        problems = {
            "ttc_decreased": [],
            "energy_cum_decreased": [],
            "done_job_without_completion_time": [],
            "done_job_completion_time_after_now": [],
            "reward_input_not_finite": [],
            "done_jobs_count_mismatch": [],
        }

        job_details = []

        # current metrics
        curr_ttc = float(self._compute_TTC())
        curr_ewt = float(self._compute_total_EWT())
        curr_etwt = float(self._compute_total_ETWT())
        curr_e_cum = float(getattr(self, "E_cum", 0.0))

        prev_ttc = float(getattr(self, "prev_TTC", 0.0))
        prev_ewt = float(getattr(self, "prev_total_EWT", 0.0))
        prev_etwt = float(getattr(self, "prev_total_ETWT", 0.0))
        prev_e_norm = float(getattr(self, "prev_E_norm", 0.0))
        t_now = float(getattr(self, "t", 0.0))

        prev_e_cum_audit = getattr(self, "_prev_E_cum_audit", None)
        if prev_e_cum_audit is None:
            prev_e_cum_audit = curr_e_cum

        # -----------------------------
        # 1) monotonicity checks
        # -----------------------------
        if curr_e_cum + eps < float(prev_e_cum_audit):
            problems["energy_cum_decreased"].append({
                "prev_E_cum": float(prev_e_cum_audit),
                "curr_E_cum": curr_e_cum,
            })

        # -----------------------------
        # 2) done/completion_time checks
        # -----------------------------
        actual_done_jobs = 0
        for jid, job in self.jobs.items():
            if not isinstance(job, dict):
                continue

            done = bool(job.get("done", False))
            ctime = job.get("completion_time", None)

            if done:
                actual_done_jobs += 1

                if ctime is None:
                    problems["done_job_without_completion_time"].append(str(jid))
                else:
                    try:
                        ctime_f = float(ctime)
                        if ctime_f > t_now + eps:
                            problems["done_job_completion_time_after_now"].append({
                                "job_id": str(jid),
                                "completion_time": ctime_f,
                                "t_now": t_now,
                            })
                    except Exception:
                        problems["done_job_without_completion_time"].append(str(jid))

            if done:
                job_details.append({
                    "job_id": str(jid),
                    "done": True,
                    "completion_time": job.get("completion_time", None),
                    "due_date": float(job.get("due_date", 0.0)),
                    "weight": float(job.get("weight", job.get("w", job.get("wi", 1.0)))),
                })

        info_done_jobs = None
        if hasattr(self, "_last_info_metrics_audit") and isinstance(self._last_info_metrics_audit, dict):
            info_done_jobs = self._last_info_metrics_audit.get("num_done_jobs", None)

        if info_done_jobs is not None and int(info_done_jobs) != int(actual_done_jobs):
            # NOTE: this can happen due to timing between event handling and info snapshot
            # treat as soft inconsistency, do not raise
            pass

        # -----------------------------
        # 3) finiteness checks
        # -----------------------------
        vals = {
            "curr_ttc": curr_ttc,
            "curr_ewt": curr_ewt,
            "curr_etwt": curr_etwt,
            "curr_E_cum": curr_e_cum,
            "prev_ttc": prev_ttc,
            "prev_ewt": prev_ewt,
            "prev_etwt": prev_etwt,
            "prev_E_norm": prev_e_norm,
            "t_now": t_now,
        }

        for k, v in vals.items():
            if not np.isfinite(float(v)):
                problems["reward_input_not_finite"].append({
                    "name": str(k),
                    "value": float(v),
                })

        total_issues = sum(len(v) for v in problems.values())
        return {
            "t": t_now,
            "total_issues": int(total_issues),
            "problems": problems,
            "metrics": {
                "curr_ttc": curr_ttc,
                "curr_ewt": curr_ewt,
                "curr_etwt": curr_etwt,
                "curr_E_cum": curr_e_cum,
                "prev_ttc": prev_ttc,
                "prev_ewt": prev_ewt,
                "prev_etwt": prev_etwt,
                "prev_E_norm": prev_e_norm,
                "prev_E_cum_audit": float(prev_e_cum_audit),
                "actual_done_jobs": int(actual_done_jobs),
            },
            "job_details": job_details,
        }

    def _print_metrics_objective_audit(self, tag: str = "METRICS_OBJECTIVE") -> None:
        rep = self._audit_metrics_objective_consistency()
        if rep["total_issues"] <= 0 and (not bool(self.debug.get("debug_metrics_objective_summary", False))):
            return

        print(f"\n[DBG {tag}] t={rep['t']} total_issues={rep['total_issues']}")
        print("  metrics =", rep["metrics"])

        for k, v in rep["problems"].items():
            if len(v) > 0:
                print(f"  {k}: {v}")

    def _print_background_only_idle_debug(self):
        diag = self._diagnose_unfinished_jobs()
        print("\n[DBG background_only_idle diagnosis]")
        print("t =", diag["t"])
        print("num_total_jobs =", diag["num_total_jobs"])
        print("num_done_jobs =", diag["num_done_jobs"])
        print("num_unfinished_jobs =", diag["num_unfinished_jobs"])
        print("task_pool_size =", diag["task_pool_size"])
        print("idle_agv_count =", diag["idle_agv_count"])
        print("pending_event_type_counts =", diag["pending_event_type_counts"])
        print("categories =", diag["categories"])
        print("unfinished_jobs_detail =")
        for rec in diag["unfinished_jobs"]:
            print(" ", rec)

    def _audit_consistency(self) -> Dict[str, Any]:
        problems = {
            "job_assigned_machine_but_nowhere": [],
            "job_assigned_agv_but_not_transit": [],
            "job_in_transit_without_agv": [],
            "job_in_transit_without_pending_agv_event": [],
            "job_processing_but_machine_not_busy": [],
            "machine_busy_without_current_job": [],
            "machine_current_job_mismatch": [],
            "job_queue_op_invalid": [],
            "agv_busy_without_pending_event": [],
            "agv_idle_with_task_but_not_started": [],
        }

        def _has_pending_agv_event(aid):
            aid = self._norm_agv_id(aid)
            for item in list(getattr(self, "event_queue", [])):
                ev = item[2] if (isinstance(item, tuple) and len(item) >= 3) else item
                if not isinstance(ev, dict):
                    continue
                if ev.get("type") not in ("agv_arrive_pickup", "agv_arrive_machine", "agv_arrive_finished"):
                    continue
                if self._norm_agv_id(ev.get("agv_id", None)) == aid:
                    return True
            return False

        def _has_pending_job_event(jid):
            for item in list(getattr(self, "event_queue", [])):
                ev = item[2] if (isinstance(item, tuple) and len(item) >= 3) else item
                if not isinstance(ev, dict):
                    continue
                if str(ev.get("job_id", None)) == str(jid):
                    return True
            return False

        for jid, job in self.jobs.items():
            if bool(job.get("done", False)):
                continue

            assigned_machine = job.get("assigned_machine", None)
            assigned_agv = job.get("assigned_agv", None)
            in_transit = bool(job.get("in_transit", False))
            current_op = int(job.get("current_op", 0))
            reserved_op = job.get("reserved_op", None)

            processing_mid = self._job_processing_machine(jid)
            in_queue = self._job_in_any_machine_queue(jid)

            in_agv_task_list = self._job_in_any_agv_task_list(jid)
            assigned_agv_task_queued = (
                assigned_agv is not None and self._job_assigned_agv_id_in_task_list(jid, assigned_agv)
            )

            # legal waiting state:
            # job sudah assigned ke AGV/machine, tapi task masih antre di AGV task_list
            waiting_for_agv_dispatch = (
                (not in_transit)
                and (processing_mid is None)
                and (not in_queue)
                and in_agv_task_list
            )

            if (
                assigned_machine is not None
                and (not in_transit)
                and (processing_mid is None)
                and (not in_queue)
                and (not waiting_for_agv_dispatch)
            ):
                problems["job_assigned_machine_but_nowhere"].append(jid)

            if (
                assigned_agv is not None
                and (not in_transit)
                and (not _has_pending_job_event(jid))
                and (not assigned_agv_task_queued)
            ):
                problems["job_assigned_agv_but_not_transit"].append(jid)

            if in_transit and assigned_agv is None:
                problems["job_in_transit_without_agv"].append(jid)

            if in_transit and assigned_agv is not None and not _has_pending_agv_event(assigned_agv):
                problems["job_in_transit_without_pending_agv_event"].append(jid)

            ops = job.get("operations", []) or []
            if in_queue and current_op < len(ops):
                proc_map = ops[current_op].get("proc_time", {}) or {}
                valid_machines = {self._norm_machine_id(x) for x in proc_map.keys()}
                found_valid_queue = False
                for mid, m in self.machines.items():
                    if jid in m.get("queue", []):
                        if self._norm_machine_id(mid) in valid_machines:
                            found_valid_queue = True
                if not found_valid_queue:
                    problems["job_queue_op_invalid"].append(jid)

        for mid, m in self.machines.items():
            busy = bool(m.get("busy", False))
            cur = m.get("current_job_id", None)

            if busy and cur is None:
                problems["machine_busy_without_current_job"].append(mid)

            if cur is not None:
                cur = str(cur)
                if cur not in self.jobs:
                    problems["machine_current_job_mismatch"].append(mid)
                elif not busy:
                    problems["machine_current_job_mismatch"].append(mid)

        for aid, a in self.agvs.items():
            busy = bool(a.get("busy", False))
            task_list = a.get("task_list", []) or []

            if busy and not _has_pending_agv_event(aid):
                problems["agv_busy_without_pending_event"].append(aid)

            if (not busy) and len(task_list) > 0:
                problems["agv_idle_with_task_but_not_started"].append(aid)

        total_issues = sum(len(v) for v in problems.values())
        return {
            "t": float(self.t),
            "total_issues": int(total_issues),
            "problems": problems,
        }
    
    def _print_consistency_audit(self, tag="AUDIT"):
        rep = self._audit_consistency()
        if rep["total_issues"] <= 0:
            return
        print(f"\n[DBG {tag}] t={rep['t']} total_issues={rep['total_issues']}")
        for k, v in rep["problems"].items():
            if len(v) > 0:
                print(f"  {k}: {v}")

    def build_task_pool(self):
        pool = []

        # === SMART REFRESH (EVENT-BASED) ===
        if self._need_metric_refresh:
            self.refresh_surrogate_metrics()
            self._need_metric_refresh = False

        # candidate AGV tetap semua AGV
        all_agvs = list(self.agvs.keys())

        for job_id, job in self.jobs.items():
            if bool(job.get("done", False)):
                continue

            ops = job.get("operations", []) or []
            n_ops = len(ops)
            current_op = int(job.get("current_op", 0))
            released_op = int(job.get("released_op", 1))

            # clamp aman
            if current_op < 0:
                current_op = 0
            if released_op < 0:
                released_op = 0
            if released_op > n_ops:
                released_op = n_ops

            # ============================================================
            # CASE A: all processing finished -> need logistics to finished area
            # ============================================================
            if current_op >= n_ops:
                ready_finish = bool(job.get("_ready_to_finish_transport", False))
                finish_scheduled = bool(job.get("_finish_transport_scheduled", False))
                finish_locked = bool(job.get("_finish_transport_locked", False))
                in_transit = bool(job.get("in_transit", False))
                assigned_agv = job.get("assigned_agv", None)

                if ready_finish and (not finish_scheduled) and (not finish_locked) and (not in_transit) and (assigned_agv is None):
                    pool.append({
                        "job_id": job_id,
                        "op_id": current_op,
                        "is_logistics_only": True,
                        "is_future_release": False,
                        "pickup_location": int(job.get("location", 0)),
                        "candidate_machines": [],
                        "candidate_agvs": list(all_agvs),
                        "processing_time": float(job.get("_task_service_est", job.get("EATP", 0.0))),
                        "proc_time_map": {},
                        "job": {
                            "completion_rate": current_op / max(n_ops, 1),
                            "remaining_time": float(job.get("RT_est", 0.0)),
                            "EATP": float(job.get("EATP", 0.0)),
                            "EWTP": float(job.get("EWTP", 0.0)),
                            "task_service_mode": str(job.get("_task_service_mode", "unknown")),
                            "task_service_delivery_est": float(job.get("_task_service_delivery_est", 0.0)),
                            "task_service_processing_est": float(job.get("_task_service_processing_est", 0.0)),
                        }
                    })
                continue

            # ============================================================
            # CASE B: released processing tasks
            #
            # IMPORTANT:
            # - current active frontier task must disappear
            # - future released ops may appear
            # ============================================================
            if current_op >= released_op:
                continue

            # ============================================================
            # PATCH: split frontier state into:
            # - frontier_live      : exact frontier is really committed/live
            # - frontier_reopened  : exact frontier was reopened by disruption
            #
            # Reopened frontier must be allowed to reappear in task_pool.
            # ============================================================
            frontier_live = False

            # 1) exact frontier op active
            if self._op_is_active(job, current_op):
                frontier_live = True

            # 2) exact frontier op currently in transport
            # Prefer task-level transport tracker. This avoids ambiguity when
            # future ops from the same job are also scheduled.
            if not frontier_live:
                tr_map = job.get("_transport_by_op", {})
                tr = tr_map.get(int(current_op), None)

                if isinstance(tr, dict):
                    status = str(tr.get("status", ""))
                    if status in {"pickup", "loaded"}:
                        frontier_live = True
                else:
                    # Backward compatibility fallback for older job-level transport flag.
                    if bool(job.get("in_transit", False)):
                        last_tr = job.get("_last_transport", None)
                        tr_op = current_op
                        if isinstance(last_tr, dict):
                            try:
                                tr_op = int(last_tr.get("op_id", current_op))
                            except Exception:
                                tr_op = current_op

                        if int(tr_op) == int(current_op):
                            frontier_live = True

            # 3) exact frontier op currently processing
            if (not frontier_live):
                proc_op = job.get("_processing_op_id", None)
                try:
                    if (proc_op is not None) and (int(proc_op) == int(current_op)):
                        frontier_live = True
                except Exception:
                    pass

            frontier_reopened = self._is_reopened_frontier(job)

            # IMPORTANT:
            # - normal live frontier disappears from task_pool
            # - reopened frontier is explicitly allowed to reappear
            current_frontier_active = bool(frontier_live and (not frontier_reopened))

            if bool(self.debug.get("debug_frontier_filter", False)):
                active_ops_dbg = sorted(list(job.get("_active_task_ops", set())))
                print(
                    "[DBG frontier_filter]",
                    "job_id=", job_id,
                    "current_op=", current_op,
                    "frontier_live=", frontier_live,
                    "frontier_reopened=", frontier_reopened,
                    "current_frontier_active=", current_frontier_active,
                    "active_ops=", active_ops_dbg,
                    "assigned_machine=", job.get("assigned_machine", None),
                    "assigned_agv=", job.get("assigned_agv", None),
                    "reopened_frontier_op=", job.get("_reopened_frontier_op", None),
                )

            # if current_frontier_active:
            #     continue

            if bool(self.debug.get("debug_task_pool_frontier_filter", False)):
                print(
                    "[DBG frontier_filter]",
                    "job_id=", job_id,
                    "current_op=", int(current_op),
                    "current_frontier_active=", bool(current_frontier_active),
                    "active_ops=", sorted(list(job.get("_active_task_ops", set()))),
                    "assigned_machine=", job.get("assigned_machine", None),
                    "assigned_agv=", job.get("assigned_agv", None),
                )

            for op_id in range(current_op, released_op):
                # op yang sudah aktif/terpilih tidak boleh muncul lagi
                if self._op_is_active(job, op_id):
                    continue
                if op_id < 0 or op_id >= n_ops:
                    continue

                # current frontier yang sudah aktif harus hilang
                if int(op_id) == int(current_op) and current_frontier_active:
                    continue

                op = ops[op_id]
                proc_map = op.get("proc_time", None)
                if not isinstance(proc_map, dict) or len(proc_map) == 0:
                    continue

                machine_candidates_all = []
                machine_candidates_healthy = []

                for raw_mid in proc_map.keys():
                    mid = self._norm_machine_id(raw_mid)

                    mob = self.machines.get(mid, None)
                    if mob is None:
                        mob = self.machines.get(raw_mid, None) or self.machines.get(str(raw_mid), None)
                        if mob is None:
                            continue
                        mid = raw_mid if raw_mid in self.machines else str(raw_mid)

                    # all candidate machines are kept for paper-faithful state/action decoding
                    machine_candidates_all.append(mid)

                    is_faulty = bool(mob.get("faulty", mob.get("is_faulty", False)))
                    if not is_faulty:
                        machine_candidates_healthy.append(mid)

                # IMPORTANT:
                # Do NOT continue when healthy candidates are empty.
                # Paper-style action decoding ranks all tasks, then removes unavailable tasks.
                is_unavailable = (len(machine_candidates_healthy) == 0)

                if len(machine_candidates_all) == 0:
                    continue

                pickup_loc = int(self._task_pool_pickup_location_for_op(job, op_id))
                proc_est = float(self._task_pool_processing_time_for_op(job, op_id, pickup_loc))

                pool.append({
                    "job_id": job_id,
                    "op_id": int(op_id),
                    "is_logistics_only": False,
                    "is_future_release": bool(op_id > current_op),
                    "pickup_location": pickup_loc,
                    "candidate_machines": list(machine_candidates_all),
                    "candidate_machines_all": list(machine_candidates_all),
                    "candidate_machines_healthy": list(machine_candidates_healthy),
                    "is_unavailable": bool(is_unavailable),
                    "candidate_agvs": list(all_agvs),
                    "processing_time": proc_est,
                    "proc_time_map": proc_map,
                    "job": {
                        "completion_rate": op_id / max(n_ops, 1),
                        "remaining_time": float(job.get("RT_est", 0.0)),
                        "EATP": float(job.get("EATP", 0.0)),
                        "EWTP": float(job.get("EWTP", 0.0)),
                        "task_service_mode": str(job.get("_task_service_mode", "unknown")),
                        "task_service_delivery_est": float(job.get("_task_service_delivery_est", 0.0)),
                        "task_service_processing_est": float(job.get("_task_service_processing_est", 0.0)),
                    }
                })

        return pool

    # ============================================================
    # Internal simulation logic
    # ============================================================

    def _apply_action(self, action: Dict) -> Dict:
        job_id = action["job_id"]
        machine_id = action.get("machine_id", None)
        agv_id = action["agv_id"]
        op_id = int(action.get("op_id", 0))

        job = self.jobs[job_id]
        current_op = int(job.get("current_op", 0))

        if bool(job.get("done", False)):
            raise RuntimeError(f"Invalid action: job already done. job_id={job_id}")

        # ------------------------------------------------------------
        # CASE 1: logistics-only final transport
        # ------------------------------------------------------------
        if machine_id is None:
            if not bool(job.get("_ready_to_finish_transport", False)):
                raise RuntimeError(
                    f"Invalid finish_transport action: job not ready. "
                    f"job_id={job_id} current_op={job.get('current_op')}"
                )

            if bool(job.get("in_transit", False)):
                raise RuntimeError(f"Invalid finish_transport: job already in transit. job_id={job_id}")

            if job.get("assigned_agv", None) is not None:
                raise RuntimeError(f"Invalid finish_transport: job already assigned_agv. job_id={job_id}")

            self.event_manager.schedule_to_finished_area(
                current_time=self.t,
                job_id=job_id,
                agv_id=agv_id,
            )
            return {"type": "finish_transport", "job_id": job_id, "agv_id": agv_id}

        # ------------------------------------------------------------
        # CASE 2: normal to_machine dispatch
        # ------------------------------------------------------------
        released_op = int(job.get("released_op", 1))

        if op_id < current_op or op_id >= released_op:
            raise RuntimeError(
                f"Invalid action: op not released/invalid. "
                f"job_id={job_id} op_id={op_id} current_op={current_op} released_op={released_op}"
            )

        if self._op_is_active(job, op_id):
            raise RuntimeError(
                f"Invalid action: op already active. "
                f"job_id={job_id} op_id={op_id}"
            )  

        # current frontier tetap tidak boleh dobel aktif
        if op_id == current_op:
            if bool(job.get("in_transit", False)):
                raise RuntimeError(f"Invalid action: current frontier already in transit. job_id={job_id}")
            if job.get("assigned_machine", None) is not None:
                raise RuntimeError(f"Invalid action: current frontier already assigned_machine. job_id={job_id}")
            if job.get("assigned_agv", None) is not None:
                raise RuntimeError(f"Invalid action: current frontier already assigned_agv. job_id={job_id}")
            if self._job_is_currently_processing(job_id):
                raise RuntimeError(f"Invalid action: current frontier already processing. job_id={job_id}")

        self.event_manager.schedule_to_machine(
            current_time=self.t,
            job_id=job_id,
            machine_id=str(machine_id),
            agv_id=agv_id,
            op_id=op_id,
        )

        return {
            "type": "to_machine",
            "job_id": job_id,
            "machine_id": machine_id,
            "agv_id": agv_id,
        }

    def _mean_processing_time_sec(self) -> float:
        vals = []
        for _, j in self.jobs.items():
            for op in j.get("operations", []):
                pt = op.get("proc_time", None)
                if isinstance(pt, dict):
                    for v in pt.values():
                        try:
                            vals.append(float(v))
                        except Exception:
                            pass
        if not vals:
            return 1.0
        return float(np.mean(vals))

    def _sample_exp(self, mean: float) -> float:
        mean = float(mean)
        if mean <= 0:
            return 0.0
        return float(self.rng.exponential(mean))

    def _push_event(self, ev: dict) -> None:
        """Push event dict ke priority queue: (time, seq, ev)"""
        t = float(ev.get("time", 0.0))
        self._evt_seq += 1
        heapq.heappush(self.event_queue, (t, self._evt_seq, ev))

    def _pop_event(self):
        """Pop event dari priority queue. Return (time, ev_dict) atau (None, None) jika kosong."""
        if not self.event_queue:
            return None, None
        t, _, ev = heapq.heappop(self.event_queue)
        return float(t), ev

    def _init_machine_breakdown_schedule(self) -> None:
        dist = self.config.get("disturbance", {}) if isinstance(self.config, dict) else {}

        # ambil Ag dan mttr_factor (kalau pilihan list, ambil pertama / atau kalau ada value fixed pakai itu)
        Ag = dist.get("breakdown_level_Ag", None)
        if Ag is None:
            choices = dist.get("breakdown_level_Ag_choices", [])
            Ag = float(choices[0]) if isinstance(choices, (list, tuple)) and len(choices) > 0 else 0.0
        Ag = float(Ag)

        mttr_factor = float(dist.get("mttr_factor", 3.0))
        if Ag <= 0.0 or mttr_factor <= 0.0:
            return  # breakdown disabled

        # mean PT dari semua op semua job (seconds)
        pts = []
        for j in self.jobs.values():
            for op in (j.get("operations", []) or []):
                pt_map = op.get("proc_time", {}) or {}
                for v in pt_map.values():
                    try:
                        pts.append(float(v))
                    except Exception:
                        pass
        mean_pt = float(np.mean(pts)) if len(pts) > 0 else 1.0

        MTTR = mttr_factor * mean_pt
        # Ag = MTTR/(MTBF+MTTR) => MTBF = MTTR*(1-Ag)/Ag
        MTBF = MTTR * (1.0 - Ag) / max(Ag, 1e-9)

        # simpan mean ke semua mesin + schedule breakdown event pertama
        for mid, m in self.machines.items():
            m["mttr_mean"] = float(MTTR)
            m["mtbf_mean"] = float(MTBF)
            # reset status
            m["is_faulty"] = False
            m["faulty"] = False
            m.setdefault("busy", False)
            m.setdefault("current_job_id", None)
            m["interrupted_job_id"] = None
            m["repair_done_time"] = None

            t_bd = float(self.rng.exponential(MTBF)) if MTBF > 0 else 0.0
            self._push_event({
                "type": "machine_breakdown",
                "time": float(self.t) + t_bd,
                "machine_id": mid,
            })

    def _advance_time(self) -> Tuple[Dict[str, Any], float, Dict[str, float], float]:
        """Advance simulation clock until the next decision point."""
        if not self.event_queue:
            return None, 0.0, {"machine_run":0.0, "machine_idle":0.0, "agv_move":0.0, "agv_idle":0.0}, 0.0

        delta_E = 0.0
        delta_breakdown = {"machine_run":0.0, "machine_idle":0.0, "agv_move":0.0, "agv_idle":0.0}
        delta_itm = 0.0
        
        # =========================
        # DEBUG WATCHDOG (non-intrusive)
        # =========================
        dbg = getattr(self, "debug", {}) or {}
        wd_enabled = bool(dbg.get("watchdog", True))
        wd_max_events = int(dbg.get("watchdog_max_events_per_step", 50000))
        wd_max_same_time = int(dbg.get("watchdog_max_same_time", 20000))
        wd_print_every = int(dbg.get("watchdog_print_every", 0))

        processed = 0
        same_time_count = 0
        last_t = None
        last_event = None

        while True:
            t, event = self._pop_event()

            # =========================================================
            # FIX 1: handle exhausted queue IMMEDIATELY after _pop_event()
            # =========================================================
            if event is None:
                return {
                    "time": float(self.t),
                    "event_type": None,
                    "decision": False,
                    "job_id": None,
                    "termination_reason": "event_queue_exhausted",
                }, float(delta_E), dict(delta_breakdown), float(delta_itm)

            processed += 1
            last_event = event
            t_ev = float(event.get("time", float("nan")))

            if last_t is None:
                last_t = t_ev
            else:
                if t_ev == last_t:
                    same_time_count += 1
                else:
                    same_time_count = 0
                    last_t = t_ev

            if wd_enabled:
                if wd_print_every and (processed % wd_print_every == 0):
                    print(f"[WD] processed={processed} q={len(self.event_manager.event_queue)} t={getattr(self,'t',None)} ev=({event.get('type')},{event.get('machine_id')},{event.get('job_id')}) at {t_ev}")

                if processed > wd_max_events or same_time_count > wd_max_same_time:
                    # dump ringkas kondisi queue + duplikasi breakdown
                    snapshot = self.event_manager.debug_snapshot(max_items=30)
                    dup = self.event_manager.check_breakdown_uniqueness()
                    raise RuntimeError(
                        "WATCHDOG: kemungkinan hang/event-storm.\n"
                        f"processed_events={processed}, same_time_count={same_time_count}\n"
                        f"env_t={getattr(self,'t',None)}, last_event={last_event}\n"
                        f"queue_size={len(self.event_manager.event_queue)}\n"
                        f"breakdown_duplicates={dup}\n"
                        f"queue_head_snapshot=\n{snapshot}\n"
                    )

            # accumulate energy + paper-style ITM between events
            dt = float(t - self.t)
            if dt < 0:
                raise ValueError(f"Event time went backwards: dt={dt}")

            E_dt, bd = self._accumulate_energy(dt)
            delta_E += E_dt
            for k in delta_breakdown:
                delta_breakdown[k] += bd[k]

            delta_itm += self._accumulate_itm(dt)

            # advance clock
            self.t = float(t)

            event_info = self.event_manager.handle_event(event)

            if bool(self.debug.get("audit_after_event", False)):
                rep = self._audit_consistency()
                if rep["total_issues"] > 0:
                    self._print_consistency_audit(tag=f"after_event:{event.get('type')}")
                    if bool(self.debug.get("raise_on_consistency_error", False)):
                        raise RuntimeError(
                            f"Consistency audit failed after event {event.get('type')} at t={self.t}"
                        )

            if all(job.get("done", False) for job in self.jobs.values()):
                print("ALL JOBS DONE")
                return event_info, float(delta_E), delta_breakdown, float(delta_itm)

            # =========================================================
            # STRICT PAPER DECISION POINT RULE
            # open decision only if:
            # - some event suggests decision candidate
            # - task pool is non-empty
            # - at least one AGV is idle
            # otherwise continue advancing events
            # =========================================================
            if event_info.get("decision", False):
                if self.debug.get("debug_decision_point", False):
                    print(
                        "[DBG decision_trigger_check]",
                        "event=", event_info.get("event_type", None),
                        "t=", self.t,
                        "job_id=", event_info.get("job_id", None),
                        "machine_id=", event_info.get("machine_id", None),
                        "need_finish_transport=", event_info.get("need_finish_transport", False),
                        "task_pool=", len(self.task_pool),
                        "idle_agv=", sum(1 for a in self.agvs.values() if not bool(a.get("busy", False))),
                    )

                if self._paper_decision_ready():
                    if self.debug.get("debug_decision_point", False):
                        print(
                            "[DBG decision_trigger]",
                            "event=", event_info.get("event_type", None),
                            "t=", self.t,
                            "job_id=", event_info.get("job_id", None),
                            "machine_id=", event_info.get("machine_id", None),
                            "need_finish_transport=", event_info.get("need_finish_transport", False),
                        )
                    return event_info, float(delta_E), delta_breakdown, float(delta_itm)
                else:
                    # =====================================================
                    # DEAD-ZONE GUARD:
                    # if no productive events remain and no valid decision
                    # can be formed, stop advancing endless machine
                    # breakdown/repair background events
                    # =====================================================
                    self.event_manager._drain_idle_machine_queues(float(self.t)) 
                    no_productive_event_left = not self._has_pending_productive_event()
                    no_valid_decision = not self._paper_decision_ready()

                    if no_productive_event_left and no_valid_decision:
                        # return control to env; caller can terminate cleanly
                        return {
                            "time": float(self.t),
                            "event_type": "background_only_idle",
                            "decision": False,
                            "need_finish_transport": False,
                            "job_id": None,
                            "termination_reason": "background_only_idle",
                        }, float(delta_E), delta_breakdown, float(delta_itm)

                    continue

    # ============================================================
    # Energy & Reward
    # ============================================================

    def _accumulate_energy(self, dt: float):
        """
        Accumulate energy with consistent units:
        - power in kW
        - dt in seconds
        - energy in kWh

        Return:
            (E_total, breakdown)
        where:
            E_total   : total energy increment during dt [kWh]
            breakdown : dict of energy components [kWh]
        """
        if dt <= 0:
            return 0.0, {"machine_run": 0.0, "machine_idle": 0.0, "agv_move": 0.0, "agv_idle": 0.0}

        dt = float(dt)
        dt_h = dt / 3600.0  # sec -> hour

        # --- ambil power ---
        # rekomendasi: mesin by-type, AGV scalar
        energy_cfg = self.config.get("energy", self.config)  # fallback kalau kamu simpan langsung di root
        m_cfg = energy_cfg.get("machines", {})
        a_cfg = energy_cfg.get("agvs", {})

        P_idle_by_type = m_cfg.get("P_idle_by_type_kw", None)
        P_run_by_type = m_cfg.get("P_run_by_type_kw", None)

        P_idle_A = float(a_cfg.get("P_idle_kw", energy_cfg.get("P_idle_A", 0.0)))
        P_move_A = float(a_cfg.get("P_move_kw", energy_cfg.get("P_move_A", 0.0)))

        breakdown = {"machine_run": 0.0, "machine_idle": 0.0, "agv_move": 0.0, "agv_idle": 0.0}

        # --- mesin ---
        for _, m in self.machines.items():
            busy = bool(m.get("busy", False))

            # ambil type_id kalau ada, kalau belum ada fallback scalar
            type_id = m.get("type_id", None)

            if (type_id is not None) and (P_idle_by_type is not None) and (P_run_by_type is not None):
                p_idle = float(P_idle_by_type[int(type_id)])
                p_run = float(P_run_by_type[int(type_id)])
            else:
                # fallback scalar kalau belum by-type
                p_idle = float(energy_cfg.get("P_idle_M", 0.0))
                p_run = float(energy_cfg.get("P_run_M", 0.0))

            if busy:
                breakdown["machine_run"] += p_run * dt_h
            else:
                breakdown["machine_idle"] += p_idle * dt_h

        # --- agv ---
        for _, a in self.agvs.items():
            busy = bool(a.get("busy", False))
            if busy:
                breakdown["agv_move"] += P_move_A * dt_h
            else:
                breakdown["agv_idle"] += P_idle_A * dt_h

        E_total = sum(breakdown.values())
        return float(E_total), breakdown
    
    def _accumulate_itm(self, dt: float) -> float:
        """
        Compute paper-style ITM contribution over a time segment dt:

            ITM_seg = (sum over machines of idle_time_on_segment) / N_machines
                    = dt * (#idle_machines / #machines)

        Notes:
        - faithful to paper form: average idle-machine-time over all machines
        - computed per event segment, then accumulated until next decision point
        - machine marked faulty is NOT counted as idle-machine exploitation penalty
        because breakdown-induced downtime is not a scheduling choice
        """
        dt = float(dt)
        if dt <= 0.0:
            return 0.0

        if not isinstance(self.machines, dict) or len(self.machines) == 0:
            return 0.0

        idle_count = 0
        active_machine_count = 0

        for _, m in self.machines.items():
            is_faulty = bool(m.get("faulty", m.get("is_faulty", False)))
            if is_faulty:
                continue  # do not penalize breakdown downtime as idle-time misuse

            active_machine_count += 1
            is_busy = bool(m.get("busy", False))
            if not is_busy:
                idle_count += 1

        if active_machine_count <= 0:
            return 0.0

        itm_seg = dt * (float(idle_count) / float(active_machine_count))
        return float(itm_seg)

    # ============================================================
    # State & termination
    # ============================================================

    def _build_state(self) -> Dict:
        # pastikan task_pool exist
        task_pool = getattr(self, "task_pool", None)
        if task_pool is None:
            task_pool = self.build_task_pool()

        # OA & TS bisa dibangun langsung (TS pakai aggregate EF_TS di StateBuilder kamu)
        s_oa = self.state_builder.state_objective_agent()
        s_ts = self.state_builder.state_task_agent()

        # Untuk MS/AS: kita butuh “task terpilih” dan “machine terpilih”.
        # Karena belum ada action saat build state, kita siapkan state MS/AS = None dulu,
        # dan kandidat + mask kita lempar lewat context.
        context = {
            "task_pool": task_pool
        }

        return {
            "oa": s_oa,
            "ts": s_ts,
            "ms": None,
            "as": None,
            "context": context,
            "time": float(self.t),
            "E_cum": float(self.E_cum),
        }

    def _check_done(self) -> bool:
        """
        Episode selesai hanya jika:
        - semua job yang sudah ada di sistem selesai
        - TIDAK ada future job yang masih akan datang (pending job_arrival di event queue)
        """

        # 1) semua job yang sudah masuk sistem harus done
        all_current_done = all(bool(job.get("done", False)) for job in self.jobs.values())
        if not all_current_done:
            return False

        # 2) cek apakah masih ada event job_arrival yang belum diproses
        def _extract_event(item):
            # event_queue biasanya heap berisi tuple (time, uid, ev_dict)
            if isinstance(item, tuple) and len(item) >= 3:
                return item[2]
            return item

        for item in list(getattr(self, "event_queue", [])):
            ev = _extract_event(item)
            if isinstance(ev, dict) and ev.get("type") == "job_arrival":
                return False

        return True

    # ============================================================
    # Utilities
    # ============================================================

    def _delta_t(self) -> float:
        return self.config.get("delta_t", 1.0)

    def _reset_jobs(self):
        for job in self.jobs.values():
            job["done"] = False

    def _reset_machines(self):
        for m in self.machines.values():
            m["busy"] = False
            m["utilization"] = 0.0
            m["completion_time"] = 0.0
            m["is_faulty"] = False

    def _reset_agvs(self):
        for a in self.agvs.values():
            a["busy"] = False
            a["utilization"] = 0.0
            a["completion_time"] = 0.0

    def _compute_total_EWT(self) -> float:
        """
        Standardized total EWT:
        - done job    -> realized tardiness
        - undone job  -> estimated weighted tardiness (EWTP)
        """
        total = 0.0
        for jid, job in self.jobs.items():
            if bool(job.get("done", False)):
                total += float(self.realized_job_ewt(jid))
            else:
                total += float(self.estimate_job_ewtp(jid))
        return float(total)
    
    def _compute_total_ETWT(self) -> float:
        """
        ETWT (paper-style proxy for OA reward):
        only unfinished jobs are considered, each using estimated weighted tardiness.
        """
        total = 0.0
        for jid, job in self.jobs.items():
            if bool(job.get("done", False)):
                continue
            total += float(self.estimate_job_ewtp(jid))
        return float(total)

    def _compute_TTC(self) -> float:
        """
        TTC (paper objective):
        TTC = sum_i w_i * max(0, C_i - D_i)
        Use completion_time when job is done; otherwise tardiness is not realized yet.
        """
        total = 0.0
        for job in self.jobs.values():
            D = float(job.get("due_date", 0.0))
            w = float(job.get("weight", job.get("w", job.get("wi", 1.0))))

            if bool(job.get("done", False)):
                C = float(job.get("completion_time", 0.0))
                total += w * max(0.0, C - D)

        return float(total)

    def _normalize_energy(self, delta_E: float) -> float:
        """
        Normalize delta energy using a stable baseline reference.
        Priority is resolved once in __init__ and stored in:
            self.energy_baseline_expected
        """
        E_ref = float(getattr(self, "energy_baseline_expected", 10000.0))
        if E_ref <= 0:
            E_ref = 10000.0
        return float(delta_E)

    def _compute_ITM(self, t_prev: float, t_curr: float) -> float:
        """
        ITM(t): time-based penalty between two decision points.

        Sesuai intent Bab 3 / paper:
        gunakan elapsed time aktual dari decision sekarang ke decision berikutnya,
        bukan konstanta delta_t dari config dan bukan field event_info yang belum
        tentu terisi konsisten.
        """
        try:
            dt = float(t_curr) - float(t_prev)
        except Exception:
            dt = 0.0
        return max(0.0, dt)
    
    def _machine_key(self, mid: Any) -> str:
        s = str(mid).strip()
        if isinstance(self.machines, dict):
            if s in self.machines:
                return s
            digits = "".join(ch for ch in s if ch.isdigit())
            if digits and digits in self.machines:
                return digits
            if digits and ("M" + digits) in self.machines:
                return "M" + digits
        return s

    def _agv_key(self, aid: Any) -> str:
        s = str(aid).strip()
        if isinstance(self.agvs, dict):
            if s in self.agvs:
                return s
            digits = "".join(ch for ch in s if ch.isdigit())
            if digits and digits in self.agvs:
                return digits
            if digits and ("A" + digits) in self.agvs:
                return "A" + digits
        return s

    def _norm_machine_id(self, mid):
        """Normalize machine id to match keys in self.machines."""
        if mid is None:
            return None
        # int -> "M17"
        if isinstance(mid, int):
            return f"M{mid}"
        s = str(mid)
        # "17" -> "M17"
        if s.isdigit():
            return f"M{s}"
        # already "M17"
        if s.startswith("M") and s[1:].isdigit():
            return s
        return s

    def _norm_agv_id(self, aid):
        """Normalize agv id to match keys in self.agvs."""
        if aid is None:
            return None
        if isinstance(aid, int):
            return f"A{aid}"
        s = str(aid)
        if s.isdigit():
            return f"A{s}"
        if s.startswith("A") and s[1:].isdigit():
            return s
        return s
