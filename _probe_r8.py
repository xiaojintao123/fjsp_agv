# -*- coding: utf-8 -*-
"""诊断 R8(WSPT) 口径：在**论文口径 + 论文释放规则**下，R8 比 R1 差 2.6 倍。

论文 Table S-III 里 R8 与 R1 的 SP 是同一量级（如第一格 39.0 vs 37.3），
我们这里 R8=84.7k / R1=32.2k，说明 WSPT 的打分口径和论文不一致。

本脚本把 WSPT 的几种常见口径放在同一实例集上对比（机器/AGV 选择固定为
R8 的 SCTM + SCPT，只变任务选择）：
  op      w / 本道工序平均加工时间          （当前实现）
  rem     w / 工件剩余总加工时间            （WSPT 常用于"剩余工作"）
  op_rdy  同 op，但**优先只从可立即取料的任务里选**（无则退回全池）
  rem_rdy 同 rem，可立即取料优先
  rem_dd  w / 剩余工作 × 1/(1+松弛度)        （WSPT 与 EDD 的混合对照）

用法: python _probe_r8.py [种子个数] [--paper]
"""
import sys
sys.path.insert(0, '.')
import numpy as np
import config

N_SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 2
SEEDS = [30000 + i for i in range(N_SEED)]
if '--paper' in sys.argv:
    config.apply_paper_caliber()
if '--gate' in sys.argv:
    config.apply_paper_caliber(require_ready=True)
if '--ready' in sys.argv:
    config.apply_paper_caliber(ready_only=True)

from env.shop_env import ShopEnv                     # noqa: E402
from composite_pdr import generate_composite_pdrs     # noqa: E402

config.DYNAMIC_JOBS_MIN = config.DYNAMIC_JOBS_MAX = config.DYNAMIC_JOBS_TOTAL = 100
config.DDT_MAX = 1.5
config.WORKSHOP_UTILIZATION = 0.9
config.ARRIVAL_INTERVAL_MEAN = config._mtba(0.9)
config.ENABLE_DISRUPTIONS = False

pdrs = generate_composite_pdrs()
R8 = pdrs[7]

print(f'SCORE_AGG={config.SCORE_AGG} READY_ONLY={config.TASK_CANDIDATES_READY_ONLY} '
      f'REQUIRE_READY={config.REQUIRE_READY_TASK} SEAT={config.SEAT_MODE} '
      f'INFLIGHT={getattr(config, "TASK_RELEASE_MAX_INFLIGHT", "?")}')


def _cands(env, ready_only):
    mask = np.asarray(env.task_candidate_mask(), dtype=float) \
        if hasattr(env, 'task_candidate_mask') else np.ones(len(env.task_pool))
    out = []
    for i, t in enumerate(env.task_pool):
        if i < len(mask) and mask[i] <= 0:
            continue
        if ready_only and not env._task_ready(t['job'], t):
            continue
        out.append(i)
    return out if out else list(range(len(env.task_pool)))


def _mk_score(kind):
    def score(env, i):
        t = env.task_pool[i]
        job = t['job']
        ops = job.operations
        idx = int(t.get('op_idx', 0) or 0)
        op = ops[idx] if 0 <= idx < len(ops) else ops[-1]
        p_op = max(float(op.get('processing_time') or 1.0), 1e-9)
        p_rem = max(float(job.remaining_processing_time), 1e-9)
        w = float(getattr(job, 'weight', 1.0))
        if kind in ('op', 'op_rdy'):
            return w / p_op
        if kind in ('rem', 'rem_rdy'):
            return w / p_rem
        slack = max(job.due_date - env.current_time, 1e-9)
        return w / p_rem * (1.0 / (1.0 + slack / 100.0))
    return score


def make_decide(kind):
    ready_only = kind.endswith('_rdy')
    score = _mk_score(kind)

    def decide(env):
        cands = _cands(env, ready_only)
        best_i = max(cands, key=lambda i: score(env, i))
        task = env.task_pool[best_i]
        mid = None
        if task['type'] == 'to_machine':
            mid = R8.decide_machine(env, task)
            if mid is None:
                c = [m.machine_id for m in env.machines
                     if m.machine_type == task['machine_type']]
                mid = c[0] if c else None
        aid = R8.decide_agv(env, task, mid)
        return (best_i, mid, aid)
    return decide


VARIANTS = ['op', 'rem', 'op_rdy', 'rem_rdy', 'rem_dd']
print(f'Jnew=100 DDTH=1.5 U=0.9 seeds={SEEDS}')
hdr = (f'{"seed":>6} ' + ' '.join(f'{v:>9}' for v in VARIANTS)
       + f' {"R1":>9} {"R6":>9} {"R8真":>9}')
print(hdr)
for sd in SEEDS:
    row = []
    for v in VARIANTS:
        env = ShopEnv(seed=sd)
        row.append(env.run_episode(make_decide(v)))
    base = []
    for idx in (0, 5, 7):
        env = ShopEnv(seed=sd)
        base.append(env.run_episode(pdrs[idx].get_action))
    print(f'{sd:>6} ' + ' '.join(f'{x:9.0f}' for x in row) +
          ' ' + ' '.join(f'{x:9.0f}' for x in base))
