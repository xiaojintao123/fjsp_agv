# -*- coding: utf-8 -*-
"""★ 最终综合实验（5 实例，论文 Table IV 协议）：
  ① 基线口径（就绪集 vs 全池+一在途）各自的 SP 与基线强度
  ② 逐实例 SP 分布（评估稳健性 —— 论文报 mean/std）
  ③ N_PER 敏感性（2 vs 5 实例）
  ④ 与论文 Table IV 逐基线对照
"""
import sys
sys.path.insert(0, '.')
import itertools
import numpy as np
import torch
import config
import train_mappo as tm
import composite_pdr as cp
from agent.state_action import get_state_dims, load_state_norm, set_norm_training

MD = sys.argv[1] if len(sys.argv) > 1 else 'models_P4main_s50/best'
SEED0 = int(sys.argv[2]) if len(sys.argv) > 2 else 20001
N = int(sys.argv[3]) if len(sys.argv) > 3 else 5
GRID = [(100,1.5,0.9),(150,1.5,0.9),(200,2.0,0.95)]
paper_g1 = np.array([37.3, 58.9, 39.5, 33.5, 55.0, 32.5, 58.0, 39.0, 49.2, 78.8])


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float); ra -= ra.mean()
    rb = np.argsort(np.argsort(b)).astype(float); rb -= rb.mean()
    d = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / d) if d > 0 else 0.0


config.apply_saved_caliber(MD, verbose=False)
dims = get_state_dims()
ck = torch.load(f'{MD}/state_norm.pth', map_location='cpu', weights_only=False)
load_state_norm(ck['norm'])
set_norm_training(False)
ags = {}
for k in ('task', 'machine', 'agv'):
    a = tm.PPOAgent(dims[k], tm.CAND_W_DIM[k], 'cpu', k)
    a.actor.load_state_dict(torch.load(f'{MD}/{k}_actor.pth', map_location='cpu',
                                       weights_only=True))
    ags[k] = a
pdrs = cp.generate_composite_pdrs()[:10]
seeds = [SEED0 + i for i in range(N)]

for label, b_ready, one_inflight in (('就绪集（当前口径）', True, False),
                                     ('全池 + 一工件一在途', False, True)):
    config.TASK_ASSIGN_ONE_INFLIGHT = one_inflight
    cp.PDR_READY_ONLY = b_ready
    A = np.zeros((len(GRID), 10))
    BT = np.zeros((len(GRID), 10))
    XT = np.zeros((len(GRID), N))
    per_inst = []
    for gi, (J, D, U) in enumerate(GRID):
        config.apply_disturbance(jnew=J, ddth=D, utilization=U,
                                  breakdown=False, rework=False, transport=False)
        x = np.asarray(tm.evaluate_policy(ags['task'], ags['machine'],
                                          ags['agv'], seeds), dtype=np.float64)
        XT[gi] = x
        for ri, p in enumerate(pdrs):
            y = np.asarray(tm._run_rule_policy(p, seeds), dtype=np.float64)
            BT[gi, ri] = y.mean()
            A[gi, ri] = ((y - x) / x * 100.0).mean()
            if ri == 0:
                per_inst.extend(((y - x) / x * 100.0).tolist())
    m = A.mean(0)
    pi = np.array(per_inst)
    print(f'\n===== {label} =====')
    print(f'  全网格 SP {A.mean():+.1f}%   达标 {int((A >= 14.58).sum())}/{A.size}')
    print(f'  逐基线 std {m.std(ddof=1):.2f}  极差比 {m.max() / m.min():.2f}x  '
          f'与论文第1组秩相关 {spearman(paper_g1, (m - m.min()) / m.min() * 100):+.3f}')
    print(f'  基线 TTC 均值 {BT.mean():.0f}   MAPPO TTC 均值 {XT.mean():.0f}')
    print(f'  逐实例 SP: mean {pi.mean():+.1f}  sd {pi.std(ddof=1):.1f}  '
          f'min {pi.min():+.1f}  max {pi.max():+.1f}  '
          f'|sd/mean| {pi.std(ddof=1) / abs(pi.mean()) * 100:.0f}%')
    print(f'  逐实例 SP 中位 {np.median(pi):+.1f}   负 SP 占比 {np.mean(pi < 0) * 100:.1f}%')
    print('  逐基线: ' + ' '.join(f'{v:.1f}' for v in m))

config.TASK_ASSIGN_ONE_INFLIGHT = False
cp.PDR_READY_ONLY = True
print('\n论文: 全网格 SP 46.13%  逐基线 std 14.67  极差比 2.18x')
