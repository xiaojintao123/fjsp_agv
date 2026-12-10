# -*- coding: utf-8 -*-
"""口径差异的影响评估：MAPPO（全池）vs 基线（就绪集）。

论文原文没有澄清：复合 PDR 基线是否与 MAPPO 面对**同一个候选集**。
我们的实现是：
  MAPPO  : 候选 = 任务池全量（含未就绪任务）—— 论文 Table III 的 SEAT 语义
  基线   : 候选 = 就绪集                        —— 纯派工规则语义
本探针测量这个差异对 SP 的影响，并给出"基线也用全池"的对照（会崩，作为说明）。

同时给出可写进报告的敏感性结论。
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

MD = sys.argv[1] if len(sys.argv) > 1 else 'models_P3canary/best'
GRID = list(itertools.product([100, 150, 200], [1.5, 2.0], [0.9, 0.95]))
N_PER = int(sys.argv[2]) if len(sys.argv) > 2 else 5
SEED0 = int(sys.argv[3]) if len(sys.argv) > 3 else 20001

config.apply_saved_caliber(MD, verbose=False)
dims = get_state_dims()
ck = torch.load(f'{MD}/state_norm.pth', map_location='cpu', weights_only=False)
load_state_norm(ck['norm'])
set_norm_training(False)
agents = {}
for k in ('task', 'machine', 'agv'):
    a = tm.PPOAgent(dims[k], tm.CAND_W_DIM[k], 'cpu', k)
    a.actor.load_state_dict(torch.load(f'{MD}/{k}_actor.pth', map_location='cpu',
                                       weights_only=True))
    agents[k] = a

pdrs = cp.generate_composite_pdrs()[:10]

for label, baseline_ready in (('基线=就绪集（当前实现）', True),
                              ('基线=全池（对照，会崩）', False)):
    cp.PDR_READY_ONLY = baseline_ready
    A = np.zeros((len(GRID), 10))
    for gi, (J, D, U) in enumerate(GRID):
        config.apply_disturbance(jnew=J, ddth=D, utilization=U,
                                  breakdown=False, rework=False, transport=False)
        seeds = [SEED0 + i for i in range(N_PER)]
        x = np.asarray(tm.evaluate_policy(agents['task'], agents['machine'],
                                           agents['agv'], seeds), dtype=np.float64)
        for ri, p in enumerate(pdrs):
            y = np.asarray(tm._run_rule_policy(p, seeds), dtype=np.float64)
            A[gi, ri] = ((y - x) / x * 100.0).mean()
    print(f'\n=== {label} ===')
    print(f'  全网格 SP 均值 {A.mean():.2f}%   达标 {int((A >= 14.58).sum())}/{A.size}  '
          f'(≥14.58% 的单元格)')
    print(f'  逐基线均值: ' + ' '.join(f'{v:.1f}' for v in A.mean(0)))
    print(f'  逐基线 std {A.mean(0).std(ddof=1):.2f}  (论文 14.67)')
