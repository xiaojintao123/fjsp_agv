# -*- coding: utf-8 -*-
"""诊断：训练评估曲线呈锯齿（周期 50 ep = 评估间隔）的成因。

观察：三组的确定性评估在 ep100/200/300/400/500/600 较好，ep150/250/450/550 较差，
     呈明显锯齿，且周期恰等于 --eval-every。

候选解释：
  H1  评估本身有副作用（改 config / state_norm 统计被污染）
  H2  PPO 更新在**混合 12 个工况**的 buffer 上做，state_norm 也是混合统计；
      评估是单一固定工况 → 输入尺度偏移 → 表现周期性变差
  H3  训练实例 seed=ep 与评估 seed 重合/不重合造成
  H4  PPO 的 batch 内跨工况混合导致优势估计偏差（与 H2 同源）

本探针在**同一模型**上，对比：
  ① 混合工况统计的 state_norm（训练产物） vs 各工况单独统计的 norm
  ② 在 12 个工况上分别评估同一个模型
若某工况的 TTC 显著高于其余，即证实 H2。
"""
import sys
sys.path.insert(0, '.')
import itertools
import numpy as np
import torch
import config
import train_mappo as tm
from agent.state_action import (get_state_dims, load_state_norm, set_norm_training,
                               state_norm_state_dict)

MD = sys.argv[1] if len(sys.argv) > 1 else 'models_P3main_s50/best'
GRID = list(itertools.product([100, 150, 200], [1.5, 2.0], [0.9, 0.95]))
SEEDS = [11000, 11001, 11002, 11003]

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

print(f'模型 {MD}')
print('\n逐工况评估（同一模型、同一 4 个实例）：')
ttcs = []
for (J, D, U) in GRID:
    config.apply_disturbance(jnew=J, ddth=D, utilization=U,
                              breakdown=False, rework=False, transport=False)
    ev = np.asarray(tm.evaluate_policy(agents['task'], agents['machine'],
                                        agents['agv'], SEEDS), dtype=np.float64)
    ttcs.append(ev.mean())
    print(f'  J{J:<4d} DDTH={D:<4} U={U:<5} TTC均值 {ev.mean():9.0f}   '
          f'{" <- 异常高" if ev.mean() > 1.8 * np.median(ttcs or [ev.mean()]) else ""}')
t = np.array(ttcs)
print(f'\n12 工况 TTC: min {t.min():.0f}  中位 {np.median(t):.0f}  '
      f'max {t.max():.0f}   极差比 {t.max() / max(t.min(), 1e-9):.2f}x')
print('若极差比 > 2，说明单一模型在不同工况间泛化差（与 state_norm 的混合统计有关）')
