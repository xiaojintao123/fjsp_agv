# -*- coding: utf-8 -*-
"""★ 决定性实验：基线改用**全池**（与 MAPPO 同一候选集）能否同时解决两个问题？

问题 1（SP 偏高 32.2pp）：ours 78.34% vs paper 46.13%
问题 2（基线离散度偏小）：逐基线 std ours 7.15 vs paper 14.67

论文 Algorithm 1 line 4 原文：
    "Consider machine breakdown and remove unavailable tasks"
    "Select the task with highest priority from the task pool"
=> 论文只移除"机器全故障"的任务，**不移除"工件还没加工完"的任务**。
=> 按此，R1~R10 这十条纯规则基线也应当在**全池**上选任务。
=> 而我们此前给基线用了就绪集（PDR_READY_ONLY=True），这是**我们自己加的**限制。

但此前实测"基线全池"会崩（部分规则 TTC=0）。本实验定位崩溃的真因并尝试修复：
  H1  崩溃源于 TASK_ASSIGN_ONE_INFLIGHT=False ⇒ 同一工件的下一段也被派出，
      AGV 队列堆满永远无法执行的任务 → 死锁（120 件 0 完工）。
      ⇒ 修复：TASK_ASSIGN_ONE_INFLIGHT=True（一工件一在途），不改基线语义。
  H2  崩溃源于 AGV 干等 ⇒ 修复：允许 AGV 到点等待工件就绪（当前已是
      AGV_DROP_UNREADY=False，符合论文 Table III 的 "long-time wait of AGV"）。

本实验枚举 (基线候选集 × 一工件在途约束)，测：
  ① 10 条基线是否存活（无 TTC=0）
  ② 逐基线 std / 极差比（目标 14.67 / 2.18x）
  ③ 与 MAPPO（全池）的 SP（目标 ≈46%）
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
GRID = list(itertools.product([100, 150, 200], [1.5, 2.0], [0.9, 0.95]))
N_PER = int(sys.argv[2]) if len(sys.argv) > 2 else 2
SEED0 = int(sys.argv[3]) if len(sys.argv) > 3 else 20001
paper_g1 = np.array([37.3, 58.9, 39.5, 33.5, 55.0, 32.5, 58.0, 39.0, 49.2, 78.8])


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float); ra -= ra.mean()
    rb = np.argsort(np.argsort(b)).astype(float); rb -= rb.mean()
    d = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / d) if d > 0 else 0.0


def load(md):
    config.apply_saved_caliber(md, verbose=False)
    dims = get_state_dims()
    ck = torch.load(f'{md}/state_norm.pth', map_location='cpu', weights_only=False)
    load_state_norm(ck['norm'])
    set_norm_training(False)
    ags = {}
    for k in ('task', 'machine', 'agv'):
        a = tm.PPOAgent(dims[k], tm.CAND_W_DIM[k], 'cpu', k)
        a.actor.load_state_dict(torch.load(f'{md}/{k}_actor.pth', map_location='cpu',
                                           weights_only=True))
        ags[k] = a
    return ags


ags = load(MD)
pdrs = cp.generate_composite_pdrs()[:10]

print(f'模型 {MD}   N_PER={N_PER}')
print(f'{"基线候选集":10s}{"一在途":7s}{"存活":6s}{"逐基线std":>10s}'
      f'{"极差比":>8s}{"SP均值":>9s}{"达标":>8s}{"Spearman":>10s}')

for b_ready in (True, False):
    for one_inflight in (False, True):
        config.TASK_ASSIGN_ONE_INFLIGHT = one_inflight
        cp.PDR_READY_ONLY = b_ready
        A = np.zeros((len(GRID), 10))
        alive = True
        for gi, (J, D, U) in enumerate(GRID):
            config.apply_disturbance(jnew=J, ddth=D, utilization=U,
                                      breakdown=False, rework=False, transport=False)
            seeds = [SEED0 + i for i in range(N_PER)]
            x = np.asarray(tm.evaluate_policy(ags['task'], ags['machine'],
                                              ags['agv'], seeds), dtype=np.float64)
            for ri, p in enumerate(pdrs):
                y = np.asarray(tm._run_rule_policy(p, seeds), dtype=np.float64)
                if np.any(y <= 0):
                    alive = False
                A[gi, ri] = ((y - x) / x * 100.0).mean()
        m = A.mean(0)
        g1 = (m - m.min()) / m.min() * 100
        print(f'{("就绪集" if b_ready else "全池"):10s}{str(one_inflight):7s}'
              f'{("是" if alive else "否"):6s}{m.std(ddof=1):10.0f}'
              f'{m.max() / max(m.min(), 1e-9):7.2f}x{A.mean():+8.1f}%'
              f'{str(int((A >= 14.58).sum())) + "/" + str(A.size):>8s}'
              f'{spearman(paper_g1, g1):+10.3f}')

config.TASK_ASSIGN_ONE_INFLIGHT = False
cp.PDR_READY_ONLY = True
print('\n论文基线逐基线 std 14.67、极差比 2.18x、全网格 SP 46.13%')
