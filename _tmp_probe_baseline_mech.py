# -*- coding: utf-8 -*-
"""★ 决定性实验：论文基线"会因 AGV 干等而受损"的机制能否在实现里复现？

论文 Table III 原文：
  "some tasks in the task pool are put in advance, and their jobs may be being
   processed on the machine. If these tasks are selected, **a long-time wait of
   AGV will occur**. Rule SEAT can avoid this situation."
=> 论文里 R1~R10（纯规则、无 SEAT）**会选中未就绪任务 → AGV 干等 → 性能受损**。
   这正是论文 SP 能达到 32.5~78.8% 的原因：基线被"AGV 干等"拖住，10 条规则的
   差异由此放大。

我们的实现与论文的三处差异（已逐条实测）：
  ① 基线用**就绪集**（我们自加的限制）⇒ 基线从不吃 AGV 干等的亏
  ② AGV_DROP_UNREADY=False（AGV 到点等工件就绪）⇒ 干等真的发生，但只对 MAPPO
  ③ TASK_ASSIGN_ONE_INFLIGHT=False（可多段在途）⇒ 全池基线会死锁（TTC=0）

本实验枚举 (基线候选集 × AGV_DROP_UNREADY × 一工件一在途)，找**能让基线存活、
且 10 条规则离散度接近论文 2.18x、SP 接近论文 46%** 的组合。
关键判据：
  - 存活（无 TTC=0）
  - 逐基线极差比 → 论文 2.18x（就绪集 1.27x / 全池+一在途 11.94x）
  - 全网格 SP → 论文 46.13%（就绪集 96.7% / 全池+一在途 808.8%）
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
GRID = [(100, 1.5, 0.9), (150, 1.5, 0.9), (200, 2.0, 0.95)]
N_PER = 3
SEED0 = 20001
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
seeds = [SEED0 + i for i in range(N_PER)]

print(f'{"组合":40s}{"存活":6s}{"基线TTC":>10s}{"极差比":>8s}'
      f'{"SP":>9s}{"达标":>8s}{"秩相关":>9s}')
for b_ready in (True, False):
    for drop in (False, True):
        for one_inflight in (False, True):
            config.TASK_ASSIGN_ONE_INFLIGHT = one_inflight
            config.AGV_DROP_UNREADY = drop
            cp.PDR_READY_ONLY = b_ready
            A = np.zeros((len(GRID), 10))
            B = np.zeros((len(GRID), 10))
            alive = True
            for gi, (J, D, U) in enumerate(GRID):
                config.apply_disturbance(jnew=J, ddth=D, utilization=U,
                                          breakdown=False, rework=False, transport=False)
                x = np.asarray(tm.evaluate_policy(ags['task'], ags['machine'],
                                                  ags['agv'], seeds), dtype=np.float64)
                for ri, p in enumerate(pdrs):
                    y = np.asarray(tm._run_rule_policy(p, seeds), dtype=np.float64)
                    if np.any(y <= 0):
                        alive = False
                    B[gi, ri] = y.mean()
                    A[gi, ri] = ((y - x) / x * 100.0).mean()
            m = A.mean(0)
            bm = B.mean(0)
            tag = (f'{"就绪集" if b_ready else "全池  "} '
                   f'{"退回" if drop else "等待"} '
                   f'{"一在途" if one_inflight else "多在途"}')
            if not alive:
                print(f'{tag:40s}{"否":6s}{"    崩溃":>10s}')
                continue
            g1 = (bm - bm.min()) / bm.min() * 100
            print(f'{tag:40s}{"是":6s}{bm.mean():10.0f}'
                  f'{bm.max() / max(bm.min(), 1e-9):7.2f}x{A.mean():+8.1f}%'
                  f'{str(int((A >= 14.58).sum())) + "/" + str(A.size):>8s}'
                  f'{spearman(paper_g1, g1):+9.3f}')

config.TASK_ASSIGN_ONE_INFLIGHT = False
config.AGV_DROP_UNREADY = False
cp.PDR_READY_ONLY = True
print('\n论文: 基线极差比 2.18x  全网格 SP 46.13%  逐基线秩相关(与第1组) = 1.0')
