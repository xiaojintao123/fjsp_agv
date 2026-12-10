# -*- coding: utf-8 -*-
"""三 seed 汇总的 Table IV 复算（论文口径）。

用法：python _tmp_table_iv_3seed.py [model_dir1,model_dir2,model_dir3] [每格实例数] [起始种子]
输出：逐基线 12 格均值、逐格达标数、与论文 Table S-Ⅲ 第 1 组的结构对照。
"""
import sys
sys.path.insert(0, '.')
import itertools
import json
import numpy as np
import torch
import config
import train_mappo as tm
import composite_pdr as cp
from agent.state_action import get_state_dims, load_state_norm, set_norm_training

MODELS = (sys.argv[1].split(',') if len(sys.argv) > 1
          else ['models_P3main_s50/best', 'models_P3main_s51/best',
                'models_P3main_s52/best'])
N_PER = int(sys.argv[2]) if len(sys.argv) > 2 else 5
SEED0 = int(sys.argv[3]) if len(sys.argv) > 3 else 20001

GRID = list(itertools.product([100, 150, 200], [1.5, 2.0], [0.9, 0.95]))
paper = np.array([37.3, 58.9, 39.5, 33.5, 55.0, 32.5, 58.0, 39.0, 49.2, 78.8])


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


pdrs = cp.generate_composite_pdrs()[:10]
allA = []
for md in MODELS:
    ags = load(md)
    A = np.zeros((len(GRID), 10))
    for gi, (J, D, U) in enumerate(GRID):
        config.apply_disturbance(jnew=J, ddth=D, utilization=U,
                                  breakdown=False, rework=False, transport=False)
        seeds = [SEED0 + i for i in range(N_PER)]
        x = np.asarray(tm.evaluate_policy(ags['task'], ags['machine'],
                                           ags['agv'], seeds), dtype=np.float64)
        for ri, p in enumerate(pdrs):
            y = np.asarray(tm._run_rule_policy(p, seeds), dtype=np.float64)
            A[gi, ri] = ((y - x) / x * 100.0).mean()
    allA.append(A)
    print(f'{md}: 全网格 SP {A.mean():.2f}%  达标 {int((A >= 14.58).sum())}/{A.size}')

A = np.mean(allA, axis=0)
m = A.mean(0)
print(f'\n=== {len(MODELS)} seed 平均 ===')
print(f'全网格 SP 均值 = {A.mean():.2f}%   达标单元格 {int((A >= 14.58).sum())}/{A.size}'
      f'   论文 46.13% / 120/120')
print(f'逐基线 std {m.std(ddof=1):.2f}  (论文 14.67)')
print('\n基线  our   paper(第1组)   差')
for i in range(10):
    print(f'R{i+1:<3d} {m[i]:7.1f}  {paper[i]:9.1f}  {m[i] - paper[i]:+7.1f}')
json.dump({'sp_A': A.tolist(), 'seeds': MODELS},
          open('logs/table_iv_3seed.json', 'w', encoding='utf-8'), ensure_ascii=False)
print('\n已写入 logs/table_iv_3seed.json')
