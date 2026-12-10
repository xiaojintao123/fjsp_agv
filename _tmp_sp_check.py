# -*- coding: utf-8 -*-
"""按论文式(26) 计算 SP（SP_XY = (TTC_Y − TTC_X)/TTC_X），并与论文 Table IV 对照。

用法：python _tmp_sp_check.py <model_dir> [seeds...]
"""
import sys
sys.path.insert(0, '.')
import numpy as np
import torch
import config
import train_mappo as tm
import composite_pdr as cp
from agent.state_action import get_state_dims, load_state_norm, set_norm_training

MD = sys.argv[1] if len(sys.argv) > 1 else 'models_P3canary/best'
SEEDS = [int(x) for x in sys.argv[2:]] or [11000, 11001, 11002, 11003]

config.apply_saved_caliber(MD, verbose=True)
dims = get_state_dims()
ck = torch.load(f'{MD}/state_norm.pth', map_location='cpu', weights_only=False)
load_state_norm(ck['norm'])
set_norm_training(False)

agents = {}
for k in ('task', 'machine', 'agv'):
    a = tm.PPOAgent(dims[k], tm.CAND_W_DIM[k], 'cpu', k)
    a.actor.load_state_dict(torch.load(f'{MD}/{k}_actor.pth',
                                       map_location='cpu', weights_only=True))
    agents[k] = a

x = np.asarray(tm.evaluate_policy(agents['task'], agents['machine'],
                                   agents['agv'], SEEDS), dtype=np.float64)
print(f'\n模型 {MD}')
print(f'MAPPO TTC: {[int(v) for v in x]}  均值 {x.mean():.0f}')

pdrs = cp.generate_composite_pdrs()
rows = []
for i, p in enumerate(pdrs):
    y = np.asarray(tm._run_rule_policy(p, SEEDS), dtype=np.float64)
    sp_i = (y - x) / x * 100.0
    rows.append((i + 1, y.mean(), sp_i.mean(), sp_i.min(), sp_i.max()))
    print(f'  R{i+1:<2d} 基线均值 {y.mean():8.0f}   SP 均值 {sp_i.mean():+7.2f}%  '
          f'区间 {sp_i.min():+7.1f} ~ {sp_i.max():+7.1f}')

sp_all = np.array([r[2] for r in rows])
print(f'\nSP 全 10 条均值 = {sp_all.mean():.2f}%   '
      f'区间 [{sp_all.min():.2f}%, {sp_all.max():.2f}%]')
print(f'达到论文最小门槛 14.58% 的条数: {int((sp_all >= 14.58).sum())}/10')
print(f'论文 Table IV: 46.13%  区间 [14.58%, 118%]')
