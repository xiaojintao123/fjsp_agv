# -*- coding: utf-8 -*-
"""对照：训练日志里的 TTC近10平均 与"同一批训练实例上的确定性 TTC"是否同一量级。

若两者接近，说明 TTC近10 反映的是实例难度 + 该检查点的确定性水平，
而不是"随机策略比确定性策略更好"。
"""
import os, sys
sys.path.insert(0, '.')
os.environ.setdefault('MAPPO_STRICT', '1')
import numpy as np
import torch
import config

MD = 'models_paper600_paperFix2G600s50/ep200'
config.apply_saved_caliber(MD, verbose=False)
import train_mappo as tm
from agent.state_action import get_state_dims, load_state_norm, set_norm_training

DIMS = get_state_dims()
ck = torch.load(os.path.join(MD, 'state_norm.pth'), map_location='cpu', weights_only=False)
load_state_norm(ck['norm'])
agents = {}
for name, ad in [('task', tm.CAND_W_DIM['task']), ('machine', tm.CAND_W_DIM['machine']),
                 ('agv', tm.CAND_W_DIM['agv'])]:
    a = tm.PPOAgent(DIMS[name], ad, 'cpu', name)
    a.actor.load_state_dict(torch.load(os.path.join(MD, f'{name}_actor.pth'),
                                       map_location='cpu', weights_only=True))
    agents[name] = a

set_norm_training(False)
SEEDS = list(range(41, 51))
det = []
for sd in SEEDS:
    ttc, *_ = tm.collect_episode(agents['task'], agents['machine'], agents['agv'],
                                 seed=sd, training=False, collect=False)
    det.append(ttc)
print('seeds', SEEDS)
print('确定性 TTC ', [int(v) for v in det])
print(f'确定性均值 = {np.mean(det):.0f}   日志 ep50 TTC近10平均 = 27810')
