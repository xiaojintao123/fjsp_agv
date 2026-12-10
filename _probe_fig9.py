# -*- coding: utf-8 -*-
"""探针：确认模型可载入、单集耗时、决策点数、权重张量形状"""
import time
import numpy as np
from _eval_kit import load_agents, set_case
from train_mappo import collect_episode

MD = 'models_P4main_s50/best'
ags, cal = load_agents(MD, verbose=True)
print('caliber:', {k: cal[k] for k in ('SCORE_AGG', 'SIGMOID_SCOPE', 'SEAT_MODE')})

for J in (100, 150, 200):
    set_case(J, 1.5, 0.9)
    t0 = time.time()
    ttc, dec, _, _, _, info = collect_episode(
        ags['task'], ags['machine'], ags['agv'], seed=30001,
        training=False, collect=False)
    dt = time.time() - t0
    w = info['weights']
    print(f'Jnew={J:3d}  TTC={ttc:8.0f}  决策={dec:4d}  用时={dt:6.2f}s  '
          f'{dt/max(dec,1)*1000:5.2f}ms/决策  权重形状='
          f'{ {k: (len(v), len(v[0]) if v else 0) for k, v in w.items()} }')
