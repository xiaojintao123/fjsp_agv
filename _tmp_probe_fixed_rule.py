# -*- coding: utf-8 -*-
"""探针 5：MAPPO 是否只是"5 条 PDR 等权 + SEAT(5)"这条固定规则？

在 strict 口径（W_ADJ_FIXED=True，w_TS=5/w_MS=1/w_AS=5）下，
把任务 5 个权重设成等权、机器 SCTM、AGV SCTA，与检查点直接对比。
"""
import sys, os
sys.path.insert(0, '.')
import numpy as np
import torch
import config

config.apply_paper_caliber(score_agg='minmax', sigmoid_scope='task_only',
                           ready_only=False, require_ready=False,
                           release_moment='transport_done', seat_mode='eatp')
config.DYNAMIC_JOBS_MIN = config.DYNAMIC_JOBS_MAX = config.DYNAMIC_JOBS_TOTAL = 100
config.DDT_MAX = 1.5
config.WORKSHOP_UTILIZATION = 0.9
config.ARRIVAL_INTERVAL_MEAN = config._mtba(0.9)

import train_mappo as tm
from agent.state_action import get_state_dims, load_state_norm, set_norm_training
import composite_pdr as cp

SEEDS = [30000, 30001, 30002, 30003, 30004]
set_norm_training(False)

MD = 'models_paper600_paperFixG600s51/best'
ck = torch.load(os.path.join(MD, 'state_norm.pth'), map_location='cpu', weights_only=False)
dims = get_state_dims()
load_state_norm(ck['norm'])
ags = {}
for name, ad in [('task', 7), ('machine', 4), ('agv', 4)]:
    a = tm.PPOAgent(dims[name], ad, 'cpu', name)
    a.actor.load_state_dict(torch.load(os.path.join(MD, f'{name}_actor.pth'),
                                       map_location='cpu', weights_only=True))
    ags[name] = a
x = np.asarray(tm.evaluate_policy(ags['task'], ags['machine'], ags['agv'], SEEDS))
print(f'MAPPO(best)                          TTC={x.mean():9.0f}  {[int(v) for v in x]}')

for tag, tw, mw, aw in [
    ('等权5PDR + SCTM + SCTA', [0.2] * 5, [0, 0, 1], [0, 1, 0]),
    ('等权5PDR + SDPT + SCTA', [0.2] * 5, [0, 1, 0], [0, 1, 0]),
    ('BEWT   + SCTM + SCTA', [1, 0, 0, 0, 0], [0, 0, 1], [0, 1, 0]),
]:
    r = cp.CompositePDR(task_weights=np.array(tw, float),
                        machine_weights=np.array(mw, float),
                        agv_weights=np.array(aw, float), adj=((5.0, 0.0), 0.0, 0.0))
    y = np.asarray(tm._run_rule_policy(r, SEEDS))
    print(f'{tag:36s} TTC={y.mean():9.0f}  vs MAPPO {((y - x) / x * 100).mean():+7.1f}%'
          f'  {[int(v) for v in y]}')
