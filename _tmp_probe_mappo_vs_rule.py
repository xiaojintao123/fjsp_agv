# -*- coding: utf-8 -*-
"""探针 3：严格按检查点口径（STRICT=1 -> W_ADJ_FIXED、128-64-64）同实例对比

必须用 MAPPO_STRICT=1 启动，否则 W_ADJ_FIXED=False 会改变 w_TS/w_MS/w_AS 的语义
（训练时被固定成 5/1/5，评估时却读网络输出，等于把 SEAT 关掉）。
"""
import sys, os
sys.path.insert(0, '.')
import numpy as np
import torch
import config

MD = sys.argv[1] if len(sys.argv) > 1 else 'models_paper600_paperFixG600s51/best'
CAL = config.apply_saved_caliber(MD, verbose=True)
config.DYNAMIC_JOBS_MIN = config.DYNAMIC_JOBS_MAX = config.DYNAMIC_JOBS_TOTAL = 100
config.DDT_MAX = 1.5
config.WORKSHOP_UTILIZATION = 0.9
config.ARRIVAL_INTERVAL_MEAN = config._mtba(0.9)

import train_mappo as tm
from agent.state_action import get_state_dims, load_state_norm, set_norm_training
import composite_pdr as cp

print('W_ADJ_FIXED =', tm.W_ADJ_FIXED, ' NET_HIDDEN =', tm.NET_HIDDEN,
      ' ACTION_DIST =', tm.ACTION_DIST)

SEEDS = [30000, 30001, 30002, 30003, 30004]
set_norm_training(False)

ck = torch.load(os.path.join(MD, 'state_norm.pth'), map_location='cpu', weights_only=False)
dims = get_state_dims()
assert ck['dims'] == dims, (ck['dims'], dims)
load_state_norm(ck['norm'])
agents = {}
for name, ad in [('task', 7), ('machine', 4), ('agv', 4)]:
    a = tm.PPOAgent(dims[name], ad, 'cpu', name)
    a.actor.load_state_dict(torch.load(os.path.join(MD, f'{name}_actor.pth'),
                                       map_location='cpu', weights_only=True))
    agents[name] = a

x = np.asarray(tm.evaluate_policy(agents['task'], agents['machine'], agents['agv'], SEEDS))
print(f'\nMAPPO  TTC={x.mean():9.0f}  {[int(v) for v in x]}')

pdrs = cp.generate_composite_pdrs()[:10]

# --- 基线必须用"纯规则"口径：关掉 W_ADJ_FIXED，否则 w_TS/w_MS/w_AS 被强制成
#     5/1/5，adj 项（值域 [0,5]）彻底压过 PDR 项（值域 [0,1]），R1~R10 退化成
#     几乎同一条规则（实测 29k~31k、彼此差 <10%），不是论文的复合 PDR。
config.W_ADJ_FIXED = False
print('\n--- R1~R10（纯规则口径：W_ADJ_FIXED=False、adj 关闭）---')
for i, r in enumerate(pdrs):
    y = np.asarray(tm._run_rule_policy(r, SEEDS))
    print(f'  R{i+1:<2d} TTC={y.mean():9.0f}  SP={((y - x) / x * 100).mean():+7.1f}%'
          f'   {[int(v) for v in y]}')
