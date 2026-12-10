# -*- coding: utf-8 -*-
"""找出让"最强复合 PDR vs MAPPO"落在 20%~100% 的环境/基线口径。

四组组合（Jnew=100, DDTH=1.5, U=0.9，3 个实例）：
  A 现状: W_ADJ_FIXED=True  门控关  候选全池
  B 纯规则: W_ADJ_FIXED=False 门控关  候选全池
  C 纯规则+门控: W_ADJ_FIXED=False 门控开  候选就绪
  D 固定+门控: W_ADJ_FIXED=True  门控开  候选就绪
用法: python _probe_envfix.py [模型目录]
"""
import sys
sys.path.insert(0, '.')
import numpy as np
import torch
import config

MD = sys.argv[1] if len(sys.argv) > 1 else 'models_paper600_paperFixG600s51/best'
config.apply_saved_caliber(MD, verbose=False)

import composite_pdr as cp                                        # noqa: E402
from env.shop_env import ShopEnv                                  # noqa: E402
from agent.state_action import get_state_dims, load_state_norm, set_norm_training  # noqa: E402
from train_mappo import PPOAgent, evaluate_policy                 # noqa: E402

config.DYNAMIC_JOBS_MIN = config.DYNAMIC_JOBS_MAX = config.DYNAMIC_JOBS_TOTAL = 100
config.DDT_MAX = 1.5
config.WORKSHOP_UTILIZATION = 0.9
config.ARRIVAL_INTERVAL_MEAN = config._mtba(0.9)
config.ENABLE_DISRUPTIONS = False
SEEDS = [30000, 30001, 30002]

dims = get_state_dims()
ck = torch.load(f'{MD}/state_norm.pth', map_location='cpu', weights_only=False)
load_state_norm(ck['norm'])
set_norm_training(False)
ags = {}
for name, ad in [('task', 7), ('machine', 4), ('agv', 4)]:
    a = PPOAgent(dims[name], ad, 'cpu', name)
    a.actor.load_state_dict(torch.load(f'{MD}/{name}_actor.pth',
                                       map_location='cpu', weights_only=True))
    ags[name] = a
x = np.asarray(evaluate_policy(ags['task'], ags['machine'], ags['agv'], SEEDS), float)
print(f'MAPPO TTC={x.mean():.0f} {[int(v) for v in x]}')

pdrs = cp.generate_composite_pdrs()[:10]
COMBOS = [
    ('A 现状        ', True, False, False),
    ('B 纯规则      ', False, False, False),
    ('C 纯规则+就绪 ', False, True, True),
    ('D 固定+就绪   ', True, True, True),
]
print(f'\n{"组合":14} ' + ' '.join(f'{f"R{i+1}":>8}' for i in (0, 2, 5, 7)) +
      '  最强PDR   SP(最强)')
for name, wfix, gate, rdy in COMBOS:
    config.W_ADJ_FIXED = wfix
    config.REQUIRE_READY_TASK = gate
    cp.PDR_READY_ONLY = rdy
    vals = []
    for i in (0, 2, 5, 7):
        y = []
        for sd in SEEDS:
            env = ShopEnv(seed=sd)
            y.append(env.run_episode(pdrs[i].get_action))
        vals.append(np.mean(y))
    best = min(vals)
    print(f'{name:14} ' + ' '.join(f'{v:8.0f}' for v in vals) +
          f' {best:9.0f} {(best - x.mean()) / x.mean() * 100:+8.1f}%')
