# -*- coding: utf-8 -*-
"""诊断：同一格实例上，各条基线是不是被**个别实例的尾部**拉高了均值。

对给定模型与 (Jnew, DDTH, U) 单元格，打印 MAPPO 与 R1~R10 在 5 个实例上的
逐实例 TTC、相对 MAPPO 的 SP，以及"最大值/中位数"这个尾部指标。

用法: python _probe_baseline_tail.py models_xxx/best [Jnew DDTH U]
"""
import sys
sys.path.insert(0, '.')
import numpy as np
import torch
import config

MD = sys.argv[1] if len(sys.argv) > 1 else 'models_paper600_paperFixG600s52/best'
CELL = (int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 \
    else (100, 1.5, 0.9)
config.apply_saved_caliber(MD, verbose=False)

from agent.state_action import get_state_dims, load_state_norm, set_norm_training  # noqa: E402
from train_mappo import PPOAgent, evaluate_policy, _run_rule_policy                # noqa: E402
from composite_pdr import generate_composite_pdrs                                  # noqa: E402

J, D, U = CELL
config.DYNAMIC_JOBS_MIN = config.DYNAMIC_JOBS_MAX = config.DYNAMIC_JOBS_TOTAL = J
config.DDT_MAX = D
config.WORKSHOP_UTILIZATION = U
config.ARRIVAL_INTERVAL_MEAN = config._mtba(U)
config.ENABLE_DISRUPTIONS = False
SEEDS = [30000 + i for i in range(5)]

dims = get_state_dims()
ck = torch.load(f'{MD}/state_norm.pth', map_location='cpu', weights_only=False)
assert ck['dims'] == dims
load_state_norm(ck['norm'])
set_norm_training(False)
ags = {}
for name, ad in [('task', 7), ('machine', 4), ('agv', 4)]:
    a = PPOAgent(dims[name], ad, 'cpu', name)
    a.actor.load_state_dict(torch.load(f'{MD}/{name}_actor.pth', map_location='cpu',
                                       weights_only=True))
    ags[name] = a

x = np.asarray(evaluate_policy(ags['task'], ags['machine'], ags['agv'], SEEDS), float)
print(f'cell Jnew={J} DDTH={D} U={U}  model={MD}')
print(f'{"":6} ' + ' '.join(f'{s:>9}' for s in SEEDS) + f' {"均值":>9} {"max/中位":>8}')
print(f'{"MAPPO":6} ' + ' '.join(f'{v:9.0f}' for v in x) + f' {x.mean():9.0f}')

pdrs = generate_composite_pdrs()[:10]
for i, cp in enumerate(pdrs):
    y = np.asarray(_run_rule_policy(cp, SEEDS), float)
    sp = (y - x) / x * 100
    tail = y.max() / max(np.median(y), 1e-9)
    print(f'R{i+1:<5} ' + ' '.join(f'{v:9.0f}' for v in y) +
          f' {y.mean():9.0f} {tail:8.2f}' +
          f'   SP={sp.mean():+7.1f}% 各实例SP={np.round(sp, 0).astype(int).tolist()}')

print('\n[判读] max/中位 ≈1.x → 基线表现均匀，SP 高是策略确实强；'
      '≥2 → 均值被个别实例的尾部拉高，属基线在难实例上崩掉。')
