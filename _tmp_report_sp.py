# -*- coding: utf-8 -*-
"""报告用：旧口径（ready_only=1+eatp+minmax）三 seed vs 新口径三 seed，
在报表集 10001-10008 上按式(26) 算 SP。基线只算一次（pure_rule_caliber）。

输出 logs/report_sp.json，供复现报告直接引用。
"""
import os, sys, json
sys.path.insert(0, '.')
os.environ.setdefault('MAPPO_STRICT', '1')

import numpy as np
import torch
import config
import train_mappo as tm
import composite_pdr as cp
from agent.state_action import get_state_dims, load_state_norm, set_norm_training

SEEDS = list(range(10001, 10009))
MODELS = [
    'models_paper600_paperFix2G600s50/best',
    'models_paper600_paperFix2G600s51/best',
    'models_paper600_paperFix2G600s52/best',
    'models_Bmain50_softminmax_task_only/best',
    'models_Bmain51_softminmax_task_only/best',
    'models_Bmain52_softminmax_task_only/best',
]

# ---- 基线：与模型无关，只算一次 ----
pol = cp.generate_composite_pdrs()
RULE = {}
for i, p in enumerate(pol[:10]):
    RULE[f'R{i+1}'] = np.asarray(tm._run_rule_policy(p, SEEDS), dtype=float)
B = np.stack([RULE[f'R{i+1}'] for i in range(10)])
print(f'基线（8 实例 {SEEDS[0]}-{SEEDS[-1]}，纯规则口径）:')
for i in range(10):
    print(f'  R{i+1:<2d} 均值 {B[i].mean():8.0f}  {[int(v) for v in B[i]]}')
print(f'  跨规则极差 {B.mean(1).max()/B.mean(1).min():.2f}x （论文 Table IV 2.18x）')

DIMS = get_state_dims()
rows = {}
for MD in MODELS:
    config.apply_saved_caliber(MD, verbose=False)
    ck = torch.load(os.path.join(MD, 'state_norm.pth'), map_location='cpu',
                    weights_only=False)
    load_state_norm(ck['norm'])
    agents = {}
    for n in ('task', 'machine', 'agv'):
        a = tm.PPOAgent(DIMS[n], tm.CAND_W_DIM[n], 'cpu', n)
        a.actor.load_state_dict(torch.load(os.path.join(MD, f'{n}_actor.pth'),
                                          map_location='cpu', weights_only=True))
        agents[n] = a
    set_norm_training(False)
    m = []
    for sd in SEEDS:
        m.append(float(tm.collect_episode(*[agents[n] for n in ('task', 'machine', 'agv')],
                                          seed=sd, training=False, collect=False)[0]))
    m = np.asarray(m)
    sp = (B - m[None, :]) / B * 100.0
    sp_r = sp.mean(1)
    tag = MD.split('/')[0]
    rows[tag] = dict(mappo=m.tolist(), sp_per_rule=sp_r.tolist(),
                     mean=float(m.mean()), sd=float(m.std(ddof=1)),
                     sp_mean=float(sp.mean()), sp_min=float(sp_r.min()),
                     sp_max=float(sp_r.max()),
                     pass_cnt=int((sp_r >= 14.58).sum()),
                     sp_sd=float(sp.std(ddof=1)))
    print(f'\n== {tag}')
    print(f'  MAPPO 均值 {m.mean():.0f} (sd {m.std(ddof=1):.0f})  '
          f'SP 均值 {sp.mean():+.1f}% ± {sp.std(ddof=1):.1f}  '
          f'[{sp_r.min():+.1f}, {sp_r.max():+.1f}]  达标 {(sp_r >= 14.58).sum()}/10')

out = dict(seeds=SEEDS, baseline={k: v.tolist() for k, v in RULE.items()}, models=rows)
json.dump(out, open('logs/report_sp.json', 'w', encoding='utf-8'),
          ensure_ascii=False, indent=1)
print('\n已写 logs/report_sp.json')
