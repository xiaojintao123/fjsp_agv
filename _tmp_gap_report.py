# -*- coding: utf-8 -*-
"""同口径差距报告：MAPPO（各 seed 的 best） vs R1~R10，逐实例配对算 SP。

基线走 `pure_rule_caliber()`（纯规则、adj≡0/1），与模型侧口径解耦；
MAPPO 走各自 caliber.json 恢复的口径。两边同一批实例（11000-11003）。
"""
import os, sys
sys.path.insert(0, '.')
os.environ.setdefault('MAPPO_STRICT', '1')

import json
import numpy as np
import torch
import config

SEEDS = [11000, 11001, 11002, 11003]
MODELS = sys.argv[1:] or [
    'models_Bmain50_softminmax_task_only/best',
    'models_Bmain51_softminmax_task_only/best',
    'models_Bmain52_softminmax_task_only/best',
    'models_Aprime200_softminmax_task_only/best',
]

import train_mappo as tm
import composite_pdr as cp
from agent.state_action import get_state_dims, load_state_norm, set_norm_training

# ---- 基线：只算一次（与模型无关） ----
pol = cp.generate_composite_pdrs()
RULE = {}
for i, p in enumerate(pol[:10]):
    RULE[f'R{i+1}'] = np.asarray(tm._run_rule_policy(p, SEEDS), dtype=float)
B = np.stack([RULE[f'R{i+1}'] for i in range(10)])          # [10, n_seed]
print('基线（纯规则口径，seeds 11000-11003）:')
for i in range(10):
    print(f'  R{i+1:<2d} {[int(v) for v in B[i]]}  均值 {B[i].mean():8.0f}')
print(f'  R1~R10 的跨规则极差/最小 = {B.mean(1).max()/B.mean(1).min():.2f}x'
      f'   （论文 Table IV 约 2.18x）')

DIMS = get_state_dims()
rows = []
for MD in MODELS:
    config.apply_saved_caliber(MD, verbose=False)
    ck = torch.load(os.path.join(MD, 'state_norm.pth'), map_location='cpu', weights_only=False)
    load_state_norm(ck['norm'])
    agents = {}
    for name in ('task', 'machine', 'agv'):
        a = tm.PPOAgent(DIMS[name], tm.CAND_W_DIM[name], 'cpu', name)
        a.actor.load_state_dict(torch.load(os.path.join(MD, f'{name}_actor.pth'),
                                           map_location='cpu', weights_only=True))
        agents[name] = a
    set_norm_training(False)
    m = []
    for sd in SEEDS:
        ttc, *_ , info = tm.collect_episode(agents['task'], agents['machine'], agents['agv'],
                                            seed=sd, training=False, collect=False)
        m.append(ttc)
    m = np.asarray(m, dtype=float)
    sp = (B - m[None, :]) / B * 100.0                        # [10, n_seed]
    sp_r = sp.mean(1)                                        # 每条规则一个 SP（跨 seed 均值）
    rows.append((MD, m, sp_r, sp.mean()))
    tag = MD.split('/')[0].replace('models_', '').replace('_softminmax_task_only', '')
    print(f'\n== {tag}')
    print(f'  MAPPO: {[int(v) for v in m]}  均值 {m.mean():.0f}  sd {m.std(ddof=1):.0f}')
    print('  SP@各规则: ' + ' '.join(f'R{i+1}:{sp_r[i]:+.1f}' for i in range(10)))
    print(f'  SP 均值 {sp.mean():+.1f}%  区间 [{sp_r.min():+.1f}, {sp_r.max():+.1f}]'
          f'   ≥14.58% 的规则数 {int((sp_r >= 14.58).sum())}/10')

# ---- 汇总：按 seed 的可比性 ----
print('\n== 汇总（相对 B 的三 seed 平均）')
base_m = np.mean([r[1] for r in rows if 'Bmain' in r[0]], axis=0)
for MD, m, sp_r, spm in rows:
    tag = MD.split('/')[0].replace('models_', '').replace('_softminmax_task_only', '')
    print(f'  {tag:16s} MAPPO均值 {m.mean():7.0f}  ({m.mean()/base_m.mean():.3f}x B均值)  '
          f'SP均值 {spm:+6.1f}%')

out = {MD: dict(mappo=[float(x) for x in m], sp=[float(x) for x in sp_r],
                mean=float(m.mean()), sp_mean=float(spm))
       for MD, m, sp_r, spm in rows}
out['_baseline'] = {k: [float(x) for x in v] for k, v in RULE.items()}
out['_seeds'] = SEEDS
os.makedirs('logs', exist_ok=True)
with open('logs/gap_report.json', 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print('\n已写入 logs/gap_report.json')
