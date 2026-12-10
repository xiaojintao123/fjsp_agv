# -*- coding: utf-8 -*-
"""诊断：新旧两组模型 13k vs 20k 的差异，到底来自哪个开关。

旧 run（paperFix2G600s50）: minmax  + ready_only=1 + seat_mode=eatp
新 run（Bmain50）        : softminmax + ready_only=0 + seat_mode=wait

同时改了三个变量，所以做 2x4 矩阵：两套权重 × 四组口径
  0) 自身口径
  1) 只翻转 ready_only
  2) 只翻转 seat_mode
  3) 只翻转 score_agg
8 个报表实例（10001-10008），确定性 argmax。
"""
import os, sys
sys.path.insert(0, '.')
os.environ.setdefault('MAPPO_STRICT', '1')

import numpy as np
import torch
import config

SEEDS = list(range(10001, 10009))
MODELS = {
    'old(s50)': 'models_paper600_paperFix2G600s50/best',
    'new(s50)': 'models_Bmain50_softminmax_task_only/best',
}

import train_mappo as tm
from agent.state_action import get_state_dims, load_state_norm, set_norm_training

DIMS = get_state_dims()
set_norm_training(False)


def load(MD):
    config.apply_saved_caliber(MD, verbose=False)
    ck = torch.load(os.path.join(MD, 'state_norm.pth'), map_location='cpu',
                    weights_only=False)
    load_state_norm(ck['norm'])
    agents = {}
    for name in ('task', 'machine', 'agv'):
        a = tm.PPOAgent(DIMS[name], tm.CAND_W_DIM[name], 'cpu', name)
        a.actor.load_state_dict(torch.load(os.path.join(MD, f'{name}_actor.pth'),
                                          map_location='cpu', weights_only=True))
        agents[name] = a
    return (agents['task'], agents['machine'], agents['agv'])


def run(agents, seeds):
    out = []
    for sd in seeds:
        ttc = tm.collect_episode(*agents, seed=sd, training=False,
                                 collect=False)[0]
        out.append(float(ttc))
    return np.array(out)


print('实例集: %d~%d (%d 个)' % (SEEDS[0], SEEDS[-1], len(SEEDS)))
print('基准说明：旧 run 的训练口径下这里是 13000 级，新 run 是 20226 级\n')

rows = []
for tag, MD in MODELS.items():
    agents = load(MD)
    base = dict(READY=config.TASK_CANDIDATES_READY_ONLY,
                SEAT=config.SEAT_MODE,
                AGG=config.SCORE_AGG)
    print(f'== {tag}  自身口径: ready_only={base["READY"]} '
          f'seat={base["SEAT"]} agg={base["AGG"]}')

    cfgs = [('0 自身口径', {})]
    cfgs.append(('1 翻 ready_only', {'TASK_CANDIDATES_READY_ONLY': not base['READY']}))
    cfgs.append(('2 翻 seat_mode',
                 {'SEAT_MODE': 'wait' if base['SEAT'] != 'wait' else 'eatp'}))
    cfgs.append(('3 翻 score_agg',
                 {'SCORE_AGG': 'minmax' if base['AGG'] != 'minmax' else 'softminmax'}))

    for name, ov in cfgs:
        # 每次从自身口径重新覆盖，保证只翻转一个变量
        config.TASK_CANDIDATES_READY_ONLY = ov.get('TASK_CANDIDATES_READY_ONLY',
                                                   base['READY'])
        config.SEAT_MODE = ov.get('SEAT_MODE', base['SEAT'])
        config.SCORE_AGG = ov.get('AGG', base['AGG'])
        y = run(agents, SEEDS)
        rows.append((tag, name, y))
        print(f'   {name:16s} TTC={y.mean():7.0f}  '
              f'[{int(y.min())}~{int(y.max())}]  '
              f'sd={y.std(ddof=1):5.0f}')
    print()

# 复原
config.apply_saved_caliber(MODELS['new(s50)'], verbose=False)

print('== 相对自身口径的变化 ==')
for tag, _ in MODELS.items():
    sub = [r for r in rows if r[0] == tag]
    b = sub[0][2].mean()
    for name, y in [(r[1], r[2]) for r in sub[1:]]:
        print(f'  {tag:9s} {name:16s} {y.mean() / b * 100 - 100:+6.1f}%')
