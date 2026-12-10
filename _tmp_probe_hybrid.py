# -*- coding: utf-8 -*-
"""头杂交：定位新旧差 51% 是 task / machine / agv 哪个头造成的。

同时验证一个推论：new 的 machine/agv PDR 权重塌到 ~0，
等价于"纯 SCTM / 纯 SCTA"两条规则，是否本身就慢。
"""
import os, sys
sys.path.insert(0, '.')
os.environ.setdefault('MAPPO_STRICT', '1')

import numpy as np
import torch
import config
import train_mappo as tm
from agent.state_action import get_state_dims, load_state_norm, set_norm_training

SEEDS = list(range(10001, 10009))
OLD = 'models_paper600_paperFix2G600s50/best'
NEW = 'models_Bmain50_softminmax_task_only/best'
D = get_state_dims()
set_norm_training(False)


def load_agents(MD):
    out = {}
    for n in ('task', 'machine', 'agv'):
        a = tm.PPOAgent(D[n], tm.CAND_W_DIM[n], 'cpu', n)
        a.actor.load_state_dict(torch.load(os.path.join(MD, f'{n}_actor.pth'),
                                          map_location='cpu', weights_only=True))
        out[n] = a
    return out


A_OLD, A_NEW = load_agents(OLD), load_agents(NEW)


def run(mix, norm_from, label):
    config.apply_saved_caliber(norm_from, verbose=False)
    ck = torch.load(os.path.join(norm_from, 'state_norm.pth'), map_location='cpu',
                    weights_only=False)
    load_state_norm(ck['norm'])
    ag = [mix['task'], mix['machine'], mix['agv']]
    y = []
    for sd in SEEDS:
        y.append(float(tm.collect_episode(*ag, seed=sd, training=False,
                                          collect=False)[0]))
    y = np.array(y)
    print(f'  {label:34s} TTC={y.mean():7.0f}  '
          f'[{int(y.min())}~{int(y.max())}]  sd={y.std(ddof=1):5.0f}')
    return y


print('任务候选口径统一为 ready_only=1（98.4% 单候选，task 头几乎无自由度）')
print('归一化统计量随主模型：old 组用 old，new 组用 new\n')

print('== 全 old / 全 new ==')
b = run({'task': A_OLD['task'], 'machine': A_OLD['machine'], 'agv': A_OLD['agv']},
        OLD, 'task=old mach=old agv=old')
n = run({'task': A_NEW['task'], 'machine': A_NEW['machine'], 'agv': A_NEW['agv']},
        NEW, 'task=new mach=new agv=new')

print('\n== 头杂交（归一化统一用 new 的统计量）==')
c = run({'task': A_NEW['task'], 'machine': A_OLD['machine'], 'agv': A_OLD['agv']},
        NEW, 'task=new mach=old agv=old')
d = run({'task': A_OLD['task'], 'machine': A_NEW['machine'], 'agv': A_NEW['agv']},
        NEW, 'task=old mach=new agv=new')
e = run({'task': A_NEW['task'], 'machine': A_NEW['machine'], 'agv': A_OLD['agv']},
        NEW, 'task=new mach=new agv=old')
f = run({'task': A_NEW['task'], 'machine': A_OLD['machine'], 'agv': A_NEW['agv']},
        NEW, 'task=new mach=old agv=new')

print('\n== 归因（相对全 new 20226）==')
for lab, y in [('换成 old 的 machine+agv', c), ('换成 old 的 machine 单头', f),
               ('换成 old 的 agv 单头', e)]:
    print(f'  {lab:26s} {y.mean():7.0f}  {y.mean() / n.mean() * 100 - 100:+6.1f}%')
print(f'  {"换成 old 的 task 单头":26s} {d.mean():7.0f}  '
      f'{d.mean() / n.mean() * 100 - 100:+6.1f}%')

print('\n== 归一化交叉（分离 norm 与权重）==')
g = run({'task': A_OLD['task'], 'machine': A_OLD['machine'], 'agv': A_OLD['agv']},
        NEW, 'task=old mach=old agv=old [new norm]')
h = run({'task': A_NEW['task'], 'machine': A_NEW['machine'], 'agv': A_NEW['agv']},
        OLD, 'task=new mach=new agv=new [old norm]')
