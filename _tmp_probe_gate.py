# -*- coding: utf-8 -*-
"""在真实 episode 内统计：候选数、选中未就绪任务的比例、以及该选择的等待代价。

回答两个问题：
  1) ready_only 打开/关闭时，决策点的候选数差多少；
  2) 新模型的 20k 是否来自"选了要等的任务"（gate 有没有真的挡住代价）。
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
from agent.state_action import (get_state_dims, load_state_norm, set_norm_training,
                                ready_only_candidates, task_ready_flags)

DIMS = get_state_dims()
set_norm_training(False)

CAP = []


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


_orig_act = tm.PPOAgent.act


def patched(self, state, feats, deterministic=False, mask=None):
    out = _orig_act(self, state, feats, deterministic, mask)
    if self.name == 'task':
        m = np.ones(len(feats)) if mask is None else np.asarray(mask, float).ravel()
        n_pool = len(feats)
        idx = int(out[1])
        # 候选有效数 / 池大小 / 选中的是否在掩码内
        CAP.append((n_pool, float(m.sum()), 1.0 if idx < len(m) and m[idx] > 0 else 0.0))
    return out


tm.PPOAgent.act = patched


def run(agents):
    ttcs, stats = [], []
    for sd in SEEDS:
        CAP.clear()
        ttc = tm.collect_episode(*agents, seed=sd, training=False, collect=False)[0]
        ttcs.append(float(ttc))
        a = np.array(CAP)
        stats.append((a[:, 0].mean(), a[:, 1].mean(),
                      np.mean(a[:, 1] <= 1) * 100, a[:, 2].mean() * 100,
                      100 * np.mean(a[:, 0] - a[:, 1])))
    return np.array(ttcs), np.array(stats)


print('实例 %d~%d\n' % (SEEDS[0], SEEDS[-1]))
print(f'{"模型":10s} {"口径":26s} {"TTC":>7s} {"池":>5s} {"有效候选":>7s} '
      f'{"单候选%":>7s} {"命中掩码%":>8s} {"被掩掉%":>8s}')

for tag, MD in MODELS.items():
    for ro in (True, False):
        agents = load(MD)
        config.TASK_CANDIDATES_READY_ONLY = ro
        y, st = run(agents)
        lab = f'ready_only={int(ro)} seat={config.SEAT_MODE}'
        print(f'{tag:10s} {lab:26s} {y.mean():7.0f} {st[:,0].mean():5.1f} '
              f'{st[:,1].mean():7.2f} {st[:,2].mean():7.1f} {st[:,3].mean():8.1f} '
              f'{st[:,4].mean():8.1f}')
    print()

tm.PPOAgent.act = _orig_act
