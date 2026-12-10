# -*- coding: utf-8 -*-
"""诊断：决策点上的候选是否"退化"——权重是否根本没机会影响选择。

对每个决策点记录 (候选特征, 掩码)，然后离线检查三件事：
  1. 有效候选数 n_valid 的分布（=1 表示没得选，梯度必然为 0）
  2. 在等权 w=0.5 下，argmax 是否等于"只看 SEAT/adj 项"的 argmax
     （是 ⇒ 调整项主导，PDR 权重是摆设）
  3. 把 PDR 权重随机撒在 [0,1]^K 上 500 次，argmax 的不变比例
     （接近 1 ⇒ 决策对权重结构性不敏感，任何 PG 算法都学不动）
"""
import os, sys
sys.path.insert(0, '.')
os.environ.setdefault('MAPPO_STRICT', '1')

import numpy as np
import torch
import config

MD = sys.argv[1] if len(sys.argv) > 1 else 'models_paper600_paperFix2G600s50/best'
config.apply_saved_caliber(MD, verbose=False)
import train_mappo as tm
from agent.state_action import get_state_dims, load_state_norm, set_norm_training

DIMS = get_state_dims()
ck = torch.load(os.path.join(MD, 'state_norm.pth'), map_location='cpu', weights_only=False)
load_state_norm(ck['norm'])
agents = {}
for name, ad in [('task', tm.CAND_W_DIM['task']), ('machine', tm.CAND_W_DIM['machine']),
                 ('agv', tm.CAND_W_DIM['agv'])]:
    a = tm.PPOAgent(DIMS[name], ad, 'cpu', name)
    a.actor.load_state_dict(torch.load(os.path.join(MD, f'{name}_actor.pth'),
                                       map_location='cpu', weights_only=True))
    agents[name] = a

CAP = {'task': [], 'machine': [], 'agv': []}
_orig = tm.PPOAgent.act
ADJ_FIXED = {'task': 5.0, 'machine': 1.0, 'agv': 5.0}


def patched(self, state, feats, deterministic=False, mask=None):
    f = np.asarray(feats, dtype=np.float64)
    m = np.ones(len(f)) if mask is None else np.asarray(mask, dtype=np.float64).ravel()
    CAP[self.name].append((f, m))
    return _orig(self, state, feats, deterministic, mask)


tm.PPOAgent.act = patched
set_norm_training(False)
for sd in (11000, 11001):
    tm.collect_episode(agents['task'], agents['machine'], agents['agv'],
                       seed=sd, training=False, collect=False)

rng = np.random.default_rng(0)
print(f'\n== {MD}')
for role in ('task', 'machine', 'agv'):
    K = tm.CAND_PDR_K[role]
    rows = CAP[role]
    nval = np.array([m.sum() for _, m in rows])
    one = float((nval == 1).mean() * 100)
    le2 = float((nval <= 2).mean() * 100)
    # 只统计有 >=2 个有效候选的决策点
    multi = [(f, m) for f, m in rows if m.sum() >= 2]
    seat_hit = []
    stable = []
    uniq = []
    for f, m in multi:
        idx = np.where(m > 0)[0]
        fm = f[idx]
        adj = fm[:, K:] * ADJ_FIXED[role]
        x_eq = 0.5 * fm[:, :K].sum(1)                   # 等权 0.5（sigmoid(0)）
        adj_sum = adj.sum(1)
        tot = x_eq + adj_sum
        if len(idx) > 1:
            seat_hit.append(int(np.argmax(adj_sum) == np.argmax(tot)))
        w = rng.random((500, K))
        sc = w @ fm[:, :K].T + adj_sum[None, :]
        am = sc.argmax(1)
        stable.append(float((am == int(np.argmax(tot))).mean()))
        uniq.append(len(np.unique(am)) / len(idx))
    seat_hit = np.array(seat_hit) if seat_hit else np.array([np.nan])
    stable = np.array(stable) if stable else np.array([np.nan])
    uniq = np.array(uniq) if uniq else np.array([np.nan])
    print(f'\n  [{role}] 决策点 {len(rows)}')
    print(f'    n_valid: 均值 {nval.mean():.2f}  中位 {np.median(nval):.0f}  '
          f'=1 占 {one:.1f}%  ≤2 占 {le2:.1f}%  最大 {int(nval.max())}')
    print(f'    可比较点 {len(multi)}；其中 adj 项单独决定 argmax 的比例 {100*np.nanmean(seat_hit):.1f}%')
    print(f'    随机权重(500 组)下 argmax 与等权一致的比例 均值 {100*np.nanmean(stable):.1f}%'
          f'（中位 {100*np.nanmedian(stable):.1f}%）')
    print(f'    随机权重下 argmax 覆盖到不同候选的比例 均值 {100*np.nanmean(uniq):.1f}%')
