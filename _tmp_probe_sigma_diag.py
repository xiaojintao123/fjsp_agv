# -*- coding: utf-8 -*-
"""诊断：σ=1 固定时，训练 TTC 下降到底是"策略变好"还是"采样噪声惩罚变小"。

对每个检查点做三件事（同一批实例、同一口径）：
  1. 确定性评估 TTC（eval 用的那条路径：取 μ，硬 minmax）
  2. 随机采样评估 TTC（训练时那条路径：w~N(μ,1)）
  3. 统计每个决策点头部输出 |μ| 的均值，以及 σ=1 采样后 argmax 与原 argmax 的翻转率

若 |μ| 上升、翻转率下降、随机 TTC 从远高于确定性 TTC 收敛到确定性水平，
则训练 TTC 的"改善"主要是噪声惩罚消失，而不是策略变好。
"""
import os, sys
sys.path.insert(0, '.')
os.environ.setdefault('MAPPO_STRICT', '1')

import numpy as np
import torch
import config

MDS = sys.argv[1:] or [
    'models_paper600_paperFix2G600s50/ep100',
    'models_paper600_paperFix2G600s50/ep200',
]
SEEDS = [41, 42, 43]
STOCH_REP = 2

config.apply_saved_caliber(MDS[0], verbose=False)
import train_mappo as tm
from agent.state_action import get_state_dims, load_state_norm, set_norm_training

DIMS = get_state_dims()
NAMES = [('task', tm.CAND_W_DIM['task']), ('machine', tm.CAND_W_DIM['machine']),
         ('agv', tm.CAND_W_DIM['agv'])]

stats = {'flip': {}, 'mu': {}, 'w': {}}
_orig_act = tm.PPOAgent.act


def patched(self, state, feats, deterministic=False, mask=None):
    out = _orig_act(self, state, feats, deterministic, mask)
    with torch.no_grad():
        st = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        mean, std = self.actor(st)
        f, m = self._feats_tensor(feats, mask)
        w_s = torch.normal(mean, std)
        lg_det = tm.candidate_logits(self.name, mean, f, m, self.logit_scale)
        lg_s = tm.candidate_logits(self.name, w_s, f, m, self.logit_scale)
        i_det = int(torch.argmax(lg_det, dim=-1).item())
        i_s = int(torch.argmax(lg_s, dim=-1).item())
        d = stats['flip'].setdefault(self.name, [0, 0])
        d[0] += int(i_det != i_s)
        d[1] += 1
        stats['mu'].setdefault(self.name, []).append(float(mean.abs().mean().item()))
        stats['w'].setdefault(self.name, []).append(mean.squeeze(0).numpy())
    return out


tm.PPOAgent.act = patched


def build(md):
    ck = torch.load(os.path.join(md, 'state_norm.pth'), map_location='cpu',
                    weights_only=False)
    load_state_norm(ck['norm'])
    agents = {}
    for name, ad in NAMES:
        a = tm.PPOAgent(DIMS[name], ad, 'cpu', name)
        a.actor.load_state_dict(torch.load(os.path.join(md, f'{name}_actor.pth'),
                                           map_location='cpu', weights_only=True))
        agents[name] = a
    return agents


for md in MDS:
    stats['flip'].clear(); stats['mu'].clear(); stats['w'].clear()
    agents = build(md)
    set_norm_training(False)
    det = []
    for sd in SEEDS:
        ttc, nd, *_ = tm.collect_episode(agents['task'], agents['machine'], agents['agv'],
                                         seed=sd, training=False, collect=False)
        det.append(ttc)
    st = []
    for r in range(STOCH_REP):
        for sd in SEEDS:
            ttc, nd, *_ = tm.collect_episode(agents['task'], agents['machine'], agents['agv'],
                                             seed=sd, training=True, collect=False)
            st.append(ttc)
    print(f'\n== {md}')
    print(f'   确定性 TTC  {[int(v) for v in det]}  均值={np.mean(det):8.0f}')
    print(f'   随机 σ=1  均值={np.mean(st):8.0f}   倍数={np.mean(st)/np.mean(det):5.2f}x'
          f'   {[int(v) for v in st]}')
    for name in ('task', 'machine', 'agv'):
        f, n = stats['flip'].get(name, [0, 0])
        mu = np.array(stats['mu'].get(name, [np.nan]))
        ws = np.array(stats['w'].get(name, [np.zeros(1)]))
        print(f'   {name:8s} |mu|={mu.mean():6.3f} (p90={np.percentile(mu, 90):5.3f})'
              f'   argmax翻转率={100.0 * f / max(n, 1):5.1f}%  决策点={n}'
              f'   权重均值={np.round(ws.mean(0), 2)}')
