# -*- coding: utf-8 -*-
"""临时诊断：ACTION_LOGIT_SCALE 是否把候选上的策略推成"饱和→梯度饿死"。

背景（本轮问题）：
  候选池从 1.15 涨到 ~19（'transport_done' + 新增就绪列）后，1500 episode 的正式
  训练在 ep300 达到最优（评估 34,201）之后一路劣化到 ep900 的 59,904，而就绪门控
  的固定规则基线是 11k~17k。怀疑原因之一：logits = final * ACTION_LOGIT_SCALE，
  候选数变大后 final 的**极差**没变，但 softmax 在候选数更多时更容易饱和，于是
  p(a_exec)≈1 ⇒ ∂log π(a_exec)/∂raw ≈ 0 ⇒ 梯度被饿死（策略只被少数样本驱动）。

本脚本用**一次固定 episode** 直接量出这个效应，比跑训练快几个数量级：
  - 每个 scale 下：熵/log n、平均 top-1 概率、p(a_exec)>0.9 的占比、
    逐样本 |∂log π(a_exec)/∂raw| 为 0 的占比与中位数。

用法: python _probe_logit_scale.py
"""
import sys
sys.path.insert(0, '.')
import numpy as np
import torch
from torch.distributions import Categorical

import train_mappo as tm
from agent.state_action import CAND_FEAT_DIM, READY_SCALE, set_norm_training

SCALES = [1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]
N_SAMPLE = 400          # 逐样本梯度只抽前 N_SAMPLE 个决策点（够看趋势）
ROLES = ['task', 'machine', 'agv']

torch.manual_seed(0)
np.random.seed(0)

dims = tm.get_state_dims()
agents = {k: tm.PPOAgent(dims[k], tm.CAND_W_DIM[k], 'cpu', k) for k in ROLES}
set_norm_training(True)
ttc, nd, tb, mb, ab, info = tm.collect_episode(
    agents['task'], agents['machine'], agents['agv'], seed=0, training=True)
print(f'固定 episode(seed=0): TTC={ttc:.0f}  决策={nd}')
print(f'ACTION_LOGIT_SCALE 默认={tm.ACTION_LOGIT_SCALE}  READY_SCALE={READY_SCALE}')

recon = {}
for k, buf in [('task', tb), ('machine', mb), ('agv', ab)]:
    F = CAND_FEAT_DIM[k]
    maxn = max(len(c) for c in buf.cands)
    feats = np.zeros((len(buf), maxn, F), np.float32)
    mask = np.zeros((len(buf), maxn), np.float32)
    for i, c in enumerate(buf.cands):
        n = len(c)
        feats[i, :n] = c
        mask[i, :n] = 1.0
    recon[k] = (torch.FloatTensor(np.array(buf.states)),
                torch.from_numpy(feats), torch.from_numpy(mask),
                torch.LongTensor(buf.act_idx),
                np.array([len(c) for c in buf.cands], dtype=float))

for k in ROLES:
    states, feats_t, mask_t, idx_t, ncand = recon[k]
    ag = agents[k]
    with torch.no_grad():
        mean, _ = ag.actor(states)
    print(f'\n[{k}]  平均候选数={ncand.mean():.2f}  最大={int(ncand.max())}  '
          f'决策数={len(ncand)}')
    if k == 'task':
        ready = (feats_t[:, :, 6] > 0).sum(1).float()
        print(f'        每个决策点的"就绪候选"数: 均值={ready.mean():.2f}  '
              f'为 0 的占比={100 * float((ready == 0).float().mean()):.1f}%')
    print(f'  {"scale":>6s} {"熵/logn":>8s} {"top1均值":>8s} {"p>0.9占比":>9s} '
          f'{"梯度=0占比":>10s} {"梯度中位数":>11s} {"梯度均值":>11s}')
    for scale in SCALES:
        with torch.no_grad():
            logits = tm.candidate_logits(k, mean, feats_t, mask_t, float(scale))
            dist = Categorical(logits=logits)
            lp = dist.log_prob(idx_t)
            ent = dist.entropy()
            top1 = dist.probs.max(1).values
            p_chosen = dist.probs.gather(1, idx_t.unsqueeze(1)).squeeze(1)
            log_n = torch.log(torch.FloatTensor(ncand))
        raw = mean.detach().clone().requires_grad_(True)
        lp2 = Categorical(
            logits=tm.candidate_logits(k, raw, feats_t, mask_t, float(scale))
        ).log_prob(idx_t)
        sel = torch.arange(min(N_SAMPLE, len(idx_t)))
        gn = torch.stack([torch.autograd.grad(lp2[i], raw, retain_graph=True)[0].norm()
                          for i in sel])
        zero_frac = 100 * float((gn <= 1e-9).float().mean())
        print(f'  {scale:6.1f} {float((ent / log_n.clamp(min=1e-9)).mean()):8.3f} '
              f'{float(top1.mean()):8.3f} '
              f'{100 * float((p_chosen > 0.9).float().mean()):8.1f}% '
              f'{zero_frac:9.1f}% {float(gn.median()):11.5f} {float(gn.mean()):11.5f}')
