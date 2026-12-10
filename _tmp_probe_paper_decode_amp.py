# -*- coding: utf-8 -*-
"""诊断：σ=1 采样在**论文解码链路**下造成的权重/分数扰动幅度。

论文解码链路（Alg.1 line 3/9/16 + 式17/18/20）：
  task    : Y = Norm(Sigmoid(aTS)·PDRTS) ; PVTS = Y + wTS·PVSEAT   (wTS=5)
  machine : PVMS = Norm(aMS·PDRMS)        ; + wMS·PVSCTM          (wMS=1)
  agv     : PVAS = Norm(aAS·PDRAS)        ; + wAS·PVSCTA          (wAS=5)
本探针在真实决策点上测量：
  ① 采样权重经 sigmoid 后的**有效权重差**（task 头）
  ② 采样导致的**最终分数**波动（相对 wTS·SEAT 项的占比）
  ③ 三个头分别的 argmax 翻转率（与上次的探针互为印证）
"""
import sys
sys.path.insert(0, '.')
import numpy as np
import torch
import config
import train_mappo as tm
from agent.state_action import (get_state_dims, set_norm_training,
                               task_candidate_features, task_candidate_mask,
                               machine_candidate_features, agv_candidate_features)
from env.shop_env import ShopEnv
import composite_pdr as cp

SEEDS = [11000, 11001, 11002]
NSAMP = 16

config.apply_paper_caliber()
dims = get_state_dims()
set_norm_training(True)
agents = {k: tm.PPOAgent(dims[k], tm.CAND_W_DIM[k], 'cpu', k)
          for k in ('task', 'machine', 'agv')}


def logits_of(role, raw, feats, mask):
    m = torch.as_tensor(raw, dtype=torch.float32).unsqueeze(0)
    f = torch.as_tensor(np.asarray(feats, dtype=np.float32)).unsqueeze(0)
    mk = torch.as_tensor(np.asarray(mask, dtype=np.float32)).reshape(1, -1)
    lg = tm.candidate_logits(role, m, f, mk, 1.0)
    return lg[0].numpy()


stats = {r: {'flip': [], 'dS': [], 'adj_ratio': []} for r in ('task', 'machine', 'agv')}

for sd in SEEDS:
    env = ShopEnv(seed=sd)
    env.reset()
    pol = cp.generate_composite_pdrs()[0]
    dec = 0
    while not env.done and dec < 2000:
        env.step()
        if env.done:
            break
        if not env._is_decision_point() or not env.task_pool:
            continue
        t0 = env.task_pool[0]
        for role, fn in (('task', None), ('machine', machine_candidate_features),
                         ('agv', agv_candidate_features)):
            if role == 'task':
                f = task_candidate_features(env)
                mk = task_candidate_mask(env)
                if f is None:
                    continue
                sel = np.flatnonzero(mk > 0)
                if len(sel) < 2:
                    continue
                f, mk = f[sel], mk[sel]
            else:
                r = fn(env, t0)
                if r is None:
                    continue
                ids, f = r
                if ids is None or len(ids) < 2:
                    continue
                mk = np.ones(len(f))
            agent = agents[role]
            st = torch.zeros(1, dims[role])
            with torch.no_grad():
                mean, std = agent.actor(st)
            mu = mean.numpy()[0]
            base = logits_of(role, mu, f, mk)
            b = int(np.argmax(base))
            flips, dmax = 0, 0.0
            for _ in range(NSAMP):
                with torch.no_grad():
                    s = (mean + std * torch.randn_like(mean)).numpy()[0]
                lg = logits_of(role, s, f, mk)
                if int(np.argmax(lg)) != b:
                    flips += 1
                dmax = max(dmax, float(np.abs(lg - base).max()))
            stats[role]['flip'].append(flips / NSAMP)
            stats[role]['dS'].append(dmax)
            # 调整项占比：adj 列乘固定权重后的幅度
            k = tm.CAND_PDR_K[role]
            adjw = {'task': 5.0, 'machine': 1.0, 'agv': 5.0}[role]
            adjv = np.asarray(f)[:, k] * adjw
            stats[role]['adj_ratio'].append(
                float(adjv.max() - adjv.min()) if len(adjv) else 0.0)
        a = pol.get_action(env)
        if a is None:
            break
        env.step(a)
        dec += 1

print(f'{"头":8s}{"决策点":>7s}{"翻转率":>9s}{"分数波动max":>13s}{"调整项幅度":>12s}')
for role in ('task', 'machine', 'agv'):
    s = stats[role]
    if not s['flip']:
        continue
    print(f'{role:8s}{len(s["flip"]):7d}{np.mean(s["flip"]) * 100:8.1f}%'
          f'{np.mean(s["dS"]):13.3f}{np.mean(s["adj_ratio"]):12.3f}')
