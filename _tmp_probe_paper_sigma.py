# -*- coding: utf-8 -*-
"""诊断：论文原式（σ=1 固定高斯 + 式(18) 硬 min-max）下的探索强度。

论文 Section IV-F 原文：权重从 Normal(μ, σ=1) 采样后按 Alg.1 解码取 argmax。
在 5 维权重空间上，σ=1 意味着单维噪声就有 1.0 的量级 —— 远大于 PDR 权重
经 sigmoid 后的有效范围 (0,1)。本探针量化：
  ① 采样后 argmax 与 μ-argmax 的翻转率（探索是否有效）
  ② 采样权重的有效范围（是否已把 sigmoid 推到饱和区）
  ③ 任务/机器/AGV 三个头分别的翻转率
"""
import sys
sys.path.insert(0, '.')
import numpy as np
import torch
import config
import train_mappo as tm
from agent.state_action import (get_state_dims, set_norm_training, load_state_norm,
                               task_candidate_features, task_candidate_mask,
                               machine_candidate_features, agv_candidate_features)

MODEL = sys.argv[1] if len(sys.argv) > 1 else None
SEEDS = [11000, 11001, 11002]
NSAMP = 8

config.apply_paper_caliber()
dims = get_state_dims()
set_norm_training(True)

agents = {}
for k in ('task', 'machine', 'agv'):
    a = tm.PPOAgent(dims[k], tm.CAND_W_DIM[k], 'cpu', k)
    if MODEL:
        sd = torch.load(f'{MODEL}/{k}_actor.pth', map_location='cpu', weights_only=True)
        a.actor.load_state_dict(sd)
    agents[k] = a


def decode(role, raw, feats, mask):
    m = torch.as_tensor(raw, dtype=torch.float32).unsqueeze(0)
    f = torch.as_tensor(np.asarray(feats, dtype=np.float32)).unsqueeze(0)
    mk = torch.as_tensor(np.asarray(mask, dtype=np.float32)).reshape(1, -1)
    lg = tm.candidate_logits(role, m, f, mk, 1.0)
    return int(torch.argmax(lg[0]).item())


def collect():
    """跑一遍 episode，收集三个头的 (raw_mu, feats, mask)"""
    out = {'task': [], 'machine': [], 'agv': []}
    from env.shop_env import ShopEnv
    import composite_pdr as cp
    pol = cp.generate_composite_pdrs()[0]
    for sd in SEEDS:
        env = ShopEnv(seed=sd)
        env.reset()
        dec = 0
        while not env.done and dec < 2000:
            env.step()
            if env.done:
                break
            if not env._is_decision_point() or not env.task_pool:
                continue
            a = pol.get_action(env)
            if a is None:
                break
            # 在**执行前**抓三个头的候选与 μ
            for role, featfn in (('task', task_candidate_features),
                                 ('machine', machine_candidate_features),
                                 ('agv', agv_candidate_features)):
                pass
            task = env.task_pool[0] if env.task_pool else None
            # task 头
            tf = task_candidate_features(env)
            if tf is not None:
                tm_ = task_candidate_mask(env)
                sel = np.flatnonzero(tm_ > 0)
                if len(sel) > 1:
                    out['task'].append((agents['task'], tf[sel], tm_[sel]))
            # machine / agv 需要一个已选中的任务，这里用规则派的那个
            st = env.task_pool[0]
            mf = machine_candidate_features(env, st)
            if mf is not None:
                ids, f = mf
                if ids is not None and len(ids) > 1:
                    out['machine'].append((agents['machine'], f, np.ones(len(f))))
            af = agv_candidate_features(env, st)
            if af is not None:
                ids, f = af
                if ids is not None and len(ids) > 1:
                    out['agv'].append((agents['agv'], f, np.ones(len(f))))
            env.step(a)
            dec += 1
    return out


data = collect()
print(f'采集到的决策点: task={len(data["task"])} machine={len(data["machine"])} '
      f'agv={len(data["agv"])}')

for role in ('task', 'machine', 'agv'):
    items = data[role]
    if not items:
        continue
    flip, mu_rng, samp_rng, sat = [], [], [], 0
    for agent, feats, mask in items:
        st = torch.zeros(1, dims[role])
        with torch.no_grad():
            mean, std = agent.actor(st)
        mu = mean.numpy()[0]
        base = decode(role, mu, feats, mask)
        flips = 0
        for _ in range(NSAMP):
            with torch.no_grad():
                s = mean + std * torch.randn_like(mean)
            if decode(role, s.numpy()[0], feats, mask) != base:
                flips += 1
        flip.append(flips / NSAMP)
        mu_rng.append(float(np.abs(mu).max()))
        samp_rng.append(float(np.abs(s.numpy()[0]).max()))
        # sigmoid 饱和比例（task 头过 sigmoid）
        if role == 'task':
            sat += int((np.abs(mu) > 3).sum())
    print(f'\n[{role}]  决策点={len(items)}  argmax翻转率(σ=1 采样)='
          f'{np.mean(flip) * 100:.1f}%  '
          f'|μ|均值={np.mean(mu_rng):.2f}  采样后|μ|均值={np.mean(samp_rng):.2f}  '
          f'饱和(|μ|>3)占比={sat / max(len(items), 1):.1%}')
