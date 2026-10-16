# -*- coding: utf-8 -*-
"""临时：短程训练 A/B 消融（ACTOR_STD / ALPHA_IDLE 到底哪个才是"训练不进步"的原因）

为什么另写一个：train_mappo.train() 结尾会跑一整轮基线对比（≈130 episodes），
做消融太贵。这里只跑训练主循环 + 少量留出评估，且用的 seed 序列与正式训练完全一致
（seed = episode 下标），所以可以和 logs/train_curve.csv 的同一批 episode 段直接对比。

用法: python _ablate_train.py [explore] [alpha] [episodes]
    # explore 的含义由 tm.ACTION_DIST 决定：
    #   'categorical'（默认）-> 候选 logits 的逆温度 ACTION_LOGIT_SCALE
    #   'gaussian'           -> 权重采样标准差 ACTOR_STD
    python _ablate_train.py 6.0 2 150      # 复现当前配置（应与 train_curve.csv 的 ep1-150 吻合）
    python _ablate_train.py 2.0 2 150      # 只改探索强度（更平坦的候选分布）
    python _ablate_train.py 20.0 2 150     # 探索强度拉满（等价于确定性 argmax，没有探索）
"""
import sys
import os
sys.path.insert(0, '.')
import numpy as np
import torch

import train_mappo as tm
from config import EVAL_SEEDS, MEMORY_SIZE

_DEFAULT_EXPLORE = (tm.ACTION_LOGIT_SCALE if tm.ACTION_DIST == 'categorical'
                    else tm.ACTOR_STD)
EXPLORE = float(sys.argv[1]) if len(sys.argv) > 1 else _DEFAULT_EXPLORE
ALPHA = float(sys.argv[2]) if len(sys.argv) > 2 else tm.ALPHA_IDLE
N_EP = int(sys.argv[3]) if len(sys.argv) > 3 else 150

# PPOAgent.__init__ 里读的就是这两个模块级变量（构造时快照）
tm.ACTOR_STD = EXPLORE
tm.ACTION_LOGIT_SCALE = EXPLORE
tm.ALPHA_IDLE = ALPHA     # compute_reward 里读的也是模块级变量
torch.manual_seed(0)
np.random.seed(0)

dims = tm.get_state_dims()
agents = {k: tm.PPOAgent(dims[k], ad, 'cpu', k)
          for k, ad in [('task', 7), ('machine', 4), ('agv', 4)]}
buffers = {k: tm.RolloutBuffer() for k in agents}

hist = []
updates = 0
for ep in range(N_EP):
    tm.set_norm_training(True)
    ttc, n_dec, tb, mb, ab, info = tm.collect_episode(
        agents['task'], agents['machine'], agents['agv'], seed=ep, training=True)
    buffers['task'].extend(tb)
    buffers['machine'].extend(mb)
    buffers['agv'].extend(ab)
    if len(buffers['task']) >= MEMORY_SIZE:
        for k, ag in agents.items():
            ag.update(buffers[k])
            buffers[k].clear()
        updates += 1
    hist.append(ttc)

h = np.array(hist)
print(f'\n=== EXPLORE={EXPLORE} (ACTION_DIST={tm.ACTION_DIST})  ALPHA_IDLE={ALPHA}  '
      f'episodes={N_EP}  '
      f'PPO更新次数={updates} ===')
for i in range(0, len(h), 50):
    seg = h[i:i + 50]
    print(f'  ep {i + 1:4d}-{i + len(seg):4d}: mean={seg.mean():8.0f} '
          f'median={np.median(seg):8.0f} best={seg.min():7.0f} worst={seg.max():8.0f}')

ev = tm.evaluate_policy(agents['task'], agents['machine'], agents['agv'], EVAL_SEEDS[:4])
print(f'  留出评估(前4实例, 确定性): {np.mean(ev):8.0f}  {[int(x) for x in ev]}')

w = tm.collect_policy_weights(agents['task'], agents['machine'], agents['agv'], EVAL_SEEDS[:4])
for k in ['task', 'machine', 'agv']:
    print(f'  mu[{k:7s}] = {np.round(w[k].mean(axis=0), 2).tolist()}')
