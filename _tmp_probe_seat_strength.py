# -*- coding: utf-8 -*-
"""验证：论文全池口径下，SEAT(w_TS=5) 能否把 TTC 拉回就绪集的水平。

若能，说明论文的机制是自洽的（SEAT 让智能体避开未就绪任务），
我们的实现只要让 SEAT 真正起作用即可；若不能，说明全池口径在我们的
环境里不可行（与论文不符），应回退到就绪集 + 另找 SEAT 的表达。
"""
import sys
sys.path.insert(0, '.')
import numpy as np
import torch
import config
import train_mappo as tm
from agent.state_action import get_state_dims, set_norm_training

SEEDS = [11000, 11001, 11002, 11003]

config.apply_paper_caliber()
dims = get_state_dims()
set_norm_training(True)

for wts in (5.0, 20.0, 100.0):
    config.W_ADJ_VALUES = dict(config.W_ADJ_VALUES)
    config.W_ADJ_VALUES['task'] = wts
    ag = {k: tm.PPOAgent(dims[k], tm.CAND_W_DIM[k], 'cpu', k)
          for k in ('task', 'machine', 'agv')}
    # 让 task 头的 PDR 权重近似等权（随机初始化即可），只变 w_TS
    ev = tm.evaluate_policy(ag['task'], ag['machine'], ag['agv'], SEEDS)
    print(f'w_TS={wts:6.1f}  随机策略 TTC: ' +
          ' '.join(f'{int(x):7d}' for x in ev) +
          f'   均值 {np.mean(ev):9.0f}')
config.W_ADJ_VALUES['task'] = 5.0

# 对照：就绪集口径
config.apply_paper_caliber(ready_only=True)
ag = {k: tm.PPOAgent(dims[k], tm.CAND_W_DIM[k], 'cpu', k)
      for k in ('task', 'machine', 'agv')}
ev = tm.evaluate_policy(ag['task'], ag['machine'], ag['agv'], SEEDS)
print(f'就绪集口径(w_TS=5) 随机策略 TTC: ' +
      ' '.join(f'{int(x):7d}' for x in ev) + f'   均值 {np.mean(ev):9.0f}')
