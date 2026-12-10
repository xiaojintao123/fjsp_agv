# -*- coding: utf-8 -*-
"""论文口径（ready_only=1）下，任务头的决策空间有多大：
每个决策点有几个"可立即取料"的任务？若几乎恒为 1，task 头数学上无可学。
"""
import sys
sys.path.insert(0, '.')
import numpy as np
import config

config.apply_paper_caliber(score_agg='minmax', sigmoid_scope='task_only',
                           ready_only=True, require_ready=True,
                           release_moment='assign', seat_mode='eatp')
import composite_pdr as cp
from env.shop_env import ShopEnv

SEEDS = list(range(10001, 10009))
pol = cp.generate_composite_pdrs()[0]   # 任一条规则，只为推进时间

n_ready, n_pool, ttc = [], [], []
for sd in SEEDS:
    env = ShopEnv(seed=sd)
    env.reset()
    dec = 0
    while not env.done and dec < 20000:
        env.step()
        if env.done:
            break
        if not env._is_decision_point() or not env.task_pool:
            continue
        r = sum(1 for t in env.task_pool if env._task_ready(t['job'], t))
        n_ready.append(r)
        n_pool.append(len(env.task_pool))
        a = pol.get_action(env)
        if a is None:
            break
        env.step(a)
        dec += 1
    ttc.append(env.finalize())

r = np.array(n_ready)
p = np.array(n_pool)
print(f'实例 {SEEDS[0]}~{SEEDS[-1]}，决策点 {len(r)} 个')
print(f'  池大小均值 {p.mean():.1f}')
print(f'  可立即取料任务数：均值 {r.mean():.2f}  中位 {np.median(r):.0f}  '
      f'最大 {r.max()}')
print('  分布：')
for k, lab in [(0, '0 个（空闲等料）'), (1, '1 个（无选择）')]:
    print(f'    {lab:16s} {np.mean(r == k) * 100:5.1f}%')
print(f'    ≥2 个（有选择）   {np.mean(r >= 2) * 100:5.1f}%')
print(f'    ≥3 个             {np.mean(r >= 3) * 100:5.1f}%')
print(f'  TTC 均值 {np.mean(ttc):.0f}')
