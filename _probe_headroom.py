# -*- coding: utf-8 -*-
"""临时诊断：环境还剩多少"状态相关决策"的空间？

在固定权重规则空间里随机采样大量规则，计算：
  mean_best  = 按实例平均最优的那条固定规则（最强的静态基线，对应论文的复合PDR）
  oracle     = 每个实例各自最优规则的TTC，再对实例平均（"提前知道是哪个实例"的静态最优）
  gap        = (mean_best - oracle) / mean_best
gap 是"利用实例信息"能拿到的上限；真正状态相关的策略可以超过它，但它是必要条件的量度。
如果 gap 很小，说明环境里静态规则已经接近最优，DRL 的 14% 根本无处可来。
"""
import sys
sys.path.insert(0, '.')
import numpy as np
from env.shop_env import ShopEnv
from agent.state_action import (
    decode_task_action, decode_machine_action, decode_agv_action)

SEEDS = list(range(10001, 10009))


def run(tw, mw, aw, seed):
    env = ShopEnv(seed=seed)
    env.reset()
    n = 0
    while not env.done and n < 20000:
        env.step()
        if env.done:
            break
        if not env._is_decision_point() or not env.task_pool:
            continue
        ti = decode_task_action(tw, env)
        if ti >= len(env.task_pool):
            ti = 0
        task = env.task_pool[ti]
        mid = None
        if task['type'] == 'to_machine':
            mid = decode_machine_action(mw, env, task)
            if mid is None:
                c = [m.machine_id for m in env.machines if m.machine_type == task['machine_type']]
                mid = c[0] if c else None
        aid = decode_agv_action(aw, env, task)
        env.step((ti, mid, aid))
        n += 1
    return env.total_tardiness_cost


rng = np.random.RandomState(0)
rules = []
# 内置的单规则 + 等权
B = 6.0
S, L = -B, B
for i in range(5):
    tw = np.full(7, S); tw[i] = L; tw[5] = S; tw[6] = S   # 7 = 5 PDR + w_TS + w_READY
    for j in range(3):
        mw = np.full(4, S); mw[j] = L; mw[3] = S
        for k in range(3):
            aw = np.full(4, S); aw[k] = L; aw[3] = S
            rules.append((tw, mw, aw))
rules.append((np.zeros(7), np.zeros(4), np.zeros(4)))
# 随机规则
for _ in range(80):
    rules.append((rng.uniform(-3, 3, 7), rng.uniform(-3, 3, 4), rng.uniform(-3, 3, 4)))

print(f'评估 {len(rules)} 条固定规则 × {len(SEEDS)} 个实例...')
M = np.zeros((len(rules), len(SEEDS)))
for i, (tw, mw, aw) in enumerate(rules):
    for j, sd in enumerate(SEEDS):
        M[i, j] = run(tw, mw, aw, sd)
    if (i + 1) % 25 == 0:
        print(f'  已跑 {i+1}/{len(rules)}')

mean_per_rule = M.mean(axis=1)
bi = int(np.argmin(mean_per_rule))
mean_best = mean_per_rule[bi]
oracle = M.min(axis=0).mean()
worst = mean_per_rule.max()

print(f'\n=== 固定规则空间（{len(rules)}条）===')
print(f'  最优固定规则(按实例平均)          : {mean_best:9.0f}   规则#{bi}')
print(f'  最差固定规则                     : {worst:9.0f}')
print(f'  逐实例oracle(每个实例各自最优规则) : {oracle:9.0f}')
print(f'  gap = (mean_best - oracle)/mean_best = {(mean_best-oracle)/mean_best*100:5.2f}%')
print(f'  规则间离散度 (最好->最差)          : {(worst-mean_best)/worst*100:5.2f}%')

# 每个实例下"最优规则"是否相同
best_per_seed = M.argmin(axis=0)
print(f'\n  各实例的最优规则编号: {best_per_seed.tolist()}')
print(f'  不同实例选中不同最优规则 -> 说明确实存在"随实例变化"的空间')

# 前5名规则
order = np.argsort(mean_per_rule)[:5]
print('\n  前5名固定规则:')
for r in order:
    tw, mw, aw = rules[r]
    print(f'    规则#{r:3d}: mean={mean_per_rule[r]:8.0f}  '
          f'task_raw={np.round(tw,2).tolist()}  mach_raw={np.round(mw,2).tolist()}  agv_raw={np.round(aw,2).tolist()}')
import json
import os
MAPPO_NOW = None
_be = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'logs', 'baseline_eval.json')
if os.path.exists(_be):
    with open(_be, encoding='utf-8') as f:
        _d = json.load(f)
    if 'MAPPO' in _d:
        MAPPO_NOW = float(np.mean(_d['MAPPO']))
if MAPPO_NOW is not None:
    print(f'\n  MAPPO 当前留出评估(读 logs/baseline_eval.json): {MAPPO_NOW:.0f}')
    print(f'  参考: 策略若能追上最优固定规则 -> '
          f'{(mean_best-MAPPO_NOW)/MAPPO_NOW*100:+.1f}%')
    print(f'  参考: 论文要求对复合PDR SP>=14.58% -> 需 TTC <= {mean_best/1.1458:.0f}')
