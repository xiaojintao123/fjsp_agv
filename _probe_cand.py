# -*- coding: utf-8 -*-
"""临时诊断：为什么三者的梯度信号是 task > machine ≈ agv？

上一轮结论：
  cos 随 N 上升 : task 0.037->0.245（有弱信号）；machine/agv 一直 ≈0（纯噪声）
  动作翻转率   : task 0.5% / machine 8.8% / agv 0.0%
  反事实 TTC   : 改一个 task_idx -> TTC 跨度 30k~53k（决策极其重要）
矛盾点：machine 翻转率最高、cos 却最低。本脚本检验一个解释：
  梯度大小 ∝ P(动作翻转) × |ΔA|。
  - task   ：翻转少，但不同任务 -> ΔTTC 巨大  -> ΔA 大  -> 有信号
  - machine：翻转多，但同类型机器互相冗余   -> ΔA≈0   -> 无信号
  - agv    ：候选只有 1 辆空闲 AGV（决策被强行指定）-> 完全不翻转 -> 恰好 0

测量：
  1) 各决策点的候选数分布（任务池大小 / 同型机器台数 / 空闲AGV数）
  2) 固定其余两个角色、只变一个角色的反事实 TTC 跨度
"""
import sys
import copy
sys.path.insert(0, '.')
import numpy as np
from env.shop_env import ShopEnv
from agent.state_action import (
    set_norm_training, get_global_state,
    decode_task_action, decode_machine_action, decode_agv_action)

BIG = 6.0
TW = np.array([-BIG, -BIG, -BIG, BIG, -BIG, -BIG, -BIG])   # 纯 EDD
MW = np.array([-BIG, -BIG, BIG, -BIG])               # 纯 SCTM
AW = np.array([-BIG, BIG, -BIG, -BIG])               # 纯 SCTA   (raw[1] = SCTA)


def _pick(env, ti):
    task = env.task_pool[ti]
    mid = None
    if task['type'] == 'to_machine':
        mid = decode_machine_action(MW, env, task)
        if mid is None:
            c = [m.machine_id for m in env.machines if m.machine_type == task['machine_type']]
            mid = c[0] if c else None
    return task, mid, decode_agv_action(AW, env, task)


def _finish(env):
    set_norm_training(False)
    n = 0
    stall = 0
    while not env.done and n < 20000:
        t_before = env.current_time
        env.step()
        if env.done:
            break
        if not env._is_decision_point() or not env.task_pool:
            if t_before == env.current_time:
                stall += 1
                if stall > 200:
                    break
            continue
        stall = 0
        ti = decode_task_action(TW, env)
        if ti >= len(env.task_pool):
            ti = 0
        _, mid, aid = _pick(env, ti)
        env.step((ti, mid, aid))
        n += 1
    return env.total_tardiness_cost


# ---------------- 1. 候选数分布 ----------------
print('=== 1. 决策点的候选数分布（seed=10001）===')
env = ShopEnv(seed=10001)
env.reset()
n_task, n_mach, n_agv = [], [], []
dec = 0
while not env.done and dec < 20000:
    env.step()
    if env.done:
        break
    if not env._is_decision_point() or not env.task_pool:
        continue
    n_task.append(len(env.task_pool))
    idle = [a for a in env.agvs if a.is_idle]
    n_agv.append(len(idle) if idle else len(env.agvs))
    task = env.task_pool[decode_task_action(TW, env)]
    if task['type'] == 'to_machine':
        n_mach.append(sum(1 for m in env.machines if m.machine_type == task['machine_type']))
    ti = decode_task_action(TW, env)
    if ti >= len(env.task_pool):
        ti = 0
    _, mid, aid = _pick(env, ti)
    env.step((ti, mid, aid))
    dec += 1

for name, arr in [('候选任务数', n_task), ('同型机器台数', n_mach), ('空闲AGV数', n_agv)]:
    a = np.array(arr)
    if len(a) == 0:
        print(f'  {name:12s}: (无)')
        continue
    vals, cnts = np.unique(a, return_counts=True)
    dist = ', '.join(f'{int(v)}:{c/len(a)*100:.1f}%' for v, c in zip(vals, cnts))
    print(f'  {name:12s}: 均值={a.mean():.2f} 分布[{dist}]')
print('  -> 空闲AGV数若恒为1，decode_agv_action 只有一个候选，AGV选谁是被强行指定的，'
      '奖励与该智能体动作无关，梯度恒为 0。')

# ---------------- 2. 单角色反事实 TTC 跨度 ----------------
print('\n=== 2. 只改一个角色的反事实 TTC 跨度（seed=10001，前3个决策点）===')
env = ShopEnv(seed=10001)
env.reset()
pts = 0
while not env.done and pts < 3:
    env.step()
    if env.done:
        break
    if not env._is_decision_point() or not env.task_pool:
        continue
    pts += 1
    base_ti = decode_task_action(TW, env)
    if base_ti >= len(env.task_pool):
        base_ti = 0
    base_task, base_mid, base_aid = _pick(env, base_ti)

    # (a) 只变 task_idx
    tvals = []
    for ti in range(min(8, len(env.task_pool))):
        e2 = copy.deepcopy(env)
        _, mid, aid = _pick(e2, ti)
        e2.step((ti, mid, aid))
        tvals.append(_finish(e2))

    # (b) 只变 machine
    mvals = []
    if base_task['type'] == 'to_machine':
        cand = [m.machine_id for m in env.machines
                if m.machine_type == base_task['machine_type']]
        for mid in cand:
            e2 = copy.deepcopy(env)
            aid = decode_agv_action(AW, e2, e2.task_pool[base_ti])
            e2.step((base_ti, mid, aid))
            mvals.append(_finish(e2))

    # (c) 只变 agv（在全部 AGV 上强制指定，看"本可以选别的车"的影响）
    avals = []
    for aid in range(len(env.agvs)):
        e2 = copy.deepcopy(env)
        _, mid, _ = _pick(e2, base_ti)
        e2.step((base_ti, mid, aid))
        avals.append(_finish(e2))

    def stat(v):
        if not v:
            return 'n/a'
        a = np.array(v, dtype=float)
        return f'{a.min():.0f}~{a.max():.0f} 跨度={a.max()-a.min():7.0f}'

    print(f'  决策点#{pts} (t={env.current_time:.1f}, 池={len(env.task_pool)}):')
    print(f'      只变 task_idx  : {stat(tvals)}')
    print(f'      只变 machine   : {stat(mvals)}')
    print(f'      只变 agv(强制) : {stat(avals)}')

    _, mid, aid = _pick(env, base_ti)
    env.step((base_ti, mid, aid))
