# -*- coding: utf-8 -*-
"""临时诊断：任务释放协议 × 就绪约束 × 任务动作空间可表达性。

已确立的事实：
  1) 'process_finish' 下任务候选池均值 1.15、98.5% 决策点只有 1 个候选
     -> 任务智能体动作被强行指定，梯度恒为 0。
  2) 'transport_done' 能把池子放大到 12~44，但它把"空闲 AGV"变成"占着等待的
     AGV"（AGV.is_idle 只看 current_task），83.8% 的决策点池里一个可立即取料的
     任务都没有，AGV 被绑在车上等，救援能力被抽干 -> 基线崩 15 倍。
  3) 加 cfg.REQUIRE_READY_TASK（决策点要求池里有就绪任务）后，AGV 不再被迫占用，
     'transport_done' 的池子仍有 ~17 个候选、而 TTC/horizon 与 'process_finish'
     基本持平（同一量级、horizon 一致）-> 候选池放大 15 倍且环境不劣化。

本节要回答的新问题（决定 MAPPO 能不能学）：
  4) 共享动作空间 raw_task（5 个 PDR 权重 + 1 个 SEAT 调整项）能否表达"优先取
     就绪任务"？若不能（SEAT 用 remaining_processing_time，方向上偏向'快完工'的
     未就绪任务），则任务智能体在 'transport_done' 下无论怎么学都够不到就绪感知
     基线的水平，必须给候选特征补一列"取料就绪延迟"。

用法: python _probe_seat.py
"""
import sys
sys.path.insert(0, '.')
import numpy as np
import config
from env.shop_env import ShopEnv
from composite_pdr import CompositePDR, weights_to_raw
from agent.state_action import (
    decode_task_action, decode_machine_action, decode_agv_action,
    set_norm_training)

set_norm_training(False)
SEEDS = (10001, 10002, 10003, 10004)
ADJ_ON = 12.0          # sigmoid(+12)≈1：SEAT 调整项打开
ADJ_OFF = -12.0


def delay(env, t):
    return max(0.0, env._job_ready_time(t['job'], t) - env.current_time)


def make_pick(mode):
    """mode 里的"就绪"统一用硬判据 env._task_ready（与决策点门控同一判据）"""
    def pick(env):
        pool = env.task_pool
        n = len(pool)
        due = [t['job'].due_date for t in pool]
        hard = [env._task_ready(t['job'], t) for t in pool]
        ready = [i for i in range(n) if hard[i]]
        if mode == 'EDD':
            return int(np.argmin(due))
        if mode == '就绪优先+EDD':
            return min(ready, key=lambda i: due[i]) if ready else int(np.argmin(due))
        if mode == '就绪优先+LWKR':
            if ready:
                return min(ready, key=lambda i: pool[i]['job'].remaining_processing_time)
            return int(np.argmin(due))
        raise ValueError(mode)
    return pick


def make_decider(pick, cp):
    def decide(env):
        ti = pick(env)
        if ti >= len(env.task_pool):
            ti = 0
        task = env.task_pool[ti]
        mid = None
        if task["type"] == "to_machine":
            mid = decode_machine_action(cp.raw_machine, env, task)
            if mid is None:
                cands = [m.machine_id for m in env.machines
                         if m.machine_type == task["machine_type"]]
                mid = cands[0] if cands else None
        return (ti, mid, decode_agv_action(cp.raw_agv, env, task))
    return decide


cp = CompositePDR()


def run(decide, seed):
    env = ShopEnv(seed=seed)
    env.reset()
    pools, readies = [], []
    guard = 0
    while not env.done and guard < 200000:
        guard += 1
        if env._is_decision_point() and env.task_pool:
            pools.append(len(env.task_pool))
            readies.append(sum(1 for t in env.task_pool
                               if env._task_ready(t['job'], t)))
            env.step(decide(env))
        else:
            env.step()
    return (env.total_tardiness_cost, env.current_time,
            np.mean(pools) if pools else 0.0,
            np.mean(readies) if readies else 0.0)


# ---------------- 1. 释放协议 × 就绪约束 ----------------
print('=== 1. 释放协议 × 就绪约束（4 seeds 均值）===')
print(f'  {"配置":34s} {"TTC":>9s} {"horizon":>8s} {"池均值":>7s} {"就绪均值":>7s}')
for moment, req in (('process_finish', False), ('transport_done', True)):
    config.TASK_RELEASE_MOMENT = moment
    config.REQUIRE_READY_TASK = req
    for mode in ('EDD', '就绪优先+EDD', '就绪优先+LWKR'):
        res = [run(make_decider(make_pick(mode), cp), s) for s in SEEDS]
        ttc = np.mean([r[0] for r in res])
        hor = np.mean([r[1] for r in res])
        p = np.mean([r[2] for r in res])
        rd = np.mean([r[3] for r in res])
        label = f'{moment} 要求就绪={req} {mode}'
        print(f'  {label:34s} {ttc:9.0f} {hor:8.0f} {p:7.2f} {rd:7.2f}')

# ---------------- 2. 共享动作空间能表达什么 ----------------
print('\n=== 2. transport_done+要求就绪 下，raw_task(6维) 可表达的最优规则 ===')
config.TASK_RELEASE_MOMENT = 'transport_done'
config.REQUIRE_READY_TASK = True
TASK_RULES = ['BEWT', 'LWKR', 'CR', 'EDD', 'S/RT']
cands = [('纯就绪优先', weights_to_raw(np.zeros(5), (ADJ_OFF, ADJ_ON))),
         ('均衡+就绪', weights_to_raw(np.full(5, 0.2), (ADJ_OFF, ADJ_ON)))]
for i, nm in enumerate(TASK_RULES):
    tw = np.zeros(5)
    tw[i] = 1.0
    cands.append((nm, weights_to_raw(tw, (ADJ_OFF, ADJ_OFF))))
    cands.append((nm + '+SEAT', weights_to_raw(tw, (ADJ_ON, ADJ_OFF))))
    cands.append((nm + '+就绪', weights_to_raw(tw, (ADJ_OFF, ADJ_ON))))
    cands.append((nm + '+SEAT+就绪', weights_to_raw(tw, (ADJ_ON, ADJ_ON))))
print(f'  {"raw_task 规则":22s} {"TTC":>9s} {"horizon":>8s} {"池均值":>7s}')
best = None
for name, raw in cands:
    res = [run(make_decider(lambda e: decode_task_action(raw, e), cp), s)
           for s in SEEDS[:2]]
    ttc = np.mean([r[0] for r in res])
    hor = np.mean([r[1] for r in res])
    p = np.mean([r[2] for r in res])
    if best is None or ttc < best[0]:
        best = (ttc, name)
    print(f'  {name:22s} {ttc:9.0f} {hor:8.0f} {p:7.2f}')
print(f'  -> 共享动作空间最优: {best[1]} TTC={best[0]:.0f}'
      f'（就绪感知基线 TTC≈16886，两者接近才说明动作空间能表达就绪感知）')
