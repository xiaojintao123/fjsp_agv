# -*- coding: utf-8 -*-
"""临时诊断：任务池恒为 1、任务智能体候选池退化的真因是不是"AGV 供给过剩"？

观察：'process_finish' 下空闲 AGV 均值 8.33/10、AGV 利用率仅 16.6%，而任务池
均值 1.15（98.5% 的决策点只有 1 个候选）。也就是说"任务一被释放就被空闲 AGV
立刻吃掉"，根本排不起队 —— 任务选择没有余地。

本脚本按论文式(2) 同步缩放工件到达率（保持 U=0.9 的实例定义不变），只改 AGV
台数，看任务池规模/候选数是否随 AGV 变稀缺而变大。

论文式(2): MTBA = N_ope·TPT/(U·ΣNx) + (N_ope+1)·TLT/(U·l)

用法: python _probe_agv_scarcity.py
"""
import sys
sys.path.insert(0, '.')
import numpy as np
import config
from env.shop_env import ShopEnv
from composite_pdr import CompositePDR
from agent.state_action import set_norm_training

set_norm_training(False)

N_OPE = (config.MIN_OPERATIONS + config.MAX_OPERATIONS) / 2.0
TPT = (config.MIN_PROCESS_TIME + config.MAX_PROCESS_TIME) / 2.0
U = config.WORKSHOP_UTILIZATION
SUM_NX = sum(config.MACHINES_PER_TYPE)
TLT = config.TLT_SEC / 60.0
SEEDS = (10001, 10002)


def mtba_for(n_agv):
    return N_OPE * TPT / (U * SUM_NX) + (N_OPE + 1) * TLT / (U * n_agv)


def run(n_agv, seed):
    config.NUM_AGVS = n_agv
    config.ARRIVAL_INTERVAL_MEAN = mtba_for(n_agv)
    cp = CompositePDR()                       # 任务/机器/AGV 都用 EDD+SCTM+SCPT
    env = ShopEnv(seed=seed)
    env.reset()
    pools = []
    guard = 0
    while not env.done and guard < 200000:
        guard += 1
        if env._is_decision_point() and env.task_pool:
            pools.append(len(env.task_pool))
            env.step(cp.get_action(env))
        else:
            env.step()
    H = env.current_time
    a_busy = sum(a.total_transport_time for a in env.agvs)
    m_busy = sum(m.total_busy_time for m in env.machines)
    return dict(
        pool=np.mean(pools) if pools else 0.0,
        one=100 * np.mean(np.array(pools) == 1) if pools else 0.0,
        dec=len(pools),
        ttc=env.total_tardiness_cost,
        hor=H,
        agv_util=100 * a_busy / (max(n_agv, 1) * max(H, 1e-9)),
        m_util=100 * m_busy / (len(env.machines) * max(H, 1e-9)),
    )


print(f'{"AGV台数":>7s} {"MTBA":>6s} {"池均值":>7s} {"仅1候选":>7s} {"决策数":>6s} '
      f'{"AGV利用":>7s} {"机器利用":>7s} {"horizon":>8s} {"TTC":>9s}')
for n_agv in (10, 8, 6, 5, 4, 3, 2):
    res = [run(n_agv, s) for s in SEEDS]
    agg = {k: np.mean([r[k] for r in res]) for k in res[0]}
    print(f'{n_agv:7d} {mtba_for(n_agv):6.1f} {agg["pool"]:7.2f} {agg["one"]:6.1f}% '
          f'{agg["dec"]:6.0f} {agg["agv_util"]:6.1f}% {agg["m_util"]:6.1f}% '
          f'{agg["hor"]:8.0f} {agg["ttc"]:9.0f}')
