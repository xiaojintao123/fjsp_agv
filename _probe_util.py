# -*- coding: utf-8 -*-
"""临时诊断：一次固定规则调度里，时间到底花在哪了？

回答三个问题：
1) 机器 / AGV 的实际利用率 vs 论文式(2)隐含的 U=0.9；
2) 时间轴长度（horizon）vs 新工件到达跨度（MTBA × Jnew）—— 若 horizon 远大于
   到达跨度，说明系统在"协调"上严重空转，而不是产能不足；
3) 每个工件的时间去向：到达->第一次运输完成、加工、运输、纯等待各占多少。

用法: python _probe_util.py [实例数]
"""
import sys
sys.path.insert(0, '.')
import numpy as np

from env.shop_env import ShopEnv
from composite_pdr import generate_composite_pdrs
from config import ARRIVAL_INTERVAL_MEAN, NUM_AGVS, DYNAMIC_JOBS_MIN, MACHINES_PER_TYPE

N_SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 2
SEEDS = list(range(10001, 10001 + N_SEED))
cps = generate_composite_pdrs()

print(f'MTBA={ARRIVAL_INTERVAL_MEAN:.2f} min, 到达跨度(Jnew={DYNAMIC_JOBS_MIN})≈'
      f'{ARRIVAL_INTERVAL_MEAN * DYNAMIC_JOBS_MIN:.0f} min, AGV={NUM_AGVS}台, '
      f'机器={sum(MACHINES_PER_TYPE)}台')

for si in (7, 9):          # R8 / R10
    cp = cps[si]
    for sd in SEEDS:
        env = ShopEnv(seed=sd)
        env.reset()
        n_assign = 0
        guard = 0
        while not env.done and guard < 200000:
            guard += 1
            if env._is_decision_point() and env.task_pool:
                env.step(cp.get_action(env))
                n_assign += 1
            else:
                env.step()

        H = env.current_time
        n_m = len(env.machines)
        n_a = len(env.agvs)
        m_busy = sum(m.total_busy_time for m in env.machines)
        a_busy = sum(a.total_transport_time for a in env.agvs)
        jobs = env.jobs
        n_tasks = sum(1 for _ in ())  # 占位
        pt_sum = sum(sum(op["processing_time"] for op in j.operations) for j in jobs)
        flow = np.array([j.completion_time - j.arrival_time for j in jobs])
        arrive = np.array([j.arrival_time for j in jobs])

        print(f'\nR{si + 1} seed={sd}: horizon={H:9.0f} min  TTC={env.total_tardiness_cost:9.0f}  '
              f'分配次数={n_assign}')
        print(f'  最后到达={arrive.max():.0f} min   到达跨度={arrive.max() - arrive.min():.0f} min'
              f'   -> horizon/到达跨度 = {H / max(arrive.max() - arrive.min(), 1):.1f}x')
        print(f'  机器利用率 = {m_busy / (n_m * H) * 100:5.1f}%   '
              f'AGV利用率 = {a_busy / (n_a * H) * 100:5.1f}%')
        print(f'  产能需求: 加工 {pt_sum:.0f} machine-min / (产能 {n_m * H:.0f}) = '
              f'{pt_sum / (n_m * H) * 100:.1f}%')
        print(f'  流动时间 均值={flow.mean():8.0f}  中位={np.median(flow):8.0f}  '
              f'最大={flow.max():8.0f}  (工件自身加工量均值 '
              f'{pt_sum / len(jobs):.0f} machine-min)')
        print(f'  工件完工时间 p50={np.percentile([j.completion_time for j in jobs], 50):.0f}  '
              f'p90={np.percentile([j.completion_time for j in jobs], 90):.0f}  '
              f'max={max(j.completion_time for j in jobs):.0f}')
        print(f'  结束时: 空闲AGV={sum(a.is_idle for a in env.agvs)}  任务池={len(env.task_pool)}  '
              f'输入缓冲区总长={sum(len(m.input_buffer) for m in env.machines)}  '
              f'输出缓冲区总长={sum(len(m.output_buffer) for m in env.machines)}')
