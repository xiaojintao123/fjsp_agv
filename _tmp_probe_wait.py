# -*- coding: utf-8 -*-
"""探针 4：量化"任务未就绪 + AGV 被占住干等"的严重程度

测量：决策点池大小 / 可立即取料任务数 / 派工时 AGV 需要干等的时长 / AGV 利用率
"""
import sys
sys.path.insert(0, '.')
import numpy as np
import config

config.apply_paper_caliber(score_agg='minmax', sigmoid_scope='task_only',
                           ready_only=False, require_ready=False,
                           release_moment='transport_done', seat_mode='eatp')
import train_mappo as tm
import composite_pdr as cp
from env.shop_env import ShopEnv

SEEDS = [30000, 30001, 30002]


def probe(policy, seeds, tag):
    pool, ready, waits, makespans, agv_util = [], [], [], [], []
    for sd in seeds:
        env = ShopEnv(seed=sd)
        env.reset()
        dec = 0
        while not env.done and dec < 20000:
            env.step()
            if env.done:
                break
            if not env._is_decision_point() or not env.task_pool:
                continue
            pool.append(len(env.task_pool))
            ready.append(sum(1 for t in env.task_pool if env._task_ready(t['job'], t)))
            a = policy.get_action(env)
            if a is None:
                break
            ti, mi, ai = a
            if 0 <= ti < len(env.task_pool):
                t = env.task_pool[ti]
                waits.append(max(0.0, env._job_ready_time(t['job'], t) - env.current_time))
            env.step(a)
            dec += 1
        ttc = env.finalize()
        mk = env.current_time
        makespans.append(mk)
        agv_util.append(np.mean([x.total_transport_time / max(mk, 1) for x in env.agvs]))
        print(f'  seed {sd}: TTC={ttc:9.0f} makespan={mk:7.0f} 决策={dec:5d} '
              f'池均值={np.mean(pool[-dec:]):5.1f} 就绪均值={np.mean(ready[-dec:]):4.2f} '
              f'AGV利用率={agv_util[-1]:.2f}')
    pool, ready, waits = np.array(pool), np.array(ready), np.array(waits)
    print(f'[{tag}] 池均值={pool.mean():.1f}  就绪均值={ready.mean():.2f}  '
          f'池中未就绪占比={1 - ready.sum() / pool.sum():.1%}  '
          f'决策点"零就绪"占比={np.mean(ready == 0):.1%}  '
          f'派工平均干等={waits.mean():.1f} min  AGV利用率={np.mean(agv_util):.2f}\n')


print('=== 论文口径（全池候选、不要求就绪）===')
config.W_ADJ_FIXED = True      # 与 strict 训练一致：w_TS=5 生效
probe(cp.generate_composite_pdrs()[0], SEEDS, 'R1 + 强制 w_TS=5')
config.W_ADJ_FIXED = False
probe(cp.generate_composite_pdrs()[0], SEEDS, 'R1 纯规则（无 SEAT）')
