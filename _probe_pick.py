# -*- coding: utf-8 -*-
"""单实例诊断：R1 在"纯规则+门控+就绪候选"下到底选了什么。

打印：决策数、选中任务中"未就绪"的占比、被选任务所属工件的重复度、
平均干等、最终 TTC。用来判断 40 万是"选了未就绪任务"还是"就绪任务之间的饥饿"。
"""
import sys
sys.path.insert(0, '.')
import numpy as np
import config
config.apply_saved_caliber('models_paper600_paperFixG600s51/best', verbose=False)

import composite_pdr as cp
from env.shop_env import ShopEnv

config.DYNAMIC_JOBS_MIN = config.DYNAMIC_JOBS_MAX = config.DYNAMIC_JOBS_TOTAL = 100
config.DDT_MAX = 1.5
config.WORKSHOP_UTILIZATION = 0.9
config.ARRIVAL_INTERVAL_MEAN = config._mtba(0.9)
config.ENABLE_DISRUPTIONS = False
config.W_ADJ_FIXED = False
config.REQUIRE_READY_TASK = True
cp.PDR_READY_ONLY = True

env = ShopEnv(seed=30000)
p = cp.generate_composite_pdrs()[0]
n_dec = n_unready = 0
picked_jobs = []
waits = []
orig = p.decide_task


def wrapped(e):
    global n_dec, n_unready
    i = orig(e)
    t = e.task_pool[i]
    n_dec += 1
    if not e._task_ready(t['job'], t):
        n_unready += 1
    picked_jobs.append(id(t['job']))
    waits.append(max(0.0, e._job_ready_time(t['job'], t) - e.current_time))
    return i


p.decide_task = wrapped
ttc = env.run_episode(p.get_action)
jobs = env.jobs
tard = np.array([j.tardiness() for j in jobs if j.completed])
print(f'TTC={ttc:.0f}  决策={n_dec}  选中未就绪={n_unready} ({n_unready/max(n_dec,1)*100:.1f}%)  '
      f'平均干等={np.mean(waits):.1f} min')
print(f'工件数={len(jobs)}  完成={sum(j.completed for j in jobs)}  '
      f'不同工件被选次数={len(set(picked_jobs))}  '
      f'最热工件被选={max(np.bincount(np.unique(picked_jobs, return_inverse=True)[1]))} 次')
print(f'拖期件数={int((tard>0).sum())}  最大拖期={tard.max():.0f}  平均拖期={tard.mean():.0f}')
