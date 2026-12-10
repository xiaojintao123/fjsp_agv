# -*- coding: utf-8 -*-
"""检查新协议下 episode 是否正常跑完（TTC=0 的排查）"""
import sys
sys.path.insert(0, '.')
import numpy as np
import config
config.apply_paper_caliber()
import os
config.TASK_RELEASE_MOMENT = os.environ.get('PROBE_RELEASE', 'transport_done')
config.AGV_DROP_UNREADY = os.environ.get('PROBE_DROP', '1') == '1'
config.NUM_AGVS = int(os.environ.get('PROBE_AGVS', '10'))
config.AGV_RESERVE_CAP = int(os.environ.get('PROBE_CAP', '3'))
import composite_pdr as _cp
_cp.PDR_READY_ONLY = os.environ.get('PROBE_RDY', '1') == '1'
print(f'release={config.TASK_RELEASE_MOMENT} drop={config.AGV_DROP_UNREADY} '
      f'ready_only={_cp.PDR_READY_ONLY}')
import composite_pdr as cp
from env.shop_env import ShopEnv

config.DYNAMIC_JOBS_MIN = config.DYNAMIC_JOBS_MAX = config.DYNAMIC_JOBS_TOTAL = 100
config.DDT_MAX = 1.5
config.WORKSHOP_UTILIZATION = 0.9
config.ARRIVAL_INTERVAL_MEAN = config._mtba(0.9)
config.ENABLE_DISRUPTIONS = False

env = ShopEnv(seed=30000)
p = cp.generate_composite_pdrs()[0]
n = 0


def act(e):
    global n
    n += 1
    a = p.get_action(e)
    if n <= 5:
        t = e.task_pool[a[0]]
        print(f'  决策{n}: t={e.current_time:.1f} 池={len(e.task_pool)} '
              f'选中={a[0]} op={t["op_idx"]} 就绪={e._task_ready(t["job"], t)} '
              f'完成={sum(j.completed for j in e.jobs)}')
    return a


ttc = env.run_episode(act)
done = sum(j.completed for j in env.jobs)
tard = np.array([j.tardiness() for j in env.jobs if j.completed])
print(f'TTC={ttc:.1f} 决策={n} makespan={env.current_time:.1f} '
      f'完成={done}/{len(env.jobs)} 拖期件={int((tard > 0).sum())} '
      f'最大拖期={tard.max() if tard.size else 0:.1f}')
print(f'退回未就绪任务={env.n_dropped} 次  退回时空等合计={env.drop_wait_total:.0f} min  '
      f'AGV原地等待合计={env.agv_wait_total:.0f} min')
