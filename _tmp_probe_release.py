# -*- coding: utf-8 -*-
import sys
sys.path.insert(0, '.')
import numpy as np
import config
import composite_pdr as cp
from env.shop_env import ShopEnv

SEEDS = list(range(10001, 10005))
pol = cp.generate_composite_pdrs()[0]

for moment in ('assign', 'transport_done'):
    config.apply_paper_caliber(score_agg='minmax', sigmoid_scope='task_only',
                               ready_only=True, require_ready=True,
                               release_moment=moment, seat_mode='eatp')
    R, P, T = [], [], []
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
            R.append(sum(1 for t in env.task_pool if env._task_ready(t['job'], t)))
            P.append(len(env.task_pool))
            a = pol.get_action(env)
            if a is None:
                break
            env.step(a)
            dec += 1
        T.append(env.current_time)
    r, p = np.array(R), np.array(P)
    print(f'release={moment:15s} 决策点={len(r):6d} 池={p.mean():5.1f} '
          f'就绪={r.mean():5.2f} 单候选={np.mean(r<=1)*100:5.1f}% '
          f'≥2={np.mean(r>=2)*100:5.1f}% TTC={np.mean(T):8.0f}')
