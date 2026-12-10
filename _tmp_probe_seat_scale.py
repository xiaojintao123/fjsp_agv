# -*- coding: utf-8 -*-
"""SEAT(w_TS=5) 与 PDR 项在同一决策点上的量级比，两种 SEAT 语义各测一次。"""
import sys
sys.path.insert(0, '.')
import numpy as np
import config
import train_mappo as tm
from env.shop_env import ShopEnv
from agent.state_action import task_candidate_features, task_candidate_mask

SEEDS = list(range(10001, 10004))

for seat in ('eatp', 'wait'):
    config.apply_paper_caliber(score_agg='softminmax', sigmoid_scope='task_only',
                              ready_only=False, require_ready=True,
                              release_moment='assign', seat_mode=seat)
    ratios, seatv, pdrv, ncand = [], [], [], []
    from composite_pdr import generate_composite_pdrs
    pol = generate_composite_pdrs()[0]
    for sd in SEEDS:
        env = ShopEnv(seed=sd); env.reset(); dec = 0
        while not env.done and dec < 3000:
            env.step()
            if env.done: break
            if not env._is_decision_point() or not env.task_pool: continue
            f = task_candidate_features(env)
            m = task_candidate_mask(env)
            f = f[m > 0]
            if len(f) > 1:
                ncand.append(len(f))
                s = f[:, 5]
                p = f[:, :5].mean(1)
                seatv.append(s.max() - s.min())
                pdrv.append(p.max() - p.min())
                ratios.append(5 * (s.max() - s.min()) / max(p.max() - p.min(), 1e-6))
            a = pol.get_action(env)
            if a is None: break
            env.step(a); dec += 1
    print(f'seat={seat:5s} 多候选决策点={len(ratios):5d} 候选均值={np.mean(ncand):5.1f} '
          f'| SEAT跨度={np.mean(seatv):7.3f} PDR跨度={np.mean(pdrv):6.3f} '
          f'| 5*SEAT/PDR 中位={np.median(ratios):7.1f}x')
