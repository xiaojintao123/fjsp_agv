# -*- coding: utf-8 -*-
"""判定实验：论文 SEAT 语义（候选集含未就绪任务）能否与基线共存。

背景：
  论文 Table III 解释 SEAT 的作用是"some tasks in the task pool are put in advance,
  and their jobs may be being processed on the machine. If these tasks are selected,
  a long-time wait of AGV will occur. Rule SEAT can avoid this situation."
  => 论文的**任务池包含未就绪任务**，SEAT(EATP) 才有区分度，w_TS=5 才有意义。
  => 但历史实测说"全池会让 R1~R10 崩到 10万~29万"，于是我们把候选集限制成
     就绪集（ready_only=True），结果 **EATP 跨度恒为 0、SEAT 完全失效**。

本探针在真实决策点上，枚举 (释放协议 × 候选集口径)，测量：
  ① EATP 跨度（SEAT 是否有区分度）
  ② MAPPO（随机权重）与 R1 纯规则的 TTC
  ③ 两者之比（基线相对强度 —— 这决定 SP 能不能落在论文区间）

关键：如果存在某个组合使 "SEAT 有区分度" 且 "基线不崩"，那就是论文口径。
"""
import sys
sys.path.insert(0, '.')
import numpy as np
import config
import train_mappo as tm
from env.shop_env import ShopEnv
from agent.state_action import (task_candidate_features, task_candidate_mask,
                               _job_eatp)
import composite_pdr as cp

SEEDS = [11000, 11001, 11002]

RELEASES = ['process_finish', 'transport_done', 'assign']
# 候选集口径：'ready' = 只留可立即取料（历史默认）；'full' = 全池（论文 SEAT 语义）
MODES = [('ready', True, True), ('full', False, True)]


def run(release, ready_only, require_ready, seat_mode):
    config.apply_paper_caliber(score_agg='minmax', sigmoid_scope='task_only',
                              ready_only=ready_only, require_ready=require_ready,
                              release_moment=release, seat_mode=seat_mode)
    import agent.state_action as sa
    sa._MODE_CACHE = None
    # 环境侧的 release moment 需在构造 ShopEnv 前设定
    config.TASK_RELEASE_MOMENT = release
    config.TASK_CANDIDATES_READY_ONLY = ready_only
    config.REQUIRE_READY_TASK = require_ready
    config.SEAT_MODE = seat_mode
    pol = cp.generate_composite_pdrs()[0]
    spans, pool, ncand, ttcs = [], [], [], []
    for sd in SEEDS:
        env = ShopEnv(seed=sd)
        env.reset()
        dec = 0
        while not env.done and dec < 3000:
            env.step()
            if env.done:
                break
            if not env._is_decision_point() or not env.task_pool:
                continue
            f = task_candidate_features(env)
            m = task_candidate_mask(env)
            if f is not None:
                sel = np.flatnonzero(m > 0)
                if len(sel) > 1:
                    e = np.array([_job_eatp(env, env.task_pool[i]['job'],
                                           env.task_pool[i]) for i in sel])
                    spans.append(float(e.max() - e.min()))
                    pool.append(len(env.task_pool))
                    ncand.append(len(sel))
            a = pol.get_action(env)
            if a is None:
                break
            env.step(a)
            dec += 1
        ttcs.append(env.current_time)
    return (np.mean(spans) if spans else 0.0,
            np.mean(pool) if pool else 0.0,
            np.mean(ncand) if ncand else 0.0,
            np.mean(ttcs))


print(f'{"释放协议":16s}{"候选集":8s}{"EATP跨度":>10s}{"池":>7s}{"候选":>7s}{"R1 TTC":>10s}')
for release in RELEASES:
    for nm, ro, rr in MODES:
        try:
            sp, pool, nc, ttc = run(release, ro, rr, 'eatp')
            print(f'{release:16s}{nm:8s}{sp:10.3f}{pool:7.1f}{nc:7.1f}{ttc:10.0f}')
        except Exception as e:
            print(f'{release:16s}{nm:8s}  异常: {type(e).__name__}: {str(e)[:60]}')
