# -*- coding: utf-8 -*-
"""判定：基线候选集只有 1.24 个（97.5% 单候选）如何修正。

现状：基线 R1~R10 用就绪集（PDR_READY_ONLY=True），实测就绪任务数均值 1.24、
97.5% 的决策点只有 1 个可选 —— 基线的任务规则**没有选择余地**，所以 10 条规则
拉不开（我们的逐基线 std 7.44 vs 论文 14.67）。

论文的基线能拉开 2.18x，说明它们面对的候选集不止 1 个。可能的原因：
  ① 任务释放协议：'assign'（指派即释放下一段）比 'process_finish' 更早，
     池里就绪任务更多；
  ② 环境里同一工件的下一段运输任务被提前释放后就绪（工件已加工完、只是车没到）；
  ③ 论文的"就绪"定义与我们不同。

本探针在 (释放协议 × 候选集口径) 上测量：
  - 就绪任务数均值 / ≥2 的占比
  - 10 条基线的 TTC 离散度（逐基线 std 与极差比）
并与论文 Table S-Ⅲ 第 1 组的逐基线结构对照。
"""
import sys
sys.path.insert(0, '.')
import itertools
import numpy as np
import config
import train_mappo as tm
import composite_pdr as cp
from env.shop_env import ShopEnv

GRID = [(100, 1.5, 0.9)]
N_PER = 1
SEED0 = 40001
paper_g1 = np.array([37.3, 58.9, 39.5, 33.5, 55.0, 32.5, 58.0, 39.0, 49.2, 78.8])


def probe(release, ready_only):
    config.apply_paper_caliber(score_agg='minmax', sigmoid_scope='task_only',
                              ready_only=ready_only, require_ready=True,
                              release_moment=release, seat_mode='eatp')
    config.TASK_RELEASE_MOMENT = release
    config.TASK_CANDIDATES_READY_ONLY = ready_only
    cp.PDR_READY_ONLY = ready_only
    pdrs = cp.generate_composite_pdrs()[:10]
    T = np.zeros((len(GRID), 10))
    rstats = []
    for gi, (J, D, U) in enumerate(GRID):
        config.apply_disturbance(jnew=J, ddth=D, utilization=U,
                                  breakdown=False, rework=False, transport=False)
        seeds = [SEED0 + i for i in range(N_PER)]
        for ri, p in enumerate(pdrs):
            v = np.asarray(tm._run_rule_policy(p, seeds), dtype=np.float64)
            T[gi, ri] = v.mean()
        # 候选集统计（用第一条规则跑一遍）
        pol = pdrs[0]
        for sd in seeds[:1]:
            env = ShopEnv(seed=sd)
            env.reset()
            dec = 0
            while not env.done and dec < 1500:
                env.step()
                if env.done:
                    break
                if not env._is_decision_point() or not env.task_pool:
                    continue
                rstats.append(sum(1 for t in env.task_pool
                                  if env._task_ready(t['job'], t)))
                a = pol.get_action(env)
                if a is None:
                    break
                env.step(a)
                dec += 1
    r = np.array(rstats) if rstats else np.array([0.0])
    m = T.mean(0)
    return m, r


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float); ra -= ra.mean()
    rb = np.argsort(np.argsort(b)).astype(float); rb -= rb.mean()
    d = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / d) if d > 0 else 0.0


print(f'{"释放协议":16s}{"候选":6s}{"就绪均值":>9s}{"≥2占比":>9s}'
      f'{"基线极差比":>11s}{"逐基线std":>10s}')
for release in ('assign', 'process_finish'):
    for nm, ro in (('就绪', True), ('全池', False)):
        try:
            m, r = probe(release, ro)
            print(f'{release:16s}{nm:6s}{r.mean():9.2f}{np.mean(r >= 2) * 100:8.1f}%'
                  f'{m.max() / m.min():10.2f}x{m.std(ddof=1):10.0f}')
        except Exception as e:
            print(f'{release:16s}{nm:6s} 异常 {type(e).__name__}: {str(e)[:50]}')
print('\n论文 Table S-Ⅲ 第 1 组逐基线: ' + ' '.join(f'{v:.1f}' for v in paper_g1))
print('论文逐基线 std 14.67；基线之间能拉开 2.18x —— 说明论文的基线面对的'
      '候选集不止 1 个')
