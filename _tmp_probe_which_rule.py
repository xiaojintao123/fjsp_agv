# -*- coding: utf-8 -*-
"""全池基线下，10 条规则各自的 TTC —— 定位是哪条规则异常。

上一步实测：基线全池 + 一工件一在途 ⇒ 存活，但逐基线 std 636、极差比 12.98x
（论文 2.18x）。极差比 13x 远超合理范围，说明**某一条（或几条）规则的 TTC
异常高**，可能是"规则公式实现与论文不同"，而不是候选集口径问题。

本探针逐条输出 10 条规则在 12 格上的 TTC，并标出：
  ① 逐格 TTC（看是否集中在某些格）
  ② 相对同格中位数的倍数（定位异常规则）
  ③ 与论文 Table S-Ⅲ 第 1 组逐基线 SP 的秩相关
"""
import sys
sys.path.insert(0, '.')
import itertools
import numpy as np
import config
import train_mappo as tm
import composite_pdr as cp

GRID = list(itertools.product([100, 150, 200], [1.5, 2.0], [0.9, 0.95]))
N_PER = 1
SEED0 = 20001
paper_g1 = np.array([37.3, 58.9, 39.5, 33.5, 55.0, 32.5, 58.0, 39.0, 49.2, 78.8])
NAMES = ['R1 BEWT+SCTA', 'R2 BEWT+SCPT', 'R3 LWKR+SCPT', 'R4 CR+SCTA', 'R5 CR+SCPT',
         'R6 EDD+SCTA', 'R7 EDD+SCPT', 'R8 WSPT+SCPT', 'R9 SRT+SCTA', 'R10 SRT+SCPT']


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float); ra -= ra.mean()
    rb = np.argsort(np.argsort(b)).astype(float); rb -= rb.mean()
    d = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / d) if d > 0 else 0.0


for b_ready, one_inflight in ((True, False), (False, True)):
    config.apply_paper_caliber()
    config.TASK_ASSIGN_ONE_INFLIGHT = one_inflight
    cp.PDR_READY_ONLY = b_ready
    pdrs = cp.generate_composite_pdrs()[:10]
    T = np.zeros((len(GRID), 10))
    for gi, (J, D, U) in enumerate(GRID):
        config.apply_disturbance(jnew=J, ddth=D, utilization=U,
                                  breakdown=False, rework=False, transport=False)
        seeds = [SEED0 + i for i in range(N_PER)]
        for ri, p in enumerate(pdrs):
            v = np.asarray(tm._run_rule_policy(p, seeds), dtype=np.float64)
            T[gi, ri] = v.mean()
    m = T.mean(0)
    med = np.median(T, axis=1, keepdims=True)
    print(f'\n===== 基线 {"就绪集" if b_ready else "全池"} '
          f'(一在途={one_inflight}) =====')
    print(f'{"规则":16s}{"12格均值":>10s}{"中位倍数":>9s}{"最大倍数":>9s}')
    for ri in range(10):
        ratio = T[:, ri] / med[:, 0]
        print(f'{NAMES[ri]:16s}{m[ri]:10.0f}{np.median(ratio):9.2f}{ratio.max():9.1f}')
    print(f'  逐基线 std {m.std(ddof=1):.0f}  极差比 {m.max() / m.min():.2f}x  '
          f'与论文第1组秩相关 {spearman(paper_g1, (m - m.min()) / m.min() * 100):+.3f}')
    # 哪些格最异常
    worst = np.argsort(-T.max(1))[:3]
    for gi in worst:
        print(f'  最异常格{gi+1} (J{GRID[gi][0]},DDTH{GRID[gi][1]},U{GRID[gi][2]}): '
              + ' '.join(f'{int(x)}' for x in T[gi]))
