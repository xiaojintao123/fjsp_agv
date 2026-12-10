# -*- coding: utf-8 -*-
"""判定：基线 R1~R10 的候选集口径（就绪集 vs 全池），哪个与论文 Table S-Ⅲ 一致？

判据（论文第 1 组 J100_1.5_0.9 的逐基线真值）：
  R1=37.3 R2=58.9 R3=39.5 R4=33.5 R5=55.0 R6=32.5 R7=58.0 R8=39.0 R9=49.2 R10=78.8
  ① 逐基线 SP 的**排序/相关结构**（Spearman）
  ② SCTA 系 vs SCPT 系的强弱（论文 -16.8pp）
  ③ 逐基线 std（论文 14.67）
  ④ 均值水平（论文 46.13）

同时检查：MAPPO 与基线是否面对**同一个候选集**（公平性）。
"""
import sys
sys.path.insert(0, '.')
import itertools
import numpy as np
import config
import train_mappo as tm
import composite_pdr as cp


def spearman(a, b):
    """手算 Spearman 秩相关（无 scipy 依赖）"""
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / denom) if denom > 0 else 0.0

GRID = list(itertools.product([100, 150, 200], [1.5, 2.0], [0.9, 0.95]))
N_PER = 3
SEED0 = 30001
# 论文 Table S-Ⅲ 第 1 组的逐基线真值
paper_g1 = np.array([37.3, 58.9, 39.5, 33.5, 55.0, 32.5, 58.0, 39.0, 49.2, 78.8])
SCTA_IDX = [0, 3, 5, 8]
SCPT_IDX = [1, 2, 4, 6, 7, 9]

config.apply_paper_caliber()
pdrs = cp.generate_composite_pdrs()[:10]

for ro in (True, False):
    cp.PDR_READY_ONLY = ro
    T = np.zeros((len(GRID), 10))
    for gi, (J, D, U) in enumerate(GRID):
        config.apply_disturbance(jnew=J, ddth=D, utilization=U,
                                  breakdown=False, rework=False, transport=False)
        seeds = [SEED0 + i for i in range(N_PER)]
        for ri, p in enumerate(pdrs):
            v = np.asarray(tm._run_rule_policy(p, seeds), dtype=np.float64)
            T[gi, ri] = v.mean()
    m = T.mean(0)
    # 第 1 组的 TTC 相对均值 -> 近似 SP（分母是 MAPPO，此处只看结构）
    g1 = T[0]
    g1_sp = (g1 - g1.min()) / g1.min() * 100
    rho = spearman(paper_g1, g1_sp)
    scta, scpt = m[SCTA_IDX].mean(), m[SCPT_IDX].mean()
    print(f'\n=== 基线 PDR_READY_ONLY={ro} ===')
    print(f'  极差比 {m.max() / m.min():.2f}x   逐基线 std {m.std(ddof=1):.0f}  '
          f'(极差比用 TTC 归一；std 与论文 14.67 不同量纲，仅看组内结构)')
    print(f'  SCTA系 {scta:.0f}  SCPT系 {scpt:.0f}  差 {scta - scpt:+.0f}  '
          f'(论文 -16.8pp 同号则为 {"对" if (scta - scpt) < 0 else "错"})')
    print(f'  任务规则边际: ' + ' '.join(
        f'{k}={v:.0f}' for k, v in zip(
            ['BEWT', 'LWKR', 'CR', 'EDD', 'WSPT', 'S/RT'],
            [m[[0, 1]].mean(), m[[2]].mean(), m[[3, 4]].mean(),
             m[[5, 6]].mean(), m[[7]].mean(), m[[8, 9]].mean()])))
    print(f'  相对第 1 组的排序相关 Spearman = {rho:.3f}')
