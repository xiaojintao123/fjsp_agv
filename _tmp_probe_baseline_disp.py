# -*- coding: utf-8 -*-
"""诊断：为什么我们的基线离散度（逐基线 std 7.44）比论文（14.67）小？

论文 Table IV 的 R1~R10 逐基线均值跨度 32.5%~78.8%（std 14.67）。
我们 12 格均值 47.7%~71.9%（std 7.44）—— 区间更窄，说明 10 条规则
在我们环境里的区分度不够。

关键线索：论文的 R1~R10 里，SCTA 系与 SCPT 系交错（R1=SCTA, R2=SCPT,
R4=SCTA, R5=SCPT, ...），且 R10(S/RT+SCPT)=78.8 是最强基线（最难打）。
如果我们的 SCPT 系普遍偏强（此前定位的 SCTA/SCPT 强弱序反转），
R10 会偏弱、R1/R4/R6 偏强 —— 逐基线 std 变小、极差变小。

本探针测量：
  ① 每条规则在 12 格里各自的 TTC（定位哪几条被压平）
  ② 任务规则维度（BEWT/LWKR/CR/EDD/S-RT/WSPT）的边际效应
  ③ AGV 规则维度（SCTA vs SCPT）的边际效应
"""
import sys
sys.path.insert(0, '.')
import itertools
import numpy as np
import config
import train_mappo as tm
import composite_pdr as cp

GRID = list(itertools.product([100, 150, 200], [1.5, 2.0], [0.9, 0.95]))
N_PER = 3
SEED0 = 30001

config.apply_paper_caliber()
pdrs = cp.generate_composite_pdrs()[:10]

# 论文 Table S-Ⅲ 第一组 (100,1.5,0.9) 的逐基线真值
paper_g1 = np.array([37.3, 58.9, 39.5, 33.5, 55.0, 32.5, 58.0, 39.0, 49.2, 78.8])

T = np.zeros((len(GRID), 10))
for gi, (J, D, U) in enumerate(GRID):
    config.apply_disturbance(jnew=J, ddth=D, utilization=U,
                              breakdown=False, rework=False, transport=False)
    seeds = [SEED0 + i for i in range(N_PER)]
    for ri, p in enumerate(pdrs):
        v = np.asarray(tm._run_rule_policy(p, seeds), dtype=np.float64)
        T[gi, ri] = v.mean()

print('各基线 TTC 的 12 格均值:')
for ri in range(10):
    print(f'  R{ri+1:<2d} {T[:,ri].mean():9.0f}   (组内极差 {T[:,ri].max()-T[:,ri].min():8.0f})')
print(f'\n基线 TTC 极差比 = {T.mean(0).max() / T.mean(0).min():.2f}x')
print(f'逐基线 std = {T.mean(0).std(ddof=1):.2f}')

# 边际效应分解：任务规则 / AGV 规则
TASK_OF = {0: 'BEWT', 1: 'BEWT', 2: 'LWKR', 3: 'CR', 4: 'CR',
            5: 'EDD', 6: 'EDD', 7: 'WSPT', 8: 'S/RT', 9: 'S/RT'}
AGV_OF = {0: 'SCTA', 1: 'SCPT', 2: 'SCPT', 3: 'SCTA', 4: 'SCPT',
          5: 'SCTA', 6: 'SCPT', 7: 'SCPT', 8: 'SCTA', 9: 'SCPT'}
m = T.mean(0)
print('\n边际效应（TTC 越低 = 该规则越强 = 越难打）：')
for key, src in (('任务规则', TASK_OF), ('AGV规则', AGV_OF)):
    agg = {}
    for ri, nm in src.items():
        agg.setdefault(nm, []).append(m[ri])
    line = '  '.join(f'{k}={np.mean(v):8.0f}' for k, v in agg.items())
    print(f'  {key}: {line}')
scta = np.mean([m[ri] for ri in range(10) if AGV_OF[ri] == 'SCTA'])
scpt = np.mean([m[ri] for ri in range(10) if AGV_OF[ri] == 'SCPT'])
print(f'\n  SCTA 系 TTC 均值 {scta:.0f}  SCPT 系 {scpt:.0f}  '
      f'差 {scta - scpt:+.0f}  （负 = SCPT 更强）')
print('  论文 Table S-Ⅲ 第 1 组：SCTA 系 37.3/33.5/32.5/49.2 均值 38.1，'
      ' SCPT 系 58.9/39.5/55.0/58.0/39.0/78.8 均值 54.9，差 -16.8')
