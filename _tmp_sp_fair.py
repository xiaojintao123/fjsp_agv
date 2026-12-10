# -*- coding: utf-8 -*-
"""用「可比口径」重算论文式(26) SP。

背景：_eval_saved.py 在 SIGMOID_SCOPE=task_only（本次训练口径）下把基线 R1~R10
跑到 75 万 TTC（彼此只差 1%），是基线侧的 adj 权重没被关掉导致的解码退化，
不能拿来当证据。这里把基线放回"纯规则"口径（默认 scope=all，adj raw=-12 经
sigmoid 后≈0，等价于 adj 关闭），MAPPO 侧沿用检查点里的 task_only 口径（不变）。

用法: MAPPO_STRICT=1 python _tmp_sp_fair.py
"""
import numpy as np

import config
import train_mappo as tm
import composite_pdr as cp
from config import EVAL_SEEDS

M = {
    's50': [4757, 6322, 14155, 11698, 17795, 10863, 22169, 16243],
    's51': [7010, 6417, 21177, 12411, 19553, 15941, 22053, 19476],
    's52': [6265, 6616, 14750, 14896, 17734, 15120, 16194, 21432],
}
X = {k: np.asarray(v, float) for k, v in M.items()}
for k, v in X.items():
    print(f'MAPPO {k}: 均值={v.mean():9.0f}  {[int(t) for t in v]}')

print('\n基线（纯规则口径：scope=all，adj≈0）')
print(f'{"规则":5s} {"TTC均值":>9s} | {"SP_s50":>8s} {"SP_s51":>8s} {"SP_s52":>8s}')
rows = []
for i, pdr in enumerate(cp.generate_composite_pdrs()[:10]):
    y = np.asarray(tm._run_rule_policy(pdr, EVAL_SEEDS), float)
    sps = [float(np.mean((y - X[k]) / X[k] * 100.0)) for k in ('s50', 's51', 's52')]
    rows.append((f'R{i+1}', y.mean(), *sps, y))
    print(f'R{i+1:<4d} {y.mean():9.0f} | ' + ' '.join(f'{v:+8.1f}' for v in sps))

sps = np.array([r[2:5] for r in rows], float)
print('\n汇总（对 R1~R10 逐条，论文要求每条 SP>=14.58%）')
print(f'  三 seed 平均 SP：均值={sps.mean():+.2f}%  最小={sps.min():+.2f}%  最大={sps.max():+.2f}%')
print(f'  达标条数(>=14.58%)：{int((sps >= 14.58).sum())}/{sps.size}')
