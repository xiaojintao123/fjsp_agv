# -*- coding: utf-8 -*-
"""诊断：SCPT 系基线(R5/R10) 在单 group 内 5 实例的逐实例 SP 分布。
若单实例能到论文量级(如 78.8)，说明 5 实例平均把它稀释了；
若 5 实例都中等、无一接近，则说明我们的 SCPT 真比论文弱(可能 bug)。"""
import sys
sys.path.insert(0, '.')
import numpy as np, config
from composite_pdr import generate_composite_pdrs
from train_mappo import _run_rule_policy

config.apply_disturbance(jnew=100, ddth=1.5, utilization=0.9)
seeds = list(range(20001, 20006))   # 5 实例
pdrs = generate_composite_pdrs()[:10]
names = ['R1','R2','R3','R4','R5','R6','R7','R8','R9','R10']
print(f'group J100_1.5_0.9, seeds={seeds}')
print('逐实例 SP (%):')
print('  baseline  ' + ' '.join(f'{s:>7}' for s in seeds) + '    mean')
for n in ['R4','R5','R6','R8','R10']:
    i = names.index(n)
    sp = np.asarray(_run_rule_policy(pdrs[i], seeds), dtype=float)
    print(f'  {n:>5}    ' + ' '.join(f'{v:7.1f}' for v in sp) + f'  {sp.mean():7.1f}')

print('\n论文 Table S-III 量级参考: R4≈33.5  R8≈39.0  R10≈78.8')
print('若 R5/R10 的单实例里出现接近 39/78 的值，则 5 实例平均稀释了解释成立。')
