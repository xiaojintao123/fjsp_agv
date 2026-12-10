# -*- coding: utf-8 -*-
"""验证 S/RT 修复：R9(R4 的 S/RT 版) 与 R4 不再恒等，R10 与 R5 不再恒等。"""
import sys
sys.path.insert(0, '.')
import numpy as np
import config
from composite_pdr import generate_composite_pdrs
from train_mappo import _run_rule_policy

# 论文网格某点：Jnew=100, DDTH=1.5, U=0.9
config.apply_disturbance(jnew=100, ddth=1.5, utilization=0.9)
seeds = [20001, 20002]
pdrs = generate_composite_pdrs()[:10]
names = ['R1','R2','R3','R4','R5','R6','R7','R8','R9','R10']
res = {}
for i, cp in enumerate(pdrs):
    res[names[i]] = np.asarray(_run_rule_policy(cp, seeds), dtype=float)
print('TTC by baseline (2 seeds):')
for n in names:
    print(f'  {n:3s} = {res[n].round(0).tolist()}')
print('\n恒等检查（修复前 R4==R9, R5==R10）：')
print(f'  R4 vs R9 相等? {np.allclose(res["R4"], res["R9"])}   R4={res["R4"]}  R9={res["R9"]}')
print(f'  R5 vs R10 相等? {np.allclose(res["R5"], res["R10"])}   R5={res["R5"]}  R10={res["R10"]}')
