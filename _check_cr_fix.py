# -*- coding: utf-8 -*-
"""CR 修复定向验证：只跑 5 个基线 R4/R5/R8/R9/R10 在 12 组×5 实例的 TTC。
R4/R5 走 score_pdr_tasks col2(CR)，R8=WSPT、R9/R10=S/RT 走独立分支，故只有 R4/R5 会变。
对比改动前 baseline TTC（从 table_iv_5*b.log 反推：MAPPO_TTC*(1+SP/100)）。
"""
import os
os.environ['MAPPO_STRICT'] = '1'
import numpy as np
import config
from env.shop_env import ShopEnv
from composite_pdr import generate_composite_pdrs

GROUPS = [
    (100,1.5,0.9),(100,1.5,0.95),(100,2.0,0.9),(100,2.0,0.95),
    (150,1.5,0.9),(150,1.5,0.95),(150,2.0,0.9),(150,2.0,0.95),
    (200,1.5,0.9),(200,1.5,0.95),(200,2.0,0.9),(200,2.0,0.95),
]
SEEDS = list(range(20001, 20006))
IDX = {'R4':3,'R5':4,'R8':7,'R9':8,'R10':9}

# 改动前 baseline TTC（来自 table_iv_50b.log: MAPPO_TTC 与 SP@R1~R10）
BEFORE = {
 1:(28293,[11.7,-1.7,9.5,27.0,2.5,-1.8,8.4,11.7,37.4,18.0]),
 2:(45412,[-29.9,-48.4,-12.9,-28.5,-35.3,6.8,-12.2,-6.5,-27.4,-19.3]),
 3:(19332,[22.1,39.0,23.9,90.1,-16.7,65.1,-0.9,19.1,40.5,20.4]),
 4:(15889,[138.8,79.8,135.3,146.6,165.7,91.4,36.7,166.5,101.2,96.4]),
 5:(48222,[4.4,4.9,4.0,18.2,-20.6,-10.8,-11.0,-1.7,35.9,11.4]),
 6:(71484,[-27.2,-37.1,-7.4,-23.2,-37.3,19.0,-11.5,3.7,-20.8,-19.9]),
 7:(30202,[25.5,40.0,33.4,101.1,-20.3,88.7,-12.4,14.8,56.1,26.6]),
 8:(33177,[69.6,21.9,78.7,77.9,95.5,42.7,4.7,108.2,86.2,40.4]),
 9:(70604,[1.1,2.7,1.3,29.6,-34.9,-13.6,-14.7,-0.4,30.8,1.3]),
10:(102755,[-22.9,-34.8,-7.0,-26.2,-34.1,20.8,-9.3,1.9,-18.6,-26.7]),
11:(42822,[9.4,39.4,31.3,91.4,-20.2,71.6,-17.1,17.8,60.5,18.2]),
12:(59450,[10.7,3.6,45.7,29.1,50.1,6.4,-8.8,52.5,82.5,17.7]),
}

pdrs = generate_composite_pdrs()
print('group | R4_TTC(after) R4_before | R5(after) R5_before | R8/R9/R10(after)')
for gi,(jn,dd,u) in enumerate(GROUPS,1):
    config.apply_disturbance(jnew=jn, ddth=dd, utilization=u)
    after = {}
    for name,k in IDX.items():
        vals=[]
        for sd in SEEDS:
            env = ShopEnv(seed=sd)
            env.reset()
            ttc = env.run_episode(pdrs[k].get_action)
            vals.append(ttc)
        after[name]=np.mean(vals)
    m,sps = BEFORE[gi]
    before_r4 = m*(1+sps[3]/100.0)
    before_r5 = m*(1+sps[4]/100.0)
    print(f'{gi:2d} J{jn}/{dd}/{u} | R4 {after["R4"]:8.0f} vs {before_r4:8.0f} '
          f'| R5 {after["R5"]:8.0f} vs {before_r5:8.0f} '
          f'| R8 {after["R8"]:8.0f} R9 {after["R9"]:8.0f} R10 {after["R10"]:8.0f}')
