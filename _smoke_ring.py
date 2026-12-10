# -*- coding: utf-8 -*-
"""段级弧占用拥塞代理：健全性检查（复刻评测 harness 环境搭建 + 每次调用前重置 RNG 保证同实例可比）。
k=0 必须 bit-exact（group8 R4 与 table_iv_50b.log 一致）；k>0 应单调、适度拉长 TTC，
且 SCPT 系基线（R5/R10）相对 SCTA 退化（拥塞使"最早能开工的车"假设失效）。
"""
import os
os.environ['MAPPO_STRICT'] = '1'
import random
import numpy as np
import config
from train_mappo import _run_rule_policy
from composite_pdr import generate_composite_pdrs

config.apply_saved_caliber('models_Bmain50_softminmax_task_only/best', verbose=False)
pdrs = generate_composite_pdrs()
config.apply_disturbance(jnew=150, ddth=2.0, utilization=0.95)
SEED = 20001

def run_k(k):
    # 每次重置 RNG，保证 4 条基线 + 各 k 跑在同一实例上
    random.seed(SEED); np.random.seed(SEED)
    config.MAPPO_CONGESTION_K = k
    r4 = _run_rule_policy(pdrs[3], [SEED])[0]   # R4 CR+SCTA
    random.seed(SEED); np.random.seed(SEED)
    r5 = _run_rule_policy(pdrs[4], [SEED])[0]   # R5 CR+SCPT
    random.seed(SEED); np.random.seed(SEED)
    r9 = _run_rule_policy(pdrs[8], [SEED])[0]   # R9 S/RT+SCTA
    random.seed(SEED); np.random.seed(SEED)
    r10 = _run_rule_policy(pdrs[9], [SEED])[0]  # R10 S/RT+SCPT
    return r4, r5, r9, r10

print('=== group8 (J150/DDTH2.0/U0.95) 单 seed，同实例比较 ===')
prev = None
for k in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
    r4, r5, r9, r10 = run_k(k)
    mono = '' if prev is None else ('OK↑' if r4 >= prev else '!!下降(假象/超阈值)')
    print(f'  k={k:4.1f}  R4={r4:9.0f}  R5={r5:9.0f}  R9={r9:9.0f}  R10={r10:9.0f}  '
          f'R4-R5={r4-r5:+8.0f}  R9-R10={r9-r10:+8.0f}  {mono}')
    prev = r4
