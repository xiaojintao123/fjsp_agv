# -*- coding: utf-8 -*-
"""论文 Fuzzy Transportation Time 烟雾测试：amp=0 必须 bit-exact，amp 增大 TTC 单调不降。"""
import random, numpy as np
import config
from train_mappo import _run_rule_policy
from composite_pdr import generate_composite_pdrs

config.apply_saved_caliber('models_Bmain50_softminmax_task_only/best', verbose=False)
pdrs = generate_composite_pdrs()
config.apply_disturbance(jnew=150, ddth=2.0, utilization=0.95)
SEED = 20001

def run(amp, idx, prob=0.10):
    random.seed(SEED); np.random.seed(SEED)   # 同实例
    config.MAPPO_FUZZY_AMP = amp
    config.MAPPO_FUZZY_PROB = prob
    return _run_rule_policy(pdrs[idx], [SEED])[0]

print('=== group8 R4(idx3) 单调性验证（amp=0 应=92197；prob=0 必=92197）===')
print(f'  amp=0.0 prob=0.10 : {run(0.0, 3):9.0f}  (期望 92197)')
print(f'  amp=0.1 prob=0.0  : {run(0.1, 3, 0.0):9.0f}  (期望 92197，证明实例同)')
print(f'  amp=0.1 prob=0.10 : {run(0.1, 3, 0.10):9.0f}  (论文参数；应 >=92197)')
prev = None
for amp in [0.0, 0.05, 0.10, 0.20, 0.30]:
    t = run(amp, 3)
    mono = '' if prev is None else ('OK↑' if t >= prev else '!!下降')
    print(f'  amp={amp:4.2f}  R4 TTC={t:9.0f}  {mono}')
    prev = t

print('=== R5(SCPT,idx4) vs R9(SCTA,idx8) 随 amp（SCPT 应更敏感）===')
for amp in [0.0, 0.4, 0.8]:
    t5 = run(amp, 4); t9 = run(amp, 8)
    print(f'  amp={amp:4.1f}  R5(SCPT)={t5:9.0f}  R9(SCTA)={t9:9.0f}  (R5-R9)={t5-t9:+9.0f}')
