# -*- coding: utf-8 -*-
"""拥塞代理烟雾测试（修正 seed：每次迭代重置随机状态，保证同一实例可比较）。
k=0 必须 bit-exact；TTC 应随 k 单调非降；SCPT(R5) 对拥塞应比 SCTA(R9) 更敏感。
"""
import os
os.environ['MAPPO_STRICT'] = '1'
import random
import numpy as np
import config
from env.shop_env import ShopEnv
import env.agv as _agvmod
from composite_pdr import generate_composite_pdrs

pdrs = generate_composite_pdrs()
config.apply_disturbance(jnew=150, ddth=2.0, utilization=0.95)
SEED = 20001

def run_k(k, pdr_idx):
    random.seed(SEED); np.random.seed(SEED)      # 每次重置，保证同一实例
    _agvmod.clear_dbg()
    config.MAPPO_CONGESTION_K = k
    env = ShopEnv(seed=SEED)
    ttc = env.run_episode(pdrs[pdr_idx].get_action)
    done, comp, total = env.completion_stats()
    assert done and comp == total, f'未完成 k={k} comp={comp}/{total}'
    tot = sum(a.total_transport_time for a in env.agvs)
    return ttc, tot, _agvmod.get_dbg_maxwait()

print('=== R4(idx3) TTC 随 k 单调性（同实例，应单调非降）===')
prev = None
for k in [0.0, 0.5, 1.0, 2.0]:
    t, tot, w = run_k(k, 3)
    mono = '' if prev is None else ('OK↑' if t >= prev else '!!下降')
    print(f'  k={k:4.1f}  R4 TTC={t:9.0f}  总运输={tot:7.0f}  占用叠加最大等待={w:9.1f}  {mono}')
    prev = t

print('=== R5(SCPT,idx4) vs R9(SCTA,idx8) 对 k 的响应（SCPT 应更敏感）===')
for k in [0.0, 1.0, 2.0]:
    t5, _, w5 = run_k(k, 4); t9, _, w9 = run_k(k, 8)
    print(f'  k={k:4.1f}  R5(SCPT)={t5:9.0f}  R9(SCTA)={t9:9.0f}  (R5-R9)={t5-t9:+9.0f}  占用等待 R5={w5:.1f} R9={w9:.1f}')
