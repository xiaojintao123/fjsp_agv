# -*- coding: utf-8 -*-
"""★ 核心假设检验：我们的 AGV 队列是否恒为空，导致论文的 CTA_y 公式退化？

论文式(10)：CTA_y = RTING_Ay + Σ_{e=1}^{Ny} TLT_ye
  —— 求和项 Σ TLT_ye 是"该 AGV 已排队各物流任务的运输时间之和"，
     说明**论文的 AGV 会同时持有多个待执行任务**（补充材料 Table S-Ⅰ 假设 2：
     "Each AGV can only perform one logistics task at a time" —— 一次只做一个，
     其余排队）。

我们的实现：`AGV_RESERVE_CAP=0` ⇒ 只有**空闲** AGV 才能被指派 ⇒
  AGV.task_list 深度恒 ≤ 1 ⇒ 求和项退化 ⇒ CTA_y ≈ "现在"（对所有候选几乎相同）
  ⇒ **SCTA（只看 CTA）与 SPUT（只看 PUT）都几乎无信息**，
     而 SCPT = CTA + PUT 反而信息量最大 ⇒ SCTA 系基线偏弱、SCPT 系偏强。
  而论文里 SCTA 系（R1/R4/R6/R9）恰是**强基线**（SP 低 16.8pp）。

本探针测量：
  ① 决策点处 AGV 队列深度分布（验证"恒 ≤1"）
  ② CTA_y 列在 AGV 候选上的极差（区分度）—— 若恒为 0 则 SCTA 退化
  ③ 开启"AGV 可预接任务"（AGV_RESERVE_CAP>0）后，上述两项如何变化
"""
import sys
sys.path.insert(0, '.')
import numpy as np
import config
import train_mappo as tm
import composite_pdr as cp
from env.shop_env import ShopEnv
from agent.state_action import score_pdr_agvs, task_candidate_mask

SEEDS = [11000, 11001, 11002]

for cap in (0, 3, 6):
    config.apply_paper_caliber()
    config.AGV_RESERVE_CAP = cap
    cp.PDR_READY_ONLY = True
    pol = cp.generate_composite_pdrs()[0]
    depths, cta_rng, put_rng, scpt_rng = [], [], [], []
    for sd in SEEDS:
        env = ShopEnv(seed=sd)
        env.reset()
        dec = 0
        while not env.done and dec < 2000:
            env.step()
            if env.done:
                break
            if not env._is_decision_point() or not env.task_pool:
                continue
            depths.extend(len(a.task_list) for a in env.agvs)
            st = env.task_pool[0]
            r = score_pdr_agvs(env, st)
            if r is not None and r[0] is not None:
                P = r[1]
                cta_rng.append(float(P[:, 1].max() - P[:, 1].min()))
                put_rng.append(float(P[:, 0].max() - P[:, 0].min()))
                scpt_rng.append(float(P[:, 2].max() - P[:, 2].min()))
            a = pol.get_action(env)
            if a is None:
                break
            env.step(a)
            dec += 1
    d = np.array(depths) if depths else np.array([0])
    print(f'\n=== AGV_RESERVE_CAP={cap} ===')
    print(f'  AGV 队列深度: 均值 {d.mean():.2f}  中位 {np.median(d):.0f}  '
          f'最大 {d.max()}  非空占比 {np.mean(d > 0) * 100:.1f}%  '
          f'深度≥2 占比 {np.mean(d >= 2) * 100:.1f}%')
    if cta_rng:
        print(f'  AGV 候选上的极差: CTA(SCTA列) {np.mean(cta_rng):.3f}  '
              f'PUT(SPUT列) {np.mean(put_rng):.3f}  SCPT {np.mean(scpt_rng):.3f}')
        print(f'  ⇒ 若 CTA 列极差≈0，SCTA 规则在 AGV 侧退化为"随便选"')
