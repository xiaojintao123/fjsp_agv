# -*- coding: utf-8 -*-
"""验证 SCTA / SCPT 在我们实现中是否真的退化（论文口径下 SCPT 应明显强于 SCTA）。

论文定义（paper_text.txt 332-338 行）：
  SCTA: the AGV with **smallest CTA_y** is selected first.
  SCPT: the AGV with **smallest CTA_y + PUT_yg** is selected first.
  *"rule SCTA can enable each logistics task to be executed as soon as possible."*

论文 Table IV 完整 12 格表里，同一任务规则下 SCPT 版 SP 比 SCTA 版高 +23~+33pp
⇒ 论文里 CTA 与 PUT 组合出了实质区分度。
我们这边（12 格完整表）：BEWT +0.0 / CR -13.7（反号） / EDD -7.0（反号） / S/RT +1.0
⇒ 怀疑 SCTA 退化成"选任意一辆车"。

本探针测量（对每个 AGV 决策点）：
  1. CTA_y 在所有 AGV 候选上的极差（归一化到 0~1）
  2. SCTA 选中的 AGV 与 SCPT 选中的 AGV **是否相同**
  3. AGV 队列深度（CTA 区分度的上游原因）

用法：python _tmp_probe_scta_scpt.py
"""
import sys
sys.path.insert(0, '.')
import numpy as np
import config
import composite_pdr as cp
from env.shop_env import ShopEnv
from agent.state_action import score_pdr_agvs

config.apply_paper_caliber()
cp.PDR_READY_ONLY = True

SEEDS = [20001, 20002]
GRID = [(100, 1.5, 0.9), (150, 1.5, 0.9), (200, 2.0, 0.95)]

cta_rng = []
scta_pick = []      # SCTA 选中的 AGV 在候选中的序号
scpt_pick = []
same = 0
tot = 0
qdepth = []
n_cand = []

for (J, D, U) in GRID:
    config.apply_disturbance(jnew=J, ddth=D, utilization=U,
                              breakdown=False, rework=False, transport=False)
    for sd in SEEDS:
        env = ShopEnv(seed=sd)
        env.reset()
        # 用 R1（BEWT+SCTM+SCTA）驱动轨迹，在每个 AGV 决策点比较两种选车方式
        pol = cp.generate_composite_pdrs()[0]
        for _ in range(3000):
            env.step()
            if env.done:
                break
            if not env._is_decision_point() or not env.task_pool:
                continue
            task = env.task_pool[0]
            try:
                ids, pdr = score_pdr_agvs(env, task)
            except Exception:
                ids, pdr = None, None
            if ids is not None and pdr is not None and len(ids) > 1:
                cta = pdr[:, 1]          # SCTA 列：CTA_y
                put = pdr[:, 0]          # SPUT 列：PUT_yg
                cta_rng.append(float(cta.max() - cta.min()))
                n_cand.append(len(ids))
                i_scta = int(np.argmin(cta))
                i_scpt = int(np.argmin(cta + put))
                scta_pick.append(i_scta)
                scpt_pick.append(i_scpt)
                same += int(i_scta == i_scpt)
                tot += 1
            qd = []
            for a in getattr(env, 'agvs', []):
                tl = getattr(a, 'task_list', None)
                qd.append(0 if tl is None else len(tl))
            if qd:
                qdepth.append(float(np.mean(qd)))
            a = pol.get_action(env)
            if a is None:
                break
            env.step(a)

print('=' * 66)
print('SCTA / SCPT 区分度测量（论文口径，基线走 R1 的轨迹）')
print('=' * 66)
print(f'AGV 决策点样本数 = {tot}')
if cta_rng:
    r = np.array(cta_rng)
    print('CTA_y 在候选间的极差: 均值 %.4f  中位 %.4f  最大 %.4f' %
          (r.mean(), np.median(r), r.max()))
    print('  极差 < 0.05 占比 %.1f%%   < 0.20 占比 %.1f%%' %
          (np.mean(r < 0.05) * 100, np.mean(r < 0.20) * 100))
if n_cand:
    print('AGV 候选数: 均值 %.1f  中位 %.0f' % (np.mean(n_cand), np.median(n_cand)))
if tot:
    print('SCTA 与 SCPT 选中**同一台** AGV 的比例: %.1f%%  (%d/%d)' %
          (same / tot * 100, same, tot))
    print('  ⇒ 比例接近 100%% ⇒ 两种规则在行为上几乎等价 ⇒ SCTA 退化为"选任意一辆"')
if qdepth:
    q = np.array(qdepth)
    print('AGV 队列深度: 均值 %.3f  非空占比 %.1f%%  深度>=2 占比 %.1f%%' %
          (q.mean(), np.mean(q > 0) * 100, np.mean(q >= 2) * 100))
    print('  ⇒ 队列几乎为空 ⇒ CTA_y = RTING_Ay + Σ TLT_ye 的 Σ 项 ≈ 0')
    print('  ⇒ CTA 退化为"该车何时空闲"，而多数车都空闲 ⇒ 极差 ≈ 0')
