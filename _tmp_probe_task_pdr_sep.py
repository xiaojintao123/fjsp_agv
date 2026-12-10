# -*- coding: utf-8 -*-
"""验证：为什么基线的**任务规则**维度区分度只有 AGV 维度的 1/3.6？

基线在就绪集上决策，实测就绪任务均值 1.24、97.5% 决策点单候选。
但"单候选"只解释了一部分 —— 剩下 2.5% 的多候选决策点上，5 个任务 PDR 之间的
**排序**是否也高度一致？若一致，则即使有多个候选，各规则也选出同一个。

本探针在**多候选**决策点上（≥2 个就绪任务），测量：
  ① 5 个任务 PDR 在这批候选上的两两 Spearman 相关（越高 = 越难区分）
  ② 每个 PDR 作为"选谁"时的**命中率**（若各 PDR 选出的都是同一个任务，
     命中率就都是 1，规则之间无从区分）
  ③ 论文口径下 5 个 PDR 各自选出的任务集合的 Jaccard 重叠

对照：机器/AGV 侧（3 个 PDR、10 个候选）的同类指标。
若任务侧相关性显著高于 AGV 侧 ⇒ 确认"任务规则维度被压扁"。
"""
import sys
sys.path.insert(0, '.')
import numpy as np
import config
from env.shop_env import ShopEnv
from agent.state_action import (task_candidate_features, task_candidate_mask,
                               score_pdr_tasks, score_pdr_machines, score_pdr_agvs)

config.apply_paper_caliber()
import composite_pdr as cp
cp.PDR_READY_ONLY = True
pol = cp.generate_composite_pdrs()[0]

TASK_NAMES = ['BEWT', 'LWKR', 'CR', 'EDD', 'S/RT']
MACH_NAMES = ['SURM', 'SDPT', 'SCTM']
AGV_NAMES = ['SPUT', 'SCTA', 'SCPT']


def spearman(a, b):
    if len(a) < 3 or np.allclose(a, a[0]) or np.allclose(b, b[0]):
        return float('nan')
    ra = np.argsort(np.argsort(a)).astype(float); ra -= ra.mean()
    rb = np.argsort(np.argsort(b)).astype(float); rb -= rb.mean()
    d = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / d) if d > 0 else float('nan')


task_corr, mach_corr, agv_corr = [], [], []
task_pick, mach_pick, agv_pick = [], [], []
n_multi = 0

for sd in (11000, 11001, 11002):
    env = ShopEnv(seed=sd)
    env.reset()
    dec = 0
    while not env.done and dec < 2500:
        env.step()
        if env.done:
            break
        if not env._is_decision_point() or not env.task_pool:
            continue
        # --- 任务侧：多候选决策点 ---
        m = task_candidate_mask(env)
        sel = np.flatnonzero(m > 0)
        if len(sel) >= 2:
            n_multi += 1
            P = score_pdr_tasks(env)[sel]        # [n,5] 越大越好
            for i in range(5):
                for j in range(i + 1, 5):
                    task_corr.append(spearman(P[:, i], P[:, j]))
            # 各 PDR 选出的 argmax 是否同一个
            picks = [int(np.argmax(P[:, k])) for k in range(5)]
            task_pick.append(len(set(picks)))
        # --- 机器侧 ---
        st = env.task_pool[0]
        r = score_pdr_machines(env, st)
        if r is not None and r[0] is not None and len(r[0]) >= 3:
            P = r[1]
            for i in range(3):
                for j in range(i + 1, 3):
                    mach_corr.append(spearman(P[:, i], P[:, j]))
            mach_pick.append(len(set(int(np.argmax(P[:, k])) for k in range(3))))
        # --- AGV 侧 ---
        r = score_pdr_agvs(env, st)
        if r is not None and r[0] is not None and len(r[0]) >= 3:
            P = r[1]
            for i in range(3):
                for j in range(i + 1, 3):
                    agv_corr.append(spearman(P[:, i], P[:, j]))
            agv_pick.append(len(set(int(np.argmax(P[:, k])) for k in range(3))))
        a = pol.get_action(env)
        if a is None:
            break
        env.step(a)
        dec += 1

print(f'多候选（≥2 就绪任务）决策点：{n_multi}\n')


def rep(name, corr, pick):
    c = np.array([x for x in corr if not np.isnan(x)]) if corr else np.array([])
    p = np.array(pick) if pick else np.array([])
    print(f'{name}:')
    if len(c):
        print(f'   两两 Spearman 均值 {c.mean():+.3f}  (中位 {np.median(c):+.3f}, '
              f'|>0.9| 占比 {np.mean(np.abs(c) > 0.9) * 100:.0f}%)')
    if len(p):
        print(f'   各 PDR 选出**不同**任务的比例: {np.mean(p > 1) * 100:.0f}%  '
              f'(平均选出 {p.mean():.2f} 个不同任务 / {len(TASK_NAMES) if "任务" in name else 3} 个 PDR)')


rep('任务侧（5 个 PDR，候选=就绪任务）', task_corr, task_pick)
rep('机器侧（3 个 PDR）', mach_corr, mach_pick)
rep('AGV 侧（3 个 PDR，10 个候选）', agv_corr, agv_pick)
print('\n判读：任务侧 Spearman 越高 / "选出不同任务"比例越低 ⇒ 5 个任务规则'
      '在多候选上也难区分 ⇒ 任务规则维度被压扁')
