# -*- coding: utf-8 -*-
"""决定性实验：AGV 队列（预约制）是否是残差的关键机制？

背景
----
论文式(10)  CTA_y = RTING_Ay + Σ_{e=1}^{Ny} TLT_ye
论文式(11)  PUT_yg = t(L1, L2)，L1 = "AGV 队列最后一个任务的目的地"
  ⇒ 两条公式都预设：同一台 AGV 可以**同时持有多个待执行任务**（队列）。

我们的实现 AGV_RESERVE_CAP = 0（每车同时只挂 1 个任务）⇒ 队列恒空
  ⇒ CTA 的 Σ 项恒为 0，式(10) 退化成"当前任务剩余时间"
  ⇒ PUT 的 L1 恒为"当前任务目的地"，式(11) 退化成"从当前位置到取料点"
  ⇒ SCTA 与 SCPT 的差别只剩"要不要考虑距离"，而运输只占 ~9% 工期
  ⇒ 论文里 SCPT 比 SCTA 高 +25.7pp，我们这里 ≈ 0。

本实验：扫描 AGV_RESERVE_CAP ∈ {0,1,2,3,4,6}，测量
  ① AGV 队列深度分布（是否真的积压）
  ② SCTA 与 SCPT 的 TTC 相对差（论文同对 = +25.7pp，方向为 SCPT 更优）
  ③ 运输在 makespan 中的占比
若某个 cap 下 SCPT 明显优于 SCTA ⇒ 队列是残差的关键机制。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('MAPPO_STRICT', '1')

import numpy as np

import config
import composite_pdr as cp
import train_mappo as tm
from env.shop_env import ShopEnv

cp.PDR_READY_ONLY = True
POLS = cp.generate_composite_pdrs()[:10]
R_SCTA, R_SCPT = POLS[0], POLS[1]
SEEDS = [20001, 20002, 20003, 20004, 20005]


def queue_stats():
    """跑一遍基线，统计 AGV 队列深度分布"""
    env = ShopEnv(seed=SEEDS[0])
    env.reset()
    pol = R_SCTA
    depths = []
    for _ in range(3000):
        env.step()
        if env.done:
            break
        if not env._is_decision_point() or not env.task_pool:
            continue
        a = pol.get_action(env)
        if a is None:
            break
        env.step(a)
        for ag in env.agvs:
            depths.append(len(ag.task_list))
    d = np.array(depths) if depths else np.zeros(1)
    return d.mean(), np.mean(d >= 1), np.mean(d >= 2), d.max()


def ttc(pol):
    return np.asarray(tm._run_rule_policy(pol, SEEDS), float)


def main():
    config.apply_paper_caliber()
    config.apply_disturbance(jnew=200, ddth=2.0, utilization=0.95,
                              breakdown=False, rework=False, transport=False)

    print('=' * 84)
    print('扫描 AGV_RESERVE_CAP：队列是否积压 → SCPT 是否显出论文优势')
    print('  论文同对差：SCPT 相对 SCTA = +25.7pp（SP 口径，越正越好）')
    print('=' * 84)
    print('  %-6s %-10s %-10s %-10s %-11s %-11s %-10s' % (
        'cap', '队列均值', '非空%', '深>=2%', 'R1(SCTA)', 'R2(SCPT)', 'SCPT-SCTA'))
    orig_cap = config.AGV_RESERVE_CAP
    for cap in (0, 1, 2, 3, 4, 6):
        config.AGV_RESERVE_CAP = cap
        try:
            qm, ne, ge2, mx = queue_stats()
            a = ttc(R_SCTA)
            b = ttc(R_SCPT)
            d = (b.mean() - a.mean()) / a.mean() * 100
            print('  %-6d %-10.2f %-10.1f %-10.1f %-11.0f %-11.0f %+9.1f%%' % (
                cap, qm, ne * 100, ge2 * 100, a.mean(), b.mean(), d))
        except Exception as e:
            print('  %-6d 失败: %s' % (cap, str(e)[:50]))
    config.AGV_RESERVE_CAP = orig_cap
    print()
    print('  ⇒ 若 cap>0 时 SCPT-SCTA 转正且接近 +25pp，')
    print('    则残差根因 = 【AGV 队列恒空】，而队列是论文式(10)(11) 的前提。')
    print()

    # 再测：即使 cap=0，是否有别的机制让 CTA 有区分度
    print('=' * 84)
    print('附加：cap=0 时 CTA 的区分度从哪来（RTING 项）')
    print('=' * 84)
    config.AGV_RESERVE_CAP = 0
    from agent.state_action import score_pdr_agvs
    env = ShopEnv(seed=SEEDS[0])
    env.reset()
    pol = R_SCTA
    n_dec = 0
    busy_frac = []
    same = 0
    for _ in range(3000):
        env.step()
        if env.done:
            break
        if not env._is_decision_point() or not env.task_pool:
            continue
        t = env.task_pool[0]
        try:
            ids, pdr = score_pdr_agvs(env, t)
        except Exception:
            ids, pdr = None, None
        if ids is not None and pdr is not None and len(ids) > 1:
            n_dec += 1
            nb = sum(1 for ag in env.agvs if not ag.is_idle())
            busy_frac.append(nb)
            i_s = int(np.argmin(pdr[:, 1]))
            i_p = int(np.argmin(pdr[:, 1] + pdr[:, 0]))
            if i_s == i_p:
                same += 1
        a = pol.get_action(env)
        if a is None:
            break
        env.step(a)
    print('  AGV 决策点 %d' % n_dec)
    print('  决策时刻忙碌 AGV 数 均值 %.2f（共 10 台）' % np.mean(busy_frac))
    print('  忙碌 AGV 数为 0 的比例 %.1f%%' % (np.mean(np.array(busy_frac) == 0) * 100))
    print('  SCTA 与 SCPT 选同一台车 %.1f%%' % (same / max(n_dec, 1) * 100))
    print()
    print('  ★ 若"忙碌 AGV 数均值≈0"且"73~74% 决策点选同一台车"，')
    print('    则 SCTA 退化为"随便选一台"、SCPT 退化为"选最近的一台"，')
    print('    两者都对 makespan 几乎无影响 ⇒ AGV 规则维度被压扁（= 我们观测到的残差）。')


if __name__ == '__main__':
    main()
