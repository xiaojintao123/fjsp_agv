# -*- coding: utf-8 -*-
"""决定性实验：为什么基线的 AGV 规则维度在论文里差 +25pp、我们这里差 ~0？

思路：
  1) 测量每个决策点的"选车可选空间"与"选车的边际影响"
     - 候选数、CTA 极差、PUT 极差
     - 若两种规则（SCTA / SCPT）选出同一台车 → 该决策点规则无效
  2) 测量运输在 makespan 中的占比
     - 机器阻塞等待工件的时间 vs 机器实际加工时间
     - 若加工远大于运输 → 选车对 makespan 的影响必然被稀释
  3) 扫描：若把 AGV 数量减少到 N 台，运输占比上升，SCPT 是否开始显出优势？
     - 这是判断"是否场景参数问题"的关键对照
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('MAPPO_STRICT', '1')

import numpy as np

import config
import composite_pdr as cp
from env.shop_env import ShopEnv
from agent.state_action import score_pdr_agvs

cp.PDR_READY_ONLY = True
POLS = cp.generate_composite_pdrs()[:10]

# R1 = BEWT+SCTM+SCTA, R2 = BEWT+SCTM+SCPT  → 唯一差别是 AGV 规则
R_SCTA, R_SCPT = POLS[0], POLS[1]

SEEDS = [20001, 20002, 20003]


def measure_candidate_space():
    """每个 AGV 决策点：候选/CTA/PUT 区分度、两规则是否选同一台车"""
    env = ShopEnv(seed=SEEDS[0])
    env.reset()
    pol = R_SCTA
    n_dec = 0
    same = 0
    cta_rng = []
    put_rng = []
    for _ in range(4000):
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
            cta = pdr[:, 1]
            put = pdr[:, 0]
            cta_rng.append(cta.max() - cta.min())
            put_rng.append(put.max() - put.min())
            i_s = int(np.argmin(cta))
            i_p = int(np.argmin(cta + put))
            if i_s == i_p:
                same += 1
        a = pol.get_action(env)
        if a is None:
            break
        env.step(a)
    return dict(n=n_dec, same_rate=same / max(n_dec, 1),
                cta=np.mean(cta_rng) if cta_rng else 0,
                put=np.mean(put_rng) if put_rng else 0)


def measure_transport_share():
    """机器时间分解：加工 vs 等待工件（运输导致）"""
    env = ShopEnv(seed=SEEDS[0])
    env.reset()
    pol = R_SCTA
    for _ in range(4000):
        env.step()
        if env.done:
            break
        if not env._is_decision_point() or not env.task_pool:
            continue
        a = pol.get_action(env)
        if a is None:
            break
        env.step(a)
    ms = env.current_time
    agv_total = sum(getattr(ag, 'total_transport_time', 0) for ag in env.agvs)
    proc_total = 0.0
    for m in env.machines:
        proc_total += getattr(m, 'total_processing_time', 0) or 0
    return ms, agv_total, proc_total


def run_policy_ttc(pol, seeds=SEEDS):
    import train_mappo as tm
    return np.asarray(tm._run_rule_policy(pol, seeds), float)


def main():
    config.apply_paper_caliber()
    config.apply_disturbance(jnew=200, ddth=2.0, utilization=0.95,
                              breakdown=False, rework=False, transport=False)

    print('=' * 74)
    print('实验 1：AGV 决策点的可选空间与两规则是否等价')
    print('=' * 74)
    m = measure_candidate_space()
    print('  AGV 决策点总数           %d' % m['n'])
    print('  SCTA 与 SCPT 选同一台车   %.1f%%   ← 越高说明规则越无效' % (m['same_rate'] * 100))
    print('  CTA 在候选间的极差(归一化) 均值 %.3f' % m['cta'])
    print('  PUT 在候选间的极差(归一化) 均值 %.3f' % m['put'])
    print()

    print('=' * 74)
    print('实验 2：运输 vs 加工 的时间占比（决定选车影响的量级）')
    print('=' * 74)
    ms, agv_total, proc_total = measure_transport_share()
    print('  makespan            %8.0f min' % ms)
    print('  10 台 AGV 累计运输   %8.0f min  ⇒ 运输并行度 %.2f 台满载' % (agv_total, agv_total / ms))
    print('  机器累计加工         %8.0f min' % proc_total)
    print('  单台 AGV 负担         %8.0f min  = 跨度的 %.1f%%' % (
        agv_total / 10, agv_total / 10 / ms * 100))
    print()

    print('=' * 74)
    print('实验 3：SCPT 相对 SCTA 的 SP 差（当前参数）')
    print('=' * 74)
    a = run_policy_ttc(R_SCTA)
    b = run_policy_ttc(R_SCPT)
    print('  R1 (SCTA) TTC %s  均值 %.0f' % (np.round(a, 0), a.mean()))
    print('  R2 (SCPT) TTC %s  均值 %.0f' % (np.round(b, 0), b.mean()))
    sp_a = (a - a.mean()) / a.mean() * 100
    print('  两者 TTC 相对差 %.2f%%' % ((b.mean() - a.mean()) / a.mean() * 100))
    print('  ★ 论文同对差 = +25.7pp（SP 口径）')
    print()

    print('=' * 74)
    print('实验 4：AGV 数量扫描 —— 减少 AGV 让运输占比上升，SCPT 是否显出优势？')
    print('=' * 74)
    print('  %-8s %-12s %-12s %-12s %-10s' % ('AGV数', '运输并行度', 'R1(SCTA)', 'R2(SCPT)', 'SCPT-SCTA'))
    orig_agvs = config.NUM_AGVS
    for n_agv in (10, 6, 4, 3, 2):
        config.NUM_AGVS = n_agv
        try:
            ms2, agv2, _ = measure_transport_share()
            x = run_policy_ttc(R_SCTA)
            y = run_policy_ttc(R_SCPT)
            print('  %-8d %-12.2f %-12.0f %-12.0f %-10s' % (
                n_agv, agv2 / ms2, x.mean(), y.mean(),
                '%+.1f%%' % ((y.mean() - x.mean()) / x.mean() * 100)))
        except Exception as e:
            print('  %-8d 失败: %s' % (n_agv, str(e)[:50]))
    config.NUM_AGVS = orig_agvs
    print()
    print('  → 若 AGV 减少到 2~3 台时 SCPT 明显优于 SCTA，')
    print('    则证明残差是【运输占比】问题（场景参数层），而非实现 bug。')


if __name__ == '__main__':
    main()
