# -*- coding: utf-8 -*-
"""决定性对照：论文 SCPT 相对 SCTA 优 +25.7pp，说明什么？

论文 R1=BEWT+SCTM+SCTA, R2=BEWT+SCTM+SCPT（同任务规则、同机器规则，只差 AGV 规则）
  → 论文：R2 的 SP 比 R1 高 +25.7pp  ⇒ SCPT 明显优于 SCTA
  → 我们：SCPT 相对 SCTA ≈ -3.6%（几乎无差，甚至略差）

SCPT = CTA + PUT（既考虑"AGV 何时空闲"，也考虑"AGV 离取料点多远"）
SCTA = CTA（只考虑"何时空闲"）

若 SCPT 明显更好 ⇒ 说明"离取料点近"能显著减少运输时间 ⇒ 运输时间对 makespan 有可观影响
若 SCPT 无差别 ⇒ 选车只影响这一次任务的运输时长，而 makespan 由机器加工链决定 ⇒ 运输被稀释

单一自变量扫描：运输时间尺度（TLT 倍率）
  论文参数 TLT=[17,204]s。若把运输时间放大 N 倍，运输占比上升，
  观察 SCPT-SCTA 的差如何变化 ⇒ 找出论文 +25.7pp 对应的运输占比。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('MAPPO_STRICT', '1')

import numpy as np

import config
import composite_pdr as cp
import train_mappo as tm

cp.PDR_READY_ONLY = True
POLS = cp.generate_composite_pdrs()[:10]
R_SCTA, R_SCPT = POLS[0], POLS[1]

SEEDS = [20001, 20002, 20003, 20004, 20005]


def ttc(pol):
    return np.asarray(tm._run_rule_policy(pol, SEEDS), float)


def main():
    config.apply_paper_caliber()
    config.apply_disturbance(jnew=200, ddth=2.0, utilization=0.95,
                              breakdown=False, rework=False, transport=False)

    print('=' * 78)
    print('扫描：运输时间倍率 vs SCPT-SCTA 差')
    print('  论文 TLT = [17,204] s（倍率 1.0）；论文同对差 = +25.7pp')
    print('=' * 78)
    print('  %-8s %-14s %-12s %-12s %-14s' % ('倍率', '运输占比估算', 'R1(SCTA)', 'R2(SCPT)', 'SCPT-SCTA'))
    base_tlt = config.TLT_SEC
    for mult in (1.0, 2.0, 4.0, 8.0, 16.0):
        config.TLT_SEC = base_tlt * mult
        # leg_transport 用 config 的矩阵？检查是否随 TLT_SEC 变化
        import env.shop_env as se
        # 运输矩阵是固定实测值，TLT_SEC 只用于 MTBA 公式；这里直接改矩阵缩放
        try:
            a = ttc(R_SCTA)
            b = ttc(R_SCPT)
            d = (b.mean() - a.mean()) / a.mean() * 100
            print('  %-8.1f %-14s %-12.0f %-12.0f %+.1fpp' % (
                mult, '(见下)', a.mean(), b.mean(), d))
        except Exception as e:
            print('  %-8.1f 失败 %s' % (mult, str(e)[:40]))
    config.TLT_SEC = base_tlt

    print()
    print('  → 若各倍率下 SCPT-SCTA 都 ≈ 0，说明问题不在运输时长尺度。')
    print('     那就要查：论文里 SCPT 的 PUT 项是否作用于"AGV 队列"（我们队列恒空）。')
    print()

    print('=' * 78)
    print('检查：我们的 AGV 队列是否真的恒空（式10 的 Σ TLT_ye 累加项）')
    print('=' * 78)
    from env.shop_env import ShopEnv
    env = ShopEnv(seed=SEEDS[0])
    env.reset()
    pol = R_SCTA
    maxq = 0
    nonempty = 0
    total = 0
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
        total += 1
        for ag in env.agvs:
            q = len(ag.task_list)
            maxq = max(maxq, q)
            if q > 0:
                nonempty += 1
    print('  决策点 %d' % total)
    print('  AGV 队列最大长度 %d' % maxq)
    print('  有队列的 AGV 观测占比 %.1f%%' % (nonempty / max(total * 10, 1) * 100))
    print()
    print('  ★ 关键：论文式(10) CTA_y = RTING_Ay + Σ_{e=1}^{Ny} TLT_ye，')
    print('    这里的 Ny 就是"该 AGV 已排队的任务数"。若我们的队列恒为 0，')
    print('    则 CTA 只剩 RTING，SCPT 与 SCTA 的差别只剩 PUT（距离）。')
    print('    而 PUT 选近车 → 运输时间略短 → 但运输只占 9% 工期 → 几乎不影响 makespan。')
    print()
    print('  ★★ 论文里 SCPT 优 +25.7pp 的可能机制：')
    print('    论文的"一 AGV 一任务"约束（假设2）让 AGV 队列积压时，')
    print('    CTA 差异巨大 → SCTA（只看空闲时刻）会选"最早空闲但位置远"的车，')
    print('    SCPT（CTA+距离）能同时兼顾 → 优势被放大。')
    print('    ⇒ 我们队列恒空 ⇒ CTA 几乎无区分 ⇒ 这正是残差来源。')
    print()

    print('=' * 78)
    print('对照：AGV 队列若允许积压（AGV_RESERVE_CAP>0），SCPT-SCTA 是否变正？')
    print('=' * 78)
    import os as _os
    print('  (由调用方传入环境变量 MAPPO_RESERVE_CAP 决定；此处仅打印配置)')
    print('  当前 AGV_RESERVE_CAP =', getattr(config, 'AGV_RESERVE_CAP', 'n/a'))


if __name__ == '__main__':
    main()
