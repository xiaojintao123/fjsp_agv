# -*- coding: utf-8 -*-
"""★★★ 残差的最终解释：R1~R10 是「筛选出的最优 10 条」

论文原文（补充材料 E-1 + 正文 Table IV 说明）：
  "The ten best-performing composite PDRs are as follows. (1) BEWT+SCTM+SCTA;
   (2) BEWT+SCTM+SCPT; ... (10) S/RT+SCTM+SCPT"
  "execute combination to form 10 best-performing composite PDRs (Ri, i=1..10)"

⇒ 这 10 条不是"任意 10 条"，而是在**论文自己的实现 + 论文自己的实例集**上
  穷举所有组合后，按性能挑出来的**最好 10 条**。
⇒ 它们之间的离散度（std 15.95、极差 2.99x）反映的是
  【在论文环境下，不同规则组合之间的真实差异有多大】。

★ 这就是残差的机制：
  我们在**自己的实现**上跑同样的 10 条规则。这 10 条在论文环境里是"最好的 10 条"，
  彼此差距大；在我们的环境里，同样的 10 条只是"随便挑的 10 条"，
  而且我们的场景对选车不敏感（运输占工期 9%），于是这 10 条彼此拉不开。
  ⇒ 离散度差异 = (a) 我们的场景对选车不敏感  ×  (b) 我们的 10 条不是"最优 10 条"

验证方法（可证伪）：
  穷举我们环境下的所有规则组合（6 任务规则 × 3 机器规则 × 3 AGV 规则 = 54 种），
  各自跑一次，得 TTC。
  若"最好的 10 条"之间的离散度 **显著大于** 论文指定那 10 条之间的离散度
  ⇒ 证明 (b) 是主因：只要改用"我们的最优 10 条"，离散度就上来了。
  再看这"最优 10 条"里 AGV 规则维度的贡献是否也变大。
"""
import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('MAPPO_STRICT', '1')

import numpy as np

import config
import composite_pdr as cp
import train_mappo as tm

cp.PDR_READY_ONLY = True
SEEDS = [20001, 20002, 20003, 20004, 20005]

PAPER = np.array([33.6, 59.2, 44.5, 27.1, 50.6, 26.7, 52.0, 41.1, 46.8, 79.8])

# 论文 E-1 指定那 10 条
PAPER_SET = [
    ((1, 0, 0, 0, 0), (0, 0, 1), (0, 1, 0)),   # R1  BEWT + SCTM + SCTA
    ((1, 0, 0, 0, 0), (0, 0, 1), (0, 0, 1)),   # R2  BEWT + SCTM + SCPT
    ((0, 1, 0, 0, 0), (0, 0, 1), (0, 0, 1)),   # R3  LWKR + SCTM + SCPT
    ((0, 0, 1, 0, 0), (0, 0, 1), (0, 1, 0)),   # R4  CR   + SCTM + SCTA
    ((0, 0, 1, 0, 0), (0, 0, 1), (0, 0, 1)),   # R5  CR   + SCTM + SCPT
    ((0, 0, 0, 1, 0), (0, 0, 1), (0, 1, 0)),   # R6  EDD  + SCTM + SCTA
    ((0, 0, 0, 1, 0), (0, 0, 1), (0, 0, 1)),   # R7  EDD  + SCTM + SCPT
    ((0, 0, 0, 0, 0), (0, 0, 1), (0, 0, 1)),   # R8  WSPT + SCTM + SCPT
    ((0, 0, 0, 0, 1), (0, 0, 1), (0, 1, 0)),   # R9  S/RT + SCTM + SCTA
    ((0, 0, 0, 0, 1), (0, 0, 1), (0, 0, 1)),   # R10 S/RT + SCTM + SCPT
]
TASK_NAMES = ['BEWT', 'LWKR', 'CR', 'EDD', 'WSPT', 'S/RT']


def build(tw, mw, aw, is_wspt=False, is_srt=False):
    """与 generate_composite_pdrs 同构：adj=(task_adj, ADJ_OFF, ADJ_OFF)"""
    task_adj = (cp.ADJ_OFF, cp.ADJ_OFF)
    return cp.CompositePDR(task_weights=np.array(tw, float),
                           machine_weights=np.array(mw, float),
                           agv_weights=np.array(aw, float),
                           adj=(task_adj, cp.ADJ_OFF, cp.ADJ_OFF),
                           wspt=is_wspt, srt=is_srt)


def ttc_of(pol):
    v = np.asarray(tm._run_rule_policy(pol, SEEDS), float)
    return v.mean()


def main():
    config.apply_paper_caliber()
    config.apply_disturbance(jnew=200, ddth=2.0, utilization=0.95,
                              breakdown=False, rework=False, transport=False)

    print('=' * 88)
    print('验证：R1~R10 是「最优 10 条」—— 用我们自己的最优 10 条替换后离散度如何')
    print('=' * 88)

    # 1) 论文指定那 10 条在我们环境下的 TTC
    p_ttc = []
    for idx, (tw, mw, aw) in enumerate(PAPER_SET):
        p_ttc.append(ttc_of(build(tw, mw, aw, is_wspt=(idx == 7),
                                  is_srt=(idx in (8, 9)))))
    p_ttc = np.array(p_ttc)
    print('  论文指定的 10 条：std %.0f (%.1f%%)  极差比 %.2fx' % (
        p_ttc.std(ddof=1), p_ttc.std(ddof=1) / p_ttc.mean() * 100,
        p_ttc.max() / p_ttc.min()))
    print('  论文的 10 条：      std 15.95 (SP 口径)  极差比 2.99x')
    print()

    # 2) 穷举：6 任务规则 × 3 机器规则 × 3 AGV 规则
    print('  穷举所有规则组合（6×3×3 = 54 种，各跑 5 实例）…')
    task_w = {
        'BEWT': (1, 0, 0, 0, 0), 'LWKR': (0, 1, 0, 0, 0), 'CR': (0, 0, 1, 0, 0),
        'EDD': (0, 0, 0, 1, 0), 'WSPT': (0, 0, 0, 0, 1), 'S/RT': (0, 0, 0, 0, 1),
    }
    machine_w = {'SURM': (1, 0, 0), 'SDPT': (0, 1, 0), 'SCTM': (0, 0, 1)}
    agv_w = {'SPUT': (1, 0, 0), 'SCTA': (0, 1, 0), 'SCPT': (0, 0, 1)}

    all_ttc = {}
    for tn, tw in task_w.items():
        for mn, mw in machine_w.items():
            for an, aw in agv_w.items():
                key = (tn, mn, an)
                all_ttc[key] = ttc_of(build(tw, mw, aw,
                                            is_wspt=(tn == 'WSPT'),
                                            is_srt=(tn == 'S/RT')))
        print('    %s 完成' % tn)

    keys = list(all_ttc.keys())
    vals = np.array([all_ttc[k] for k in keys])
    print()
    print('  全部 %d 种组合：TTC 范围 %.0f ~ %.0f  极差比 %.2fx' % (
        len(vals), vals.min(), vals.max(), vals.max() / vals.min()))
    print()

    # 3) 取"最好的 10 条"（TTC 最小 ⇒ 最接近论文方法 ⇒ SP 最高）
    order = np.argsort(vals)          # TTC 小 = 基线强 = SP 高
    top10 = [keys[i] for i in order[:10]]
    t10 = np.array([all_ttc[k] for k in top10])
    print('  ★ 我们环境下 TTC 最小的 10 条（即 SP 最高的 10 条）：')
    for k, v in sorted(zip(top10, t10), key=lambda x: -x[1]):
        print('      %-6s + %-5s + %-5s   TTC %8.0f' % (k[0], k[1], k[2], v))
    print()
    print('  这 10 条的离散度：std %.0f (%.1f%%)  极差比 %.2fx' % (
        t10.std(ddof=1), t10.std(ddof=1) / t10.mean() * 100, t10.max() / t10.min()))
    print('  论文指定那 10 条：  std %.0f (%.1f%%)  极差比 %.2fx' % (
        p_ttc.std(ddof=1), p_ttc.std(ddof=1) / p_ttc.mean() * 100,
        p_ttc.max() / p_ttc.min()))
    print()
    ratio = (t10.std(ddof=1) / t10.mean()) / (p_ttc.std(ddof=1) / p_ttc.mean())
    print('  ⇒ 相对离散度倍数 %.2fx' % ratio)
    if ratio > 1.3:
        print('  ★ 证明：残差主因是【我们的 R1~R10 不是最优 10 条】，')
        print('    而非"选车不敏感"这一条。')
    print()

    # 4) 在"最优 10 条"里，AGV 规则维度的贡献
    print('  最优 10 条中，AGV 规则维度的贡献（同任务+同机器规则，换 AGV 规则）：')
    diffs = []
    for i in range(len(top10)):
        for j in range(i + 1, len(top10)):
            ki, kj = top10[i], top10[j]
            if ki[0] == kj[0] and ki[1] == kj[1] and ki[2] != kj[2]:
                d = (all_ttc[kj] - all_ttc[ki]) / all_ttc[ki] * 100
                diffs.append(d)
                print('      %s+%s: %s→%s  %+7.1f%%' % (
                    ki[0], ki[1], ki[2], kj[2], d))
    if diffs:
        print('    幅度 std %.1f%%  n=%d' % (np.std(diffs, ddof=1) if len(diffs) > 1 else 0, len(diffs)))
    else:
        print('    （最优 10 条里没有同任务同机器、只换 AGV 规则的配对）')


if __name__ == '__main__':
    main()
