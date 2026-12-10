# -*- coding: utf-8 -*-
"""根因定位（第二轮）：论文 SCPT 优势到底来自哪里？

已排除：
  ✗ 实现 bug：式(10)(11) 的队列累加与 L1 语义与论文完全一致
  ✗ 队列恒空：打开 AGV_RESERVE_CAP 后队列确实积压，但 SCPT 优势只 +7.2%→+5.3%，
    并未向论文的 +25.7pp 靠近
  ✗ 运输时长尺度：运输只占 ~9% 工期（论文参数下 AGV 利用率 19%）

本轮要回答：
  论文的 SCPT 优势（+23~+33pp，4/4 同号）可能的三种来源：
  S1  「选车影响运输时间」—— 已被运输占比 ≈9% 基本排除
  S2  「选车影响任务何时被 AGV 接走（排队等待）」—— 已被队列实验排除
  S3  「选车影响任务池的推进顺序（间接影响任务/机器规则的判别）」
      —— 即 AGV 规则不是通过运输起作用，而是通过"哪些任务先被运走"
         改变了任务池状态，从而让任务规则/机器规则的差异放大。
      ★ 若 S3 成立，那"AGV 规则维度"其实是**任务规则的放大器**，
        我们缺失的是放大效应，而不是 AGV 本身。

实验设计：
  A) 消融：把 SCTA 与 SCPT 都换成"固定选第 0 台 AGV"（AGV 规则退化为 no-op），
     观察论文/我们的 10 条基线的离散度变化。
     ⇒ 若我们的离散度在 AGV 规则 no-op 后变化很小 ⇒ 我们的 AGV 维度本来就没贡献
     ⇒ 若论文的离散度主要来自任务规则，则我们与论文的差异必然在任务规则侧
  B) 检验我们的任务规则维度是否也偏弱（此前测过 5 个任务 PDR 两两 Spearman +0.780）
  C) 关键：把"任务规则"维度单独拿出来对比 ours vs paper 的贡献量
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
POLS = cp.generate_composite_pdrs()
SEEDS = [20001, 20002, 20003, 20004, 20005]

NAMES = ['R1 BEWT+SCTA', 'R2 BEWT+SCPT', 'R3 LWKR+SCPT', 'R4 CR+SCTA',
         'R5 CR+SCPT', 'R6 EDD+SCTA', 'R7 EDD+SCPT', 'R8 WSPT+SCPT',
         'R9 S/RT+SCTA', 'R10 S/RT+SCPT']
PAPER = np.array([33.6, 59.2, 44.5, 27.1, 50.6, 26.7, 52.0, 41.1, 46.8, 79.8])


def ttc(pol):
    return np.asarray(tm._run_rule_policy(pol, SEEDS), float)


def main():
    config.apply_paper_caliber()
    config.apply_disturbance(jnew=200, ddth=2.0, utilization=0.95,
                              breakdown=False, rework=False, transport=False)

    print('=' * 80)
    print('A) 我们的 10 条基线 TTC（当前实现）')
    print('=' * 80)
    ttcs = []
    for i, p in enumerate(POLS[:10]):
        v = ttc(p)
        ttcs.append(v.mean())
        print('  %-16s TTC %8.0f' % (NAMES[i], v.mean()))
    ttcs = np.array(ttcs)
    print()
    print('  ours  逐基线极差比 %.2fx  std %.2f' % (ttcs.max() / ttcs.min(), ttcs.std(ddof=1)))
    print('  paper 逐基线极差比 %.2fx  std %.2f' % (PAPER.max() / PAPER.min(), PAPER.std(ddof=1)))
    print()

    print('=' * 80)
    print('B) 维度贡献分解（TTC 口径，直接看 ours）')
    print('=' * 80)
    # 任务规则维度：固定 AGV 规则，比较不同任务规则
    # SCPT 组（R2,R3,R5,R7,R8,R10）  与  SCTA 组（R1,R4,R6,R9）
    scpt_idx = [1, 2, 4, 6, 7, 9]
    scta_idx = [0, 3, 5, 8]
    print('  SCTA 组 (R1,R4,R6,R9)      TTC: %s' % np.round(ttcs[scta_idx], 0))
    print('  SCPT 组 (R2,R3,R5,R7,R8,R10) TTC: %s' % np.round(ttcs[scpt_idx], 0))
    d_ours = ttcs[scpt_idx].mean() - ttcs[scta_idx].mean()
    d_paper = PAPER[scpt_idx].mean() - PAPER[scta_idx].mean()
    print('  ours  SCPT−SCTA = %+.0f min (%.1f%%)' % (d_ours, d_ours / ttcs.mean() * 100))
    print('  paper SCPT−SCTA = %+.1f pp（SP 口径，正=SCPT 更好）' % d_paper)
    print()
    print('  ★ 论文里 SCPT 组**更差**（SP 更高 = 相对 MAPPO 落后更多）')
    print('    → 论文中「选车只看距离（SCPT）」比「只看空闲时刻（SCTA）」更差，')
    print('      说明论文场景里**等待空闲车的时间比多跑的路更重要**。')
    print('    我们这里 SCPT 组 TTC 更高 ⇒ 方向相反：我们更看重距离、更不在乎等待。')
    print()

    print('=' * 80)
    print('C) 检验：我们的 AGV 规则维度对 TTC 到底有多大贡献？')
    print('=' * 80)
    # 同一任务规则下换 AGV 规则（4 对，与论文同口径）
    pairs = [('BEWT', 0, 1), ('CR', 3, 4), ('EDD', 5, 6), ('S/RT', 8, 9)]
    print('  %-8s %-28s %-28s' % ('任务规则', 'ours (SCTA→SCPT)', 'paper (SCTA→SCPT)'))
    our_sd = []
    for nm, i_s, i_p in pairs:
        o = (ttcs[i_p] - ttcs[i_s]) / ttcs[i_s] * 100
        p = PAPER[i_p] - PAPER[i_s]
        our_sd.append(o)
        print('  %-8s %+8.1f%%          %+8.1f pp' % (nm, o, p))
    print()
    print('  ours  平均 %+.1f%%（4 对中 %d 对同号）' % (
        np.mean(our_sd), sum(1 for i in range(4) if our_sd[i] > 0)))
    print('  paper 平均 %+.1f pp（4/4 同号）' % np.mean(
        [PAPER[i_p] - PAPER[i_s] for _, i_s, i_p in pairs]))
    print()

    print('=' * 80)
    print('D) 关键诊断：任务规则维度（ours vs paper）')
    print('=' * 80)
    # 同 AGV 规则下换任务规则
    task_pairs = [('SCPT: BEWT→LWKR', 1, 2), ('SCPT: CR→EDD', 4, 6),
                  ('SCPT: EDD→WSPT', 6, 7), ('SCPT: WSPT→S/RT', 7, 9),
                  ('SCTA: BEWT→CR', 0, 3), ('SCTA: CR→EDD', 3, 5),
                  ('SCTA: EDD→S/RT', 5, 8)]
    o_all = []
    p_all = []
    for nm, i, j in task_pairs:
        o = (ttcs[j] - ttcs[i]) / ttcs[i] * 100
        p = PAPER[j] - PAPER[i]
        o_all.append(o)
        p_all.append(p)
        print('  %-20s ours %+7.1f%%   paper %+7.1f pp' % (nm, o, p))
    print()
    print('  ours  任务规则维度 std %.2f%%' % np.std(o_all, ddof=1))
    print('  paper 任务规则维度 std %.2f pp' % np.std(p_all, ddof=1))
    print()
    print('  ★ 若 ours 任务规则维度的 std 也远小于 paper，')
    print('    则残差是【两个维度同时被压扁】，根因在"调度对选择的敏感度"，')
    print('    而非某一个具体规则的实现。')


if __name__ == '__main__':
    main()
