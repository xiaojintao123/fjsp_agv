# -*- coding: utf-8 -*-
"""探针：在"论文口径"下，纯规则（含 SEAT）能到多少 TTC？

目的：区分两种可能
  A) 环境/口径本身把 TTC 抬到 5 万（谁来做都一样） -> 论文口径不可用
  B) 规则能到 1.5~2 万，而 MAPPO 只有 4.8 万        -> 是训练没学动
"""
import sys
sys.path.insert(0, '.')
import numpy as np
import config

# ==== 口径 1：论文口径（全池候选、不要求就绪、transport_done、eatp）====
config.apply_paper_caliber(score_agg='minmax', sigmoid_scope='task_only',
                           ready_only=False, require_ready=False,
                           release_moment='transport_done', seat_mode='eatp')

import train_mappo as tm
from agent.state_action import set_norm_training
import composite_pdr as cp

SEEDS = [40000, 40001, 40002]
set_norm_training(False)


def rule(task_w, mach_w, agv_w, adj=((5.0, 0.0), 0.0, 0.0), wspt=False):
    return cp.CompositePDR(task_weights=np.array(task_w, float),
                           machine_weights=np.array(mach_w, float),
                           agv_weights=np.array(agv_w, float),
                           adj=adj, wspt=wspt)


def run(tag, r, ready_only):
    cp.PDR_READY_ONLY = ready_only
    vals = tm._run_rule_policy(r, SEEDS)
    print(f'  {tag:28s} TTC={np.mean(vals):9.0f}   {[int(v) for v in vals]}', flush=True)
    return np.mean(vals)


RULES = [
    ('SEAT + SCTM + SCTA', rule([0, 0, 0, 0, 0], [0, 0, 1], [0, 1, 0])),
    ('BEWT + SCTM + SCTA (R1)', rule([1, 0, 0, 0, 0], [0, 0, 1], [0, 1, 0])),
    ('EDD + SCTM + SCTA', rule([0, 0, 0, 1, 0], [0, 0, 1], [0, 1, 0])),
    ('WSPT + SCTM + SCTA (R8)', rule([1, 0, 0, 0, 0], [0, 0, 1], [0, 1, 0], wspt=True)),
]

for label, ro in [('论文口径: 全池候选(含未就绪) + 不加就绪掩码', False),
                  ('对照口径: 候选=可立即取料', True)]:
    if ro:
        config.apply_paper_caliber(score_agg='minmax', sigmoid_scope='task_only',
                                   ready_only=True, require_ready=True,
                                   release_moment='transport_done', seat_mode='eatp')
    print(f'\n=== {label} ===', flush=True)
    for tag, r in RULES:
        run(tag, r, ro)
