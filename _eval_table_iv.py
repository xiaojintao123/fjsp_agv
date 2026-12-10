# -*- coding: utf-8 -*-
"""按论文 Table IV 的评估协议复算 SP（"按论文的数据"对齐，第 3 项缺口）。

论文 Table IV：考虑新工件到达时，{Jnew∈{100,150,200}} × {DDTH∈{1.5,2}} ×
{U∈{0.9,0.95}} 共 12 组，每组 5 个实例；每个数字 = 对应 5 个 SP^X_Y 的均值。
    SP^X_Y = (TTC_Y,i - TTC_X,i) / TTC_X,i * 100%   （X=MAPPO，Y=复合PDR）
逐实例 SP 再平均（论文表注原文），同 (B) 均值比并列打印。

用法:
    python _eval_table_iv.py [模型目录] [每组实例数=5] [起始随机种子=20001]
模型目录默认 models_Bmain50_softminmax_task_only/best（与 _eval_saved 同口径）。
"""
import sys, os, json, itertools
sys.path.insert(0, '.')
import numpy as np
import torch

import config
from agent.state_action import (get_state_dims, load_state_norm, set_norm_training,
                               CAND_W_DIM)
from train_mappo import PPOAgent, evaluate_policy, _run_rule_policy
from composite_pdr import generate_composite_pdrs

MODEL_DIR = sys.argv[1] if len(sys.argv) > 1 else \
    'models_Bmain50_softminmax_task_only/best'
N_PER = int(sys.argv[2]) if len(sys.argv) > 2 else 5
SEED0 = int(sys.argv[3]) if len(sys.argv) > 3 else 20001

assert os.path.isdir(MODEL_DIR), f'模型目录不存在: {MODEL_DIR}'
config.apply_saved_caliber(MODEL_DIR, verbose=False)


def load_agents():
    dims_now = get_state_dims()
    ck = torch.load(os.path.join(MODEL_DIR, 'state_norm.pth'),
                    map_location='cpu', weights_only=False)
    dims = ck['dims']
    assert dims == dims_now, f'维度不一致 {dims} vs {dims_now}'
    load_state_norm(ck['norm'])
    set_norm_training(False)
    ags = {}
    for name in ('task', 'machine', 'agv'):
        # 动作维度按论文式(13)(14)(16) = 5/3/3（用 CAND_W_DIM，别写死）
        a = PPOAgent(dims[name], CAND_W_DIM[name], 'cpu', name)
        a.actor.load_state_dict(torch.load(os.path.join(MODEL_DIR, f'{name}_actor.pth'),
                                           map_location='cpu', weights_only=True))
        ags[name] = a
    return ags


# 12 组网格（论文 Table IV 的 (Jnew, DDTH, U) 笛卡尔积）
GRID = list(itertools.product([100, 150, 200], [1.5, 2.0], [0.9, 0.95]))
pdrs = generate_composite_pdrs()[:10]   # 仅 R1~R10

ags = load_agents()
print(f'已载入模型: {MODEL_DIR}')

# 论文 Table IV 标题/正文："COMPARISON WITH COMPOSITE PDRS CONSIDERING NEW JOB ARRIVALS"
# —— 12 组实例只考虑【新工件到达】（Jnew/DDTH/U 三参数），不含机器故障/返工
# （那两者是 Fig.7(a)/(b) 的分图，不在 Table IV）。故关闭分项扰动开关。
# 模糊运输时间是 AGV 运输的基础物理模型（论文 III.4，始终存在），由 agv.py 的
# Fuzzy Transportation Time 实现（MAPPO_FUZZY_AMP/PROB 控制，默认 prob=0.10/amp=0.10）。
# 必须关闭本仓库旧的 DISRUPTION_VARIABLE_TRANSPORT：它把 δ 烤进【预定】运输时间，
# 既与论文"调度用预定时间、执行才加 δ"的分离机制冲突，又与新机制重复计数。
config.DISRUPTION_MACHINE_BREAKDOWN = False
config.DISRUPTION_REWORK = False
config.DISRUPTION_VARIABLE_TRANSPORT = False
print(f'  模糊运输: amp={getattr(config, "MAPPO_FUZZY_AMP", 0.0)} '
      f'prob={getattr(config, "MAPPO_FUZZY_PROB", 1.0)} '
      f'(旧 DISRUPTION_VARIABLE_TRANSPORT 已关闭，避免重复计数)')

# 表：rows = 12 组, 每组的 10 条基线 SP 均值(A) 与 均值比(B)
table_A = np.zeros((len(GRID), 10))
table_B = np.zeros((len(GRID), 10))

for gi, (Jnew, DDTH, U) in enumerate(GRID):
    config.apply_disturbance(jnew=Jnew, ddth=DDTH, utilization=U)
    seeds = [SEED0 + i for i in range(N_PER)]
    x = np.asarray(evaluate_policy(ags['task'], ags['machine'], ags['agv'], seeds),
                   dtype=np.float64)
    xm = x.mean()
    for ri, cp in enumerate(pdrs):
        y = np.asarray(_run_rule_policy(cp, seeds), dtype=np.float64)
        sp_i = (y - x) / x * 100.0
        table_A[gi, ri] = sp_i.mean()
        table_B[gi, ri] = (y.mean() - xm) / xm * 100.0
    print(f'  group {gi+1:2d} Jnew={Jnew:3d} DDTH={DDTH} U={U}: '
          f'MAPPO均TTC={xm:8.0f}  SP@R1~R10(A)='
          f'{np.round(table_A[gi],1).tolist()}')

# 输出为论文 Table IV 形态：每个 baseline 一行，12 组一列
print('\n=== Table IV 形态（行=基线 R1~R10，列=12 组，值=mean SP^X_Y %）===')
hdr = 'R\\grp | ' + ' '.join(f'J{J}_D{D}_U{U}' for (J, D, U) in GRID)
print(hdr)
for ri in range(10):
    print(f'R{ri+1:2d}   | ' + ' '.join(f'{table_A[gi,ri]:+5.1f}' for gi in range(len(GRID))))

# 汇总：是否达标（逐实例均值口径 >= 论文 14.58%）
ok = (table_A >= 14.58)
print(f'\n达标(>=14.58%) 单元格: {ok.sum()}/{len(GRID)*10}')
print(f'  每组平均达标基线数: {ok.sum(1).tolist()}')
print(f'  每条基线平均达标组数: {ok.sum(0).tolist()}')
print(f'  全网格 SP 均值(逐实例口径): {table_A.mean():.2f}%  均值比口径: {table_B.mean():.2f}%')

out = os.path.join(config.LOG_DIR, 'table_iv_sp.json')
os.makedirs(config.LOG_DIR, exist_ok=True)
with open(out, 'w', encoding='utf-8') as f:
    json.dump({'grid': GRID, 'sp_A': table_A.tolist(), 'sp_B': table_B.tolist()},
              f, indent=1)
print(f'\n已写入 {out}')
