# -*- coding: utf-8 -*-
"""用已保存的模型跑一遍"论文口径"的对比表（不需要重新训练）

论文 Li et al. 2025 的对比指标（式(26)）：
    SP^X_Y = (TTC_Y - TTC_X) / TTC_X * 100%
其中 X = 本方法(MAPPO)，Y = 某个基线；SP 越大表示本方法越好。

本脚本对 EVAL_SEEDS（8 个留出实例）分别评估：
  - MAPPO：models/ 里保存的 3 个 actor（确定性策略）
  - R1~R10：composite_pdr 的10条复合PDR（论文 Table IV 的对比对象）
  - 5 条单规则：任务规则 one-hot + 机器/AGV 等权
所有基线都走 decode_*，和 DRL 处在同一个动作空间（见 composite_pdr.py 的说明）。

用法: python _eval_saved.py [fast|all] [检查点目录]
    fast = MAPPO + R1~R10（默认）
    all  = 再加 5 条单规则
结果同时写入 <LOG_DIR>/baseline_eval.json。

口径一致性（重要）：MAPPO 的确定性动作 argmax(logits) 取决于 SCORE_AGG /
SIGMOID_SCOPE / 候选集口径，R1~R10 也走 decode_* 这同一条路，所以评估必须用
**训练时**的口径。这里默认按检查点里的 caliber.json 自动恢复（没有就保持
config 现值 = 旧行为）。指定检查点目录时建议同时给 MAPPO_RUN_TAG，把结果写到
独立日志目录，避免覆盖 logs/baseline_eval.json。

    set MAPPO_RUN_TAG=tab4_ep450
    python _eval_saved.py fast models_legacy650_softminmax_dis_v2/ep450
"""
import sys
import os
import json
sys.path.insert(0, '.')
import numpy as np
import torch

import config
from config import EVAL_SEEDS, MODEL_DIR, LOG_DIR
from agent.state_action import get_state_dims, load_state_norm, set_norm_training
from train_mappo import PPOAgent, evaluate_policy, _run_rule_policy
from composite_pdr import generate_composite_pdrs, generate_single_pdrs

MODE = sys.argv[1] if len(sys.argv) > 1 else 'fast'
# 可选：指定检查点目录（默认 config.MODEL_DIR）。快照目录用这个，不要再设 MAPPO_RUN_TAG
# 去指模型路径，否则 LOG_DIR 也会跟着跑到不存在的目录。
MODEL_DIR = sys.argv[2] if len(sys.argv) > 2 else MODEL_DIR

# 口径必须与训练一致：优先按检查点里的 caliber.json 恢复
CAL = config.apply_saved_caliber(MODEL_DIR, verbose=True)

# 打印口径摘要：模型必须用它**训练时**的 SCORE_AGG / 候选集口径来评估，
# 否则确定性动作（argmax(logits)）的含义就变了，数字不可比。
print('=== 评估口径 ===')
print(f'  模型目录       : {os.path.relpath(MODEL_DIR)}'
      f'   (MAPPO_RUN_TAG={os.environ.get("MAPPO_RUN_TAG", "") or "(空)"})')
print(f'  日志目录       : {os.path.relpath(LOG_DIR)}')
print(f'  SCORE_AGG      : {config.SCORE_AGG}'
      f'   (MAPPO_SCORE_AGG={os.environ.get("MAPPO_SCORE_AGG", "(默认)")})')
print(f'  任务候选集      : '
      f'{"只含可立即取料(论文口径)" if config.TASK_CANDIDATES_READY_ONLY else "全池(旧口径)"}')
print(f'  留出实例       : {EVAL_SEEDS}\n')


def load_agents():
    """装载归一化统计量 + 三个 actor

    ⚠️ 顺序很重要：agent.state_action 的 _NORMS 是**懒创建**的（get_norm 在
    build_*_state 里第一次调用时才建）。load_state_norm 只对已存在的 _NORMS 键
    生效，如果先 load 后建状态，它就是静默空操作，策略会拿到**未归一化的原始
    特征**（且 count<WARMUP 时 RunningNorm 直接返回原值），评估结果完全不可信。
    所以这里先跑一次 get_state_dims()（它会 build 三个状态，把 _NORMS 建全）。
    """
    dims_now = get_state_dims()
    ck = torch.load(os.path.join(MODEL_DIR, 'state_norm.pth'),
                    map_location='cpu', weights_only=False)
    dims = ck['dims']
    assert dims == dims_now, f'模型维度 {dims} 与当前状态维度 {dims_now} 不一致'
    load_state_norm(ck['norm'])
    set_norm_training(False)          # 评估：冻结状态归一化统计量
    ags = {}
    for name, ad in [('task', 6), ('machine', 4), ('agv', 4)]:   # 论文动作维度 6/4/4
        a = PPOAgent(dims[name], ad, 'cpu', name)
        a.actor.load_state_dict(torch.load(os.path.join(MODEL_DIR, f'{name}_actor.pth'),
                                           map_location='cpu', weights_only=True))
        ags[name] = a
    return ags, dims


res = {}
ags, dims = load_agents()
print(f'已载入模型: dims={dims}')

ttcs = evaluate_policy(ags['task'], ags['machine'], ags['agv'], EVAL_SEEDS)
res['MAPPO'] = ttcs
print(f'MAPPO: 平均={np.mean(ttcs):9.0f}  各实例={[int(t) for t in ttcs]}')

print('\n-- 复合PDR R1~R10（论文 Table IV 的对比对象）--')
all_pdrs = generate_composite_pdrs()
for i, cp in enumerate(all_pdrs):
    v = _run_rule_policy(cp, EVAL_SEEDS)
    res[f'R{i+1}'] = v
    tag = '' if i < 10 else '   [非论文口径：当前口径下与 R1/R3 重合，见 composite_pdr.py]'
    print(f'  R{i+1:2d}: 平均={np.mean(v):9.0f}  各实例={[int(t) for t in v]}{tag}')

if MODE == 'all':
    print('\n-- 单规则（任务one-hot + 机器/AGV等权）--')
    for name, cp in generate_single_pdrs().items():
        v = _run_rule_policy(cp, EVAL_SEEDS)
        res[name] = v
        print(f'  {name:6s}: 平均={np.mean(v):9.0f}')

# ============ 论文口径 SP（式(26)）============
#
# ⚠️ 两种统计量，必须分清（论文用的是前者）：
#   (A) 逐实例 SP 再平均 —— 论文 Table IV 原文："each number represents the mean of
#       the corresponding 5 SP^X_Y"，Fig.7 也是"mean, standard deviation, median"。
#       SP_i = (TTC_Y,i - TTC_X,i)/TTC_X,i
#   (B) 先对实例取 TTC 平均、再算 SP —— 更严（会被最差实例主导）。
# 这里以 (A) 为判定依据，(B) 作为并列的严格要求一起打印。
PAPER_SP_MIN = 14.58      # 论文 Table IV：本方法对复合PDR的最低提升
PAPER_SP_TYP = 20.0       # 论文正文："most exceeding 20%"

x_arr = np.asarray(res['MAPPO'], dtype=np.float64)
x = float(x_arr.mean())
paper = {k: np.asarray(v, dtype=np.float64)
         for k, v in res.items() if k.startswith('R') and int(k[1:]) <= 10}

print(f'\n=== 论文口径 SP = (TTC_Y - TTC_X)/TTC_X * 100%   X = MAPPO(均值 {x:.0f}) ===')
print(f'  {"基线":5s} {"TTC均值":>9s} | {"(A)逐实例SP均值":>15s} {"±std":>7s} {"中位":>7s} '
      f'| {"(B)均值比":>9s}')
rows = []
for k, v in sorted(paper.items(), key=lambda kv: kv[1].mean()):
    sp_i = (v - x_arr) / x_arr * 100.0
    sp_a, sd_a, md_a = sp_i.mean(), sp_i.std(), float(np.median(sp_i))
    sp_b = (v.mean() - x) / x * 100.0
    rows.append((k, float(v.mean()), sp_a, sp_b, sp_i))
    print(f'  {k:5s} {v.mean():9.0f} | {sp_a:+14.2f}% {sd_a:7.2f} {md_a:+7.2f} '
          f'| {sp_b:+8.2f}%')

n_ok = sum(1 for r in rows if r[2] >= PAPER_SP_MIN)
n_typ = sum(1 for r in rows if r[2] >= PAPER_SP_TYP)
n_ok_b = sum(1 for r in rows if r[3] >= PAPER_SP_MIN)
print(f'\n  论文要求：对**每一条**复合PDR 的 SP >= {PAPER_SP_MIN}%（多数 > {PAPER_SP_TYP}%）')
print(f'  (A) 逐实例SP均值口径：达标 {n_ok}/{len(rows)} 条（>=20% 的有 {n_typ} 条）')
print(f'  (B) 均值比口径（更严）  ：达标 {n_ok_b}/{len(rows)} 条')
worst = min(rows, key=lambda r: r[2])
print(f'  最紧的一条：vs {worst[0]}  (A)={worst[2]:+.2f}%  (B)={worst[3]:+.2f}%'
      f'   逐实例 SP={np.round(worst[4], 2).tolist()}')
best_y, worst_y = rows[0][1], rows[-1][1]
print(f'  标尺可信度：最强基线 {best_y:.0f} / 最弱基线 {worst_y:.0f} '
      f'= 离散度 {worst_y / best_y:.2f}x（论文 Table IV 15%~118% -> 约 2.18x）')

os.makedirs(LOG_DIR, exist_ok=True)
with open(os.path.join(LOG_DIR, 'baseline_eval.json'), 'w', encoding='utf-8') as f:
    json.dump({k: [float(t) for t in v] for k, v in res.items()}, f, indent=1,
              ensure_ascii=False)
print(f'\n已写入 {os.path.join(LOG_DIR, "baseline_eval.json")}')
