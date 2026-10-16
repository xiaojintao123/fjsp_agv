# -*- coding: utf-8 -*-
"""看策略输出的分布（不只是均值），判断它到底有没有学到"决定性"的映射

用法: python _probe_weights.py [检查点目录]
    （默认 config.MODEL_DIR，即 MAPPO_RUN_TAG 指向的目录；快照目录直接作为参数给）

两个要点：
  1) 口径必须与训练一致 —— 否则确定性解码 argmax 的含义会变，拿它当标尺会得出
     错误结论。这里按检查点里的 caliber.json 自动恢复。
  2) 末尾的"参考"改成**现场计算**：同一批实例、同一口径下 R9/R10 的 TTC。
     旧版本这里是两个硬编码历史值（5411 / 12988），来源与口径都没记，且与现场
     量到的值差 3 倍以上（当前口径下 R9≈18.5k），极易把人误导成"模型比固定规则
     差 3 倍"。
"""
import sys, os
sys.path.insert(0, '.')
import numpy as np
import torch
import config
from config import *
from agent.state_action import (load_state_norm, set_norm_training, get_state_dims)
from train_mappo import PPOAgent, collect_episode, _run_rule_policy
from composite_pdr import generate_composite_pdrs

MODEL_DIR = sys.argv[1] if len(sys.argv) > 1 else MODEL_DIR
config.apply_saved_caliber(MODEL_DIR, verbose=True)

# ⚠️ 必须先跑一次 get_state_dims()：_NORMS 是懒创建的，load_state_norm 只对已存在的
# 键生效，顺序反了就是**静默空操作**（策略拿到未归一化的原始特征，TTC 偏小、权重
# 分布也会失真）。实测顺序反了会让同一检查点从 16475 变成 13584。
dims_now = get_state_dims()
ck = torch.load(os.path.join(MODEL_DIR, 'state_norm.pth'), map_location='cpu', weights_only=False)
dims = ck['dims']
assert dims == dims_now, f'模型维度 {dims} 与当前状态维度 {dims_now} 不一致'
load_state_norm(ck['norm'])
set_norm_training(False)

ags = {}
for name, ad in [('task', 7), ('machine', 4), ('agv', 4)]:
    a = PPOAgent(dims[name], ad, 'cpu', name)
    a.actor.load_state_dict(torch.load(os.path.join(MODEL_DIR, f'{name}_actor.pth'),
                                       map_location='cpu', weights_only=True))
    ags[name] = a

names = {'task': ['BEWT', 'LWKR', 'CR', 'EDD', 'S/RT', 'w_TS', 'w_READY'],
         'machine': ['SURM', 'SDPT', 'SCTM', 'w_MS'],
         'agv': ['SPUT', 'SCTA', 'SCPT', 'w_AS']}

acc = {k: [] for k in ags}
PROBE_SEEDS = EVAL_SEEDS[:4]
mappo_ttc = []
for sd in PROBE_SEEDS:
    ttc, _, _, _, _, info = collect_episode(ags['task'], ags['machine'], ags['agv'],
                                            seed=sd, training=False, collect=False)
    mappo_ttc.append(ttc)
    for k in acc:
        if info['weights'][k]:
            acc[k].append(np.array(info['weights'][k]))

print('=== 策略原始输出（raw）的分布，以及sigmoid后的分布 ===')
for k in ['task', 'machine', 'agv']:
    w = np.concatenate(acc[k], axis=0)     # [N_decisions, dim]
    print(f'\n[{k}]  决策数={len(w)}')
    print(f'  {"规则":8s} {"raw均值":>9s} {"raw std":>8s} {"raw p5":>8s} {"raw p95":>8s} '
          f'| {"sig均值":>8s} {"sig p5":>8s} {"sig p95":>8s} {"sig std":>8s}')
    sig = 1 / (1 + np.exp(-w))
    for i, n in enumerate(names[k]):
        print(f'  {n:8s} {w[:, i].mean():9.3f} {w[:, i].std():8.3f} '
              f'{np.percentile(w[:, i], 5):8.3f} {np.percentile(w[:, i], 95):8.3f} '
              f'| {sig[:, i].mean():8.3f} {np.percentile(sig[:, i], 5):8.3f} '
              f'{np.percentile(sig[:, i], 95):8.3f} {sig[:, i].std():8.3f}')

# 关键：机器智能体里"SDPT权重 是否大于 其他两个之和"的比例
wm = np.concatenate(acc['machine'], axis=0)
sw = 1 / (1 + np.exp(-wm))
dp = sw[:, 1]
others = sw[:, 0] + sw[:, 2]
print(f'\n=== 机器选择：SDPT 权重 vs (SURM+SCTM) 权重 ===')
print(f'  SDPT > 其他两者之和 的决策占比: {np.mean(dp > others)*100:.1f}%')
print(f'  w_MS(强制SCTM调整) > 0.5 的占比: {np.mean(sw[:, 3] > 0.5)*100:.1f}%')
print(f'  SDPT 达到饱和(>0.9)的占比: {np.mean(dp > 0.9)*100:.1f}%')

# 对比标尺：同一批实例、同一口径下，本检查点 vs 固定复合PDR
# （旧版本这里是硬编码的 5411 / 12988，来源不明且与现场值差 3 倍以上，已删除）
print(f'\n=== 同实例同口径对比（{len(PROBE_SEEDS)} 个留出实例: {PROBE_SEEDS}）===')
print(f'  本检查点({os.path.relpath(MODEL_DIR)}): 平均={np.mean(mappo_ttc):9.0f}  '
      f'{[int(t) for t in mappo_ttc]}')
pdrs = generate_composite_pdrs()
for idx, tag in [(8, 'R9 固定 EDD+SDPT+SCTA'), (9, 'R10 固定全均衡权重')]:
    v = _run_rule_policy(pdrs[idx], PROBE_SEEDS)
    print(f'  {tag:26s}: 平均={np.mean(v):9.0f}  {[int(t) for t in v]}    '
          f'SP={np.mean((np.asarray(v) - np.asarray(mappo_ttc)) / np.asarray(mappo_ttc)) * 100:+.2f}%')
