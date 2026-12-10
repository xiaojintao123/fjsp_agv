# -*- coding: utf-8 -*-
"""按论文 Table IV / Table S-III 的 12 组实例矩阵做逐格校验。

论文 Table IV 的实例网格（正文 Section V + 补充材料 F-2）：
    (Jnew, DDTH, U) = {100,150,200} x {1.5,2} x {0.9,0.95}，共 12 组，每组 5 个实例。
每格报的是 SP^X_Y（X=本方法, Y=复合PDR R1~R10）在 5 个实例上的 mean/std，
Table S-III 给的就是这套 mean/std（保留一位小数）。

本脚本：
  1) 按检查点里的 caliber.json 恢复训练口径（否则 argmax 的含义会变）；
  2) 逐格设置 Jnew / DDTH / U（**不启用**故障/返工/模糊运输，Table IV 只有新工件到达）；
  3) 在该格 5 个实例上分别评估 MAPPO 与 R1~R10，逐实例算 SP 再取 mean/std；
  4) 与 Table S-III 的目标值逐格对比，输出 |Δmean| 统计。

用法:
    python _tab4_matrix.py models_paper600_strictG600/best
    python _tab4_matrix.py models_xxx --seeds 5 --seed-base 30000
    python _tab4_matrix.py models_xxx --cells 100,1.5,0.9 --seeds 1   # 冒烟
"""
import sys
import os
import json
import argparse

sys.path.insert(0, '.')
import numpy as np
import torch

import config

ap = argparse.ArgumentParser()
ap.add_argument('model_dir')
ap.add_argument('--seeds', type=int, default=5, help='每组实例个数（论文 5）')
ap.add_argument('--seed-base', type=int, default=30000,
                help='实例种子起点（与训练 0..N、留出 10001+、选点 11000+、Fig.7 20001+ 都不重叠）')
ap.add_argument('--cells', default=None,
                help='只跑指定格子，格式 "100,1.5,0.9;200,2,0.95"（默认 12 格全跑）')
ap.add_argument('--out', default=None, help='结果 JSON 路径（默认 logs/tableS3_<tag>.json）')
args = ap.parse_args()

# ============ 论文 Table S-III 目标值（mean/std，来自补充材料 F-2）============
# 每行 10 个 (mean, std)，对应 R1~R10。
_TARGET_RAW = {
    (100, 1.5, 0.9): [(37.3, 13.3), (58.9, 15.4), (39.5, 7.1), (33.5, 8.7), (55.0, 13.5),
                      (32.5, 8.4), (58.0, 16.7), (39.0, 14.3), (49.2, 8.2), (78.8, 13.6)],
    (100, 1.5, 0.95): [(14.6, 8.2), (28.0, 16.3), (24.9, 7.9), (15.8, 8.1), (29.1, 8.3),
                       (17.0, 8.4), (27.3, 11.7), (25.7, 10.9), (29.8, 10.8), (55.4, 24.4)],
    (100, 2, 0.9): [(37.5, 38.2), (56.6, 39.0), (43.9, 38.5), (24.8, 23.0), (40.8, 27.6),
                    (23.0, 15.4), (41.1, 34.8), (33.8, 31.0), (45.8, 34.4), (71.1, 45.0)],
    (100, 2, 0.95): [(30.5, 12.4), (58.1, 40.8), (46.9, 45.3), (19.3, 10.6), (45.1, 21.4),
                     (25.5, 27.8), (47.6, 26.1), (34.4, 26.8), (40.8, 24.2), (60.6, 24.8)],
    (150, 1.5, 0.9): [(35.7, 21.0), (63.0, 42.5), (45.6, 28.7), (29.3, 18.3), (50.6, 28.1),
                      (26.8, 10.9), (66.1, 34.3), (40.2, 17.4), (52.3, 30.5), (82.7, 36.4)],
    (150, 1.5, 0.95): [(22.6, 11.0), (43.5, 19.3), (25.9, 10.5), (20.6, 14.1), (32.8, 18.1),
                       (19.0, 11.4), (32.4, 14.8), (23.8, 12.4), (34.7, 13.1), (55.7, 23.6)],
    (150, 2, 0.9): [(50.5, 19.7), (96.2, 52.8), (77.6, 53.8), (43.0, 30.1), (74.2, 26.9),
                    (41.3, 24.5), (75.6, 53.2), (58.6, 29.8), (67.5, 40.4), (117.9, 61.7)],
    (150, 2, 0.95): [(46.1, 36.9), (76.7, 48.5), (70.2, 61.4), (32.3, 22.9), (66.0, 39.5),
                     (29.7, 26.8), (62.0, 50.7), (72.5, 63.4), (54.7, 29.5), (113.5, 56.4)],
    (200, 1.5, 0.9): [(44.6, 27.2), (71.4, 46.8), (42.8, 27.5), (30.4, 16.7), (64.5, 36.6),
                      (33.8, 24.3), (69.6, 38.8), (52.0, 41.4), (56.9, 28.8), (102.5, 61.8)],
    (200, 1.5, 0.95): [(32.5, 13.8), (50.3, 13.0), (38.5, 14.6), (28.5, 10.7), (47.6, 15.0),
                       (29.1, 11.7), (49.5, 14.9), (39.1, 19.1), (46.2, 16.5), (68.5, 10.0)],
    (200, 2, 0.9): [(19.0, 7.4), (45.6, 19.2), (38.3, 16.2), (19.8, 7.7), (45.8, 24.0),
                    (17.2, 8.9), (45.8, 21.9), (36.3, 12.8), (34.3, 7.9), (71.8, 18.2)],
    (200, 2, 0.95): [(31.8, 22.7), (62.6, 37.1), (39.8, 28.4), (28.0, 13.9), (55.1, 25.2),
                     (24.9, 17.0), (48.9, 25.8), (37.8, 19.0), (49.4, 26.8), (79.4, 46.2)],
}
TARGET = {k: {'mean': np.array([t[0] for t in v]), 'std': np.array([t[1] for t in v])}
          for k, v in _TARGET_RAW.items()}

# ============ 口径恢复（必须早于任何 env / PPOAgent 构造）============
CAL = config.apply_saved_caliber(args.model_dir, verbose=True)
# 训练可以用 softminmax（梯度活），**报数一律用硬 Min-Max**（论文式(18)），
# 否则同一批策略在两套归一化下的 argmax 会分叉、数字不可比。
config.SCORE_AGG = 'minmax'

from agent.state_action import get_state_dims, load_state_norm, set_norm_training  # noqa: E402
from train_mappo import PPOAgent, evaluate_policy, _run_rule_policy            # noqa: E402
from composite_pdr import generate_composite_pdrs                              # noqa: E402


def load_agents(model_dir):
    """装载顺序与 _eval_saved.py 一致：先建 state（懒创建归一化）再 load"""
    dims_now = get_state_dims()
    ck = torch.load(os.path.join(model_dir, 'state_norm.pth'),
                    map_location='cpu', weights_only=False)
    assert ck['dims'] == dims_now, f'模型维度 {ck["dims"]} != 当前 {dims_now}'
    load_state_norm(ck['norm'])
    set_norm_training(False)
    ags = {}
    for name, ad in [('task', 6), ('machine', 4), ('agv', 4)]:   # 论文动作维度 6/4/4
        a = PPOAgent(dims_now[name], ad, 'cpu', name)
        a.actor.load_state_dict(torch.load(os.path.join(model_dir, f'{name}_actor.pth'),
                                          map_location='cpu', weights_only=True))
        ags[name] = a
    return ags


def set_cell(jnew, ddth, util):
    """只改实例生成参数：Jnew 固定、DDTH 档、U 档（不启用故障/返工/模糊运输）"""
    config.DYNAMIC_JOBS_MIN = config.DYNAMIC_JOBS_MAX = config.DYNAMIC_JOBS_TOTAL = int(jnew)
    config.DDT_MAX = float(ddth)
    config.WORKSHOP_UTILIZATION = float(util)
    config.ARRIVAL_INTERVAL_MEAN = config._mtba(util)
    config.ENABLE_DYNAMIC_ARRIVAL = True
    config.ENABLE_DISRUPTIONS = False


cells = sorted(TARGET)
if args.cells:
    want = set()
    for chunk in args.cells.split(';'):
        j, d, u = (float(x) for x in chunk.split(','))
        want.add((int(j), d, u))
    cells = [c for c in cells if c in want]

ags = load_agents(args.model_dir)
pdrs = generate_composite_pdrs()[:10]
tag = os.path.basename(os.path.normpath(args.model_dir))
OUT = args.out or os.path.join('logs', f'tableS3_{tag}.json')

rows, all_delta = [], []
print(f'\n=== Table S-III 逐格校验  模型={args.model_dir}  每格 {args.seeds} 实例 ===')
for ci, cell in enumerate(cells):
    jnew, ddth, util = cell
    set_cell(jnew, ddth, util)
    seeds = [args.seed_base + ci * 100 + i for i in range(args.seeds)]
    x = np.asarray(evaluate_policy(ags['task'], ags['machine'], ags['agv'], seeds),
                   dtype=np.float64)
    sp_mean, sp_std = [], []
    for cp in pdrs:
        y = np.asarray(_run_rule_policy(cp, seeds), dtype=np.float64)
        sp_i = (y - x) / x * 100.0
        sp_mean.append(sp_i.mean())
        sp_std.append(sp_i.std())
    sp_mean, sp_std = np.array(sp_mean), np.array(sp_std)
    tgt = TARGET[cell]
    delta = sp_mean - tgt['mean']
    all_delta.extend(delta.tolist())
    rows.append({'Jnew': jnew, 'DDTH': ddth, 'U': util, 'seeds': seeds,
                 'mappo_ttc': x.tolist(),
                 'sp_mean': sp_mean.tolist(), 'sp_std': sp_std.tolist(),
                 'target_mean': tgt['mean'].tolist(), 'target_std': tgt['std'].tolist(),
                 'delta_mean': delta.tolist()})
    print(f'\n[Jnew={jnew} DDTH={ddth} U={util}] MAPPO TTC 均值={x.mean():.0f}  '
          f'实例={[int(v) for v in x]}')
    print('  ' + ' '.join(f'{f"R{i+1}":>13s}' for i in range(10)))
    print('  ' + ' '.join(f'{v:6.1f}/{s:5.1f}vs{t:5.1f}'.rjust(13) for v, s, t
                          in zip(sp_mean, sp_std, tgt['mean'])))

d = np.abs(np.array(all_delta))
print(f'\n=== 逐格偏差（ours - Table S-III，单位 pp）===')
print(f'  |Δmean| 平均={d.mean():.2f}  中位={np.median(d):.2f}  '
      f'≤3pp {int((d <= 3).sum())}/{d.size}  ≤5pp {int((d <= 5).sum())}/{d.size}  '
      f'≤10pp {int((d <= 10).sum())}/{d.size}')
print(f'  系统性偏差 ours-论文 = {np.mean(all_delta):+.2f} pp')

os.makedirs(os.path.dirname(OUT) or '.', exist_ok=True)
with open(OUT, 'w', encoding='utf-8') as f:
    json.dump({'model': args.model_dir, 'caliber': {k: str(v) for k, v in CAL.items()},
               'seeds_per_cell': args.seeds, 'seed_base': args.seed_base,
               'rows': rows}, f, ensure_ascii=False, indent=1)
print(f'\n已写入 {OUT}')
