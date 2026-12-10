# -*- coding: utf-8 -*-
"""5-seed 逐 seed 复算（论文 Table IV 口径），带基线缓存。

背景：`_tmp_table_iv_3seed.py` 把 5 个 seed 的 SP 矩阵平均后只存了 `sp_A`，
逐 seed 的 SP 丢失了，报告 §3.1/§3.4 无法给出「每个 seed 各自的成绩」。

关键优化：基线 TTC 与**模型无关** —— `_run_rule_policy` 只依赖实例 seed 和
全局 PDR 口径（`composite_pdr.PDR_READY_ONLY`，恒为 True）。所以
「12 格 × 10 基线 × N 实例」的基线 TTC 矩阵只算一次、5 个 seed 复用，
复算总耗时从「5 × (10 基线 + 1 模型)」降到「10 基线 + 5 模型」。

用法：
    python _tmp_table_iv_5seed.py <模型目录逗号分隔> [每格实例数] [起始种子]
    python _tmp_table_iv_5seed.py --cache-only          # 只算基线缓存
输出：
    logs/table_iv_5seed.json     逐 seed sp 矩阵 + 5-seed 平均 + 逐基线/逐格汇总
    logs/baseline_cache.json      基线 TTC 缓存（可复用）
"""
import sys
import os
import json
import itertools

sys.path.insert(0, '.')

import numpy as np
import torch
import config
import train_mappo as tm
import composite_pdr as cp
from agent.state_action import get_state_dims, load_state_norm, set_norm_training

GRID = list(itertools.product([100, 150, 200], [1.5, 2.0], [0.9, 0.95]))
PAPER = np.array([37.3, 58.9, 39.5, 33.5, 55.0, 32.5, 58.0, 39.0, 49.2, 78.8])
THRESH = 14.58          # 论文 Table IV 的最低 SP
CACHE = 'logs/baseline_cache.json'
OUT = 'logs/table_iv_5seed.json'

DEFAULT_MODELS = [f'models_P4main_s{s}/best' for s in (50, 51, 52, 53, 54)]


def load_model(md):
    config.apply_saved_caliber(md, verbose=False)
    dims = get_state_dims()
    ck = torch.load(f'{md}/state_norm.pth', map_location='cpu', weights_only=False)
    load_state_norm(ck['norm'])
    set_norm_training(False)
    ags = {}
    for k in ('task', 'machine', 'agv'):
        a = tm.PPOAgent(dims[k], tm.CAND_W_DIM[k], 'cpu', k)
        a.actor.load_state_dict(torch.load(f'{md}/{k}_actor.pth',
                                           map_location='cpu', weights_only=True))
        ags[k] = a
    return ags


def get_baseline_ttc(n_per, seed0, pdrs):
    """基线 TTC 矩阵 [12, 10, n_per]；命中缓存则直接读。"""
    key = f'n{n_per}_s{seed0}'
    if os.path.exists(CACHE):
        try:
            d = json.load(open(CACHE, encoding='utf-8'))
            if d.get('key') == key and 'ttc' in d:
                return np.asarray(d['ttc'], dtype=np.float64), True
        except Exception:
            pass
    ttc = np.zeros((len(GRID), len(pdrs), n_per))
    for gi, (J, D, U) in enumerate(GRID):
        config.apply_disturbance(jnew=J, ddth=D, utilization=U,
                                  breakdown=False, rework=False, transport=False)
        seeds = [seed0 + i for i in range(n_per)]
        for ri, p in enumerate(pdrs):
            ttc[gi, ri] = tm._run_rule_policy(p, seeds)
        print(f'  基线格{gi+1}/12 (J={J} D={D} U={U}) 完成', flush=True)
    json.dump({'key': key, 'ttc': ttc.tolist()},
              open(CACHE, 'w', encoding='utf-8'), ensure_ascii=False)
    return ttc, False


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    models = args[0].split(',') if args else DEFAULT_MODELS
    n_per = int(args[1]) if len(args) > 1 else 5
    seed0 = int(args[2]) if len(args) > 2 else 20001

    pdrs = cp.generate_composite_pdrs()[:10]
    print(f'模型 {len(models)} 个 | 每格 {n_per} 实例 | 起始 seed {seed0}', flush=True)

    print('== 计算基线 TTC（与模型无关，只需一次）==', flush=True)
    bttc, cached = get_baseline_ttc(n_per, seed0, pdrs)
    if cached:
        print('  命中基线缓存，直接复用', flush=True)

    per_seed = []
    for md in models:
        ags = load_model(md)
        A = np.zeros((len(GRID), 10))
        for gi, (J, D, U) in enumerate(GRID):
            config.apply_disturbance(jnew=J, ddth=D, utilization=U,
                                      breakdown=False, rework=False, transport=False)
            seeds = [seed0 + i for i in range(n_per)]
            x = np.asarray(tm.evaluate_policy(ags['task'], ags['machine'],
                                              ags['agv'], seeds), dtype=np.float64)
            y = bttc[gi]                              # [10, n_per]
            A[gi] = (((y - x[None, :]) / x[None, :]) * 100.0).mean(axis=1)
        per_seed.append(A)
        print(f'{md}: 全网格 SP {A.mean():.2f}%  达标 '
              f'{int((A >= THRESH).sum())}/{A.size}', flush=True)

    per_seed = np.stack(per_seed)                 # [S, 12, 10]
    A = per_seed.mean(axis=0)                     # [12, 10]
    m = A.mean(axis=0)                           # 逐基线 12 格均值
    g = A.mean(axis=1)                           # 逐格 12 基线均值

    print(f'\n=== {len(models)} seed 平均 ===')
    print(f'全网格 SP 均值 = {A.mean():.2f}%   达标单元格 '
          f'{int((A >= THRESH).sum())}/{A.size}   论文 46.13% / 120/120')
    print(f'逐基线 std {m.std(ddof=1):.2f}  (论文 {PAPER.std(ddof=1):.2f})')
    print(f'逐基线 max/min {m.max() / m.min():.2f}x  '
          f'(论文 {PAPER.max() / PAPER.min():.2f}x)')
    print(f'12 格 SP 范围 {g.min():.1f} ~ {g.max():.1f}  中位 {np.median(g):.1f}')
    print('\n基线  our   paper(第1组)   差')
    for i in range(10):
        print(f'R{i+1:<3d} {m[i]:7.1f}  {PAPER[i]:9.1f}  {m[i] - PAPER[i]:+7.1f}')

    print('\n逐 seed 全网格 SP:')
    for i, md in enumerate(models):
        print(f'  {md:28s} {per_seed[i].mean():7.2f}%  达标 '
              f'{int((per_seed[i] >= THRESH).sum())}/{per_seed[i].size}')

    json.dump({
        'seeds': models,
        'per_seed_sp': per_seed.tolist(),          # [S, 12, 10]
        'sp_A': A.tolist(),                        # [12, 10] 5-seed 平均
        'per_baseline': m.tolist(),
        'per_grid': g.tolist(),
        'n_per': n_per, 'seed0': seed0,
    }, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False)
    print(f'\n已写入 {OUT}')


if __name__ == '__main__':
    main()
