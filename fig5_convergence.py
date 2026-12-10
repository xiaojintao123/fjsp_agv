# -*- coding: utf-8 -*-
"""Fig.5：三种问题设置下的收敛与泛化曲线（论文 Section V-B / Fig.5）

论文口径：
  "we set three problem settings with different parameters. Each problem setting
   contains five randomly generated instances. The DNNs saved during the training
   process were evaluated on these instances... Each blue curve represents the
   mean of total tardiness costs on 5 instances, and the 90% confidence interval
   is shown shaded in red."

我们的数据来源（**不需要重训**）：训练脚本每 50 个 episode 做一次"选点评估"——
在 Table IV 的 12 格 (Jnew, DDTH, U) 上各跑 4 个独立实例（seeds 11000~11003），
把 12 格均值打印为 `[选点评估] ep XXX: 12格网格均值=... [...]`。
12 格的顺序就是 TABLE_IV_GRID = product([100,150,200],[1.5,2.0],[0.9,0.95])，
因此：
    格 0~3  -> Jnew=100
    格 4~7  -> Jnew=150
    格 8~11 -> Jnew=200
每个"问题设置"= 一个工件规模（外加 DDTH/U 两个参数各两档），与论文
"three problem settings with different parameters" 的三分图对应。

输出: fig5_convergence.json / .csv（绘图由 plot_figs.py 统一完成）
"""
import glob
import json
import os
import re

import numpy as np

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
PAT = re.compile(r'\[选点评估\]\s*ep\s*(\d+):.*?\[([0-9,\s\.]+)\]')
SEED_FILES = sorted(glob.glob(os.path.join(OUT_DIR, 'logs_P4main_s5*.out')))
BINS = [(0, 4, 100), (4, 8, 150), (8, 12, 200)]


def parse(path):
    """返回 {episode: [12 个格均值]}"""
    rows = {}
    with open(path, encoding='utf-8', errors='ignore') as f:
        for line in f:
            m = PAT.search(line)
            if not m:
                continue
            ep = int(m.group(1))
            vals = [float(x) for x in m.group(2).replace(' ', '').split(',') if x]
            if len(vals) == 12:
                rows[ep] = vals
    return rows


def main():
    seeds = {}
    for p in SEED_FILES:
        tag = os.path.basename(p).replace('logs_', '').replace('.out', '')
        seeds[tag] = parse(p)
        print(f'{p}: {len(seeds[tag])} 个评估点 '
              f'(ep {min(seeds[tag])}~{max(seeds[tag])})')
    if not seeds:
        raise SystemExit('没有解析到任何 [选点评估] 记录')

    eps = sorted(set.intersection(*[set(v) for v in seeds.values()]))
    out = {'episodes': eps, 'seeds': list(seeds), 'settings': {}}
    print(f'\n共同评估点: {eps}')

    for lo, hi, J in BINS:
        pts = []
        for ep in eps:
            # 该 episode 下所有 seed × 该规模 4 个格 = 12 个 TTC 样本
            cell = [seeds[s][ep][lo:hi] for s in seeds]
            flat = np.asarray(cell, dtype=np.float64).ravel()
            pts.append({'ep': ep, 'mean': float(flat.mean()),
                        'ci90': float(1.645 * flat.std(ddof=1) / np.sqrt(flat.size)),
                        'per_seed': [float(np.mean(c)) for c in cell]})
        out['settings'][str(J)] = pts
        print(f'Jnew={J}: ' + ' '.join(f'{p["mean"]:.0f}' for p in pts)
              + f'   (末点 CI90=±{pts[-1]["ci90"]:.0f})')

    # 首末点跌幅（论文 Fig.5 关心的"是否下降并收敛"）
    print('\n相对首个评估点的下降幅度：')
    for J, pts in out['settings'].items():
        drop = (pts[0]['mean'] - pts[-1]['mean']) / pts[0]['mean'] * 100
        print(f'  Jnew={J}: {pts[0]["mean"]:.0f} -> {pts[-1]["mean"]:.0f}  '
              f'({drop:+.1f}%)')

    p = os.path.join(OUT_DIR, 'fig5_convergence.json')
    with open(p, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(f'\n已写入 {p}')


if __name__ == '__main__':
    main()
