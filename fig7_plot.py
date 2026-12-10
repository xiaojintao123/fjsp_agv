# -*- coding: utf-8 -*-
"""图：鲁棒性实验（Fig.7(a)/(b)）—— 从 logs/fig7_disturbance.json 出 PNG/SVG

每个子图两联：
  左：6 个参数组 × 10 条复合 PDR 的 mean SP 热图（带数值）
  右：每条基线在 6 组 × 10 实例上的 SP 箱线（60 个点）
SP = (TTC_PDR − TTC_MAPPO)/TTC_MAPPO × 100，>0 表示本文方法更好。
"""
import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '_pylib'))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

for fam in ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC'):
    if any(f.name == fam for f in font_manager.fontManager.ttflist):
        plt.rcParams['font.sans-serif'] = [fam]
        break
plt.rcParams['axes.unicode_minus'] = False

HERE = os.path.dirname(os.path.abspath(__file__))
GREEN = '#0E5C38'
ORANGE = '#C0504D'
BLUE = '#2F5597'

TITLES = {
    'a': ('(a) 新工件到达 + 机器故障', 'Ag / Jnew'),
    'b': ('(b) 新工件到达 + 工件返工', 'JRP / Jnew'),
}


def load():
    with open(os.path.join(HERE, 'logs', 'fig7_disturbance.json'), encoding='utf-8') as f:
        return json.load(f)


def sp_matrix(sets_d, methods):
    """返回 (组标签列表, 基线列表, SP 矩阵 [组 × 基线 × 实例])"""
    labels = list(sets_d.keys())
    base = [m for m in methods if m != 'MAPPO']
    mats = {}
    for m in base:
        rows = []
        for lab in labels:
            x = np.asarray(sets_d[lab]['MAPPO'], dtype=float)
            y = np.asarray(sets_d[lab][m], dtype=float)
            ok = x > 0
            sp = np.full_like(x, np.nan)
            sp[ok] = (y[ok] - x[ok]) / x[ok] * 100.0
            rows.append(sp)
        mats[m] = np.vstack(rows)
    return labels, base, mats


def draw(key, sets_d, methods, fname):
    labels, base, mats = sp_matrix(sets_d, methods)
    nrow, ncol = len(labels), len(base)
    heat = np.array([[np.nanmean(mats[m][i]) for m in base] for i in range(nrow)])

    fig = plt.figure(figsize=(10.6, 4.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.30)

    # ---- 左：热图 ----
    ax = fig.add_subplot(gs[0, 0])
    lo = min(0.0, float(np.nanmin(heat)))
    hi = float(np.nanmax(heat))
    # 全部为正时用单色序列（越深 = 本文方法优势越大），保留 0 附近的对比度
    im = ax.imshow(heat, cmap='YlGn', vmin=lo, vmax=hi, aspect='auto')
    ax.set_xticks(range(ncol))
    ax.set_xticklabels(base, fontsize=10)
    ax.set_yticks(range(nrow))
    ax.set_yticklabels([l.replace('/', '\n') for l in labels], fontsize=9)
    for i in range(nrow):
        for j in range(ncol):
            v = heat[i, j]
            ax.text(j, i, f'{v:.0f}', ha='center', va='center', fontsize=8.5,
                    color='white' if (v - lo) > (hi - lo) * 0.62 else '#222222')
    ax.set_title('各参数组的平均 SP (%)', fontsize=11.5, color=GREEN, pad=8)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.ax.tick_params(labelsize=8.5)

    # ---- 右：按基线的箱线 ----
    ax2 = fig.add_subplot(gs[0, 1])
    data = [mats[m][np.isfinite(mats[m])] for m in base]
    bp = ax2.boxplot(data, patch_artist=True, widths=0.62,
                     medianprops=dict(color='#222222', lw=1.1),
                     flierprops=dict(marker='o', ms=2.2, mfc=ORANGE, mec=ORANGE,
                                     alpha=0.55, lw=0),
                     whiskerprops=dict(color='#666666', lw=0.9),
                     capprops=dict(color='#666666', lw=0.9))
    for patch in bp['boxes']:
        patch.set_facecolor('#BFD9C9')
        patch.set_edgecolor('#4A7A5F')
        patch.set_linewidth(0.8)
    ax2.axhline(0, color='#999999', ls='--', lw=0.9)
    allv = np.concatenate([d for d in data])
    hi_cut = float(np.percentile(allv, 97))
    lo_cut = min(0.0, float(np.percentile(allv, 1)))
    n_out = int(np.sum(allv > hi_cut))
    ax2.set_ylim(lo_cut - 5, hi_cut * 1.12)
    ax2.set_xticks(range(1, len(base) + 1))
    ax2.set_xticklabels(base, fontsize=10)
    ax2.set_ylabel('SP (%)', fontsize=10.5)
    ax2.set_title('相对 10 条复合 PDR 的逐实例 SP', fontsize=11.5, color=GREEN, pad=8)
    ax2.grid(axis='y', alpha=0.25, lw=0.6, ls='--')
    ax2.tick_params(labelsize=9)
    for s in ('top', 'right'):
        ax2.spines[s].set_visible(False)
    mean_all = float(np.nanmean(allv))
    med_all = float(np.nanmedian(allv))
    ax2.axhline(mean_all, color=ORANGE, ls=':', lw=1.0)
    ax2.text(0.98, 0.97, f'均值 {mean_all:+.1f}%   中位数 {med_all:+.1f}%',
             transform=ax2.transAxes, ha='right', va='top', fontsize=9,
             color=ORANGE)
    ax2.text(0.98, 0.90, f'{n_out} 个点超出量程（上端截断）',
             transform=ax2.transAxes, ha='right', va='top', fontsize=8,
             color='#777777')

    title, legend = TITLES[key]
    fig.suptitle(f'Fig.7{key} {title}（{legend}，每组 10 实例）', fontsize=12.5,
                 color='#222222', y=1.0)
    for ext in ('png', 'svg'):
        p = os.path.join(HERE, f'fig7_robust_{key}.{ext}')
        fig.savefig(p, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'  fig7_robust_{key}.png/.svg   总均值 {mean_all:+.2f}%')


def main():
    d = load()
    methods = d['methods']
    for key in ('a', 'b'):
        if key not in d['results']:
            print(f'  [跳过] Fig.7({key}) 无数据')
            continue
        draw(key, d['results'][key], methods, key)


if __name__ == '__main__':
    main()
