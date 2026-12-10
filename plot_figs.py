# -*- coding: utf-8 -*-
"""出图：Fig.5（收敛曲线）与 Fig.9（动作权重热图）

读 fig5_convergence.json / fig9_weights.json，输出 300dpi PNG（同时存 SVG）。
版式对齐论文：Fig.5 三个子图 (a)(b)(c) 对应 100/150/200 工件；蓝线=5 实例均值，
红色阴影=90% 置信区间。Fig.9 三列 = 三个智能体，三行 = 三个实例。
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '_pylib'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 10
plt.rcParams['axes.linewidth'] = 0.8

BLUE, RED = '#1F5FA9', '#C0392B'
GREEN = '#0E5C38'


# --------------------------------------------------------------- Fig.5
def fig5():
    with open(os.path.join(HERE, 'fig5_convergence.json'), encoding='utf-8') as f:
        d = json.load(f)
    settings = d['settings']
    keys = ['100', '150', '200']
    fig, axes = plt.subplots(1, 3, figsize=(8.0, 2.9), sharey=False)
    for ax, k, tag in zip(axes, keys, 'abc'):
        pts = settings[k]
        ep = np.array([p['ep'] for p in pts])
        mu = np.array([p['mean'] for p in pts])
        ci = np.array([p['ci90'] for p in pts])
        ps = np.array([p['per_seed'] for p in pts])       # (n_ep, n_seed)
        for i in range(ps.shape[1]):
            ax.plot(ep, ps[:, i], color='#999999', lw=0.7, alpha=0.45,
                    label='单 seed 曲线' if i == 0 else None, zorder=1)
        ax.fill_between(ep, mu - ci, mu + ci, color=RED, alpha=0.16,
                        linewidth=0, label='90% 置信区间', zorder=2)
        ax.plot(ep, mu, color=BLUE, lw=1.7, marker='o', ms=2.6,
                mfc='white', mew=0.9, label='3 seed 均值', zorder=3)
        ax.set_title(f'({tag}) 问题设置 {tag.upper()}：Jnew={k}', fontsize=11.5,
                     color='#222222')
        ax.set_xlabel('训练轮次 episode', fontsize=10.5)
        ax.set_ylabel('总拖期成本 TTC' if tag == 'a' else '', fontsize=10.5)
        ax.grid(alpha=0.25, lw=0.6, ls='--')
        ax.set_xlim(ep.min() - 20, ep.max() + 20)
        # 单 seed 在 ep150~250 有一次策略崩塌（最高 2×10^5），用对数轴同时看清
        # "塌陷—恢复"和收敛后的平台，否则主曲线会被离群点压扁
        ax.set_yscale('log')
        ax.set_yticks([4000, 10000, 20000, 50000, 100000, 200000])
        ax.yaxis.set_major_formatter(
            matplotlib.ticker.FuncFormatter(
                lambda v, _: f'{v/1000:.0f}k' if v < 1000 else f'{v/1000:.0f}k'))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.tick_params(labelsize=10)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.annotate(f'{mu[-1]:.0f}', xy=(ep[-1], mu[-1]),
                    xytext=(-4, 8), textcoords='offset points',
                    fontsize=9.5, color=BLUE, ha='right')
    axes[0].legend(loc='upper right', fontsize=8.5, frameon=False)
    fig.tight_layout()
    for ext in ('png', 'svg'):
        p = os.path.join(HERE, f'fig5_convergence.{ext}')
        fig.savefig(p, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('  fig5_convergence.png/.svg')


# --------------------------------------------------------------- Fig.9
def fig9():
    with open(os.path.join(HERE, 'fig9_weights.json'), encoding='utf-8') as f:
        d = json.load(f)
    rules = d['rules']
    roles = ['task', 'machine', 'agv']
    cn = {'task': '任务选择智能体 (a)', 'machine': '机器选择智能体 (b)',
          'agv': 'AGV 选择智能体 (c)'}
    js = ['100', '150', '200']

    fig, axes = plt.subplots(3, 3, figsize=(8.6, 4.95))
    fig.subplots_adjust(left=0.085, right=0.95, top=0.93, bottom=0.10,
                        wspace=0.66, hspace=0.24)
    for c, role in enumerate(roles):
        heat = np.array([d['cases'][j]['agents'][role]['heat'] for j in js])
        # 统一色标（同一智能体的三行共用一个 colorbar）
        if role == 'task':
            vmin, vmax = heat.min(), heat.max()
            norm = None
        else:
            lim = max(abs(heat.min()), abs(heat.max()))
            vmin, vmax = -lim, lim
            norm = TwoSlopeNorm(vcenter=0.0, vmin=-lim, vmax=lim)
        for r, j in enumerate(js):
            ax = axes[r, c]
            im = ax.imshow(heat[r], aspect='auto', cmap='YlGnBu' if role == 'task'
                           else 'RdBu_r', norm=norm,
                           vmin=None if norm else vmin,
                           vmax=None if norm else vmax,
                           interpolation='nearest', origin='upper')
            ax.set_yticks(range(len(rules[role])))
            ax.set_yticklabels(rules[role], fontsize=10)
            ax.set_xticks([0, heat.shape[2] // 2, heat.shape[2] - 1])
            ax.set_xticklabels(['0', '50', '100'], fontsize=9)
            if r == 2:
                ax.set_xlabel('决策进度 (%)', fontsize=10)
            if r == 0:
                ax.set_title(cn[role], fontsize=11.5, color=GREEN, pad=7)
            if c == 0:
                ax.set_ylabel(f'Jnew={j}', fontsize=10)
        # 颜色条放到本列的右侧空白里（跨三行）
        p_top = axes[0, c].get_position()
        p_bot = axes[2, c].get_position()
        cax = fig.add_axes([p_top.x1 + 0.008, p_bot.y0,
                            0.011, p_top.y1 - p_bot.y0])
        cb = fig.colorbar(im, cax=cax)
        cb.ax.tick_params(labelsize=8.5)
        cb.outline.set_linewidth(0.5)
    for ext in ('png', 'svg'):
        p = os.path.join(HERE, f'fig9_heatmap.{ext}')
        fig.savefig(p, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('  fig9_heatmap.png/.svg')


if __name__ == '__main__':
    fig5()
    fig9()
    print('done')
