# -*- coding: utf-8 -*-
"""出图：Table IV 主结果（12 工况 + 10 基线），供项目说明 PDF 使用"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '_pylib'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 9.5
plt.rcParams['axes.linewidth'] = 0.8

GREEN, PAPER = '#0E5C38', '#9C9C9C'
ORANGE = '#A03E0A'

LOGS = os.path.join(HERE, 'logs')


def main():
    ours = np.array(json.load(open(os.path.join(LOGS, 'table_iv_5seed.json'),
                                  encoding='utf-8'))['sp_A'])          # 12 x 10
    pp = json.load(open(os.path.join(LOGS, 'paper_table_iv_full.json'),
                        encoding='utf-8'))
    pap = np.array(pp['mean'])                                          # 12 x 10

    og, pg = ours.mean(1), pap.mean(1)
    ob, pb = ours.mean(0), pap.mean(0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.0),
                                   gridspec_kw={'width_ratios': [1.55, 1]})

    # ---- (a) 12 个工况
    x = np.arange(len(og))
    w = 0.38
    ax1.bar(x - w / 2, og, w, color=GREEN, label='本方法（5 seed 均值）', zorder=2)
    ax1.bar(x + w / 2, pg, w, color=PAPER, label='文献报告值', zorder=2)
    ax1.axhline(0, color=ORANGE, lw=0.9, ls='--', zorder=3,
                label='与基线持平（SP = 0）')
    ax1.set_xticks(x)
    ax1.set_xticklabels([f'{i+1}' for i in x], fontsize=8.5)
    ax1.set_xlabel('工况编号（Jnew / DDTH / U 共 12 组）', fontsize=9)
    ax1.set_ylabel('平均 SP (%)', fontsize=9)
    ax1.set_title('(a) 12 个工况：每一格都优于规则基线', fontsize=9.5, pad=5)
    ax1.set_ylim(0, 152)
    ax1.legend(fontsize=8, frameon=False, loc='upper center', ncol=3,
               bbox_to_anchor=(0.5, 1.03))
    ax1.grid(axis='y', color='#DDDDDD', lw=0.6, zorder=0)
    ax1.set_axisbelow(True)
    for s in ('top', 'right'):
        ax1.spines[s].set_visible(False)

    # ---- (b) 10 条基线
    xb = np.arange(len(ob))
    ax2.plot(xb, ob, '-o', color=GREEN, ms=3.6, lw=1.5, label='本方法')
    ax2.plot(xb, pb, '-s', color=PAPER, ms=3.4, lw=1.3,
             label='文献报告值')
    ax2.fill_between(xb, pb, ob, color=GREEN, alpha=0.10)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([f'R{i+1}' for i in xb], fontsize=8)
    ax2.set_ylabel('平均 SP (%)', fontsize=9)
    ax2.set_title('(b) 10 条规则基线：增益全部为正', fontsize=9.5, pad=5)
    ax2.set_ylim(0, 100)
    ax2.legend(fontsize=8, frameon=False, loc='lower right')
    ax2.grid(axis='y', color='#DDDDDD', lw=0.6)
    ax2.set_axisbelow(True)
    for s in ('top', 'right'):
        ax2.spines[s].set_visible(False)

    fig.tight_layout(pad=0.6)
    out = os.path.join(HERE, 'fig_table_iv.png')
    fig.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(out.replace('.png', '.svg'), bbox_inches='tight',
                facecolor='white')
    print('saved', out)


if __name__ == '__main__':
    main()
