# -*- coding: utf-8 -*-
"""Fig.7：扰动事件下与复合PDR 的对比（论文 Section V-C 3) 附近）

论文 Fig.7 "Comparison with composite PDRs under various disturbance"：
  (a) 新工件到达 + 机器故障        —— 六组参数 (Ag, Jnew)
  (b) 新工件到达 + 工件返工        —— 六组参数 (JRP, Jnew)
  (c) 新工件到达 + 模糊运输时间    —— 三组参数 (Jnew)
原文："Fig. 7(a) is presented in six sets of parameters (Ag/Jnew). Fig. 7(b) is
presented in six sets of parameters (JRP/Jnew). And Fig. 7(c) is presented in
three sets of parameters (Jnew). Each set contains 10 randomly generated instances."
图上每个 (方法, 参数组) 是一个 SP^X_Y 的箱线图（X = 本方法，Y = 复合PDR），
并在图上标注 mean / std / median。

本脚本：
  1) 按参数组调用 config.apply_disturbance(...)（必须在 ShopEnv 构造前——env 在
     构造时把 config 的属性整份拷贝成 self.cfg）；
  2) 每个实例上跑 MAPPO（确定性）与 R1~R10 复合PDR，得到逐实例 SP；
  3) 打印每个参数组的 mean/std/median 表，并把逐实例 SP 与箱线图写成
     logs/fig7_disturbance.json / logs/fig7_{a,b,c}.svg。

注意（复现口径）：论文说"考虑扰动事件时所有方法都重新训练过"。本脚本直接加载
MODEL_DIR 的权重；若该权重是在**无扰动**下训练的，结果要按此解释（脚本会打印
提示）。要严格对齐需要先用扰动开启的训练跑一遍 MAPPO。

用法:
    python _fig7_disturbance.py --instances 2 --sets a          # 冒烟
    python _fig7_disturbance.py                                # 论文口径（150 实例）
    python _fig7_disturbance.py --methods MAPPO,R1,R8,R9,R10   # 少跑几条基线
    python _fig7_disturbance.py --model-dir models_xxx         # 指定检查点

口径一致性（重要）：MAPPO 的确定性动作 argmax(logits) 的含义取决于
SCORE_AGG / SIGMOID_SCOPE / 候选集（TASK_CANDIDATES_READY_ONLY）/ 释放协议，
所有基线（R1~R10）也都走 decode_* 这同一条路。所以评估**必须**用训练时的口径，
否则数字不可比。默认 --caliber auto = 若 models_*/caliber.json 存在就按它恢复
（_train_caliber.py 保存的），否则保持 config 现值（= 旧行为）。
"""
import sys
import os
import json
import argparse

sys.path.insert(0, '.')
os.environ.setdefault('MAPPO_STRICT', '1')   # strict 检查点（见 _eval_kit.py）
import numpy as np
import torch

import config
from config import EVAL_SEEDS, MODEL_DIR, LOG_DIR
from agent.state_action import get_state_dims, load_state_norm, set_norm_training
import train_mappo as tm
from train_mappo import PPOAgent, evaluate_policy, _run_rule_policy
from composite_pdr import generate_composite_pdrs
from _ablate_decode import load_agents
from env.shop_env import ShopEnv

# 论文 Section V-A 2)：Jnew ∈ {100, 150, 200}；Ag ∈ {0.025, 0.05}；JRP ∈ {0.03, 0.06}
JNEWS = [100, 150, 200]
AGS = [0.025, 0.05]
JRPS = [0.03, 0.06]

FIGS = {
    'a': dict(title='(a) new job arrivals + machine breakdowns',
              legend='Ag/Jnew',
              sets=[dict(Ag=ag, jnew=jn, breakdown=True, rework=False, transport=False)
                    for ag in AGS for jn in JNEWS]),
    'b': dict(title='(b) new job arrivals + job reworks',
              legend='JRP/Jnew',
              sets=[dict(JRP=jrp, jnew=jn, breakdown=False, rework=True, transport=False)
                    for jrp in JRPS for jn in JNEWS]),
    'c': dict(title='(c) new job arrivals + fuzzy transportation time',
              legend='Jnew',
              sets=[dict(jnew=jn, breakdown=False, rework=False, transport=True)
                    for jn in JNEWS]),
}

SET_COLORS = ['#1f77b4', '#d62728', '#2ca02c', '#ff7f0e', '#9467bd', '#8c564b']


def set_label(s):
    if 'Ag' in s:
        return f'Ag={s["Ag"]}/J={s["jnew"]}'
    if 'JRP' in s:
        return f'JRP={s["JRP"]}/J={s["jnew"]}'
    return f'J={s["jnew"]}'


def instance_seeds(n):
    """测试实例种子：与训练(0..MAX_EPISODES)/留出(EVAL_SEEDS)都不重叠"""
    base = 20001
    return [base + i for i in range(n)]


def box_svg(path, title, series, width=980, height=420, pad=80):
    """series: [(参数组标签, 方法名, 逐实例SP数组, 颜色)] —— 按方法分组画箱线图"""
    methods = []
    for _, m, _, _ in series:
        if m not in methods:
            methods.append(m)
    allv = np.concatenate([v for _, _, v, _ in series]) if series else np.array([0.0])
    y0, y1 = float(allv.min()), float(allv.max())
    if y1 - y0 < 1e-6:
        y1 = y0 + 1.0
    y0 -= (y1 - y0) * 0.08
    y1 += (y1 - y0) * 0.08
    sets = []
    for s, _, _, c in series:
        if s not in sets:
            sets.append(s)

    def sy(v):
        return height - pad - (v - y0) / (y1 - y0) * (height - 2 * pad)

    w = (width - 2 * pad) / max(len(methods), 1)
    bw = w * 0.8 / max(len(sets), 1)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
             f'<rect width="{width}" height="{height}" fill="white"/>',
             f'<text x="{width / 2}" y="30" text-anchor="middle" font-size="17">{title}</text>',
             f'<text x="{width / 2}" y="52" text-anchor="middle" font-size="12" '
             f'fill="#666">SP^X_Y (%)  X=proposed, Y=composite PDR; box = 10 instances</text>']
    # y 轴刻度
    for i in range(6):
        v = y0 + (y1 - y0) * i / 5
        parts.append(f'<line x1="{pad}" y1="{sy(v):.1f}" x2="{width - pad}" y2="{sy(v):.1f}" '
                     f'stroke="#eee"/>')
        parts.append(f'<text x="{pad - 8}" y="{sy(v) + 4:.1f}" text-anchor="end" '
                     f'font-size="11">{v:.0f}</text>')
    parts.append(f'<line x1="{pad}" y1="{sy(0):.1f}" x2="{width - pad}" y2="{sy(0):.1f}" '
                 f'stroke="#999" stroke-dasharray="4 3"/>')
    for mi, m in enumerate(methods):
        xc = pad + w * (mi + 0.5)
        parts.append(f'<text x="{xc:.1f}" y="{height - pad + 28}" text-anchor="middle" '
                     f'font-size="12">{m}</text>')
        for si, s in enumerate(sets):
            vals = [v for ss, mm, v, _ in series if ss == s and mm == m]
            if not vals:
                continue
            v = np.asarray(vals[0], dtype=float)
            c = [cc for ss, _, _, cc in series if ss == s][0]
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            lo, hi = v.min(), v.max()
            x0 = xc - (len(sets) * bw) / 2 + si * bw
            parts.append(f'<rect x="{x0:.1f}" y="{sy(q3):.1f}" width="{bw * 0.85:.1f}" '
                         f'height="{abs(sy(q1) - sy(q3)):.1f}" fill="{c}" fill-opacity="0.35" '
                         f'stroke="{c}"/>')
            parts.append(f'<line x1="{x0:.1f}" y1="{sy(med):.1f}" '
                         f'x2="{x0 + bw * 0.85:.1f}" y2="{sy(med):.1f}" stroke="{c}" '
                         f'stroke-width="2"/>')
            parts.append(f'<line x1="{x0 + bw * 0.42:.1f}" y1="{sy(lo):.1f}" '
                         f'x2="{x0 + bw * 0.42:.1f}" y2="{sy(hi):.1f}" stroke="{c}"/>')
    # 图例
    for si, s in enumerate(sets):
        c = [cc for ss, _, _, cc in series if ss == s][0]
        lx = pad + si * 130
        parts.append(f'<rect x="{lx}" y="{height - 34}" width="10" height="10" fill="{c}"/>')
        parts.append(f'<text x="{lx + 14}" y="{height - 25}" font-size="11">{s}</text>')
    parts.append('</svg>')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(parts))


def run_mappo(ags, seed):
    """跑一个实例的 MAPPO（确定性策略）；返回 (ttc, 是否跑完)"""
    ttc, dec, _, _, _, info = tm.collect_episode(ags['task'], ags['machine'], ags['agv'],
                                                 seed=seed, training=False, collect=False)
    return ttc, info['done']


def run_rule(policy, seed):
    """跑一个实例的固定规则；返回 (ttc, 是否跑完)

    必须套 pure_rule_caliber()：论文的 R1~R10 是**纯规则**，没有 SEAT/SCTM/SCTA
    调整项（wTS/wMS/wAS=5/1/5 是 MAPPO 解码式里的超参）。不套的话 ADJ_OFF(-12)
    会原样参与打分，把基线打成 5 万量级（SP 被虚高 10 倍），与 Table IV 口径不一致。
    """
    from composite_pdr import pure_rule_caliber
    with pure_rule_caliber():
        env = ShopEnv(seed=seed)
        ttc = env.run_episode(policy.get_action)
    done, _, _ = env.completion_stats()
    return ttc, done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--instances', type=int, default=10, help='每个参数组的实例数（论文 10）')
    ap.add_argument('--sets', default='a,b,c', help='要跑的子图：a,b,c')
    ap.add_argument('--methods', default='MAPPO,' + ','.join(f'R{i}' for i in range(1, 11)),
                    help='要跑的方法（默认 MAPPO + R1~R10）')
    ap.add_argument('--model-dir', default=MODEL_DIR)
    ap.add_argument('--seed-base', type=int, default=20001)
    ap.add_argument('--caliber', default='auto', choices=['auto', 'keep'],
                    help='auto=按 models_*/caliber.json 恢复训练口径（推荐）；'
                         'keep=保持 config 现值')
    args = ap.parse_args()

    methods = [m.strip() for m in args.methods.split(',') if m.strip()]
    seeds = [args.seed_base + i for i in range(args.instances)]
    rules = generate_composite_pdrs()          # R1..R10（另有序号 >10 的非论文口径）

    print('=== Fig.7 扰动事件对比（论文 Section V-C）===')
    print(f'  模型目录 : {args.model_dir}')
    print(f'  实例     : {seeds}')
    print(f'  方法     : {methods}')

    # 口径必须与训练一致（确定性解码的含义由它决定，基线 R1~R10 也走同一条路）
    cal = None
    if args.caliber == 'auto':
        cal = config.apply_saved_caliber(args.model_dir, verbose=True)
        if cal is None:
            print(f'  [caliber] {args.model_dir} 下没有 caliber.json，'
                  f'按 config 现值评估（= 旧行为）')
        tm.SCORE_AGG = config.SCORE_AGG          # 兼容仍读模块级快照的旧代码路径
        tm.SIGMOID_SCOPE = config.SIGMOID_SCOPE
    print(f'  评估口径 : SCORE_AGG={config.SCORE_AGG}'
          + (f' (τ={config.SOFT_NORM_TAU})' if config.SCORE_AGG == 'softminmax' else '')
          + f'  SIGMOID_SCOPE={config.SIGMOID_SCOPE}'
          f'  任务候选集={"只含可立即取料" if config.TASK_CANDIDATES_READY_ONLY else "全池"}'
          f'  释放={config.TASK_RELEASE_MOMENT}')
    print('  [注] 论文："All methods are retrained because four disturbance events are'
          ' considered" —— 若该权重是在无扰动下训练的，本结果按此解释\n')

    dims = get_state_dims()
    ags = load_agents(args.model_dir, dims)
    set_norm_training(False)

    out = {}
    for key in [k.strip() for k in args.sets.split(',') if k.strip()]:
        fig = FIGS[key]
        print(f'--- Fig.7({key}) {fig["title"]} ---')
        series = []
        for si, s in enumerate(fig['sets']):
            lab = set_label(s)
            config.apply_disturbance(**s)
            per_method, incomplete = {}, {}
            if 'MAPPO' in methods:
                v, dn = [], []
                for sd in seeds:
                    ttc, ok = run_mappo(ags, sd)
                    v.append(ttc)
                    dn.append(ok)
                per_method['MAPPO'] = np.asarray(v, dtype=float)
                incomplete['MAPPO'] = sum(1 for ok in dn if not ok)
            for m in methods:
                if m == 'MAPPO':
                    continue
                idx = int(m[1:]) - 1
                v, dn = [], []
                for sd in seeds:
                    ttc, ok = run_rule(rules[idx], sd)
                    v.append(ttc)
                    dn.append(ok)
                per_method[m] = np.asarray(v, dtype=float)
                incomplete[m] = sum(1 for ok in dn if not ok)

            x = per_method['MAPPO']
            bad = {m: c for m, c in incomplete.items() if c}
            flag = f'   [!] 未跑完的实例数: {bad}' if bad else ''
            print(f'  [{lab}] MAPPO={x.mean():8.0f}{flag}')
            if (x <= 0).any():
                print(f'       [!] MAPPO 有 {(x <= 0).sum()} 个实例 TTC=0，'
                      f'SP 会出现 inf，需先查这些实例')
            for m in methods:
                if m == 'MAPPO':
                    continue
                y = per_method[m]
                sp = np.where(x > 0, (y - x) / np.where(x > 0, x, 1.0) * 100.0, np.nan)
                series.append((lab, m, sp[np.isfinite(sp)], SET_COLORS[si % len(SET_COLORS)]))
                print(f'      vs {m:4s}: SP mean={np.nanmean(sp):+7.2f}%  '
                      f'std={np.nanstd(sp):6.2f}  median={np.nanmedian(sp):+7.2f}  '
                      f'(TTC={y.mean():8.0f})')
            out.setdefault(key, {})[lab] = {m: [float(v) for v in arr]
                                            for m, arr in per_method.items()}
        os.makedirs(LOG_DIR, exist_ok=True)
        p = os.path.join(LOG_DIR, f'fig7_{key}.svg')
        box_svg(p, f'Fig.7{key} {fig["title"]}  (legend: {fig["legend"]})', series)
        print(f'  箱线图 -> {p}')

    os.makedirs(LOG_DIR, exist_ok=True)
    jp = os.path.join(LOG_DIR, 'fig7_disturbance.json')
    merged = {}
    if os.path.exists(jp):        # 分批跑 a/b/c 时合并，不要互相覆盖
        try:
            with open(jp, encoding='utf-8') as f:
                merged = json.load(f).get('results', {})
        except Exception:
            merged = {}
    merged.update(out)
    with open(jp, 'w', encoding='utf-8') as f:
        json.dump({'seeds': seeds, 'methods': methods, 'results': merged}, f,
                  indent=1, ensure_ascii=False)
    print(f'\n已写入 {jp}（累计子图 {sorted(merged)}）')

    # 汇总：每个方法在所有参数组上的 SP 均值（论文正文："improvement is mostly more than 20%"）
    print('\n=== 汇总（所有参数组 × 实例的 SP）===')
    for key, sets in out.items():
        for m in methods:
            if m == 'MAPPO':
                continue
            allsp = []
            for lab, d in sets.items():
                if m in d and 'MAPPO' in d:
                    x = np.asarray(d['MAPPO'])
                    y = np.asarray(d[m])
                    ok = x > 0
                    if ok.any():
                        allsp.append((y[ok] - x[ok]) / x[ok] * 100.0)
            if allsp:
                a = np.concatenate(allsp)
                print(f'  Fig.7({key}) vs {m:4s}: SP mean={a.mean():+7.2f}%  '
                      f'median={np.median(a):+7.2f}%  n={len(a)}')


if __name__ == '__main__':
    main()
