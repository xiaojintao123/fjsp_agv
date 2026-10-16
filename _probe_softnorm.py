# -*- coding: utf-8 -*-
"""可微归一化（SCORE_AGG='softminmax'）的校验与温度标定

论文式(18) 的 Min-Max 是**逐候选**的极差归一化，有两个几何死点：
  1) 最优候选恒被映到 1、最差恒被映到 0 ⇒ 顶部候选 ∂y/∂x ≡ 0（实测
     ∂logits/∂raw 最大绝对值 3.3e-05）：加权和"好多少"完全不进梯度；
  2) 归一化后候选间 logit 差恒等于 ACTION_LOGIT_SCALE ⇒ softmax 必然饱和。
本轮新增 'softminmax'：把 min/max 换成 log-sum-exp（软 Min-Max 归一化），
值域仍是 [0,1]，argmax 与硬 Min-Max 逐候选一致（⇒ 确定性解码/固定规则基线
数值不变），但梯度处处非零；τ→0⁺ 逐点收敛回硬 Min-Max。

本脚本量四件事：
  0) 口径基线体检：default / paper 两套口径下 R1、R9 的 TTC 与 makespan
     （用于判断论文口径是否真会让复合PDR基线崩掉 —— 决定 Fig.7 该用哪套口径）
  1) argmax 等价：torch 路径 vs numpy 路径，且 softminmax == minmax == wavg
  2) 梯度存活度：逐决策点 |∂log π(a_exec)/∂raw| 的中位数/为 0 占比、softmax
     饱和率，随 τ 网格变化（τ 标定依据）
  3) 保序性：softminmax 分数与硬 Min-Max 分数的 Spearman 相关 / argmax 一致率

用法:
    python _probe_softnorm.py                                   # 论文口径
    python _probe_softnorm.py --caliber legacy --tau-list 0.2,0.5,1.0,2.0
    python _probe_softnorm.py --skip-baseline --skip-grad       # 只做等价性校验
"""
import sys
import argparse

sys.path.insert(0, '.')
import numpy as np
import torch
from torch.distributions import Categorical

import config

ap = argparse.ArgumentParser()
ap.add_argument('--caliber', default='paper', choices=['paper', 'legacy', 'default'],
                help='paper=apply_paper_caliber(); legacy/default=config 现值')
ap.add_argument('--tau-list', default='0.1,0.2,0.5,1.0,2.0',
                help='softminmax 的温度网格')
ap.add_argument('--agg', default='softminmax', help='第 2/3 步用哪套聚合口径')
ap.add_argument('--skip-baseline', action='store_true')
ap.add_argument('--skip-grad', action='store_true')
ap.add_argument('--seeds', type=int, default=2)
args = ap.parse_args()

if args.caliber == 'paper':
    cal = config.apply_paper_caliber()
else:                                   # 本仓库当前默认（池/就绪协议不变）
    cal = {k: getattr(config, k) for k in
           ['SCORE_AGG', 'SIGMOID_SCOPE', 'TASK_CANDIDATES_READY_ONLY',
            'REQUIRE_READY_TASK', 'TASK_RELEASE_MOMENT']}
    if args.agg != cal['SCORE_AGG']:
        cal.update(config.apply_paper_caliber(
            score_agg=args.agg, sigmoid_scope=cal['SIGMOID_SCOPE'],
            ready_only=cal['TASK_CANDIDATES_READY_ONLY'],
            require_ready=cal['REQUIRE_READY_TASK'],
            release_moment=cal['TASK_RELEASE_MOMENT']))

import train_mappo as tm                                    # noqa: E402
import agent.state_action as sa                             # noqa: E402
from agent.state_action import CAND_FEAT_DIM, set_norm_training   # noqa: E402

torch.manual_seed(0)
np.random.seed(0)

TAUS = [float(t) for t in args.tau_list.split(',') if t.strip()]
ROLES = ['task', 'machine', 'agv']

print('=== 可微归一化探针 ===')
print(f'  口径: {args.caliber}')
for k, v in cal.items():
    print(f'    {k:28s} = {v}')
print(f'  SOFT_NORM_TAU 默认 = {config.SOFT_NORM_TAU}')


# ---------- 0. 口径基线体检（纯规则，无 NN）----------
def run_rule(rule, seed):
    from composite_pdr import generate_composite_pdrs
    from env.shop_env import ShopEnv
    pol = generate_composite_pdrs()[rule]
    env = ShopEnv(seed=seed)
    ttc = env.run_episode(pol.get_action)
    done, _, _ = env.completion_stats()
    return ttc, env.current_time, done


if not args.skip_baseline:
    seeds = [10001 + i for i in range(args.seeds)]
    print(f'\n0) 口径基线体检（R1/R9，实例 {seeds}）')
    for rule in [0, 8]:
        row = []
        for sd in seeds:
            ttc, ms, done = run_rule(rule, sd)
            row.append(f'TTC={ttc:9.0f} makespan={ms:7.0f}{"" if done else " [!]未跑完"}')
        print(f'   R{rule + 1}: ' + '   '.join(row))


# ---------- 1. argmax 等价 ----------
print('\n1) argmax 等价：torch(candidate_logits) vs numpy(candidate_final_scores)')
print('   （三种聚合在**同一批随机候选**上比较，否则一致率只是随机猜中的概率）')
rng = np.random.RandomState(0)
AGGS = ['minmax', 'wavg', 'softminmax']
N_TRIAL = 300
for adj_off in [False, True]:
    tag = '调整列置 0（adj 关闭 = 纯 PDR 排序）' if adj_off else '调整列照常（adj 开启）'
    print(f'   -- {tag} --')
    agree = {a: [0, 0] for a in AGGS}
    picked = {a: {r: [] for r in ROLES} for a in AGGS}
    for _ in range(N_TRIAL):
        for role in ROLES:
            dim = CAND_FEAT_DIM[role]
            k = tm.CAND_PDR_K[role]
            n = int(rng.randint(1, 12))
            nv = int(rng.randint(1, n + 1))
            feats = rng.rand(1, n, dim).astype(np.float32)
            if adj_off:
                feats[0, :, k:] = 0.0
            mask = np.zeros((1, n), np.float32)
            mask[0, :nv] = 1.0
            raw = (rng.randn(1, dim) * 3).astype(np.float32)
            # 同一批数据上跑三种聚合
            for agg in AGGS:
                config.SCORE_AGG = agg
                lg = tm.candidate_logits(role, torch.from_numpy(raw),
                                         torch.from_numpy(feats),
                                         torch.from_numpy(mask),
                                         float(tm.ACTION_LOGIT_SCALE))
                i_t = int(torch.argmax(lg, dim=-1))
                i_n = int(np.argmax(sa.candidate_final_scores(
                    raw[0], feats[0][:nv], k, role=role)))
                agree[agg][0] += (i_t == i_n)
                agree[agg][1] += 1
                picked[agg][role].append(i_t)
    for agg in AGGS:
        print(f'   [{agg:11s}] torch/numpy argmax 一致率 = '
              f'{agree[agg][0] / agree[agg][1] * 100:.1f}%  ({agree[agg][0]}/{agree[agg][1]})')
    for role in ROLES:
        a = np.array(picked['minmax'][role])
        b = np.array(picked['softminmax'][role])
        c = np.array(picked['wavg'][role])
        print(f'   {role:8s} softminmax vs minmax = {np.mean(a == b) * 100:5.1f}%   '
              f'vs wavg = {np.mean(a == c) * 100:5.1f}%')

# ---------- 1b. 尺度不变性（回归测试：这是上一轮 650 episode 训死的根因）----------
# 硬 Min-Max 对 w 的任意正数倍缩放是恒等的（极差归一化消掉尺度）；软 Min-Max
# 若不先把 x 化成"加权平均"，则 w 整体缩小 ⇒ x→0 ⇒ y→常数（均匀分布）且梯度归零，
# 是个**平坦的陷阱方向** —— 网络很容易顺着它漂过去、再也回不来。
print('\n1b) 尺度不变性 y(λ·w) ≡ y(w)：软 Min-Max 是否还会漂进"均匀分布"陷阱')
print('   （消融 sigmoid=恒等映射，于是 raw 的缩放严格等于 w 的缩放）')
rngS = np.random.RandomState(7)
sa.set_ablations(('sigmoid',))
config.SCORE_AGG = 'softminmax'
config.SOFT_NORM_TAU = 1.0
for role in ROLES:
    dim = CAND_FEAT_DIM[role]
    k = tm.CAND_PDR_K[role]
    feats = rngS.rand(1, 6, dim).astype(np.float32)
    base = rngS.randn(k)
    for wscale in [1.0, 0.1, 0.01, 1e-3, 1e-4]:
        raw = np.zeros((1, dim), np.float32)
        raw[0, :k] = (base * wscale).astype(np.float32)
        y1 = tm.candidate_logits(role, torch.from_numpy(raw).clone(),
                                 torch.from_numpy(feats), torch.ones(1, 6), 1.0)
        y1 = y1 / 1.0
        if wscale == 1.0:
            ref = y1.clone()
        spread = float((y1 - ref).abs().max())
        # 同时验证 numpy/torch 两条路径给同一个 y
        yn = sa.candidate_final_scores(raw[0], feats[0], k, role=role)
        dt = float(np.abs(yn - y1.numpy()[0]).max())
        print(f'   {role:8s} λ={wscale:<8g} max|Δy| = {spread:.3e}  '
              f'(torch vs numpy {dt:.2e})'
              + ('  [!] 不尺度不变 → 会退化成均匀分布' if spread > 1e-5 else '  OK'))
sa.set_ablations(())


# ---------- 2/3. 采一集真实数据，量梯度存活度与保序性 ----------
if args.skip_grad:
    sys.exit(0)

config.SCORE_AGG = args.agg
config.SOFT_NORM_TAU = 1.0
dims = tm.get_state_dims()
agents = {k: tm.PPOAgent(dims[k], CAND_FEAT_DIM[k], 'cpu', k) for k in ROLES}
set_norm_training(True)
ttc, nd, tb, mb, ab, info = tm.collect_episode(
    agents['task'], agents['machine'], agents['agv'], seed=0, training=True)
print(f'\n2) 梯度存活度（一次固定 episode: seed=0，TTC={ttc:.0f}，决策={nd}）')
print(f'   聚合口径 = {args.agg}   ACTION_LOGIT_SCALE = {tm.ACTION_LOGIT_SCALE}')
print(f'   τ 网格 = {TAUS}')

recon = {}
for k, buf in [('task', tb), ('machine', mb), ('agv', ab)]:
    F = CAND_FEAT_DIM[k]
    maxn = max(len(c) for c in buf.cands)
    feats = np.zeros((len(buf), maxn, F), np.float32)
    mask = np.zeros((len(buf), maxn), np.float32)
    for i, c in enumerate(buf.cands):
        n = len(c)
        feats[i, :n] = c
        m = buf.cand_masks[i] if buf.cand_masks else None
        if m is None:
            mask[i, :n] = 1.0
        else:
            nn = min(len(m), maxn)
            mask[i, :nn] = (np.asarray(m, np.float32).ravel()[:nn] > 0)
    recon[k] = (torch.FloatTensor(np.array(buf.states)), torch.from_numpy(feats),
                torch.from_numpy(mask), torch.LongTensor(buf.act_idx))

N_SAMPLE = 400
for k in ROLES:
    states, feats_t, mask_t, idx_t = recon[k]
    ag = agents[k]
    with torch.no_grad():
        mean, _ = ag.actor(states)
    n_cand = mask_t.sum(1)
    hs = int((n_cand > 1).sum())
    print(f'\n   [{k}] 决策点={len(n_cand)}  候选>1 的比例={100 * hs / len(n_cand):5.1f}%  '
          f'平均候选数={float(n_cand.mean()):.2f}')
    print(f'     {"配置":>14s} {"梯度=0占比":>10s} {"梯度中位数":>11s} {"梯度均值":>11s} '
          f'{"饱和(p>0.9)":>11s} {"熵/logn":>8s}')
    sel = torch.arange(min(N_SAMPLE, len(idx_t)))
    configs = [('minmax', None), ('wavg', None)] + [('softminmax', t) for t in TAUS]
    for agg, tau in configs:
        config.SCORE_AGG = agg
        if tau is not None:
            config.SOFT_NORM_TAU = tau
        with torch.no_grad():
            lg = tm.candidate_logits(k, mean, feats_t, mask_t, float(tm.ACTION_LOGIT_SCALE))
            dist = Categorical(logits=lg)
            p_chosen = dist.probs.gather(1, idx_t.unsqueeze(1)).squeeze(1)
            log_n = torch.log(n_cand.clamp(min=1).float())
            ent_ratio = float((dist.entropy() / log_n.clamp(min=1e-9)).mean())
        raw = mean.detach().clone().requires_grad_(True)
        lp = Categorical(logits=tm.candidate_logits(
            k, raw, feats_t, mask_t, float(tm.ACTION_LOGIT_SCALE))).log_prob(idx_t)
        gn = torch.stack([torch.autograd.grad(lp[i], raw, retain_graph=True)[0].norm()
                          for i in sel])
        # 只有"有得选"（候选>1）的决策点才可能携带信息
        has = (n_cand[sel] > 1)
        gn_h = gn[has]
        tag = agg if tau is None else f'{agg} τ={tau:g}'
        print(f'     {tag:>14s} {100 * float((gn_h <= 1e-9).float().mean()):9.1f}% '
              f'{float(gn_h.median()):11.4f} {float(gn_h.mean()):11.4f} '
              f'{100 * float((p_chosen[sel][has] > 0.9).float().mean()):10.1f}% '
              f'{ent_ratio:8.3f}')

# ---------- 3. 保序性：softminmax 是否只是 minmax 的"平滑化" ----------
print('\n3) 保序性：softminmax 分数 vs 硬 Min-Max 分数')
for k in ROLES:
    states, feats_t, mask_t, idx_t = recon[k]
    with torch.no_grad():
        mean, _ = agents[k].actor(states)
    config.SCORE_AGG = 'minmax'
    with torch.no_grad():
        y_hard = tm.candidate_logits(k, mean, feats_t, mask_t, 1.0) / 1.0
    line = []
    for tau in TAUS:
        config.SCORE_AGG = 'softminmax'
        config.SOFT_NORM_TAU = tau
        with torch.no_grad():
            y_soft = tm.candidate_logits(k, mean, feats_t, mask_t, 1.0) / 1.0
        valid = mask_t > 0
        # 逐行 argmax 一致率 + 分数差的平均绝对值
        am_s = y_soft.masked_fill(~valid, -1e30).argmax(1)
        am_h = y_hard.masked_fill(~valid, -1e30).argmax(1)
        same = float((am_s == am_h).float().mean()) * 100
        d = float((y_soft - y_hard)[valid].abs().mean())
        line.append(f'τ={tau:g}: argmax一致={same:5.1f}% |Δy|={d:.3f}')
    print(f'   [{k:7s}] ' + '   '.join(line))
config.SCORE_AGG = args.agg
