# -*- coding: utf-8 -*-
"""诊断：A' 口径下 w_adj 到底能不能动、动多少才影响决策。

三问：
  1. 把 PDR 权重整体放大（raw*5）是否改变 logits？—— 若不变，则"给 a 加缩放"
     是数学上的空操作（softminmax 分支先除以 Σ|w|）。
  2. w_AS / w_MS / w_TS 分别扫到 0，argmax 翻转率是多少？
     —— 决定"学 w"这件事是否有决策含义。
  3. 逐维 |∂logp/∂raw| 与共线性：adj 通道与"被复制的 PDR 列"通道是否同向。
     同向 ⇒ 两个参数在拟合同一个方向，梯度被摊薄，w 自然不动。
"""
import os, sys
sys.path.insert(0, '.')
os.environ.setdefault('MAPPO_STRICT', '1')

import numpy as np
import torch
import torch.nn.functional as F
import config

MD = sys.argv[1] if len(sys.argv) > 1 else 'models_Aprime_softminmax_task_only/best'
SEEDS = [11000, 11001]
config.apply_saved_caliber(MD, verbose=False)
import train_mappo as tm
from agent.state_action import get_state_dims, load_state_norm, set_norm_training

DIMS = get_state_dims()
ck = torch.load(os.path.join(MD, 'state_norm.pth'), map_location='cpu', weights_only=False)
load_state_norm(ck['norm'])
agents = {}
for name in ('task', 'machine', 'agv'):
    a = tm.PPOAgent(DIMS[name], tm.CAND_W_DIM[name], 'cpu', name)
    a.actor.load_state_dict(torch.load(os.path.join(MD, f'{name}_actor.pth'),
                                      map_location='cpu', weights_only=True))
    agents[name] = a

CAP = {'task': [], 'machine': [], 'agv': []}
_orig = tm.PPOAgent.act


def patched(self, state, feats, deterministic=False, mask=None):
    out = _orig(self, state, feats, deterministic, mask)
    f = np.asarray(feats, dtype=np.float64)
    m = np.ones(len(f)) if mask is None else np.asarray(mask, dtype=np.float64).ravel()
    CAP[self.name].append((f, m, out[0].copy()))
    return out


tm.PPOAgent.act = patched
set_norm_training(False)
for sd in SEEDS:
    tm.collect_episode(agents['task'], agents['machine'], agents['agv'],
                       seed=sd, training=False, collect=False)
tm.PPOAgent.act = _orig

SCALE = tm.ACTION_LOGIT_SCALE
INIT = {'task': 5.0, 'machine': 1.0, 'agv': 5.0}


def raw_for_w(role, k, w_target):
    """把 adj 槽的 raw 反解成 softplus(raw+b)=w_target。"""
    if not config.ADJ_SOFTPLUS:
        return np.array([float(w_target)])
    b = np.log(np.expm1(INIT[role]))
    return np.array([float(np.log(np.expm1(max(w_target, 1e-8))) - b)])


def logits_np(role, raw, f, m):
    wt = torch.tensor(raw, dtype=torch.float32).unsqueeze(0)
    ft = torch.tensor(f, dtype=torch.float32).unsqueeze(0)
    mt = torch.tensor(m, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        return tm.candidate_logits(role, wt, ft, mt, SCALE).squeeze(0).numpy()


print(f'\n== {MD}')
print(f'   W_ADJ_FIXED={config.W_ADJ_FIXED}  ADJ_SOFTPLUS={config.ADJ_SOFTPLUS}  '
      f'SCORE_AGG={config.SCORE_AGG}  SIGMOID_SCOPE={config.SIGMOID_SCOPE}')

for role in ('task', 'machine', 'agv'):
    K = tm.CAND_PDR_K[role]
    rows = [(f, m, r) for f, m, r in CAP[role] if m.sum() >= 2]
    if not rows:
        print(f'\n  [{role}] 无多候选决策点')
        continue

    # 1) 整体缩放 a 是否改变 logits
    dmax, same = [], []
    for f, m, r in rows:
        lg0 = logits_np(role, r, f, m)
        r2 = r.copy()
        r2[:K] = r[:K] * 5.0
        lg1 = logits_np(role, r2, f, m)
        dmax.append(np.abs(lg0 - lg1).max())
        same.append(int(np.argmax(lg0) == np.argmax(lg1)))
    print(f'\n  [{role}] 多候选决策点 {len(rows)}')
    print(f'    ① a→5a: logits 最大差 {np.mean(dmax):.3e}  argmax 一致 {100*np.mean(same):.1f}%')

    # 2) 扫 adj 权重
    line = []
    for w_t in (5.0, 3.0, 2.0, 1.0, 0.5, 0.1, 0.0):
        flips = []
        for f, m, r in rows:
            lg0 = logits_np(role, r, f, m)
            r2 = r.copy()
            r2[K:] = raw_for_w(role, K, w_t)
            lg1 = logits_np(role, r2, f, m)
            flips.append(int(np.argmax(lg0) != np.argmax(lg1)))
        line.append((w_t, 100 * np.mean(flips)))
    print('    ② w_adj 扫描（argmax 相对当前权重翻转率）: ' +
          '  '.join(f'{w:g}→{p:.0f}%' for w, p in line))

    # 3) 扫 a 的"被复制列"倍数（SCTM 为 machine 第3列、SCTA 为 agv 第2列）
    dup = {'machine': 2, 'agv': 1}.get(role)
    if dup is not None:
        line = []
        for fac in (1.0, 2.0, 5.0, 10.0, 30.0, 100.0):
            flips = []
            for f, m, r in rows:
                lg0 = logits_np(role, r, f, m)
                r2 = r.copy()
                r2[dup] = r[dup] * fac
                lg1 = logits_np(role, r2, f, m)
                flips.append(int(np.argmax(lg0) != np.argmax(lg1)))
            line.append((fac, 100 * np.mean(flips)))
        print('    ③ 只放大 PDR 侧同一列（' + ('SCTM' if role == 'machine' else 'SCTA') + '）: ' +
              '  '.join(f'x{f:g}→{p:.0f}%' for f, p in line))

    # 4) 梯度：逐维 |∂logp/∂raw|，及 adj 与复制列的方向一致性
    gs, cos_list, zero_adj = [], [], []
    for f, m, r in rows:
        wt = torch.tensor(r, dtype=torch.float32).unsqueeze(0).requires_grad_(True)
        ft = torch.tensor(f, dtype=torch.float32).unsqueeze(0)
        mt = torch.tensor(m, dtype=torch.float32).unsqueeze(0)
        lg = tm.candidate_logits(role, wt, ft, mt, SCALE)
        idx = int(torch.argmax(lg, dim=-1).item())
        lp = F.log_softmax(lg, dim=-1)[0, idx]
        g, = torch.autograd.grad(lp, wt)
        g = g.squeeze(0).numpy()
        gs.append(g)
        zero_adj.append(float(np.abs(g[K:]).max() < 1e-7))
        if dup is not None:
            a_dup, a_adj = g[dup], g[K]
            na, nb = abs(a_dup), abs(a_adj)
            if na > 1e-9 and nb > 1e-9:
                cos_list.append(float(np.sign(a_dup) * np.sign(a_adj)))
    G = np.array(gs)
    gm = np.abs(G).mean(0)
    print('    ④ 逐维 |∂logp/∂raw|: ' +
          ' '.join(f'{v:.2e}' for v in gm) + f'   （前{K}维=PDR，后{len(gm)-K}维=adj）')
    print(f'       adj 梯度恒为 0 的决策点占比 {100*np.mean(zero_adj):.1f}%'
          + (f'   复制列与 adj 梯度同号率 {100*np.mean([c > 0 for c in cos_list]):.1f}%'
             if cos_list else ''))
    # ⑤ 一致性 = |Σg| / Σ|g|：Adam 的有效步长由它决定（梯度尺度大但符号乱 → 仍走不动）
    coh = np.abs(G.sum(0)) / (np.abs(G).sum(0) + 1e-12)
    print('    ⑤ 梯度一致性 |Σg|/Σ|g|: ' + ' '.join(f'{v:.2f}' for v in coh))
