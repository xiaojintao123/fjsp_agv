# -*- coding: utf-8 -*-
"""临时校验：候选上的 Categorical 策略（改探索分布）是否正确

1) argmax(candidate_logits) == argmax(candidate_final_scores)（含候选掩码）
   —— 即"确定性策略"与 decode_* 完全等价，评估口径没变。
2) 更新时用存下来的候选特征复现的 log π(a) 与采样时记录的 log_prob 一致
   —— ratio 从 1 出发，PPO 的裁剪才有效。
3) 真实 episode 里逐决策点比对 act(确定性) 与 decode_*，并统计初始化策略的
   探索强度（候选分布熵 / top-1 概率）。
"""
import sys
sys.path.insert(0, '.')
import numpy as np
import torch
from torch.distributions import Categorical, Normal

import train_mappo as tm
from agent.state_action import (
    get_state_dims, set_norm_training, get_global_state,
    build_task_state, build_machine_state, build_agv_state,
    task_candidate_features, machine_candidate_features, agv_candidate_features,
    task_candidate_mask,
    decode_task_action, decode_machine_action, decode_agv_action,
    candidate_final_scores, CAND_FEAT_DIM)
from env.shop_env import ShopEnv

torch.manual_seed(0)
np.random.seed(0)
print(f'ACTION_DIST={tm.ACTION_DIST}  ACTION_LOGIT_SCALE={tm.ACTION_LOGIT_SCALE}')

# ---------- 1. logits 与 final 的 argmax 等价 ----------
for role, dim in [('task', 7), ('machine', 4), ('agv', 4)]:
    for trial in range(200):
        n = int(np.random.randint(1, 12))
        n_valid = int(np.random.randint(1, n + 1))
        feats = np.random.rand(1, n, dim).astype(np.float32)
        mask = np.zeros((1, n), np.float32)
        mask[0, :n_valid] = 1.0
        raw = (np.random.randn(1, dim) * 3).astype(np.float32)
        logits = tm.candidate_logits(role, torch.from_numpy(raw), torch.from_numpy(feats),
                                     torch.from_numpy(mask), float(tm.ACTION_LOGIT_SCALE))
        assert torch.isfinite(logits[:, :n_valid]).all()
        assert (logits[:, n_valid:] <= tm.MASKNEG).all()
        i_t = int(torch.argmax(logits, dim=-1))
        i_n = int(np.argmax(candidate_final_scores(
            raw[0], feats[0][:n_valid], tm.CAND_PDR_K[role])))
        assert i_t == i_n, (role, n, n_valid, i_t, i_n)
print('1) argmax(logits) == argmax(final) 与 decode_* 等价  : OK')

# ---------- 2. 复现的 log_prob 与采样时一致 ----------
dims = get_state_dims()
agents = {k: tm.PPOAgent(dims[k], ad, 'cpu', k)
          for k, ad in [('task', 7), ('machine', 4), ('agv', 4)]}
set_norm_training(True)
ttc, nd, tb, mb, ab, info = tm.collect_episode(
    agents['task'], agents['machine'], agents['agv'], seed=0, training=True)
print(f'   collect_episode: TTC={ttc:.0f}  决策={nd}  buffer={len(tb)}/{len(mb)}/{len(ab)}')

recon = {}
for k, buf in [('task', tb), ('machine', mb), ('agv', ab)]:
    ag = agents[k]
    F = CAND_FEAT_DIM[k]
    maxn = max(len(c) for c in buf.cands)
    feats = np.zeros((len(buf), maxn, F), np.float32)
    mask = np.zeros((len(buf), maxn), np.float32)
    for i, c in enumerate(buf.cands):
        n = len(c)
        feats[i, :n] = c
        m_i = buf.cand_masks[i]                # 必须用采样时存下来的掩码复现分布
        if m_i is None:
            mask[i, :n] = 1.0
        else:
            mask[i, :min(len(m_i), maxn)] = (
                np.asarray(m_i, np.float32).ravel()[:maxn] > 0)
    states = torch.FloatTensor(np.array(buf.states))
    with torch.no_grad():
        mean, _ = ag.actor(states)
        logits = tm.candidate_logits(k, mean, torch.from_numpy(feats),
                                     torch.from_numpy(mask), ag.logit_scale)
        lp = Categorical(logits=logits).log_prob(torch.LongTensor(buf.act_idx))
    d = float((lp - torch.FloatTensor(buf.log_probs)).abs().max())
    print(f'   [{k:7s}] 复现 log π(a) 与记录值的最大偏差 = {d:.3e}')
    assert d < 1e-4, (k, d)
    recon[k] = (ag, states, torch.from_numpy(feats), torch.from_numpy(mask),
                torch.LongTensor(buf.act_idx))
print('2) 更新时复现的 log π(a) == 采样时记录值（ratio 从 1 出发）: OK')

# ---------- 2b. 被执行的那个离散动作可以直接被策略梯度优化 ----------
# 这是换分布要解决的根本问题：cat 模式下 ∂(-log π(a_exec))/∂raw ≠ 0，
# 且沿负梯度走一步之后 π(a_exec) 必须变大（"这个动作好就把它调得更可能"）。
print('2b) 被执行动作的可优化性（(a-μ) 是否作用在执行动作上）:')
for k in ['task', 'machine', 'agv']:
    ag, states, feats_t, mask_t, idx_t = recon[k]
    with torch.no_grad():
        mean, _ = ag.actor(states)
    raw = mean.detach().clone().requires_grad_(True)
    lp_before = Categorical(
        logits=tm.candidate_logits(k, raw, feats_t, mask_t, ag.logit_scale)).log_prob(idx_t)

    # 逐样本梯度（不是求和）：|grad log π(a_exec)| > 0 才算这一步决策真的能被优化
    per = torch.autograd.grad(lp_before.sum(), raw, retain_graph=True)[0]
    sel = torch.arange(min(200, len(idx_t)))      # 抽前200条做逐样本检查
    per_sample = torch.stack([torch.autograd.grad(lp_before[i], raw,
                                                  retain_graph=True)[0].norm()
                              for i in sel])

    # 该决策点是否"有得选"：候选数>1 且候选之间的 logits 真的不同
    # （logits 全相等 ⇒ 策略是均匀分布、与权重无关 ⇒ 梯度必然恒为 0）
    n_cand = mask_t.sum(1)
    with torch.no_grad():
        lg = tm.candidate_logits(k, mean, feats_t, mask_t, ag.logit_scale)
        valid = lg > tm.MASKNEG / 2
        hi = lg.masked_fill(~valid, -1e30).max(1).values
        lo = lg.masked_fill(~valid, 1e30).min(1).values
    dist = (hi - lo) > 1e-9
    d_sel = dist[sel]
    # 注意：logits 不同**不**保证梯度非零 —— 若 softmax 已饱和（p(a_exec)≈1），
    # ∂log π(a_exec)/∂raw 会趋于 0，这一决策点就学不动。协议/尺度变化会让这种
    # 饱和变多，所以这里报告饱和样本数而不是硬断言"全部非零"。
    sat = per_sample[d_sel] <= 1e-9
    if sat.any():
        with torch.no_grad():
            p = Categorical(logits=lg).probs.gather(1, idx_t.unsqueeze(1)).squeeze(1)
        ps = p[sel][d_sel][sat]
        print(f'   [{k:7s}] [!] 有得选但梯度≈0 的决策点 {int(sat.sum())}/'
              f'{int(d_sel.sum())}：p(a_exec) ∈ [{float(ps.min()):.4f}, '
              f'{float(ps.max()):.4f}]（接近 1 即 logits 饱和）')
    assert (per_sample[d_sel] > 1e-9).any(), (k, '有得选的决策点梯度全为 0')
    # logits 几乎相同的决策点（策略≈均匀、与权重无关）梯度是数值零，
    # 只报告其量级，不做硬断言（min-max 归一化在"候选几乎相同"时会放大梯度）
    zero_g = float(per_sample[~d_sel].max()) if (~d_sel).any() else 0.0

    gn = float(per.norm())
    step = per / (gn + 1e-12) * 1e-3              # 沿求和梯度走固定 1e-3 步长
    with torch.no_grad():
        lp_after = Categorical(logits=tm.candidate_logits(
            k, raw + step, feats_t, mask_t, ag.logit_scale)).log_prob(idx_t)
    d_lp = float((lp_after - lp_before).mean())
    assert d_lp > 0, (k, d_lp)

    vals, cnts = np.unique(n_cand.numpy().astype(int), return_counts=True)
    hist = ', '.join(f'{v}:{c / len(n_cand) * 100:.0f}%' for v, c in zip(vals, cnts) if
                     c / len(n_cand) > 0.005)
    print(f'   [{k:7s}] 候选数分布[{hist}]  平均={n_cand.mean():.2f}')
    print(f'   [{k:7s}] 候选>1={float((n_cand > 1).float().mean()) * 100:5.1f}%  '
          f'且候选间 logits 不同={float(dist.float().mean()) * 100:5.1f}%  '
          f'（只有这部分决策的 (a-μ) 才有非零梯度，'
          f'均值={per_sample[d_sel].mean() if d_sel.any() else 0:.3f}；'
          f'其余决策点梯度≈{zero_g:.1e}）')
    print(f'   [{k:7s}] 沿求和梯度走一步后平均 Δlog pi = {d_lp:+.3e}  (应有 >0)')

# ---------- 3. 真实 episode：确定性动作 == decode_*，并统计探索强度 ----------
env = ShopEnv(seed=7)
env.reset()
stats = {k: {'ent': [], 'top1': [], 'n': []} for k in agents}
n_dec = 0
while not env.done and n_dec < 200:
    env.step()
    if env.done or not env._is_decision_point() or not env.task_pool:
        continue
    gs = get_global_state(env)

    task_state = build_task_state(env, gs)
    task_feat = task_candidate_features(env)
    task_mask = task_candidate_mask(env)
    tw, tidx, _, _ = agents['task'].act(task_state, task_feat,
                                        deterministic=True, mask=task_mask)
    assert tidx == decode_task_action(tw, env), ('task', n_dec)
    task = env.task_pool[tidx]

    mid, m_state, mfeat = None, None, None
    if task['type'] == 'to_machine':
        mids, mfeat = machine_candidate_features(env, task)
        if mids is not None:
            m_state = build_machine_state(env, task, gs)
            mw, midx, _, _ = agents['machine'].act(m_state, mfeat, deterministic=True)
            assert mids[midx] == decode_machine_action(mw, env, task), ('machine', n_dec)
            mid = mids[midx]

    a_state = build_agv_state(env, task, gs)
    aids, afeat = agv_candidate_features(env, task)
    aw, aidx, _, _ = agents['agv'].act(a_state, afeat, deterministic=True)
    assert aids[aidx] == decode_agv_action(aw, env, task), ('agv', n_dec)

    # 探索强度：初始化策略在候选上的熵 / top-1 概率（task 要带有效性掩码）
    for k, st, fe, mk in [('task', task_state, task_feat, task_mask),
                          ('machine', m_state, mfeat, None),
                          ('agv', a_state, afeat, None)]:
        if st is None or fe is None:
            continue
        with torch.no_grad():
            mean, _ = agents[k].actor(torch.FloatTensor(st).unsqueeze(0))
            f = torch.from_numpy(np.asarray(fe, np.float32)).unsqueeze(0)
            if mk is None:
                m = torch.ones(1, f.shape[1])
            else:
                m = torch.from_numpy(np.asarray(mk, np.float32)).unsqueeze(0)
            logits = tm.candidate_logits(k, mean, f, m, agents[k].logit_scale)
            p = logits.softmax(-1)
            stats[k]['ent'].append(float(Categorical(logits=logits).entropy()))
            stats[k]['top1'].append(float(p.max()))
            stats[k]['n'].append(int(m.sum().item()))

    env.step((tidx, mid, aids[aidx]))
    n_dec += 1

print(f'3) 真实 episode 逐点 act(确定性) == decode_*（{n_dec} 个决策点）: OK')
print('   初始化策略的探索强度（训练=True 时就是按这个分布采样）:')
for k in ['task', 'machine', 'agv']:
    e = np.array(stats[k]['ent'])
    t1 = np.array(stats[k]['top1'])
    nn = np.array(stats[k]['n'])
    print(f'   [{k:7s}] 决策点数={len(nn)} 平均候选数={nn.mean():.1f}  平均熵={e.mean():.2f} '
          f'(平均 log n = {np.log(nn).mean():.2f})  top-1概率={t1.mean():.3f}')
    if len(nn) and (nn >= 5).any():
        m5 = nn >= 5
        print(f'            （候选数>=5 的决策点：熵={e[m5].mean():.2f} / '
              f'log n={np.log(nn[m5]).mean():.2f}  top-1概率={t1[m5].mean():.3f}）')

# ---------- 4. 训练脚本末尾那些老接口还能用（评估/冻结策略/权重报告） ----------
set_norm_training(False)
ev = tm.evaluate_policy(agents['task'], agents['machine'], agents['agv'], [10001, 10002])
fz, wstat = tm.evaluate_frozen_policy(agents['task'], agents['machine'], agents['agv'],
                                      [10001, 10002])
print(f'4) evaluate_policy={[int(x) for x in ev]}  frozen={[int(x) for x in fz]}')
tm.policy_weight_report(agents, [10001])
print('   老接口（评估 / 冻结策略 / Fig.9 权重报告）: OK')

# ---------- 5. A/B：同一套协议下"更新方向"的信噪比（口径：两半不相交数据各算一次 actor 梯度看 cos） ----------
# 协议：一次采样的数据切成两半互不相交，各算一次 actor 梯度，看两者的 cos。
# cos≈0 => 更新方向基本是随机方向（就是这条 1500 episode 训练曲线一条直线的病根）。

def collect_with(mode, seed=0):
    """按指定探索分布采一集数据（顺便把候选特征/动作下标一起存下来）"""
    old = (tm.ACTION_DIST, tm.ACTOR_STD, tm.ACTION_LOGIT_SCALE)
    tm.ACTION_DIST = mode
    torch.manual_seed(0)
    np.random.seed(0)
    ags = {k: tm.PPOAgent(dims[k], ad, 'cpu', k)
           for k, ad in [('task', 6), ('machine', 4), ('agv', 4)]}
    out = tm.collect_episode(ags['task'], ags['machine'], ags['agv'], seed=seed, training=True)
    tm.ACTION_DIST, tm.ACTOR_STD, tm.ACTION_LOGIT_SCALE = old
    return ags, out


def grad_half(agent, buf, rows):
    """只在 rows 这些 transition 上算 actor 梯度（优势按 update() 的 GAE 算法）"""
    rewards = np.array(buf.rewards, dtype=np.float64)
    vals = np.array(buf.values, dtype=np.float64)
    adv = np.zeros_like(rewards)
    gae = 0.0
    for i in reversed(range(len(rewards))):
        nv = 0.0 if (i == len(rewards) - 1 or buf.dones[i]) else vals[i + 1]
        gae = rewards[i] + tm.GAMMA * nv - vals[i] + tm.GAMMA * tm.GAE_LAMBDA * gae
        adv[i] = gae
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    A = torch.FloatTensor(adv[rows])

    F = CAND_FEAT_DIM[agent.name]
    maxn = max(len(c) for c in buf.cands)
    feats = np.zeros((len(buf), maxn, F), np.float32)
    mask = np.zeros((len(buf), maxn), np.float32)
    for i, c in enumerate(buf.cands):
        feats[i, :len(c)] = c
        mask[i, :len(c)] = 1.0
    feats_t = torch.from_numpy(feats)
    mask_t = torch.from_numpy(mask)
    states = torch.FloatTensor(np.array(buf.states))

    agent.actor.zero_grad()
    mean, std = agent.actor(states)
    if agent.action_dist == 'categorical':
        idx_t = torch.LongTensor(np.array(buf.act_idx))
        lp = Categorical(logits=tm.candidate_logits(agent.name, mean, feats_t, mask_t,
                                                    agent.logit_scale)).log_prob(idx_t)
    else:
        raw_t = torch.FloatTensor(np.array(buf.actions))
        lp = Normal(mean, std).log_prob(raw_t).sum(-1)
    (-(A * lp[rows]).mean()).backward()
    g = torch.cat([p.grad.flatten() for p in agent.actor.parameters()
                   if p.grad is not None]).clone()
    agent.actor.zero_grad()
    return g


print('5) A/B：更新方向的信噪比  cos(两半不相交数据上的 actor 梯度)')
for mode in ['categorical', 'gaussian']:
    ags, (ttc, nd, tb, mb, ab, info) = collect_with(mode)
    line = []
    for k, buf in [('task', tb), ('machine', mb), ('agv', ab)]:
        if len(buf) < 20:
            continue
        n = len(buf)
        cosmos = []
        rng = np.random.RandomState(0)
        for _ in range(3):
            perm = rng.permutation(n)
            h1, h2 = perm[:n // 2], perm[n // 2:]
            g1 = grad_half(ags[k], buf, h1)
            g2 = grad_half(ags[k], buf, h2)
            cosmos.append(float(torch.dot(g1, g2) /
                                (g1.norm() * g2.norm() + 1e-12)))
        line.append(f'{k}={np.mean(cosmos):+.3f}')
    print(f'   [{mode:12s}] 探索={("scale=" + str(6.0)) if mode == "categorical" else "sigma=1.0"}  '
          f'TTC={ttc:.0f} 决策={nd}  ' + '  '.join(line))
print('   注：gaussian 那一行就是改动前的口径（在权重空间采样 + argmax 解码）；')
print('       cos 越接近 0 表示这一步的更新方向越接近随机方向。')
