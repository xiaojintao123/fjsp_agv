# -*- coding: utf-8 -*-
"""三智能体 MAPPO 训练框架（任务选择 + 机器选择 + AGV选择）

本轮改动（step 1~3）：
  1) 环境负荷重设（见 config.py）
  2) 奖励函数按论文 Algorithm 2 重写：
        r_t = [EWT(t) - EWT(t+1)] - ALPHA_IDLE * (机器总空闲时长 / 机器数)
     删除了原来的 shape1/shape2/终局奖励，以及 idle_penalty 里那个 ×200 的错尺度。
  3) 累积 MEMORY_SIZE 条 transition 才更新一次（论文 Algorithm 3 line 25 的 MUC），
     并对奖励做滑动标准差归一化（对应论文用 PopArt 归一化 reward-to-go）。
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical, Normal
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.shop_env import ShopEnv
from agent.state_action import (
    get_state_dims, set_norm_training, state_norm_state_dict, load_state_norm,
    get_global_state,
    build_task_state, build_machine_state, build_agv_state,
    decode_task_action, decode_machine_action, decode_agv_action,
    task_candidate_features, machine_candidate_features, agv_candidate_features,
    task_candidate_mask,
    ablated, ROLE_ABLATION_NAME, ABLATION_ADJ_SLOT, sigmoid_scope, score_agg,
    soft_norm_tau,
    CAND_PDR_K, CAND_FEAT_DIM, CAND_W_DIM,
)
from config import *

MAX_DECISIONS = 20000      # 单个 episode 的决策点上限（防死循环）
MASKNEG = -1e9             # 无效候选的 logit（要有限值：-inf 会让 Categorical 的熵算出 NaN）


def prepare_training_episode(agents, episode, max_episodes):
    """Shared by both training entry points; use the effective paper schedule."""
    if STRICT:
        progress = episode / max(max_episodes - 1, 1)
        lr = float(np.interp(progress, [0.0, 0.5, 1.0], LR_SCHEDULE))
        for agent in agents.values():
            agent.set_lr(lr, lr)
    for agent in agents.values():
        agent.resample_noise(episode)


def compute_gae(rewards, values, dones, gamma=0.99, lam=0.95):
    rewards, values = np.asarray(rewards), np.asarray(values)
    advantages, returns = np.zeros_like(rewards, dtype=float), np.zeros_like(rewards, dtype=float)
    gae, rtg = 0.0, 0.0
    for i in reversed(range(len(rewards))):
        keep = 0.0 if dones[i] else 1.0
        next_value = values[i + 1] if i + 1 < len(values) else 0.0
        delta = rewards[i] + gamma * keep * next_value - values[i]
        gae = delta + gamma * lam * keep * gae
        rtg = rewards[i] + gamma * keep * rtg
        advantages[i], returns[i] = gae, rtg
    return advantages, returns

import itertools

# 论文 Table IV 的 12 组评估网格（固定），用于训练内评估，消除“评估继承最后一次
# 训练 episode 工况”造成的曲线锯齿。最终 Table IV 复算用 _eval_table_iv.py（每格 5 实例）。
TABLE_IV_GRID = list(itertools.product([100, 150, 200], [1.5, 2.0], [0.9, 0.95]))
# 训练内评估每格取前 2 个留出实例（控成本；最终用 5 个）
EVAL_GRID_SEEDS = (EVAL_SEEDS[:2] if len(EVAL_SEEDS) >= 2 else EVAL_SEEDS)

# 高斯动作的标准差：论文 Section IV-F 原文写死 σ=1（"the standard deviation is 1"），
# 这是**论文原式**而非缺陷 —— 熵为常数只是 σ 固定的必然结果，不影响策略梯度
# （∇_μ log N(a;μ,σ²) = (a−μ)/σ²，与 argmax 是否翻转无关）。
# MAPPO_LEARNABLE_STD=1 可改为可学习 σ（消融对照用），默认关闭 = 忠于论文。
LEARNABLE_STD = os.environ.get('MAPPO_LEARNABLE_STD', '0').lower() not in ('0', 'false', 'no')
LOGSTD_MIN = float(np.log(0.05))
LOGSTD_MAX = float(np.log(0.5))


# ============ 神经网络 ============

class Actor(nn.Module):
    """Actor 输出 PDR 权重向量（"规则权重"），再由候选特征映射成策略

    两种用法（见 config.ACTION_DIST）：
      'categorical'（默认）：权重只是"打分函数"的参数，策略是**候选上的
          Categorical**：logits = final(weights, candidates) * ACTION_LOGIT_SCALE，
          采样出的候选下标就是被执行的动作。这样 ∇logπ(a|s)·A 里的 (a-μ) 项
          作用在真正被执行的动作上，信用分配是准确的。
      'gaussian'（论文 Section IV-F 原始做法，仅作消融对照）：对输出向量做
          Normal(μ, σ=1) 采样得到权重，再 argmax 解码。问题是采样在"权重空间"、
          执行在"候选空间"，σ=1 的噪声几乎不改变 argmax（实测 task 翻转 0.5%），
          于是 (a-μ) 对执行动作几乎没有影响、梯度方向基本随机。

    注意：原实现把 log_std 做成可学习参数配合熵奖励，Normal 的熵对 log_std 的
    梯度恒为 1，会把 log_std 一路推到上界（std=2.72）、策略退化成纯随机；这里
    标准差始终是固定常数（高斯模式下仅用于采样，且不参与梯度）。
    """

    def __init__(self, state_dim, action_dim, hidden=128, std=1.0):
        super().__init__()
        # hidden 可以是 int（两层等宽，历史行为）或 list（论文补充材料
        # Section D(1) 的 128-64-64，由 config.NET_HIDDEN 传入）
        hs = [int(hidden), int(hidden)] if isinstance(hidden, int) else list(hidden)
        layers, prev = [], state_dim
        for h in hs:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        layers.append(nn.Linear(prev, action_dim))
        self.net = nn.Sequential(*layers)
        self.register_buffer('std_value', torch.tensor(float(std)))
        # σ 可学习（论文式(21) 的熵项 σ_ent·S[π] 才有梯度）。夹在 [SIG_MIN,SIG_MAX]
        # 之间，避免熵奖励把 σ 一路推到上界导致策略退化成纯随机。
        self.log_std = (nn.Parameter(torch.full((action_dim,), float(np.log(std))))
                        if LEARNABLE_STD else None)

    def forward(self, x):
        mean = self.net(x)
        if self.log_std is not None:
            std = self.log_std.clamp(LOGSTD_MIN, LOGSTD_MAX).exp().expand_as(mean)
        else:
            std = self.std_value.expand_as(mean)
        return mean, std


# ============ 候选上的策略分布 ============

def masked_minmax(v, mask):
    """按行 Min-Max 归一化（越大越好），只在 mask=1 的候选上统计

    与 agent.state_action._minmax 严格同构（列打分已是 [0,1]，这里对加权和做归一化），
    所以"argmax(final)" == decode_* 的结果；退化（候选全相等）时取 1/n_valid。
    """
    valid = mask > 0
    inf = torch.full_like(v, float('inf'))
    ninf = torch.full_like(v, float('-inf'))
    mn = torch.where(valid, v, inf).min(dim=1, keepdim=True).values
    mx = torch.where(valid, v, ninf).max(dim=1, keepdim=True).values
    n = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
    y = (v - mn) / (mx - mn + 1e-12)
    y = torch.where((mx - mn) < 1e-6, torch.full_like(y, 0.0) + 1.0 / n, y)
    return torch.where(valid, y, torch.zeros_like(y))


def masked_soft_minmax(v, mask, tau):
    """按行**软** Min-Max 归一化（越大越好），只在 mask=1 的候选上统计

    与 agent.state_action._soft_minmax 严格同构（numpy 那边候选已按掩码筛过，
    所以没有 masked 版本），因此 argmax 与硬 Min-Max、与 decode_* 完全一致：
        y_c = (v_c − smin_τ) / (smax_τ − smin_τ)，τ→0⁺ 回到硬 Min-Max。
    与 masked_minmax 的唯一区别：min/max 换成 log-sum-exp（梯度处处非零）。
    """
    valid = mask > 0
    tau = max(float(tau), 1e-6)
    big = 1e30
    z = v / tau
    smax = tau * torch.logsumexp(torch.where(valid, z, -big), dim=1, keepdim=True)
    smin = -tau * torch.logsumexp(torch.where(valid, -z, -big), dim=1, keepdim=True)
    n = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
    y = (v - smin) / (smax - smin).clamp(min=1e-6)
    # 退化（候选全相等）时与硬 Min-Max 一致地取 1/n
    inf = torch.full_like(v, float('inf'))
    ninf = torch.full_like(v, float('-inf'))
    mn = torch.where(valid, v, inf).min(dim=1, keepdim=True).values
    mx = torch.where(valid, v, ninf).max(dim=1, keepdim=True).values
    y = torch.where((mx - mn) < 1e-6, torch.zeros_like(y) + 1.0 / n, y)
    return torch.where(valid, y, torch.zeros_like(y))


def candidate_logits(role, raw, feats, mask, scale):
    """原始权重 → 每个候选的 logit（无效候选置 MASKNEG）

    raw  : [B, K+J]
    feats: [B, N, K+J]（后 J 列是各调整项，列号见 CAND_ADJ_COLS）
    mask : [B, N]（1=有效候选）

    与 agent.state_action.candidate_final_scores 严格同式（聚合方式见 config.SCORE_AGG）：
      'wavg'      : final = Σ_k w_k·S_k / Σ_k w_k + Σ_j w_j·adj_j   ← 默认，梯度不退化
      'minmax'    : final = minmax_c(Σ_k w_k·S_k) + Σ_j w_j·adj_j    ← 论文式(18)，梯度死
      'softminmax': final = 软minmax_c(Σ_k w_k·S_k) + Σ_j w_j·adj_j  ← 可微归一化
    三者 argmax 相同（都是 x 的严格单调变换）；minmax 下顶部候选恒被映到 1，
    ∂final/∂w 恒为 0（机器头梯度死的根因），softminmax 保留非零梯度。
    四个动作解码策略的消融（论文 Table III）在此与 numpy 路径逐项对齐，见
    agent.state_action.decode_weights：
      'sigmoid': w = raw（恒等映射，权重不再压进 (0,1)）
      'nonorm' : 不除以 Σ_k w_k
      'ts'/'ms'/'as': 对应角色的调整列权重置 0
    """
    k = CAND_PDR_K[role]
    scope = sigmoid_scope()          # 惰性读 config.SIGMOID_SCOPE，与 numpy 路径同源
    if ablated('sigmoid'):
        w = raw[:, :k]                                             # [B,K] 恒等映射
    else:
        # 'task_only'（论文式(16)）：只有任务智能体的 PDR 权重过 sigmoid；
        # 机器/AGV 的 PDR 权重取 raw 原值。
        sig_pdr = (scope == 'all') or (scope == 'task_only' and role == 'task')
        w = torch.sigmoid(raw[:, :k]) if sig_pdr else raw[:, :k]

    # 调整权重 w_TS/w_MS/w_AS：**论文补充材料 D(7) 的固定超参 5/1/5**，
    # 不是动作的一维（式(13)(14)(16) 的动作只有 PDR 权重）。这里以常量张量
    # 参与解码，与 agent.state_action.decode_weights 严格同值。
    import config as _cfg                     # 惰性读：口径可能在 import 之后才恢复
    fixed_adj = {'task': 5.0, 'machine': 1.0, 'agv': 5.0}[role]
    adj_w = torch.full((raw.shape[0], 1), float(fixed_adj),
                       device=raw.device, dtype=raw.dtype)
    if ablated(ROLE_ABLATION_NAME.get(role, '')):
        adj_w = torch.zeros_like(adj_w)                          # 该调整策略失效
    normalize = not ablated('nonorm')
    x = (feats[:, :, :k] * w.unsqueeze(1)).sum(-1)                 # [B,N]
    agg = score_agg()                                              # 惰性读 config.SCORE_AGG
    norm_mask = ((mask != 0).to(mask.dtype) if getattr(_cfg, 'DECODE_FILTER_ORDER', 'before_priority') == 'after_priority'
                 else mask)
    if agg == 'minmax':
        final = masked_minmax(x, norm_mask)
    elif agg == 'softminmax':
        # 先除 Σ|w| 化到尺度不变的"加权平均"再软 Min-Max（与 numpy 路径
        # agent.state_action.soft_minmax_input 同式）。不除的话"所有权重一起缩小"
        # 会把 x→0、y→常数（均匀分布）且梯度归零 —— 实测 650 episode 训死在那里。
        final = masked_soft_minmax(
            x / w.sum(-1, keepdim=True).abs().clamp(min=1e-6), norm_mask, soft_norm_tau())
    elif normalize:
        # |Σw|：权重全为 sigmoid 时与原来一致；raw 权重可能为负（见 decode_weights）
        final = x / w.sum(-1, keepdim=True).abs().clamp(min=1e-6)
    else:
        final = x
    adj = (feats[:, :, k:] * adj_w.unsqueeze(1)).sum(-1)           # [B,N]
    return ((final + adj) * scale).masked_fill(mask <= 0, MASKNEG)



class Critic(nn.Module):
    def __init__(self, state_dim, hidden=128):
        super().__init__()
        # 与 Actor 一致：hidden 可为 int 或 list（论文 128-64-64）
        hs = [int(hidden), int(hidden)] if isinstance(hidden, int) else list(hidden)
        layers, prev = [], state_dim
        for h in hs:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ============ PopArt（论文 Algorithm 3 line 23-24）============

class RunningMeanStd:
    """滑动均值/方差（PopArt 的统计部分）

    论文 Algorithm 3 line 23-24 原文：
        "Compute advantage estimate A via GAE using PopArt"
        "Compute reward-to-go R on τ and normalize with PopArt"

    PopArt = 自适应输出层归一化：critic 始终在**归一化尺度**下预测，
    统计量（μ/σ）更新后，把输出层权重与偏置按 μ/σ 重新缩放，
    从而"改变归一化尺度"不会破坏已有函数逼近。

    完整的 PopArt 需要三部分：① 目标归一化 ② 输出层重缩放 ③ 统计更新。
    这里实现全部三部分（见 PopArtNormalizer），本类只负责统计。
    """

    def __init__(self):
        self.mean = 0.0
        self.var = 1.0
        self.count = 1e-4

    def update(self, x):
        x = np.asarray(x, dtype=np.float64).ravel()
        b = x.size
        if b == 0:
            return
        bm, bv = x.mean(), x.var()
        delta = bm - self.mean
        tot = self.count + b
        self.mean = self.mean + delta * b / tot
        self.var = (self.var * self.count + bv * b + delta ** 2 * self.count * b / tot) / tot
        self.count = tot

    @property
    def std(self):
        return float(np.sqrt(max(self.var, 1e-8)))


class PopArtNormalizer:
    """论文的 PopArt 归一化（对 GAE 优势与 reward-to-go 同时生效）

    用法：
        norm = PopArtNormalizer()
        # 采样一批**未归一化**的 reward-to-go：
        norm.update_returns(R)          # 更新 μ/σ，并重缩放 critic 输出层
        R_n, A_n = norm.normalize(R, A) # 得到归一化尺度下的 return / advantage

    与"简单地把奖励除以滑动标准差"的区别（这是论文与常见实现的关键差异）：
      ① 归一化对象是 **reward-to-go**（不是逐步奖励），优势由 GAE 在**原始尺度**
         上算出后再一并归一化 —— 论文的顺序是 line 23 算 A（GAE），line 24 归一化 R；
      ② 统计量变化时 **critic 输出层被重新缩放**（w ← w/σ, b ← (b−μ)/σ），
         所以归一化尺度改变不会让 critic 突然失效 —— 这在 TTC 量级随
         Jnew 从 100 变到 200 时尤其重要（我们的 reward 量级随实例规模漂移）。
    """

    def __init__(self, eps=1e-5):
        self.rms = RunningMeanStd()
        self.eps = eps

    # --- critic 输出层的重缩放（PopArt 的核心）---
    @staticmethod
    def rescale_output(linear, old_mu, old_std, new_mu, new_std):
        """把 critic 末层从"旧归一化尺度"映射到"新归一化尺度"

        旧尺度：v = w·h + b  表示归一化价值 (真实值 − old_mu)/old_std
        新尺度需要 v' = (真实值 − new_mu)/new_std
        代入真实值 = w·h·old_std + b·old_std + old_mu
        => v' = w·(old_std/new_std)·h + (b·old_std + old_mu − new_mu)/new_std
        """
        import torch
        with torch.no_grad():
            w = linear.weight
            b = linear.bias
            ratio = (old_std / max(new_std, 1e-8))
            w.mul_(ratio)
            if b is not None:
                b.mul_(old_std / max(new_std, 1e-8)).add_(
                    (old_mu - new_mu) / max(new_std, 1e-8))

    def update_stats(self, x):
        """用新的 reward-to-go 样本更新 μ/σ，并返回 (old_mu, old_std, new_mu, new_std)"""
        old_mu, old_std = self.rms.mean, self.rms.std
        self.rms.update(x)
        return old_mu, old_std, self.rms.mean, self.rms.std

    def normalize(self, returns, advantages):
        """把 return/advantage 转到归一化尺度"""
        mu, sd = self.rms.mean, self.rms.std
        return (returns - mu) / max(sd, 1e-8), advantages / max(sd, 1e-8)


# ============ 经验存储 ============

class RolloutBuffer:
    """一个 batch 的 transition

    actions  : actor 输出的原始权重向量（Gaussian 模式下是**采样后**的权重）
    act_idx  : 实际被执行的那个候选的下标（Categorical 模式下的动作；Gaussian 模式
               下也记下来，方便和 cand 一起复现"被执行的动作"）
    cand     : 该决策点的候选特征 [n_cand, K+1]，用于在更新时**精确复现** logits
               （状态向量里只有候选特征的统计量，无法还原出打分，所以必须存）
    cand_mask: 候选有效性掩码 [n_cand]（1=有效）。论文口径下 task 的掩码 =
               可立即取料的任务，必须与采样时严格一致，否则复现出来的分布
               和当时采样用的分布不同，ratio 就不是真正的概率比。
    """

    def __init__(self):
        self.states = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []
        self.act_idx = []
        self.cands = []
        self.cand_masks = []
        self.critic_states = []
        self.policy_masks = []

    def add(self, state, action, log_prob, reward, value, done,
            act_idx=None, cand=None, cand_mask=None, critic_state=None, policy_mask=1.0):
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)
        self.act_idx.append(-1 if act_idx is None else int(act_idx))
        self.cands.append(None if cand is None else np.asarray(cand, dtype=np.float32))
        self.cand_masks.append(None if cand_mask is None
                              else np.asarray(cand_mask, dtype=np.float32))
        self.critic_states.append(np.asarray(state if critic_state is None else critic_state,
                                            dtype=np.float32))
        self.policy_masks.append(float(policy_mask))

    def extend(self, other):
        self.states.extend(other.states)
        self.actions.extend(other.actions)
        self.log_probs.extend(other.log_probs)
        self.rewards.extend(other.rewards)
        self.values.extend(other.values)
        self.dones.extend(other.dones)
        self.act_idx.extend(other.act_idx)
        self.cands.extend(other.cands)
        self.cand_masks.extend(other.cand_masks)
        self.critic_states.extend(other.critic_states)
        self.policy_masks.extend(other.policy_masks)

    def clear(self):
        self.states.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.values.clear()
        self.dones.clear()
        self.act_idx.clear()
        self.cands.clear()
        self.cand_masks.clear()
        self.critic_states.clear()
        self.policy_masks.clear()

    def __len__(self):
        return len(self.rewards)


# ============ PPO智能体 ============

class PPOAgent:
    def __init__(self, state_dim, action_dim, device='cpu', name='agent', critic_state_dim=27):
        self.device = device
        self.name = name                      # 'task' / 'machine' / 'agv'，决定候选特征怎么读
        self.actor = Actor(state_dim, action_dim, hidden=NET_HIDDEN,
                           std=ACTOR_STD).to(device)
        # 论文式(24)：critic 输入 = 状态 s_i 拼接一个长度 NOISE_LEN 的 N(0,ε²)
        # 噪声向量，每 NOISE_EVERY 个 episode 重新随机生成一次（正文："randomly
        # generate a noise vector and keep it unchanged for 100 episodes"）。
        # 噪声只进 critic，不进 actor —— 这是"noise-regularized advantage value"
        # 的做法，用来抑制优势函数过拟合。
        self.noise_len = int(NOISE_LEN)
        self.critic_state_dim = critic_state_dim
        self.critic = Critic(critic_state_dim + self.noise_len,
                             hidden=NET_HIDDEN).to(device)
        self.noise = np.zeros(self.noise_len, dtype=np.float32)
        self.opt_actor = optim.Adam(self.actor.parameters(), lr=LR_ACTOR)
        self.opt_critic = optim.Adam(self.critic.parameters(), lr=LR_CRITIC)
        self.gamma = GAMMA
        self.gae_lambda = GAE_LAMBDA
        self.clip_eps = CLIP_EPS
        self.entropy_coef = ENTROPY_COEF
        self.update_epochs = UPDATE_EPOCHS
        # 构造时快照一次，便于消融脚本通过修改 train_mappo.ACTION_DIST 切换（同 _ablate_train）
        self.action_dist = ACTION_DIST
        self.logit_scale = ACTION_LOGIT_SCALE
        if self.action_dist == 'categorical' and self.name not in CAND_FEAT_DIM:
            raise ValueError(f'未知角色 {self.name}，无法构造候选上的 Categorical 策略')
        self.rew_rms = RunningMeanStd()
        self.popart = PopArtNormalizer()      # 论文 Algorithm 3 line 23-24

    # ---------- 论文式(24) 的 critic 噪声向量 / 学习率调度 ----------

    def _critic_in(self, state_t):
        """把噪声向量拼到 critic 输入末尾（论文式(24)）；noise_len=0 时原样返回"""
        if self.noise_len <= 0:
            return state_t
        n = torch.as_tensor(self.noise, device=state_t.device,
                            dtype=state_t.dtype).unsqueeze(0)
        return torch.cat([state_t, n.expand(state_t.shape[0], -1)], dim=-1)

    def resample_noise(self, episode_idx):
        """每 NOISE_EVERY 个 episode 重抽一次噪声（论文：保持 100 集不变）"""
        if self.noise_len <= 0:
            return False
        every = max(int(NOISE_EVERY), 1)
        if episode_idx % every == 0:
            self.noise = np.random.normal(
                0.0, NOISE_EPS, self.noise_len).astype(np.float32)
            return True
        return False

    def set_lr(self, lr_actor, lr_critic):
        """按论文的线性递减调度改写优化器学习率"""
        for g in self.opt_actor.param_groups:
            g['lr'] = lr_actor
        for g in self.opt_critic.param_groups:
            g['lr'] = lr_critic

    # ---------- 策略 ----------

    def _feats_tensor(self, feats, mask=None):
        """候选特征 → ([1,N,F], mask[1,N])

        mask=None 表示全部候选有效（machine/agv 以及旧行为）；task 智能体传
        task_candidate_mask(env)（论文口径下 = 可立即取料的任务），无效候选的
        logit 会被 candidate_logits 置成 MASKNEG，且 min-max 只在有效候选上做
        —— 与 agent.state_action.decode_task_action 严格同式。
        """
        f = torch.as_tensor(np.asarray(feats, dtype=np.float32), device=self.device)
        if f.dim() == 2:
            f = f.unsqueeze(0)
        if mask is None:
            m = torch.ones(f.shape[0], f.shape[1], device=self.device)
        else:
            m = torch.as_tensor(np.asarray(mask, dtype=np.float32), device=self.device)
            if m.dim() == 1:
                m = m.unsqueeze(0)
        return f, m

    def act(self, state, feats, deterministic=False, mask=None, critic_state=None):
        """在**离散候选**上执行一次决策

        返回 (raw_weights, chosen_idx, log_prob, value)：
          raw_weights : actor 原始输出（Gaussian 模式下是采样后的权重）
          chosen_idx  : 实际被执行的动作 = 候选列表里的下标
          log_prob    : 该动作的 log π —— categorical 模式是 Categorical(logits) 的
                        log 概率（与执行动作严格对应）；gaussian 模式是权重的高斯 log 概率
        """
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            mean, std = self.actor(state_t)
            cs = np.asarray(state if critic_state is None else critic_state, dtype=np.float32)
            if cs.size != self.critic_state_dim:
                # Legacy evaluation callers need only the actor output.
                if not deterministic:
                    raise ValueError('Training requires SF1-SF4 critic observation')
                cs = np.zeros(self.critic_state_dim, dtype=np.float32)
            value = self.critic(self._critic_in(torch.as_tensor(cs, device=self.device).unsqueeze(0)))
            if POPART_ENABLED:
                value = value * self.popart.rms.std + self.popart.rms.mean
            f, mask = self._feats_tensor(feats, mask)

            if self.action_dist == 'categorical':
                logits = candidate_logits(self.name, mean, f, mask, self.logit_scale)
                if deterministic:
                    idx = torch.argmax(logits, dim=-1)
                    log_prob = torch.zeros(1, device=self.device)
                else:
                    dist = Categorical(logits=logits)
                    idx = dist.sample()
                    log_prob = dist.log_prob(idx)
                raw_used = mean
                chosen = int(idx.item())
            else:
                # 论文原始做法：先对权重采样，再 argmax 解码
                if deterministic:
                    raw_used = mean
                    log_prob = torch.zeros(1, device=self.device)
                else:
                    dist = Normal(mean, std)
                    raw_used = dist.sample()
                    log_prob = dist.log_prob(raw_used).sum(dim=-1)
                logits = candidate_logits(self.name, raw_used, f, mask, self.logit_scale)
                chosen = int(torch.argmax(logits, dim=-1).item())

        return (raw_used.squeeze(0).cpu().numpy(), chosen,
                float(log_prob.item()), float(value.item()))

    def value_only(self, critic_state):
        """Value for a joint transition whose machine action is delta_0."""
        with torch.no_grad():
            cs=torch.as_tensor(critic_state,dtype=torch.float32,device=self.device).unsqueeze(0)
            value=self.critic(self._critic_in(cs))
            if POPART_ENABLED:value=value*self.popart.rms.std+self.popart.rms.mean
        return float(value.item())

    def get_action(self, state, deterministic=False):
        """旧接口：只返回权重（高斯模式），不涉及候选。

        只在"想直接看网络输出的权重"时用；训练/评估走 act()。
        """
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            mean, std = self.actor(state_t)
            cs = state_t if state_t.shape[-1] == self.critic_state_dim else torch.zeros(
                (1, self.critic_state_dim), device=self.device)
            value = self.critic(self._critic_in(cs))
            if POPART_ENABLED:
                value = value * self.popart.rms.std + self.popart.rms.mean
            if deterministic:
                action = mean
                log_prob = torch.zeros(1, device=self.device)
            else:
                dist = Normal(mean, std)
                action = dist.sample()
                log_prob = dist.log_prob(action).sum(dim=-1)
        return action.squeeze().cpu().numpy(), float(log_prob.item()), float(value.item())

    def update(self, buffer):
        if len(buffer) == 0:
            return {}

        # --- 优势估计（论文 Algorithm 3 line 23：在**原始尺度**上做 GAE）---
        rewards = np.array(buffer.rewards, dtype=np.float64)
        values_arr = np.array(buffer.values, dtype=np.float64)
        returns = np.zeros_like(rewards)
        advantages = np.zeros_like(rewards)
        if ADV_MODE == 'episode':
            # 每 episode 一条 Monte-Carlo 优势：A_i = G_episode - V(s_i)
            #
            # 为什么需要这个开关：实测 per-decision GAE 的梯度方向在独立两半 batch 上
            # 相关性 cos ≈ -0.11~+0.14（4.4k 和 17.5k transitions 都一样），也就是
            # PPO 每步更新的方向基本是随机方向 —— 这就是 1500 episode 训练曲线一条
            # 直线的原因。原因是"当前决策"对单步奖励的贡献只有 ~15（原始单位），
            # 而 critic 残差（=优势里的噪声）有 ~300，信噪比 ~4%，单步信用分配拿不到
            # 信号。改成 episode 级优势后，信号变成"这一集整体好不好"（跨规则 TTC 差
            # ~5000），噪声是 critic 误差在 ~530 步上的聚合，信噪比大幅改善。
            G = np.zeros_like(rewards)
            start = 0
            for i in range(len(rewards)):
                if buffer.dones[i] or i == len(rewards) - 1:
                    G[start:i + 1] = rewards[start:i + 1].sum()
                    start = i + 1
            returns = G.copy()
            advantages = G - values_arr
        else:
            advantages, returns = compute_gae(rewards, values_arr, buffer.dones,
                                              self.gamma, self.gae_lambda)

        # --- PopArt 归一化（论文 Algorithm 3 line 24）---
        # 顺序严格按论文：line 23 先在**原始尺度**上用 GAE 算优势 A，
        # line 24 再用 PopArt 归一化 reward-to-go R（PopArt 同时把 A 归一化）。
        # 统计量更新后要**重缩放 critic 输出层**，否则归一化尺度一变，
        # critic 的函数逼近就失效了（我们的 reward 量级随 Jnew 从 100 到 200
        # 漂移近一倍，这一步是必需的）。
        old_mu, old_std, new_mu, new_std = self.popart.update_stats(returns)
        if POPART_ENABLED:
            out_layer = getattr(self.critic, 'net', None)
            last = out_layer[-1] if out_layer is not None and len(out_layer) else None
            if isinstance(last, torch.nn.Linear):
                PopArtNormalizer.rescale_output(
                    last, old_mu, old_std, new_mu, new_std)
            returns, advantages = self.popart.normalize(returns, advantages)
            scale = float(new_std)
        else:
            # 回退：只做优势标准化（旧的近似口径）
            self.rew_rms.update(returns)
            scale = float(np.sqrt(self.rew_rms.var) + 1e-8)
            returns = returns / scale
            advantages = advantages / scale

        states = torch.FloatTensor(np.array(buffer.states)).to(self.device)
        old_log_probs = torch.FloatTensor(np.array(buffer.log_probs)).to(self.device)
        old_values = torch.FloatTensor(values_arr).to(self.device)
        if POPART_ENABLED:
            old_values = (old_values - new_mu) / max(new_std, 1e-8)
        else:
            old_values = old_values / scale
        critic_states = torch.FloatTensor(np.array(buffer.critic_states)).to(self.device)
        policy_masks = torch.FloatTensor(buffer.policy_masks).to(self.device)
        returns_t = torch.FloatTensor(returns).to(self.device)
        adv_t = torch.FloatTensor(advantages).to(self.device)
        if len(adv_t) > 1:
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        # --- 动作表示：categorical 用候选下标 + 候选特征，gaussian 用权重向量 ---
        use_cat = self.action_dist == 'categorical'
        if use_cat and any(c is None for c in buffer.cands):
            raise ValueError(
                f'[{self.name}] categorical 模式需要 buffer 里带候选特征（cand），'
                f'请用 train_mappo.collect_episode 收集数据（它会把候选特征一起存下来），'
                f'否则无法在更新时复现 logits。')
        if use_cat:
            F = CAND_FEAT_DIM[self.name]
            max_n = max(len(c) for c in buffer.cands)
            feats_np = np.zeros((len(buffer), max_n, F), dtype=np.float32)
            mask_np = np.zeros((len(buffer), max_n), dtype=np.float32)
            # 掩码优先用采样时存下来的（论文口径下 task 的掩码 = 可立即取料的任务）；
            # 没存掩码时退回"前缀有效"（machine/agv 与旧行为）。
            masks = getattr(buffer, 'cand_masks', None)
            for i, c in enumerate(buffer.cands):
                n = min(len(c), max_n)
                feats_np[i, :n, :] = c[:n]
                m = None if not masks else masks[i]
                if m is None:
                    mask_np[i, :n] = 1.0
                else:
                    n_m = min(len(m), max_n)
                    mask_np[i, :n_m] = np.asarray(m, dtype=np.float32).ravel()[:n_m]
            feats_t = torch.from_numpy(feats_np).to(self.device)
            mask_t = torch.from_numpy(mask_np).to(self.device)
            act_idx = torch.LongTensor(np.array(buffer.act_idx, dtype=np.int64)).to(self.device)
        else:
            actions = torch.FloatTensor(np.array(buffer.actions)).to(self.device)

        N = len(buffer)
        actor_losses, critic_losses, entropies = [], [], []
        for _ in range(self.update_epochs):
            idx = torch.randperm(N)
            for start in range(0, N, BATCH_SIZE):
                mb = idx[start:start + BATCH_SIZE]
                mb_states = states[mb]
                mb_old_lp = old_log_probs[mb]
                mb_returns = returns_t[mb]
                mb_old_v = old_values[mb]
                mb_adv = adv_t[mb]

                mean, std = self.actor(mb_states)
                if use_cat:
                    # 用**存下来的候选特征 + 当前权重**精确复现当时那个候选上的
                    # 分布，所以 log π(执行的那个候选) 与采样时严格同分布，
                    # ratio 才是真正的概率比。
                    logits = candidate_logits(self.name, mean, feats_t[mb],
                                              mask_t[mb], self.logit_scale)
                    dist = Categorical(logits=logits)
                    log_probs = dist.log_prob(act_idx[mb])
                    entropy = dist.entropy().mean()
                else:
                    dist = Normal(mean, std)
                    log_probs = dist.log_prob(actions[mb]).sum(dim=-1)
                    entropy = dist.entropy().sum(dim=-1).mean()

                ratio = torch.exp(log_probs - mb_old_lp)
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * mb_adv
                pm = policy_masks[mb]
                actor_loss = -(torch.min(surr1, surr2) * pm).sum() / pm.sum().clamp_min(1) - self.entropy_coef * entropy

                v = self.critic(critic_states[mb]).squeeze(-1)
                # 论文式(23)：Huber loss + 价值裁剪
                v_clipped = mb_old_v + torch.clamp(v - mb_old_v, -self.clip_eps, self.clip_eps)
                critic_loss = torch.max(
                    nn.functional.smooth_l1_loss(v, mb_returns, reduction='none'),
                    nn.functional.smooth_l1_loss(v_clipped, mb_returns, reduction='none'),
                ).mean()

                self.opt_actor.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
                self.opt_actor.step()

                self.opt_critic.zero_grad()
                critic_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
                self.opt_critic.step()

                actor_losses.append(actor_loss.item())
                critic_losses.append(critic_loss.item())
                entropies.append(float(entropy.item()))

        return {'actor_loss': float(np.mean(actor_losses)),
                'critic_loss': float(np.mean(critic_losses)),
                'rew_scale': scale,
                # 平均策略熵：塌缩诊断用（熵→0 说明策略已经退化成"固定动作"，
                # 权重也会被推到饱和，见 config.ENTROPY_COEF）
                'entropy': float(np.mean(entropies)) if entropies else float('nan')}


# ============ 奖励计算（论文 Algorithm 2）============

def _est_transport_time(env):
    """一个物流任务（pickup + delivery 两段）的标称运输时间(min)，即论文式(2)(3)的 TLT"""
    return getattr(env.cfg, "TLT_SEC", 221.0) / 60.0


def _transport_wait(env, job):
    """估计 job 还需要多久才被送到下一台机器（只算运输，不含机器排队）"""
    est = _est_transport_time(env)
    for agv in env.agvs:
        if agv.current_task is not None and agv.current_task.get("job") is job:
            return max(0.0, agv.busy_until - env.current_time)
        ahead = 0
        for tk in agv.task_list:
            if tk.get("job") is job:
                return max(0.0, agv.busy_until - env.current_time) + (ahead + 1) * est
            ahead += 1
    return est          # 还没派车：按一次运输估


def estimated_completion(env, job):
    """前瞻估计工件完工时间：把"这次决策"的影响体现出来。

    旧实现是 `current_time + remaining_processing_time`，其中剩余时间用的是
    process 均值/已分配机器工时，**完全不考虑机器排队和 AGV 运输**。后果（实测）：
      - 在任意一个决策点上换任务，90% 的状态下 ΔEWT 恰好为 0
      - 换机器：89% 为 0；换 AGV：100% 为 0
    也就是"当前这一步决策"对单步奖励几乎没有影响（mean|ΔEWT| = 0.64，而单步奖励
    总量级 mean|ΔEWT| = 14.6 全来自时间推进，即过去决策的延迟后果）。
    于是 PPO 的 per-step 优势里没有当前动作的信息 —— 实测两半 batch 的梯度
    cos ≈ 0，更新方向基本是随机方向，1500 episode 训练曲线一条直线。

    这里改成"排队 + 加工 + 运输"的前瞻：
      ready  = max(现在, 该机器的 busy_until, 运输到位时刻)
      finish = ready + 本工序在该机器上的加工时间
      后续工序：再加 (一次运输估计 + 该工序均值加工时间)
    它对"把任务派给哪台机器"是敏感的（机器越忙，完工估计越晚），
    也对"现在派不派车"敏感。

    注意：这**不改变目标**。Φ 仍然是 Σ w_j·max(0, 估计完工 - 交货期)，且终局时
    Φ = TTC，所以整集奖励之和依然是 Φ(s_0) - TTC（Φ(s_0) 与策略无关），
    只是把同样的总额更均匀地摊到每个决策步上，让信用分配有信号。
    """
    idx = job.current_op_idx
    if idx >= len(job.operations):
        return env.current_time
    op = job.operations[idx]
    pts = op.get("processing_times")

    loc = job.location
    if isinstance(loc, str) and loc.startswith("machine_"):
        # 已在目标机器上（输入缓冲区排队 或 正在加工）
        mid = int(loc.split("_")[1])
        ready = max(env.current_time, env.machines[mid].busy_until)
        p = pts[mid] if (pts and mid in pts) else op["processing_time"]
    else:
        # 还没到机器：等运输 + 等机器空
        ready = env.current_time + _transport_wait(env, job)
        mid = op.get("machine_id")
        if mid is not None:
            ready = max(ready, env.machines[mid].busy_until)
        p = pts[mid] if (mid is not None and pts and mid in pts) else op["processing_time"]

    finish = ready + p
    # 后续工序：一次运输 + 该工序均值加工时间
    est = _est_transport_time(env)
    for i in range(idx + 1, len(job.operations)):
        finish += est + job.operations[i]["processing_time"]
    return finish


def _job_rt_eq5(env, job):
    """论文式(5) RTP_g = Σ(TPT−FTPT) + Σ(TDLT−FTDLT)

    即"剩余加工 + 剩余运输"：剩余加工用 job.remaining_processing_time，
    剩余运输按还需几段物流任务（工序 cur..N-1 各一段 + 成品运输一段）× TLT。
    刻意**不含**机器排队等待——那属于 estimated_completion 的前瞻口径，
    会让 EWT 提前"看到"拥堵，与论文 Algorithm 2 的 RT 定义不一致。
    """
    if job.completed:
        return 0.0
    return env.remaining_processing(job) + env.remaining_delivery(job)


def compute_ewt(env):
    """Σ EWT_i(t)：论文 Algorithm 2 — 已完成用 C_i，未完成用 t + RT_i（式(5)）"""
    total = 0.0
    for job in env.jobs:
        if job.completed:
            ewt = max(0.0, job.completion_time - job.due_date) * job.weight
        else:
            ewt = max(0.0, env.current_time + _job_rt_eq5(env, job) - job.due_date) \
                * job.weight
        total += ewt
    return total


def compute_reward(env, prev_ewt, prev_idle):
    """论文 Algorithm 2

      r_t = ΣEWT_i(t) − ΣEWT_i(t+1) − α · (Σ_xk ITM_xk / Σ_x N_x)

    两项单位统一为分钟。旧实现是
      (ewt_diff*0.01) - 0.1*idle_ratio*200 + shape1 + shape2
    其中 idle 项被放大到 [0,20]、还有一个 slack<0 时给 +2 的 shape1（等于奖励"已经
    拖期"的状态、方向相反），真正的目标信号被完全淹没。
    """
    curr_ewt = compute_ewt(env)
    curr_idle = env.cum_machine_idle_time

    delta_ewt = prev_ewt - curr_ewt
    mean_idle = (curr_idle - prev_idle) / max(len(env.machines), 1)

    reward = delta_ewt - ALPHA_IDLE * mean_idle
    return reward, curr_ewt, curr_idle


# ============ 收集 episode ============

def collect_episode(task_agent, machine_agent, agv_agent, seed=0, training=True,
                    collect=True):
    """One transition per joint decision, including all execution until t+1."""
    env = ShopEnv(seed=seed)
    env.reset()
    buffers = {k: RolloutBuffer() for k in ('task', 'machine', 'agv')}
    prev_ewt = initial_ewt = compute_ewt(env)
    prev_idle = env.cum_machine_idle_time
    decisions = 0
    raw_rewards = []
    weights = {k: [] for k in buffers}
    env.step()
    while not env.done and decisions < MAX_DECISIONS:
        if not env._is_decision_point() or not env.task_pool:
            break  # A nonterminal state with no future event is a simulation failure.
        gs = get_global_state(env)
        task_state = build_task_state(env, gs)
        critic_state = task_state.copy()  # Eq. (24): same SF1-SF4 for all critics.
        tc = task_candidate_features(env)
        mask = task_candidate_mask(env)
        tw, ti, tlp, tv = task_agent.act(task_state, tc, deterministic=not training,
                                        mask=mask, critic_state=critic_state)
        task = env.task_pool[ti]
        ms = build_machine_state(env, task, gs)
        machine_id = None
        machine_active = task['type'] == 'to_machine'
        if machine_active:
            mids, mc = machine_candidate_features(env, task)
            if mids is None:
                raise RuntimeError('Selected task has no available machine')
        else:
            mc = np.zeros((1, CAND_FEAT_DIM['machine']), dtype=np.float32)
        machine_mask = (np.asarray([1. if env.machine_available(mid) else
                                   (-1. if getattr(env.cfg, 'DECODE_FILTER_ORDER', 'before_priority') == 'after_priority' else 0.)
                                   for mid in mids], dtype=np.float32)
                        if machine_active else None)
        if machine_active:
            mw, mi, mlp, mv = machine_agent.act(ms, mc, deterministic=not training,
                                               critic_state=critic_state, mask=machine_mask)
        else:
            mw=np.zeros(CAND_W_DIM['machine'],dtype=np.float32);mi=0;mlp=0.0
            mv=machine_agent.value_only(critic_state)
        if machine_active:
            machine_id = mids[mi]
        avs = build_agv_state(env, task, gs, machine_id=machine_id)
        aids, ac = agv_candidate_features(env, task)
        aw, ai, alp, av = agv_agent.act(avs, ac, deterministic=not training,
                                       critic_state=critic_state)
        env.step((ti, machine_id, aids[ai]))
        env.step()  # Observe execution, including the last delivery to finished goods.
        decisions += 1
        reward, prev_ewt, prev_idle = compute_reward(env, prev_ewt, prev_idle)
        raw_rewards.append(reward)
        rows = {'task': (task_agent, task_state, tw, tlp, tv, ti, tc, mask, 1.0),
                'machine': (machine_agent, ms, mw, mlp, mv, mi, mc, machine_mask, float(machine_active)),
                'agv': (agv_agent, avs, aw, alp, av, ai, ac, None, 1.0)}
        for role, (agent, obs, action, lp, val, idx, cand, cmask, active) in rows.items():
            weights[role].append(np.asarray(action))
            if collect:
                cs = np.concatenate([critic_state, agent.noise.copy()])
                buffers[role].add(obs, action, lp, reward, val, env.done,
                                  act_idx=idx, cand=cand, cand_mask=cmask,
                                  critic_state=cs, policy_mask=active)
    ttc = env.finalize()
    done, n_done, n_jobs = env.completion_stats()
    info = {'ttc': ttc, 'decisions': decisions, 'makespan': env.current_time,
            'done': done, 'completed_jobs': n_done, 'n_jobs': n_jobs,
            'reward_mean': float(np.mean(raw_rewards)) if raw_rewards else 0.0,
            'reward_total': float(sum(raw_rewards)),
            'reward_expected': initial_ewt - compute_ewt(env)
                               - ALPHA_IDLE * env.cum_machine_idle_time / len(env.machines),
            'weights': weights}
    return ttc, decisions, buffers['task'], buffers['machine'], buffers['agv'], info


def policy_weight_report(agents, seeds, names=None):
    """统计三个智能体输出的PDR权重均值（论文 Fig.9 的行为分析）

    输出已做 sigmoid，可以直接看每个智能体偏向哪条规则。
    """
    task_names = ['BEWT', 'LWKR', 'CR', 'EDD', 'S/RT', 'w_TS']
    machine_names = ['SURM', 'SDPT', 'SCTM', 'w_MS']
    agv_names = ['SPUT', 'SCTA', 'SCPT', 'w_AS']
    acc = {'task': [], 'machine': [], 'agv': []}
    for sd in seeds:
        _, _, _, _, _, info = collect_episode(
            agents['task'], agents['machine'], agents['agv'],
            seed=sd, training=False, collect=False)
        for k in acc:
            if info['weights'][k]:
                acc[k].append(np.mean(info['weights'][k], axis=0))

    out = {}
    for k, label in [('task', task_names), ('machine', machine_names), ('agv', agv_names)]:
        if not acc[k]:
            continue
        m = np.mean(acc[k], axis=0)
        sig = 1.0 / (1.0 + np.exp(-m))
        out[k] = {n: float(s) for n, s in zip(label, sig)}
        print(f'  {k:8s} 原始输出均值={np.round(m, 2).tolist()}')
        print(f'  {k:8s} sigmoid后     ={ {n: round(float(s),3) for n, s in zip(label, sig)} }')
        # 上面一行对 machine/AGV 是无意义的：task_only 口径下它们的 PDR 权重是 raw
        # （非 sigmoid），w_adj 还可能是 softplus(raw+b)。这里按**解码真正用的**权重
        # 再打一行，避免把"raw 差异被 sigmoid 压平"误读成"权重等权"。
        try:
            from agent.state_action import decode_weights
            w_pdr, w_adj, _ = decode_weights(m, CAND_PDR_K[k], role=k)
            eff = np.concatenate([np.ravel(w_pdr), np.ravel(w_adj)])
            print(f'  {k:8s} 有效权重(解码用)={ {n: round(float(s),3) for n, s in zip(label, eff)} }')
        except Exception:
            pass
    return out


# ============ 评估 ============

def evaluate_policy(task_agent, machine_agent, agv_agent, seeds, verbose=False):
    """在给定的留出实例上用**确定性策略**（取网络输出均值）评估"""
    set_norm_training(False)
    ttcs = []
    for sd in seeds:
        ttc, dec, _, _, _, info = collect_episode(
            task_agent, machine_agent, agv_agent, seed=sd, training=False, collect=False)
        ttcs.append(ttc)
        if verbose:
            print(f'    [eval seed {sd}] TTC={ttc:.0f}  决策数={dec}  makespan={info["makespan"]:.0f}')
    return ttcs


def evaluate_policy_grid(task_agent, machine_agent, agv_agent, grid, seeds):
    """在固定 12 格 (Jnew,DDTH,U) 网格上评估确定性策略。

    训练内评估此前直接 evaluate_policy(EVAL_SEEDS)，而 ShopEnv 的工况来自全局
    config（由训练循环每个 episode 用 STRATIFY_GRID[ep%12] 改写），于是评估继承
    “最后一次训练 episode 的工况”→ 每次评估跑的工况随轮转变，曲线呈锯齿。这里
    显式逐格 apply_disturbance 固定工况，使评估曲线平滑、best 选择公平。
    返回 (平均TTC, 每格平均TTC列表)。
    """
    set_norm_training(False)
    per_cell = []
    all_t = []
    for (J, D, U) in grid:
        apply_disturbance(jnew=J, ddth=D, utilization=U,
                          breakdown=False, rework=False, transport=False)
        cell = []
        for sd in seeds:
            ttc, *_ = collect_episode(task_agent, machine_agent, agv_agent,
                                      seed=sd, training=False, collect=False)
            cell.append(ttc)
        per_cell.append(float(np.mean(cell)))
        all_t.extend(cell)
    return float(np.mean(all_t)), per_cell


def evaluate_pdr_grid(policy, grid, seeds):
    """在固定网格上评估一条规则基线（与 evaluate_policy_grid 同协议）。"""
    set_norm_training(False)
    all_t = []
    for (J, D, U) in grid:
        apply_disturbance(jnew=J, ddth=D, utilization=U,
                          breakdown=False, rework=False, transport=False)
        for sd in seeds:
            env = ShopEnv(seed=sd)
            all_t.append(env.run_episode(policy.get_action))
    return float(np.mean(all_t))


def _run_rule_policy(policy, seeds):
    """用一条固定规则（走 decode_* 动作空间）在给定实例上跑一遍

    基线口径与模型口径解耦（见 composite_pdr.pure_rule_caliber）：否则在
    `SIGMOID_SCOPE=task_only` 的模型上评估时，基线的 ADJ_OFF(-12) 会原样
    参与打分，把 R1~R10 打成 75 万量级（SP +7228% 的来源）。
    """
    from composite_pdr import pure_rule_caliber
    ttcs = []
    with pure_rule_caliber():
        for sd in seeds:
            env = ShopEnv(seed=sd)
            ttcs.append(env.run_episode(policy.get_action))
    return ttcs


def evaluate_pdr(rule, seeds):
    """单规则基线：任务规则 one-hot + 机器/AGV 等权（与 DRL 同一动作空间）。

    ⚠️ 旧实现用的是 agent.pdr_baseline.PDRScheduler：机器选"第一台空闲"、
    AGV 选"第一辆空闲"，完全没用上 PDR 打分，基线被做残（15530~19715），
    与 DRL/复合PDR 不可比，故弃用。
    """
    from composite_pdr import generate_single_pdrs
    return _run_rule_policy(generate_single_pdrs()[rule], seeds)


def evaluate_composite_pdr(seeds):
    from composite_pdr import generate_composite_pdrs
    out = {}
    for i, cp in enumerate(generate_composite_pdrs()):
        out[f'R{i+1}'] = float(np.mean(_run_rule_policy(cp, seeds)))
    return out


def collect_policy_weights(task_agent, machine_agent, agv_agent, seeds):
    """收集策略在给定实例上的 raw 权重输出（用于"冻结均值"对照与离散度分析）"""
    acc = {'task': [], 'machine': [], 'agv': []}
    for sd in seeds:
        _, _, _, _, _, info = collect_episode(
            task_agent, machine_agent, agv_agent, seed=sd, training=False, collect=False)
        for k in acc:
            if info['weights'][k]:
                acc[k].append(np.array(info['weights'][k]))
    return {k: np.concatenate(v, axis=0) for k, v in acc.items()}


def evaluate_frozen_policy(task_agent, machine_agent, agv_agent, seeds):
    """把三个智能体的输出**冻结为均值**（= 彻底去掉状态依赖）再跑一遍。

    与 evaluate_policy 的差距 == 策略实际用到的状态信息值多少钱。
    差距≈0 就说明策略退化成了一条固定规则（此时它只能追平/劣于最好的固定规则）。
    返回 (各实例TTC, 权重统计 dict)
    """
    w = collect_policy_weights(task_agent, machine_agent, agv_agent, seeds)
    raw_t = w['task'].mean(axis=0)
    raw_m = w['machine'].mean(axis=0)
    raw_a = w['agv'].mean(axis=0)

    class _Frozen:
        def get_action(self, env):
            ti = decode_task_action(raw_t, env)
            if ti >= len(env.task_pool):
                ti = 0
            task = env.task_pool[ti]
            mid = None
            if task['type'] == 'to_machine':
                mid = decode_machine_action(raw_m, env, task)
                if mid is None:
                    cands = [m.machine_id for m in env.machines
                             if m.machine_type == task['machine_type']]
                    mid = cands[0] if cands else None
            aid = decode_agv_action(raw_a, env, task)
            return (ti, mid, aid)

    return _run_rule_policy(_Frozen(), seeds), w


# ============ 训练曲线输出（不依赖 matplotlib）============

def _write_svg(path, title, series, width=920, height=380, pad=70):
    """把若干条 (name, xs, ys) 曲线画成一个自包含的 SVG"""
    all_x = [x for _, xs, _ in series for x in xs]
    all_y = [y for _, _, ys in series for y in ys]
    if not all_x or not all_y:
        return
    x0, x1 = min(all_x), max(all_x)
    y0, y1 = min(all_y), max(all_y)
    if x1 == x0:
        x1 = x0 + 1
    if y1 == y0:
        y1 = y0 + 1
    pad_y = (y1 - y0) * 0.06
    y0 -= pad_y
    y1 += pad_y

    def sx(x):
        return pad + (x - x0) / (x1 - x0) * (width - 2 * pad)

    def sy(y):
        return height - pad - (y - y0) / (y1 - y0) * (height - 2 * pad)

    colors = ['#1f77b4', '#d62728', '#2ca02c', '#ff7f0e', '#9467bd']
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
             f'<rect width="{width}" height="{height}" fill="white"/>',
             f'<text x="{width/2}" y="28" text-anchor="middle" font-size="18">{title}</text>']
    # 坐标轴
    parts.append(f'<line x1="{pad}" y1="{height-pad}" x2="{width-pad}" y2="{height-pad}" stroke="#333"/>')
    parts.append(f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{height-pad}" stroke="#333"/>')
    for k in range(6):
        yv = y0 + (y1 - y0) * k / 5
        yy = sy(yv)
        parts.append(f'<line x1="{pad-4}" y1="{yy:.1f}" x2="{pad}" y2="{yy:.1f}" stroke="#333"/>')
        parts.append(f'<text x="{pad-8}" y="{yy+4:.1f}" text-anchor="end" font-size="11">{yv:,.0f}</text>')
    for name, xs, ys, c in [(s[0], s[1], s[2], colors[i % len(colors)]) for i, s in enumerate(series)]:
        pts = ' '.join(f'{sx(x):.1f},{sy(y):.1f}' for x, y in zip(xs, ys))
        parts.append(f'<polyline fill="none" stroke="{c}" stroke-width="1.6" points="{pts}"/>')
    for i, (name, _, _) in enumerate(series):
        c = colors[i % len(colors)]
        parts.append(f'<rect x="{width-pad-170}" y="{pad+14*i}" width="12" height="12" fill="{c}"/>')
        parts.append(f'<text x="{width-pad-152}" y="{pad+24*i+10}" font-size="12">{name}</text>')
    parts.append(f'<text x="{width-pad}" y="{height-pad+22}" text-anchor="end" font-size="11">episode</text>')
    parts.append('</svg>')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(parts))


# ============ 训练主循环 ============

def train(max_episodes=None):
    max_episodes = int(max_episodes or MAX_EPISODES)
    torch.manual_seed(TRAIN_SEED)
    np.random.seed(TRAIN_SEED)

    device = 'cpu' if FORCE_CPU or not torch.cuda.is_available() else 'cuda'
    print(f'训练设备: {device}  (seed={TRAIN_SEED})')

    dims = get_state_dims()
    print(f'状态维度: task={dims["task"]} machine={dims["machine"]} agv={dims["agv"]}')
    print(f'动作维度: task={CAND_W_DIM["task"]} machine={CAND_W_DIM["machine"]} '
          f'agv={CAND_W_DIM["agv"]}')
    print(f'探索分布: {ACTION_DIST}' + (
        f' (候选上的 Categorical, logit_scale={ACTION_LOGIT_SCALE})'
        if ACTION_DIST == 'categorical' else f' (权重高斯, sigma={ACTOR_STD})'))
    print(f'环境: {NUM_MACHINE_TYPES}类机器/{sum(MACHINES_PER_TYPE)}台, {NUM_AGVS}台AGV, '
          f'工件{INITIAL_JOBS}+{DYNAMIC_JOBS_MIN}~{DYNAMIC_JOBS_MAX}, MTBA={ARRIVAL_INTERVAL_MEAN:.2f}, '
          f'U={WORKSHOP_UTILIZATION}')
    print(f'训练: {max_episodes} episodes, MUC={MEMORY_SIZE}, batch={BATCH_SIZE}, '
          f'epochs={UPDATE_EPOCHS}, ALPHA_IDLE={ALPHA_IDLE}')
    print(f'留出评估实例: {EVAL_SEEDS}\n')

    task_agent = PPOAgent(dims['task'], CAND_W_DIM['task'], device=device, name='task')
    machine_agent = PPOAgent(dims['machine'], CAND_W_DIM['machine'],
                             device=device, name='machine')
    agv_agent = PPOAgent(dims['agv'], CAND_W_DIM['agv'], device=device, name='agv')
    agents = {'task': task_agent, 'machine': machine_agent, 'agv': agv_agent}
    buffers = {k: RolloutBuffer() for k in agents}

    history = []          # (episode, ttc, moving_avg)
    eval_history = []     # (episode, eval_mean_ttc)
    recent = []
    best_ttc = float('inf')
    best_eval = float('inf')
    updates = 0
    last_losses = {}
    from paper_v5_protocol import ProblemCycle,configure as configure_problem
    problem_cycle=ProblemCycle('nominal',TRAIN_SEED)

    for episode in range(max_episodes):
        configure_problem('nominal',problem_cycle.case)
        prepare_training_episode(agents, episode, max_episodes)

        set_norm_training(True)      # 滚动更新状态 Z-Score 统计量
        ttc, n_dec, tb, mb, ab, info = collect_episode(
            task_agent, machine_agent, agv_agent, seed=problem_cycle.problem_seed, training=True)

        buffers['task'].extend(tb)
        buffers['machine'].extend(mb)
        buffers['agv'].extend(ab)

        # === MUC：累积够了才更新（论文 Algorithm 3 line 25）===
        if len(buffers['task']) >= MEMORY_SIZE:
            for k, ag in agents.items():
                last_losses[k] = ag.update(buffers[k])
                buffers[k].clear()
            updates += 1
            problem_cycle.after_update()

        recent.append(ttc)
        if len(recent) > 20:
            recent.pop(0)
        best_ttc = min(best_ttc, ttc)
        history.append((episode + 1, ttc, float(np.mean(recent))))

        if (episode + 1) % LOG_INTERVAL == 0:
            print(f'Ep {episode+1:5d}/{max_episodes} | TTC={ttc:8.0f} | 近20平均={np.mean(recent):8.0f} | '
                  f'最佳={best_ttc:8.0f} | 决策={n_dec:4d} | buffer={len(buffers["task"]):5d} | '
                  f'更新={updates:4d} | 奖励均值={info["reward_mean"]:+8.2f}')

        if (episode + 1) % EVAL_INTERVAL == 0:
            em, per_cell = evaluate_policy_grid(
                task_agent, machine_agent, agv_agent, TABLE_IV_GRID, EVAL_GRID_SEEDS)
            eval_history.append((episode + 1, em))
            flag = ''
            if em < best_eval:
                best_eval = em
                flag = '  <== 新最优'
                _save(agents, dims)
            print(f'  >>> [评估] ep{episode+1}: 12格网格平均TTC = {em:.0f} '
                  f'(各格 {[int(x) for x in per_cell]}){flag}')

    # ============ 保存与曲线 ============
    # 注意：models/ 里保留的是**评估最优**那一版（评估时按需写入）；收尾这次存到
    # models/last/，避免把最优权重覆盖成训练末期可能已发散的策略。
    _save(agents, dims, subdir='last')
    os.makedirs(LOG_DIR, exist_ok=True)

    csv_path = os.path.join(LOG_DIR, 'train_curve.csv')
    with open(csv_path, 'w', encoding='utf-8') as f:
        f.write('episode,ttc,moving_avg_20\n')
        for e, t, m in history:
            f.write(f'{e},{t:.2f},{m:.2f}\n')
    eps = [h[0] for h in history]
    _write_svg(os.path.join(LOG_DIR, 'train_curve.svg'),
               '训练曲线（每个episode的TTC）', [
                   ('每episode TTC', eps, [h[1] for h in history]),
                   ('近20episode平均', eps, [h[2] for h in history]),
               ])
    if eval_history:
        ee = [h[0] for h in eval_history]
        with open(os.path.join(LOG_DIR, 'eval_curve.csv'), 'w', encoding='utf-8') as f:
            f.write('episode,eval_mean_ttc\n')
            for e, v in eval_history:
                f.write(f'{e},{v:.2f}\n')
        _write_svg(os.path.join(LOG_DIR, 'eval_curve.svg'),
                   '留出实例评估曲线（确定性策略）',
                   [('评估平均TTC', ee, [h[1] for h in eval_history])])

    print(f'\n===== 训练完成 =====')
    print(f'训练最佳单episode TTC: {best_ttc:.0f}')
    print(f'最后20 episode平均 TTC: {np.mean(recent):.0f}')
    if eval_history:
        print(f'留出实例最佳评估TTC: {best_eval:.0f}')
    print(f'曲线已保存: {csv_path}')

    # ============ 与固定规则基线对比（统一动作空间）============
    # 所有基线都走 decode_*，和 DRL 同一个动作空间，可以直接比。
    print('\n===== 在相同留出实例上与固定规则基线对比（统一动作空间）=====')
    em_mean, _ = evaluate_policy_grid(task_agent, machine_agent, agv_agent,
                                      TABLE_IV_GRID, EVAL_GRID_SEEDS)
    drl = em_mean
    print(f'  MAPPO(本方法, 12格网格)  : {drl:9.0f}')

    from composite_pdr import (TASK_RULE_NAMES, generate_single_pdrs,
                               generate_composite_pdrs)

    pdr = {}
    for rule in TASK_RULE_NAMES:
        pdr[rule] = evaluate_pdr_grid(generate_single_pdrs()[rule],
                                      TABLE_IV_GRID, EVAL_GRID_SEEDS)
    print('  -- 单规则（任务one-hot + 机器/AGV等权）--')
    for rule in TASK_RULE_NAMES:
        print(f'    {rule:22s} : {pdr[rule]:9.0f}')
    best_rule = min(pdr, key=pdr.get)
    worst_rule = max(pdr, key=pdr.get)

    comp = {}
    for i, cp in enumerate(generate_composite_pdrs()):
        comp[f'R{i+1}'] = evaluate_pdr_grid(cp, TABLE_IV_GRID, EVAL_GRID_SEEDS)
    print('  -- 复合PDR R1~R10（+R11~R13 就绪感知补充基线）--')
    for k in sorted(comp, key=lambda s: int(s[1:])):
        print(f'    {k:22s} : {comp[k]:9.0f}')
    best_comp = min(comp.values())

    print('\n  -- 参考上界 / 去状态依赖对照 --')
    frozen_ttcs, wstat = evaluate_frozen_policy(task_agent, machine_agent, agv_agent, EVAL_SEEDS)
    frozen = float(np.mean(frozen_ttcs))
    print(f'    策略输出冻结为均值        : {frozen:9.0f}   '
          f'(各实例 {[int(t) for t in frozen_ttcs]})')
    print(f'    -> 状态依赖带来的收益     : {(frozen - drl) / frozen * 100:+.2f}%'
          f'   （≈0 表示策略已退化成一条固定规则）')
    for k in ['task', 'machine', 'agv']:
        sig = 1.0 / (1.0 + np.exp(-wstat[k]))
        print(f'    策略输出离散度[{k:7s}]: raw std均值={wstat[k].std(axis=0).mean():.3f}  '
              f'sigmoid后 std均值={sig.std(axis=0).mean():.3f}')

    print(f'\n  对比最优单规则({best_rule}, {pdr[best_rule]:.0f}) : '
          f'{(pdr[best_rule]-drl)/pdr[best_rule]*100:+.2f}%')
    print(f'  对比最差单规则({worst_rule}, {pdr[worst_rule]:.0f}) : '
          f'{(pdr[worst_rule]-drl)/pdr[worst_rule]*100:+.2f}%')
    print(f'  对比最优复合PDR({best_comp:.0f})       : {(best_comp-drl)/best_comp*100:+.2f}%')
    print(f'  对比最差复合PDR({max(comp.values()):.0f})       : '
          f'{(max(comp.values())-drl)/max(comp.values())*100:+.2f}%')

    print('\n===== 学到的PDR权重（论文 Fig.9 的行为分析）=====')
    policy_weight_report({'task': task_agent, 'machine': machine_agent, 'agv': agv_agent},
                         EVAL_SEEDS[:3])

    results = {'MAPPO': drl, 'frozen_policy': frozen, **pdr, **comp}
    return results


def _save(agents, dims, subdir=''):
    """保存权重。models/ 恒定保存**评估最优**（_eval_saved.py 读这里），
    收尾那次改存 models/last/，否则会把最优权重覆盖成训练末期的发散策略。

    实测代价：本轮 1500 episode 训练中评估值 ep300=34201（最优）之后一路劣化到
    ep900=59904，收尾若无条件 _save() 就会把 34k 的权重换成 59k 的。
    """
    path = os.path.join(MODEL_DIR, subdir) if subdir else MODEL_DIR
    os.makedirs(path, exist_ok=True)
    for name, ag in agents.items():
        torch.save(ag.actor.state_dict(), os.path.join(path, f'{name}_actor.pth'))
        torch.save(ag.critic.state_dict(), os.path.join(path, f'{name}_critic.pth'))
        torch.save({'actor_optimizer': ag.opt_actor.state_dict(),
                    'critic_optimizer': ag.opt_critic.state_dict(),
                    'popart': vars(ag.popart.rms), 'noise': ag.noise,
                    'critic_state_dim': ag.critic_state_dim},
                   os.path.join(path, f'{name}_training.pth'))
    torch.save({'dims': dims, 'norm': state_norm_state_dict()},
               os.path.join(path, 'state_norm.pth'))


if __name__ == '__main__':
    ep = sys.argv[1] if len(sys.argv) > 1 else None
    train(ep)
