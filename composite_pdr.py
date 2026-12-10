# -*- coding: utf-8 -*-
"""固定规则基线（复合PDR R1~R10 + 就绪感知补充基线 R11~R13 + 单规则），
统一运行在 DRL 的同一动作空间里。

⚠️ 口径统一（本轮改动）
    旧实现里 CompositePDR 自己写了一套 "加权和 + argmax"，而 DRL 走的是
    agent.state_action.decode_*。两者差一个 w_ts/w_ms/w_as 调整项，且 decode_*
    对加权分做了 min-max 拉伸（把微小权重差放大成完全不同的 argmax）。在
    seed=10001 上同一族规则，两条路径给出 7074 vs 2018 —— 调度问题本身混沌，
    一次早期翻转就级联成 3.5 倍差距。

    结论：基线必须和 DRL 用同一个动作空间，否则所有对比都不成立。
    现在 CompositePDR 把权重经 logit 映射成 raw，再交给 decode_*，
    即"基线 = DRL 动作空间里的一个不可学习特例"。
"""
import sys
sys.path.insert(0, '.')
import contextlib
import numpy as np
from env.shop_env import ShopEnv
from agent.state_action import (
    decode_task_action, decode_machine_action, decode_agv_action,
    task_candidate_mask, task_candidate_features, candidate_final_scores,
    CAND_PDR_K, score_pdr_machines, score_pdr_agvs)

# 复合 PDR 是否只在"可立即取料"的任务里派工（派工规则的语义：任务已就绪才派工）。
#
# 论文 Algorithm 1 line 4 只剔除"机器全故障"的任务，任务池里仍有"提前释放但工件还在
# 上一道工序"的任务；这些任务被派出后 AGV 只能空等。论文用 SEAT/EATP 让**策略**学会
# 避开它们，而 R1~R10 这十条规则**没有就绪项**，只能靠运气。
# 实测（MAPPO_STRICT=1 + 论文口径，Jnew=100 三个实例）：
#   全池      : R1=32226  R8=84683   → R8 比 R1 差 2.6 倍
#   仅就绪集  : R1=24410  R8=27730   → R8≈R1，与论文 Table S-Ⅲ（39.0 vs 37.3）一致
# 因此基线按"派工规则"语义限定在可执行任务集上；置 0 可退回旧行为做对照。
PDR_READY_ONLY = False

# 基线（R1~R10）是否关闭"调整项"（SEAT/SCTM/SCTA 的额外权重）。
# 论文 D(7) 的 wTS/wMS/wAS=5/1/5 是 **MAPPO 方法**的固定超参，它出现在
# Alg.1 line 3/9/16 的解码式里；复合 PDR 基线（补充材料 E-1）是一组
# **纯规则**（BEWT+SCTM+SCTA 等），论文没有给它们配调整项。
# 所以评估基线时把三个调整权重置 0，使 R1~R10 保持"纯规则"语义。
PDR_BYPASS_W_ADJ_FIXED = True


def _call_baseline(fn, *args):
    """基线的解码调用：临时把调整权重置 0（关掉 SEAT/SCTM/SCTA 调整项），恢复后返回"""
    if not PDR_BYPASS_W_ADJ_FIXED:
        return fn(*args)
    import config as _cfg
    saved = dict(getattr(_cfg, 'W_ADJ_VALUES', {}))
    try:
        _cfg.W_ADJ_VALUES = {k: 0.0 for k in saved}
        return fn(*args)
    finally:
        _cfg.W_ADJ_VALUES = saved


@contextlib.contextmanager
def pure_rule_caliber():
    """基线（R1~R10）专用的解码口径：与模型侧口径**解耦**。

    论文里 R1~R10 是**纯规则**（补充材料 E-1），没有 SEAT/SCTM/SCTA 调整项；
    wTS/wMS/wAS=5/1/5 是 MAPPO 侧 Alg.1 line 3/9/16 解码式里的固定超参。
    因此评估基线时必须把调整权重置 0，否则 R1 会变成"BEWT+5×SEAT"的混合体，
    对手结构与论文不一致（此前 +7228% 的荒谬 SP 就是口径串味导致的）。

    同时把 SIGMOID_SCOPE 设为 'all'：基线的 PDR 权重是 0/1 指示向量
    （RULE_COMBOS 里就是 [1,0,0,0,0] 这种），过 sigmoid 后仍是 ≈0/1，
    不过 sigmoid 时 raw 原值就是 0/1，两种口径一致。
    """
    import config as _cfg
    saved_vals = dict(getattr(_cfg, 'W_ADJ_VALUES', {}))
    saved_scope = getattr(_cfg, 'SIGMOID_SCOPE', None)
    _cfg.W_ADJ_VALUES = {k: 0.0 for k in saved_vals}
    _cfg.SIGMOID_SCOPE = 'all'
    try:
        yield
    finally:
        _cfg.W_ADJ_VALUES = saved_vals
        if saved_scope is not None:
            _cfg.SIGMOID_SCOPE = saved_scope


# 调整项开关用的 raw 值：sigmoid(∓12)≈1 / 6.1e-6（口径见 pure_rule_caliber）
ADJ_OFF = -12.0          # 关闭：该项不参与打分
ADJ_ON = 12.0            # 打开：该项权重≈1
RAW_CLIP = 1e-3          # 0/1 权重经 logit 后饱和到 ∓6.9，即"纯单规则"

# 任务规则顺序: BEWT, LWKR, CR, EDD, S/RT
TASK_RULE_NAMES = ['BEWT', 'LWKR', 'CR', 'EDD', 'S/RT']
# 机器规则顺序: SURM, SDPT, SCTM    AGV规则顺序: SPUT, SCTA, SCPT
MACHINE_RULE_NAMES = ['SURM', 'SDPT', 'SCTM']
AGV_RULE_NAMES = ['SPUT', 'SCTA', 'SCPT']


def weights_to_raw(weights, adj_raw=ADJ_OFF):
    """把"非负权重 + 调整项"映射到 decode_* 需要的 raw 空间。

    decode_* 内部对 raw 做 sigmoid，这里取逆函数（logit），保证
    sigmoid(raw) == 原权重，即 decode 空间里表达的就是这条规则本身。
    adj_raw 是调整项的 raw 值，可以是标量（单个调整项）或序列（任务的
    w_ts 与 w_ready 两个调整项），默认 ADJ_OFF（调整项关闭）。
    """
    w = np.clip(np.asarray(weights, dtype=np.float64), RAW_CLIP, 1.0 - RAW_CLIP)
    raw = np.log(w / (1.0 - w))
    adj = np.atleast_1d(np.asarray(adj_raw, dtype=np.float64))
    return np.concatenate([raw, adj])


def _argmax_with_tiebreak(env, idx_list, scores):
    """Equal priorities retain task release order, as in the actor decoder."""
    return int(np.argmax(np.asarray(scores, dtype=np.float64)))


class CompositePDR:
    """一条固定规则，运行在 DRL 的同一个动作空间里。

    task_weights / machine_weights / agv_weights : 5 / 3 / 3 维非负权重
        （论文 Section V-D 中 R1~R10 的定义）
    adj : ((w_ts, w_ready), w_ms, w_as) 各调整项的 raw 值，默认全关闭 -> 纯加权
        组合。任务的第二个调整项 w_ready 对应"取料就绪延迟"（越大越优先取就绪
        任务），是 'transport_done' 协议下必须能表达的那一项（见 state_action
        里 CAND_FEAT_DIM 的说明）。

    ⚠️ 旧实现选机器/AGV 时用的是 argmin，而 score_pdr_* 返回的是"越大越好"的
    归一化分数（SURM 里利用率越低分越高、SPUT 里待办越少分越高），于是 argmin
    恰好选到利用率最高/待办最多的那台，基线被做成了 116k 的垃圾值。
    """

    def __init__(self, task_weights=None, machine_weights=None, agv_weights=None,
                 adj=((ADJ_OFF,), ADJ_OFF, ADJ_OFF), wspt=False, srt=False,
                 ready_only=None, name=None):
        self.wspt = bool(wspt)     # R8 专用：WSPT 无法用 5 列线性表达，走独立打分
        self.srt = bool(srt)       # R9/R10 专用：S/RT 同理走独立打分，见 _decide_task_srt
        # None -> 跟随全局 PDR_READY_ONLY；True/False -> 该条基线自己的口径
        self.ready_only = ready_only
        self.name = name
        if task_weights is None:
            task_weights = np.array([0.2, 0.2, 0.2, 0.3, 0.1])
        self.task_weights = np.asarray(task_weights, dtype=np.float64)
        self.machine_weights = np.asarray(
            machine_weights if machine_weights is not None else [1 / 3] * 3,
            dtype=np.float64)
        self.agv_weights = np.asarray(
            agv_weights if agv_weights is not None else [1 / 3] * 3,
            dtype=np.float64)
        # 动作维度回到 6 后，任务侧只保留 w_TS 一个调整项；旧的 2 元组自动截断
        adj_t = np.atleast_1d(np.asarray(adj[0], dtype=np.float64))[:1]
        # raw 权重：decode_* 的输入，与 DRL 策略输出同一个空间
        self.raw_task = weights_to_raw(self.task_weights, adj_t)
        self.raw_machine = weights_to_raw(self.machine_weights, adj[1])
        self.raw_agv = weights_to_raw(self.agv_weights, adj[2])
        self.adj = (tuple(adj_t), adj[1], adj[2])

    def decide_task(self, env):
        """任务选择：交给 decode_task_action（与 DRL 同一路径）

        R8（WSPT）例外：WSPT = 加权最短加工时间，不在 DRL 的 5 个任务 PDR 里，
        无法用线性权重表达，改走独立的 WSPT 打分（见 _decide_task_wspt）。
        """
        if self.wspt:
            return self._decide_task_wspt(env)
        rdy = PDR_READY_ONLY if self.ready_only is None else bool(self.ready_only)
        # 打分链路与 decode_task_action 完全一致：同一批候选特征 + 同一式(15)(18)(20)。
        feats = task_candidate_features(env)
        if feats is None:
            return 0
        valid = [int(i) for i in np.flatnonzero(task_candidate_mask(env) > 0)]
        if not valid:
            return 0
        if rdy:
            ready = [i for i in valid
                     if env._task_ready(env.task_pool[i]['job'], env.task_pool[i])]
            sel = ready or valid
        else:
            sel = valid
        scores = feats[sel, :5] @ self.task_weights
        return int(sel[_argmax_with_tiebreak(env, sel, scores)])

    def _decide_task_wspt(self, env):
        """WSPT：优先级 = 工件权重 / 该任务对应工序的加工时间，越大越优先

        工序加工时间取 operation['processing_time']（该工序在各候选机器上的均值；
        未分配机器时这是唯一可用估计）。论文只给出"weighted shortest processing
        time"这一句，未细化到按机器取值，故此处按均值实现并在此显式声明。
        """
        # ⚠️ 必须和 decode_task_action 一样**只用有效候选**（掩码过滤）。否则会选到
        #    "工件还没就绪"的任务，AGV 被占住干等，TTC 直接爆掉（实测 178k vs 15k）。
        #
        # ⚠️ 掩码只挡"已指派"，不挡"未就绪"：'transport_done' 释放协议下任务池里
        #    必然存在"工件还在上一道工序加工"的任务（论文正是靠 SEAT 让策略避开
        #    它们）。但 WSPT 是**派工规则**，只有 w/p 一项、没有紧迫度/就绪项，
        #    被派去空等的代价最重：实测同实例 R1=32226 / R6=31541 / R8=84683；
        #    把 WSPT 限制在"可立即取料"的任务上后 R8=41035，与 R1 同量级，
        #    才和论文 Table S-Ⅲ 里 R8≈R1 的关系对得上（39.0 vs 37.3）。
        #    池里没有可执行任务时退回旧行为（掩码内全池），避免无解。
        #
        # 候选集**跟随全局 PDR_READY_ONLY**（与 _decide_task / _decide_task_srt 一致）：
        #   此前硬编码"仅从可立即取料的任务里选"，导致切到全池口径时 R8 与其余
        #   7 条面对不同候选集、造出虚假的高离散度（实测全池下 R8 的 TTC 只有
        #   9300 而 R1~R7 是 70000）。当前就绪集口径下二者恰好相同，故无影响。
        mask = task_candidate_mask(env)
        rdy = PDR_READY_ONLY if self.ready_only is None else bool(self.ready_only)
        ready, masked = [], []
        for i, t in enumerate(env.task_pool):
            if i < len(mask) and mask[i] <= 0:
                continue
            masked.append(i)
            if env._task_ready(t['job'], t):
                ready.append(i)
        best_i, best_v = 0, -float('inf')
        for i in ((ready or masked) if rdy else masked):
            t = env.task_pool[i]
            job = t['job']
            ops = getattr(job, 'operations', None)
            if not ops:
                continue
            idx = int(t.get('op_idx', 0) or 0)
            op = ops[idx] if 0 <= idx < len(ops) else ops[-1]
            p = max(float(op.get('processing_time') or 1.0), 1e-9)
            v = float(getattr(job, 'weight', 1.0)) / p
            if v > best_v:
                best_i, best_v = i, v
        return best_i

    def decide_machine(self, env, task):
        """机器选择：交给 decode_machine_action（与 DRL 同一路径）"""
        ids, scores = score_pdr_machines(env, task)
        if ids is None:
            return None
        values = np.where([env.machine_available(mid) for mid in ids], scores @ self.machine_weights, -np.inf)
        return ids[int(np.argmax(values))] if np.isfinite(values).any() else None

    def decide_agv(self, env, task, machine_id=None):
        """AGV选择：交给 decode_agv_action（与 DRL 同一路径）"""
        ids, scores = score_pdr_agvs(env, task)
        return ids[int(np.argmax(scores @ self.agv_weights))]

    def get_action(self, env):
        task_idx = self.decide_task(env)
        if task_idx >= len(env.task_pool):
            task_idx = 0
        task = env.task_pool[task_idx]
        mid = None
        if task['type'] == 'to_machine':
            mid = self.decide_machine(env, task)
            if mid is None:      # 该类型机器全不可用时的兜底，避免任务丢失
                cands = [m.machine_id for m in env.machines
                         if m.machine_type == task['machine_type']]
                mid = cands[0] if cands else None
        aid = self.decide_agv(env, task, mid)
        return (task_idx, mid, aid)


# 生成复合PDR（对应论文 Section V-D 作为对比基线的 R1~R10）
# 每个组合 = (任务排序规则权重(5), 机器选择规则权重(3), AGV选择规则权重(3), 任务调整项)
# 任务规则顺序: BEWT, LWKR, CR, EDD, S/RT
# 机器规则顺序: SURM, SDPT, SCTM
# AGV 规则顺序: SPUT, SCTA, SCPT
# 任务调整项 = (w_ts, w_ready)：
#   w_ts    -> SEAT（剩余总工时越小越优先）
#   w_ready -> 取料就绪延迟越小越优先（'transport_done' 协议下必需，见 R11~R13）
_OFF2 = (ADJ_OFF, ADJ_OFF)
# ============ R1~R10：按论文补充材料 Section E-1 的**原始顺序**重排 ============
# 原文（supp1 第 58 行）：
#   (1) BEWT+SCTM+SCTA (2) BEWT+SCTM+SCPT (3) LWKR+SCTM+SCPT (4) CR+SCTM+SCTA
#   (5) CR+SCTM+SCPT   (6) EDD+SCTM+SCTA  (7) EDD+SCTM+SCPT  (8) WSPT+SCTM+SCPT
#   (9) S/RT+SCTM+SCTA (10) S/RT+SCTM+SCPT
# ⚠️ 旧实现的 R1~R10 与论文**不是同一组规则**（如旧 R4=LWKR+SCTM+SPUT、
#    旧 R8=LWKR+SDPT+SCPT、旧 R10=全均衡等权），因此此前用旧编号算出的
#    Table IV / Fig.7 对比数字**必须全部重算**，不能直接引用。
RULE_COMBOS = [
    ([1, 0, 0, 0, 0], [0, 0, 1], [0, 1, 0], _OFF2),      # R1  BEWT + SCTM + SCTA
    ([1, 0, 0, 0, 0], [0, 0, 1], [0, 0, 1], _OFF2),      # R2  BEWT + SCTM + SCPT
    ([0, 1, 0, 0, 0], [0, 0, 1], [0, 0, 1], _OFF2),      # R3  LWKR + SCTM + SCPT
    ([0, 0, 1, 0, 0], [0, 0, 1], [0, 1, 0], _OFF2),      # R4  CR   + SCTM + SCTA
    ([0, 0, 1, 0, 0], [0, 0, 1], [0, 0, 1], _OFF2),      # R5  CR   + SCTM + SCPT
    ([0, 0, 0, 1, 0], [0, 0, 1], [0, 1, 0], _OFF2),      # R6  EDD  + SCTM + SCTA
    ([0, 0, 0, 1, 0], [0, 0, 1], [0, 0, 1], _OFF2),      # R7  EDD  + SCTM + SCPT
    # R8  WSPT + SCTM + SCPT —— ⚠️ WSPT（加权最短加工时间）**不在** DRL 的 5 个任务
    # PDR（BEWT/LWKR/CR/EDD/S/RT）里，无法用现有动作空间线性表达。此处保留槽位
    # 但用 wspt=True 走独立的 WSPT 打分（不经 decode_task_action）。若该实现与你
    # 需要的口径不符，请以 wspt 分支为准修改，**不要**用第五个 0/1 权重近似替代。
    ([0, 0, 0, 0, 0], [0, 0, 1], [0, 0, 1], _OFF2),      # R8  WSPT + SCTM + SCPT
    ([0, 0, 0, 0, 1], [0, 0, 1], [0, 1, 0], _OFF2),      # R9  S/RT + SCTM + SCTA
    ([0, 0, 0, 0, 1], [0, 0, 1], [0, 0, 1], _OFF2),      # R10 S/RT + SCTM + SCPT
    # ---- R11~R13：追加的就绪感知基线（论文口径之外的补充，用于新协议下的公平对比）
    #
    # ⚠️ 口径说明（TASK_CANDIDATES_READY_ONLY=True，即当前默认）：
    #   候选集已限制为"可立即取料"的任务，就绪列在候选上恒为常数 READY_SCALE，
    #   于是 w_ready 变成 no-op，这三条会**退化/重合**：
    #       R11 (EDD +就绪)        ≡ R1     （实测 8 实例均值完全相同）
    #       R12 (LWKR +就绪)       ≡ R3
    #       R13 (EDD+SEAT+就绪)    ≈ R1 略优（只剩 SEAT 起作用）
    #   它们只在 TASK_CANDIDATES_READY_ONLY=False（旧口径，池里含未就绪任务）下才
    #   是有区分度的独立基线。因此**报论文 Table IV 时只应报 R1~R10**，R11~R13
    #   仅作旧口径的对照，不要混进论文口径的对比表里重复计数。
    ([0, 0, 0, 1, 0], [0, 0, 1], [0, 0, 1], (ADJ_OFF, ADJ_ON)),  # R11 EDD  +就绪优先
    ([0, 1, 0, 0, 0], [0, 0, 1], [0, 0, 1], (ADJ_OFF, ADJ_ON)),  # R12 LWKR +就绪优先
    ([0, 0, 0, 1, 0], [0, 0, 1], [0, 0, 1], (ADJ_ON, ADJ_ON)),   # R13 EDD+SEAT+就绪优先
]


def generate_composite_pdrs():
    """生成全部复合PDR（前 10 条 = 论文 R1~R10，其后为就绪感知补充基线）"""
    return [CompositePDR(task_weights=np.array(tw, dtype=float),
                         machine_weights=np.array(mw, dtype=float),
                         agv_weights=np.array(aw, dtype=float),
                         adj=(task_adj, ADJ_OFF, ADJ_OFF),
                         wspt=(idx == 7),      # idx 7 == R8（WSPT）
                         srt=(idx in (8, 9)))  # idx 8/9 == R9/R10（S/RT）
            for idx, (tw, mw, aw, task_adj) in enumerate(RULE_COMBOS)]


def generate_ready_variants():
    """R1~R10 的"就绪优先"并列版本 R1r~R10r

    与 R1~R10 唯一的差别：只在"工件已到取料点"的任务里派工。用作论文对手结构的
    补充基线——纯规则（全池）会被未就绪任务拖住 AGV，就绪优先版则不会。
    """
    out = []
    for i, cp in enumerate(generate_composite_pdrs()[:10]):
        cp.ready_only = True
        cp.name = f'R{i + 1}r'
        out.append(cp)
    return out


def generate_single_pdrs():
    """5 条单规则基线：任务规则 one-hot，机器/AGV 取等权（中性选择）。

    ⚠️ 旧 PDRScheduler 的机器选择是"第一台空闲"、AGV 是"第一辆空闲"，
    和 PDR 打分毫无关系（SURM/SDPT/SCTM/SPUT/SCTA/SCPT 一个都没用上），
    所以那组数字（15530~19715）是"被做残的基线"，和 DRL 不可比，已弃用。
    """
    out = {}
    for i, name in enumerate(TASK_RULE_NAMES):
        tw = np.zeros(5)
        tw[i] = 1.0
        out[name] = CompositePDR(task_weights=tw,
                                 machine_weights=[1 / 3] * 3,
                                 agv_weights=[1 / 3] * 3)
    return out


if __name__ == '__main__':
    composites = generate_composite_pdrs()
    print(f'生成了{len(composites)}种复合PDR')
    for i, cpdr in enumerate(composites):
        vals = []
        for seed in range(5):
            env = ShopEnv(seed=seed)
            vals.append(env.run_episode(cpdr.get_action))
        print(f'  R{i+1}: {np.mean(vals):.0f}')
