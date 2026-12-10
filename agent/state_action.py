# -*- coding: utf-8 -*-
"""状态空间提取 + 状态归一化 + PDR动作解码"""
import numpy as np
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ============ 状态归一化（论文 Section IV-C：Z-Score）============
# 论文对小节明确写 "this article adopts Z-Score normalization to alleviate the
# negative effects caused by scale differences of different state features"。
# 原作是用手挑的除数（/3000、/500、/100、/5），既不随问题规模自适应，也会让
# 重尾特征（如 EWTP）量级远大于其他特征。

class RunningNorm:
    """滑动 Z-Score 归一化（Welford 在线更新）

    training=True 时每来一条状态就更新统计量；统计量样本数不足 warmup 时
    先返回原始特征（此时均值/方差还不可信）。
    """

    WARMUP = 16

    def __init__(self, dim, clip=8.0, eps=1e-4):
        self.mean = np.zeros(dim, dtype=np.float64)
        self.var = np.ones(dim, dtype=np.float64)
        self.count = 0.0
        self.clip = clip
        self.eps = eps
        self.training = False      # 只有训练采样时才更新统计量

    def update(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        b = x.shape[0]
        bm, bv = x.mean(0), x.var(0)
        delta = bm - self.mean
        tot = self.count + b
        self.mean = self.mean + delta * b / tot
        self.var = (self.var * self.count + bv * b + delta ** 2 * self.count * b / tot) / tot
        self.count = tot

    def __call__(self, x):
        x = np.asarray(x, dtype=np.float32)
        if self.training:
            self.update(x)
        if self.count < self.WARMUP:      # 样本太少，统计量不可信，先用原始特征
            return x.astype(np.float32)
        z = (x - self.mean.astype(np.float32)) / np.sqrt(self.var.astype(np.float32) + self.eps)
        return np.clip(z, -self.clip, self.clip).astype(np.float32)

    def state_dict(self):
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, d):
        self.mean = np.asarray(d["mean"], dtype=np.float64)
        self.var = np.asarray(d["var"], dtype=np.float64)
        self.count = float(d["count"])


# 三个智能体的归一化器（维度不同，按名字区分）
_NORMS = {}


def get_norm(name, dim):
    n = _NORMS.get(name)
    if n is None or n.mean.shape[0] != dim:
        n = RunningNorm(dim)
        _NORMS[name] = n
    return n


def set_norm_training(flag):
    for n in _NORMS.values():
        n.training = flag


def state_norm_state_dict():
    return {k: v.state_dict() for k, v in _NORMS.items()}


def load_state_norm(d):
    for k, sd in d.items():
        n = _NORMS.get(k)
        if n is not None and n.mean.shape[0] == len(np.asarray(sd["mean"])):
            n.load_state_dict(sd)


# ============ 状态提取 ============

def get_global_state(env):
    """SF1+SF2+SF3：全局状态（维度随机器数/AGV数变化）"""
    state = []

    # SF1: 时间信息
    state.append(env.current_time / 1500.0)  # 归一化当前时间

    # 工件统计特征（固定4维）
    unfinished = [j for j in env.jobs if not j.completed]
    if unfinished:
        remaining_times = [j.due_date - env.current_time for j in unfinished]
        state.append(np.mean(remaining_times) / 500.0)   # 平均剩余交货时间
        state.append(np.min(remaining_times) / 500.0)    # 最小剩余交货时间
        state.append(np.max(remaining_times) / 500.0)    # 最大剩余交货时间
        state.append(len(unfinished) / 100.0)            # 未完成工件数
    else:
        state.extend([0.0, 0.0, 0.0, 0.0])

    # SF2: 机器状态（每台机器4维；config.BREAKDOWN_STATE 打开时 +2 维）
    #
    # 为什么故障维只能放在这里：env.candidate_machines() 已把故障机从**机器智能体
    # 的候选集**里剔除，所以 get_machine_state（候选特征）里加 is_broken 恒为 0。
    # 而 SF2 是三个智能体共用的全局视图，故障机在这里原本表现为"空闲 + busy_until
    # 过期"，与真空闲机无法区分 —— 补上这两维后策略才拿得到"哪台在停机、还要修多久"。
    _bd = breakdown_state_on()
    for m in env.machines:
        state.append(1.0 if m.is_idle else 0.0)      # 是否空闲
        state.append(len(m.input_buffer) / 5.0)      # 输入缓冲区长度
        state.append(len(m.output_buffer) / 5.0)     # 输出缓冲区长度
        state.append(m.utilization(env.current_time))  # 利用率
        if _bd:
            _now = env.current_time
            state.append(1.0 if m.is_broken(_now) else 0.0)               # 是否停机
            state.append(max(0.0, m.broken_until - _now) / 100.0)         # 剩余维修时间

    # SF3: AGV状态（每辆AGV2维）
    for agv in env.agvs:
        state.append(1.0 if agv.is_idle else 0.0)    # 是否空闲
        state.append(len(agv.task_list) / 5.0)       # 待办任务数

    return np.array(state, dtype=np.float32)


def get_job_state(env, job, task_type="to_machine"):
    """SF4：某个任务的作业特征（8维）

    注意：这里要接收**具体任务对应的工件**。原实现里机器/AGV智能体的状态
    直接用 get_task_state(env, 0) —— 也就是任务池里的第0个任务，而不是被选中
    的那个任务，串行架构最关键的信息链（任务→机器/AGV）实际上是断的。
    """
    state = []
    rtp = job.remaining_processing_time

    # RTP: 剩余加工时间
    state.append(rtp / 100.0)

    # EWTP: 预估加权拖期
    if job.completed:
        ewt = max(0, job.completion_time - job.due_date) * job.weight
    else:
        ewt = max(0, env.current_time + rtp - job.due_date) * job.weight
    state.append(ewt / 200.0)

    # 已用流程时间 + 剩余加工时间（EATP 的代理量，完整实现见论文式(6)）
    flow = (env.current_time - job.arrival_time) + rtp
    state.append(flow / 200.0)

    # 交货期
    state.append((job.due_date - env.current_time) / 200.0)

    # 权重
    state.append(job.weight / 4.0)

    # 剩余工序数
    state.append(job.remaining_operations / 10.0)

    # 已完成工序比例
    state.append(job.current_op_idx / max(len(job.operations), 1))

    # 任务类型（0=to_machine, 1=to_finished）
    state.append(1.0 if task_type == "to_finished" else 0.0)

    return np.array(state, dtype=np.float32)


def get_task_state(env, task_idx):
    """按任务池下标取作业特征（兼容旧接口）"""
    if task_idx >= len(env.task_pool):
        return np.zeros(8, dtype=np.float32)
    task = env.task_pool[task_idx]
    return get_job_state(env, task["job"], task["type"])


def get_machine_state(env, machine_id):
    """SF5：某台机器的状态（6维）"""
    m = env.machines[machine_id]
    state = []

    n_types = max(int(getattr(env.cfg, "NUM_MACHINE_TYPES", 8)), 2)
    state.append(1.0 if m.is_idle else 0.0)              # 是否空闲
    state.append(m.utilization(env.current_time))         # 利用率
    state.append(len(m.input_buffer) / 5.0)               # 输入缓冲区
    state.append(len(m.output_buffer) / 5.0)              # 输出缓冲区
    state.append(m.busy_until / 500.0)                    # 忙到什么时候
    state.append(m.machine_type / (n_types - 1))          # 机器类型（原来写死 /4.0）

    return np.array(state, dtype=np.float32)


def get_agv_state(env, agv_id):
    """SF6：某辆AGV的状态（3维）"""
    agv = env.agvs[agv_id]
    state = []

    state.append(1.0 if agv.is_idle else 0.0)  # 是否空闲
    state.append(len(agv.task_list) / 5.0)     # 待办任务数
    state.append(agv.busy_until / 500.0)       # 忙到什么时候

    return np.array(state, dtype=np.float32)


# ============ 三个智能体的完整状态（论文 Table II：SF1~SF6）============
#
# 论文 Table II 的状态是**统计量**，不是"每台机器/每辆AGV各几维"：
#   SF1 订单/工件完成率：完成率、所有工件完成率的 mean/std
#   SF2 机器：利用率 mean/std、CTM mean/std、故障机占比
#   SF3 AGV ：利用率 mean/std、CTA mean/std
#   SF4 任务池：任务数、任务加工时间 mean/std、工件完成率 mean/std、
#              RT_g mean/std、EATP_g mean/std/min/max、EWTP_g mean/std/min/max
#   SF5 选中工件的机器候选：利用率 mean/std、DPT mean/std、候选故障占比、
#              选中工件的 EATP/EWTP
#   SF6 选中工件的AGV候选：每辆 AGV 的 CTA+PUT、选中工件的 EATP/EWTP、
#              被选AGV的 CTA
# STS={SF1,SF2,SF3,SF4}、SMS={...SF5}、SAS={...SF6}，Z-Score 归一化见 get_norm。

def _tlt_min(env):
    """一个物流任务（pickup+delivery）的标称运输时间 TLT（min）"""
    return float(getattr(env.cfg, "TLT_SEC", 221.0)) / 60.0


def _job_rate(job):
    """工件完成率 = 已完成工序数 / 总工序数"""
    return job.current_op_idx / max(len(job.operations), 1)


def _job_rt(env, job):
    """式(5) RT_g：剩余加工时间 + 剩余运输时间（含成品运输那一段）"""
    if job.completed:
        return 0.0
    return env.remaining_processing(job) + env.remaining_delivery(job)


def _job_eatp(env, job, task=None):
    """式(6) EATP_g = Σ_{a≤Jth}(TDLT−FTDLT) + Σ_{j≤Jth}(TPT−FTPT)

    literal_eq6 按 Table I 的一基工序编号，包含当前任务对应工序与配送。
    pickup_prefix 为旧的“取料前所需时间”解释，只累加前序工序。
    两种解释的差异记录在 v5 审计中；物理取料条件不由该估计控制。
    """
    if job.completed:
        return 0.0
    n = len(job.operations)
    cur = int(job.current_op_idx)
    if task is not None and task.get("type") == "to_finished":
        jth = n
    elif task is not None:
        jth = int(task.get("op_idx", cur) or 0)
    else:
        jth = cur
    if getattr(env.cfg,'EATP_INDEX_MODE','literal_eq6') == 'literal_eq6':
        # Table I defines Jth as the 1-based operation number; printed Eq.(6)
        # includes this operation and delivery. Physical pickup readiness remains
        # a separate event condition. The prose can also suggest a prior prefix;
        # preserve that historical interpretation only when explicitly selected.
        jth = min(jth+1,n+1)
    return env.remaining_processing(job, jth) + env.remaining_delivery(job, jth)


def _job_ewt(env, job):
    """式(7) EWTP_g = max(0, t + RTP_g − D_g)·w_g"""
    if job.completed:
        return max(0.0, job.completion_time - job.due_date) * job.weight
    return max(0.0, env.current_time + _job_rt(env, job) - job.due_date) * job.weight


def _machine_ctm(env, m):
    """式(8) CTM_xk = 剩余加工至空闲 + 输入缓冲区排队加工的时长（相对当前时刻）"""
    t = max(env.current_time, float(m.busy_until))
    for j in list(getattr(m, "input_buffer", [])):
        idx = m.queue_operations.get(j.job_id, j.current_op_idx)
        if idx < len(j.operations):
            op = j.operations[idx]
            t += float((op.get('processing_times') or {}).get(m.machine_id, op['processing_time']))
    return max(0.0, t - env.current_time)


def _agv_cta(env, agv):
    """式(10) CTA_y = 剩余在途时间 + 任务列表各物流任务时长（相对当前时刻）"""
    t = env._agv_projected_free_time(agv)
    return max(0.0, t - env.current_time)


def _stat_pair(vals):
    a = np.asarray(vals, dtype=np.float64)
    if a.size == 0:
        return 0.0, 0.0
    return float(a.mean()), float(a.std())


def get_global_state(env):
    """SF1 + SF2 + SF3（三个智能体共用）"""
    t = env.current_time
    jobs = list(env.jobs)
    rates = [_job_rate(j) for j in jobs]
    done = sum(1 for j in jobs if j.completed)

    sf1 = [done / max(len(jobs), 1), *_stat_pair(rates)]

    util_m = [m.utilization(t) for m in env.machines]
    ctm = [_machine_ctm(env, m) for m in env.machines]
    faulty = sum(1 for m in env.machines if m.is_broken(t)) / max(len(env.machines), 1)
    sf2 = [*_stat_pair(util_m), *_stat_pair(ctm), faulty]

    util_a = [a.utilization(t) for a in env.agvs]
    cta = [_agv_cta(env, a) for a in env.agvs]
    sf3 = [*_stat_pair(util_a), *_stat_pair(cta)]

    return np.asarray(sf1 + sf2 + sf3, dtype=np.float32)


def _job_pool_stats(env):
    """SF4：任务池统计量（论文 Table II 第 4 行）"""
    pool = list(env.task_pool)
    n = len(pool)
    pt = []
    for tk in pool:
        job = tk["job"]
        idx = int(tk.get("op_idx", 0) or 0)
        ops = job.operations
        op = ops[idx] if 0 <= idx < len(ops) else None
        pt.append(float(op.get("processing_time", 0.0)) if op else 0.0)

    rates = [_job_rate(tk["job"]) for tk in pool]
    rts = [_job_rt(env, tk["job"]) for tk in pool]
    eatps = [_job_eatp(env, tk["job"], tk) for tk in pool]
    ewts = [_job_ewt(env, tk["job"]) for tk in pool]

    ea = np.asarray(eatps) if eatps else np.zeros(1)
    ew = np.asarray(ewts) if ewts else np.zeros(1)
    return [
        n,
        *_stat_pair(pt), *_stat_pair(rates), *_stat_pair(rts),
        float(ea.mean()), float(ea.std()), float(ea.min()), float(ea.max()),
        float(ew.mean()), float(ew.std()), float(ew.min()), float(ew.max()),
    ]


def build_task_state(env, gs=None):
    """STS = {SF1, SF2, SF3, SF4}"""
    if gs is None:
        gs = get_global_state(env)
    state = np.concatenate([gs, np.asarray(_job_pool_stats(env), dtype=np.float32)])
    return get_norm('task', len(state))(state)


def build_machine_state(env, task, gs=None):
    """SMS = {SF1, SF2, SF3, SF5}"""
    if gs is None:
        gs = get_global_state(env)
    t = env.current_time
    job = task["job"]
    mids, _ = score_pdr_machines(env, task)
    mids = list(mids or [])
    util, dpt = [], []
    for mid in mids:
        m = env.machines[mid]
        util.append(m.utilization(t))
        idx = int(task.get("op_idx", 0) or 0)
        ops = job.operations
        op = ops[idx] if 0 <= idx < len(ops) else ops[-1]
        pts = op.get("processing_times") or {}
        p = float(pts.get(mid, op.get("processing_time", 0.0)))
        src = task.get("from")
        leg = 0.0
        if src:
            try:
                leg = float(env.leg_transport(src, f"machine_{mid}"))
            except Exception:
                leg = 0.0
        dpt.append(leg + p)

    # 论文 SF5 的候选集是"该工件的机器候选"，故障占比按全部候选算
    cands = [m.machine_id for m in env.machines if m.machine_type == task['machine_type']]
    faulty = sum(1 for mid in cands
                 if env.machines[mid].is_broken(t)) / max(len(cands), 1)
    ctm = [_machine_ctm(env, env.machines[mid]) for mid in mids]
    paper_sf5 = getattr(env.cfg, 'MACHINE_STATE_SF5_PAPER', False)
    ctm_features = _stat_pair(ctm) if paper_sf5 else (_stat_pair(ctm)[0],)
    dpt_features = (_stat_pair(dpt)[0],) if paper_sf5 else _stat_pair(dpt)
    sf5 = [*_stat_pair(util), *ctm_features, *dpt_features, faulty,
           _job_eatp(env, job, task), _job_ewt(env, job)]
    state = np.concatenate([gs, np.asarray(sf5, dtype=np.float32)])
    return get_norm('machine', len(state))(state)


def build_agv_state(env, task, gs=None, machine_id=None):
    """SAS = {SF1, SF2, SF3, SF6}"""
    if gs is None:
        gs = get_global_state(env)
    job = task["job"]
    src = task.get("from")
    aids, _ = score_pdr_agvs(env, task)
    aids = list(aids or [])
    rows, ctas = [], []
    for aid in aids:
        agv = env.agvs[aid]
        cta = _agv_cta(env, agv)
        put = 0.0
        if src:
            try:
                put = float(env.leg_transport(env._agv_projected_location(agv), src))
            except Exception:
                put = 0.0
        ctas.append(cta)
        rows.append(cta + put)
    machine_ctm = _machine_ctm(env, env.machines[machine_id]) if machine_id is not None else 0.0
    sf6 = [*rows, _job_eatp(env, job, task), _job_ewt(env, job), machine_ctm]
    state = np.concatenate([gs, np.asarray(sf6, dtype=np.float32)])
    return get_norm('agv', len(state))(state)


def get_state_dims():
    """探测三个智能体的状态维度（随机器数/AGV数自动变化）"""
    from env.shop_env import ShopEnv

    env = ShopEnv(seed=0)
    env.reset()
    for _ in range(500):
        env.step()
        if env.done or (env._is_decision_point() and env.task_pool):
            break
    task = env.task_pool[0] if env.task_pool else None
    if task is None:                      # 兜底：造一个假任务
        job = env.jobs[0] if env.jobs else None
        task = {"job": job, "type": "to_machine", "machine_type": 0}
    return {
        "task": len(build_task_state(env)),
        "machine": len(build_machine_state(env, task)),
        "agv": len(build_agv_state(env, task)),
    }


# ============ PDR打分 ============

def score_pdr_tasks(env):
    """对任务池里所有任务，计算5个PDR的分数
    返回: scores[N_tasks, 5]  (BEWT, LWKR, CR, EDD, S/RT)
    """
    tasks = env.task_pool
    n = len(tasks)
    if n == 0:
        return np.zeros((0, 5), dtype=np.float32)

    scores = np.zeros((n, 5), dtype=np.float32)

    for i, t in enumerate(tasks):
        job = t["job"]
        rtp = _job_rt(env, job)
        due = job.due_date
        w = job.weight

        # BEWT: 预估加权拖期（越大越优先）
        if job.completed:
            ewt = max(0, job.completion_time - due) * w
        else:
            ewt = max(0, env.current_time + rtp - due) * w
        scores[i, 0] = ewt

        # LWKR: 剩余加工时间（越小越优先，后面统一归一化）
        scores[i, 1] = rtp

        # CR: 临界比 = (due - current_time) / rtp（越小越优先）
        # 注：维持仅含加工的 rtp（调度文献 critical ratio 惯例，论文将 CR 单列为独立于
        # LWKR"least RTP_g" 的规则）。R4/R5 基线所需的 RTP_g 版 CR 在 composite_pdr.py
        # 走独立分支 _decide_task_cr，不影响 MAPPO 的输入分布。
        cr_remaining = (env.remaining_processing(job)
                        if getattr(env.cfg,'CR_REMAINING_MODE','processing_reference6') == 'processing_reference6'
                        else rtp)
        if cr_remaining > 0:
            scores[i, 2] = (due - env.current_time) / cr_remaining
        else:
            scores[i, 2] = 10.0

        # EDD: 交货期（越小越优先）
        scores[i, 3] = due

        # S/RT: 单位松弛 = (due - current_time - rtp) / rtp（越小越优先）
        if rtp > 0:
            scores[i, 4] = (due - env.current_time - rtp) / rtp
        else:
            scores[i, 4] = 10.0

    # Min-Max归一化
    # 列0(BEWT): 越大越好
    # 列1(LWKR),2(CR),3(EDD),4(S/RT): 越小越好
    for col in range(5):
        col_data = scores[:, col]
        mn, mx = col_data.min(), col_data.max()
        if mx - mn < 1e-6:
            scores[:, col] = 0.5
        else:
            if col == 0:
                # 越大越好
                scores[:, col] = (col_data - mn) / (mx - mn)
            else:
                # 越小越好
                scores[:, col] = (mx - col_data) / (mx - mn)

    return scores


def score_pdr_machines(env, task):
    """对候选机器计算3个PDR分数
    返回: (machine_ids, scores[N, 3])  (SURM, SDPT, SCTM)

    候选集剔除**故障机器**（论文 Algorithm 1 line 4 "Consider machine breakdown and
    remove unavailable tasks" / line 10 "Remove failed machines"）。
    """
    if task["type"] != "to_machine":
        return None, None

    mt = task["machine_type"]
    if getattr(env.cfg, 'DECODE_FILTER_ORDER', 'before_priority') == 'after_priority':
        candidates = [m for m in env.machines if m.machine_type == mt]
    elif hasattr(env, 'candidate_machines'):
        candidates = env.candidate_machines(mt)
    else:                                     # 兼容没有扰动机制的旧环境
        candidates = [m for m in env.machines if m.machine_type == mt]
    if not candidates:
        return None, None

    n = len(candidates)
    scores = np.zeros((n, 3), dtype=np.float32)

    op = task['job'].operations[int(task['op_idx'])]
    pts = op.get("processing_times") if op else None
    for i, m in enumerate(candidates):
        # SURM: 利用率（越小越好）
        scores[i, 0] = m.utilization(env.current_time)
        # SDPT: 本台机器上的加工时间（越小越好）
        if pts and m.machine_id in pts:
            scores[i, 1] = pts[m.machine_id]
        else:
            scores[i, 1] = op["processing_time"] if op else 0.0
        scores[i, 1] += env.leg_transport(task.get('from') or task['job'].location,
                                         f'machine_{m.machine_id}')
        # SCTM（论文式(8)）: CTM_xk = RTINGM_xk + Σ_{w=1}^{N_xk} TPT_xkw
        #   = 本机当前加工剩余时间 + 输入缓冲区里已排队工件的加工时间之和
        # 旧实现只用了 m.busy_until，漏掉排队项 -> 机器越忙反而看起来越空。
        ctm = max(env.current_time, m.busy_until)
        for queued in m.input_buffer:
            qidx = m.queue_operations.get(queued.job_id, queued.current_op_idx)
            qop = queued.operations[qidx] if qidx < len(queued.operations) else None
            if qop is None:
                continue
            qpts = qop.get("processing_times")
            if qpts and m.machine_id in qpts:
                ctm += qpts[m.machine_id]
            else:
                ctm += qop["processing_time"]
        scores[i, 2] = ctm

    # 归一化（都是越小越好）
    for col in range(3):
        col_data = scores[:, col]
        mn, mx = col_data.min(), col_data.max()
        if mx - mn < 1e-6:
            scores[:, col] = 0.5
        else:
            scores[:, col] = (mx - col_data) / (mx - mn)

    return [m.machine_id for m in candidates], scores


def score_pdr_agvs(env, task):
    """对候选AGV计算3个PDR分数（论文式(10)(11) 与 IV-D 3））

    论文 IV-D 3："The AGV selection agent receives ... AGV candidate states
    (**all AGVs**) ... one AGV is selected **from all AGVs**" —— 候选集是全部AGV，
    不是只有空闲AGV。这一点很关键：只取空闲AGV时
        PUT 与 AGV 位置无关、CTA 对所有候选都是"现在"，
    于是 SPUT/SCTA/SCPT 三列全部退化，AGV 分配变成 no-op
    （旧实现的实际后果：R1≡R2、R3≡R4，连任务规则不同也能给出完全相同的 TTC）。

    三列定义（都是越小越好）：
        SPUT = PUT_yg = t(L1, L2)，L1 = AGV 完成已排队任务后的位置，L2 = 本任务取料点
        SCTA = CTA_y  = RTINGA_y + Σ TLT_ye（AGV 预计空闲时刻）
        SCPT = CTA_y + PUT_yg
    返回: (agv_ids, scores[N, 3])
    """
    all_agvs = list(env.agvs)
    src = task.get("from") or task["job"].location
    n = len(all_agvs)
    scores = np.zeros((n, 3), dtype=np.float32)

    for i, agv in enumerate(all_agvs):
        # PUT：AGV 从"它预计所在位置"到取料点的取料那一腿运输时间
        put = env.leg_transport(env._agv_projected_location(agv), src)
        cta = env._agv_projected_free_time(agv)
        scores[i, 0] = put
        scores[i, 1] = cta
        scores[i, 2] = cta + put

    # 归一化（都是越小越好）
    for col in range(3):
        col_data = scores[:, col]
        mn, mx = col_data.min(), col_data.max()
        if mx - mn < 1e-6:
            scores[:, col] = 0.5
        else:
            scores[:, col] = (mx - col_data) / (mx - mn)

    return [a.agv_id for a in all_agvs], scores


# ============ 候选特征（策略分布与动作解码共用同一份）============
#
# 每个智能体的决策对象是一组**离散候选**：
#   task    : 任务池里的每个任务（候选数 = len(task_pool)，随时刻变化）
#   machine : 与任务所需工序同类型的每台机器（候选数 = 该类机器台数）
#   agv     : 全部AGV（论文 IV-D 3 明确 "from all AGVs"）
#
# 候选特征 = [K 个 PDR 分数（列 min-max 归一化，越大越好），若干调整项]
#   task    : K=5 (BEWT,LWKR,CR,EDD,S/RT) + SEAT(w_ts) + 取料就绪(w_ready)
#   machine : K=3 (SURM,SDPT,SCTM)        + SCTM（论文的 w_ms 调整项）
#   agv     : K=3 (SPUT,SCTA,SCPT)        + SCTA（论文的 w_as 调整项）
#
# 为什么 task 需要"取料就绪"这一列：'transport_done'（送达即释放）下池里的任务
# 大多**尚未就绪**（工件还在机器前排队/加工），选中它们会让 AGV 到取料点干等。
# 实测（4 seeds，transport_done+REQUIRE_READY_TASK）：
#   就绪感知规则 TTC≈16.7k，而旧 6 维空间里**任何**PDR+SEAT 组合最好只有 139.8k
#   —— 差 8.3 倍。也就是说旧动作空间里没有"就绪"这个量，MAPPO 无论怎么学都
#   表达不出"避开未就绪任务"，任务智能体必然学不动。SEAT（剩余总工时）不仅不
#   等价，方向上还偏向"快完工"的未就绪任务（刚到达原材料区的任务 ready 但剩余
#   工时最大），所以救不了。
#
# 有了这份固定特征，"原始权重 → 每个候选的分数"就是一个**纯粹、可微、可复现**
# 的函数：final = minmax(Σ_k sigmoid(w_k)·S_k) + Σ_j sigmoid(w_adj_j)·adj_j。
# 于是既能用它做 argmax 解码（decode_*），也能把它 softmax 成候选上的
# Categorical 策略（train_mappo.candidate_logits）——两者共用同一份打分，
# 确定性策略下"采样分布取 argmax"与"decode_*"完全等价。
# 就绪列的放大系数。这一列取"取料是否已就绪"的 0/1 可行性标志（与
# env.REQUIRE_READY_TASK 的硬约束同一件事），再乘 READY_SCALE 抬高量程。
#
# 关键：PDR 项经 minmax 后恒在 [0,1]，所以就绪候选择恒优于未就绪候选的条件是
#     0 + w_ready·READY_SCALE  >  1 + 0        ⟺   w_ready > 1 / READY_SCALE
# 即**占优与否只取决于学习到的 w_ready 是否越过 1/READY_SCALE 这条阈值**（与
# ACTION_LOGIT_SCALE 无关）。READY_SCALE 越小，阈值越高、越容易走出刀刃。
#
# 实测（60 episode，同一控制组，留出评估 4 实例）：
#   READY_SCALE=2.0（阈值 0.5）  -> 40,408   ← 旧默认，刀刃上
#   READY_SCALE=4.0（阈值 0.25） -> 16,569   ← 2.4 倍改善
#   READY_SCALE=8.0（阈值 0.125）-> 18,321
# 而且 1500 episode 的正式训练在中途把 w_ready 压到 0.029（远低于 0.5），
# 任务智能体于是照选未就绪任务、评估从 ep300 的 34,201 一路劣化到 ep900 的 59,904。
# 取 4.0：阈值 0.25 有足够余量，同时不把 PDR 项彻底压死（仍可在就绪集内排序）。
#
# 反例（为什么不能用 min-max 连续量）：min-max 是相对量，池内延迟最大者得 0、
# 最小者得 1，"延迟 5 min / 池内最大 40 min"的未就绪任务仍拿 0.875，若它 PDR 好
# 就会以 1+0.875 压过"就绪但 PDR 差"的 0+1，可表达的最优只有 51.8k（乘 2 也只到
# 26.6k）。系数写在特征里，故 numpy/torch 两条路径严格一致。
READY_SCALE = 4.0

# ⚠️ 与 TASK_CANDIDATES_READY_ONLY 的关系（config）：
#   该开关为 True（当前默认，论文口径）时，候选集已被限制为"可立即取料"的任务，
#   于是这一列在候选上恒为常数 READY_SCALE，对 argmax 与 Categorical 分布都无影响
#   —— 即 w_ready 变成 no-op，任务智能体的可行性由掩码保证，不再靠"学一个阈值"。
#   READY_SCALE 只在 TASK_CANDIDATES_READY_ONLY=False（旧口径，池里含未就绪任务）
#   时才是那个"刀刃阈值"旋钮（阈值 = 1/READY_SCALE，见上面的实测记录）。

# ============ 动作空间维度：严格按论文 = 5 / 3 / 3 ============
# 论文式(16) 原文：Sigmoid(a_TS(t)) ∈ R^{1×5}   —— 任务智能体只输出 5 个 PDR 权重。
# 论文式(13)：a_MS(t) = [wSURM, wSDPT, wSCTM] ∈ R^{1×3}
# 论文式(14)：a_AS(t) = [wSPUT, wSCTA, w_SCPT] ∈ R^{1×3}
# 调整权重 wTS/wMS/wAS 是**固定超参**（补充材料 D(7)：5/1/5），不是动作的一维，
# 它在 Algorithm 1 line 3/9/16 的解码式里作为标量系数出现：
#     PVTS = Norm(Sigmoid(aTS)·PDRTS) + wTS·PVSEAT
#     PVMS = Norm(aMS·PDRMS)        + wMS·PVSCTM
#     PVAS = Norm(aAS·PDRAS)        + wAS·PVSCTA
# 所以 **actor 的输出维度 = PDR 个数**（5/3/3），不含调整权重。
#
# 但**特征矩阵**仍是 K+1 列：末列是调整项的特征值
#   task    : PVSEAT（EATP 的 min-max 归一化，式(19)）
#   machine : PVSCTM（= PDRMS 的第 3 列，Alg.1 line 9 用它做调整项）
#   agv     : PVSCTA（= PDRAS 的第 2 列，Alg.1 line 16 用它做调整项）
# 即"特征有 K+1 列、动作只有 K 维、调整权重是解码时的固定标量"。
#
# 历史实现把 w_TS/w_MS/w_AS 也当成动作的一维（6/4/4），这与论文不符：
#   ① 动作空间多出一维，等价于让网络学一个论文规定为常数的量；
#   ② 高斯探索下这一维的 σ=1 噪声会污染 log_prob 与 PPO ratio（多一维方差）。
CAND_PDR_K = {"task": 5, "machine": 3, "agv": 3}      # PDR 权重个数
CAND_FEAT_DIM = {"task": 6, "machine": 4, "agv": 4}   # 特征列 = PDR 列 + 调整项列
CAND_ADJ_COLS = {"task": (5,), "machine": (3,), "agv": (3,)}     # 调整项列号
CAND_W_DIM = {"task": 5, "machine": 3, "agv": 3}      # actor 输出维度（= PDR 个数，论文式13/14/16）


def _minmax(v, larger_better=True):
    """Min-Max 归一化；退化（全相等）时返回 1/n（与旧 decode_* 的行为一致）"""
    v = np.asarray(v, dtype=np.float64)
    n = max(len(v), 1)
    mn, mx = v.min(), v.max()
    if mx - mn < 1e-6:
        return np.full(len(v), 1.0 / n)
    return (v - mn) / (mx - mn) if larger_better else (mx - v) / (mx - mn)


def soft_minmax_input(x, weights):
    """把加权和 x 化成**尺度不变**的量再交给软 Min-Max（softminmax 口径专用）

    硬 Min-Max（论文式(18)）对 w 的**任意正数倍缩放是恒等的**（极差归一化消掉了
    尺度），所以"所有权重一起缩小"在硬口径下是个规范自由度（gauge）。软 Min-Max
    用 log-sum-exp 代替 min/max 之后这个不变性会丢：w 整体缩小时 x→0、y→常数
    （均匀分布），策略在数值上退化成"没得选"，而且那里的梯度也趋于 0 —— 这是个
    **平坦的陷阱方向**。实测代价：650 episode 的正式训练就死在这里（三个头的
    raw 被推到 −11~−38，sigmoid 全 0），确定性留出评估 76.4 万（基线 1.5 万）。

    这里显式除掉 Σ_k|w_k|（不同的 w 都变成"加权平均"，值域仍 [0,1]）：对硬式(18)
    是恒等变换（尺度不变），对软版本则把那个陷阱方向重新变成规范自由度，从而
    τ→0 的极限对**所有** w 都逐点收敛到式(18)。
    """
    s = max(abs(float(np.sum(weights))), 1e-6)
    return np.asarray(x, dtype=np.float64) / s


def _soft_minmax(v, tau):
    """可微（软）Min-Max 归一化：论文式(18) 的 log-sum-exp 松弛

        smax_τ(x) = τ·log Σ_c exp(x_c/τ)     ≥ max_c x_c
        smin_τ(x) = −τ·log Σ_c exp(−x_c/τ)   ≤ min_c x_c
        y_c       = (x_c − smin_τ) / (smax_τ − smin_τ) ∈ [0,1]

    性质（见 config.SCORE_AGG='softminmax' 与 _probe_softnorm.py）：
      - y 是 x 的严格单调变换 ⇒ argmax(y) == argmax(x) == argmax(硬 Min-Max)，
        所以确定性解码 / 固定规则基线（R1~R10）的数值与论文口径一字不变；
      - τ→0⁺ 逐点收敛回硬 Min-Max（此时顶部梯度也趋于 0，即回到'梯度死'）；
      - 值域仍是 [0,1]（保持 ACTION_LOGIT_SCALE 的语义，无需重调温度）；
      - 候选全相等时与硬 Min-Max 一致地取 1/n（此时 y 恒为常数、argmax/分布相同）。
    """
    v = np.asarray(v, dtype=np.float64)
    n = max(len(v), 1)
    mn, mx = v.min(), v.max()
    if mx - mn < 1e-6:
        return np.full(len(v), 1.0 / n)
    tau = max(float(tau), 1e-6)
    z = v / tau
    m = z.max()
    smax = tau * (m + np.log(np.exp(z - m).sum()))
    zn = -z
    mn_ = zn.max()
    smin = -tau * (mn_ + np.log(np.exp(zn - mn_).sum()))
    return (v - smin) / (smax - smin)


def ready_only_candidates():
    """cfg.TASK_CANDIDATES_READY_ONLY（惰性读取，便于脚本运行时切换做消融对照）"""
    try:
        import config
        return bool(getattr(config, 'TASK_CANDIDATES_READY_ONLY', True))
    except Exception:
        return True


def seat_mode():
    """cfg.SEAT_MODE（惰性读取）：'remaining'（旧行为）| 'wait'（真正等到可取料的时间）"""
    try:
        import config
        return str(getattr(config, 'SEAT_MODE', 'remaining'))
    except Exception:
        return 'remaining'


def breakdown_state_on():
    """cfg.BREAKDOWN_STATE（惰性读取，便于脚本运行时切换做消融对照）

    打开时 get_global_state 的 SF2 每台机器多两维（是否停机 / 剩余维修时间）。
    默认关闭：开启会改变状态维度、必须从零重训，且偏离论文状态空间。
    """
    try:
        import config
        return bool(getattr(config, 'BREAKDOWN_STATE', False))
    except Exception:
        return False


# ============ 动作解码四策略消融（论文 Table III）============
#
# 论文 Section V-C 1) 的四个策略 → 本实现里的对应物：
#   'sigmoid' : W = sigmoid(raw)。论文原话 "Sigmoid operation can effectively
#               integrate various tardiness-oriented PDRs"，即把各规则权重压到
#               (0,1) 再做加权整合。去掉它 = 权重改为**恒等映射**（raw 直接用）。
#               另外单列一个 'nonorm'：连 Σ_k w_k 归一化也去掉。
#               （这两个必须能分开：只换映射、保留 Σ 归一化 = 只去掉"压到 (0,1)"
#                 这一步；再叠 'nonorm' = 把"加权限幅 + 归一化"这套整合整体去掉。）
#   'ts'      : 任务候选的调整列（SEAT，对应 actor 的 w_TS）。论文 TS adjustment。
#   'ms'      : 机器候选的调整列（SCTM 的额外权重，对应 w_MS）。论文 MS adjustment。
#   'as'      : AGV候选的调整列（SCTA 的额外权重，对应 w_AS）。论文 AS adjustment。
#
# 消融的做法是**把对应列置 0 / 换掉权重映射**，而不是改 actor 输出维度 —— 这样
# 训练好的模型可以直接复用，X（完整）与 Y（去掉某策略）用同一份权重。
ABLATIONS = set()

# 消融名 → 角色（'ts'/'ms'/'as' 就是那一列所属的智能体）
ROLE_ABLATION_NAME = {"task": "ts", "machine": "ms", "agv": "as"}

# 每个角色的"调整列"在 raw 权重里的下标（w=k 之后的位置，对应 CAND_ADJ_COLS）：
#   task    : 调整列 (5,6) -> 0 号 = SEAT 的 w_TS
#   machine : 调整列 (3,)  -> 0 号 = SCTM 的额外权重 w_MS
#   agv     : 调整列 (3,)  -> 0 号 = SCTA 的额外权重 w_AS
ABLATION_ADJ_SLOT = {"task": 0, "machine": 0, "agv": 0}


def set_ablations(flags=()):
    """设置要**去掉**的策略集合；空集合 = 不消融（论文里的 X）"""
    global ABLATIONS
    ABLATIONS = set(flags)


def ablated(name):
    return name in ABLATIONS


def decode_weights(raw_weights, k_pdr, role=None):
    """raw 权重 → (w_pdr[K], w_adj[J], normalize)

    **动作维度按论文 = PDR 个数**（式(13)(14)(16)）：raw_weights 只有 K 维，
    调整权重 w_TS/w_MS/w_AS **不在动作里**，而是补充材料 D(7) 的固定超参 5/1/5，
    在解码式（Alg.1 line 3/9/16）里作为标量系数出现。

    正常（不消融）：
        w = sigmoid(raw[:K])（仅 task 头，式(16)），w_adj = 固定超参
        final = Norm(Σ_k w_k·S_k) + Σ_j w_adj_j·adj_j
    消融 'sigmoid'（论文 Table III 的 Sigmoid 列）：w = raw[:K]（恒等映射）。
    消融 'nonorm'：不加归一化。
    消融 role 对应的调整列（ts/ms/as）：把该调整权重置 0（该策略不生效）。

    cfg.SIGMOID_SCOPE='task_only'（论文式(16) 口径）时：只有任务智能体的 5 个
    PDR 权重过 sigmoid，机器/AGV 的权重取 raw 原值 ——
    这样消融 'sigmoid' 才恰好等于论文那列（只动任务智能体）。
    """
    raw = np.asarray(raw_weights, dtype=np.float64).ravel()
    scope = sigmoid_scope()
    if ablated('sigmoid'):
        w = raw[:k_pdr].copy()
    else:
        sig_pdr = (scope == 'all') or (scope == 'task_only' and role == 'task')
        w = (1.0 / (1.0 + np.exp(-raw[:k_pdr]))) if sig_pdr else raw[:k_pdr].copy()

    # 调整权重 w_TS/w_MS/w_AS：论文补充材料 Section D(7) 固定为 5/1/5，
    # **不是动作的一维**（式(13)(14)(16) 的动作只有 PDR 权重）。
    # 消融某一项 = 把对应调整权重置 0。
    try:
        import config as _cfg
        w_adj = np.zeros(1, dtype=np.float64)
        if role:
            w_adj[0] = float(getattr(_cfg, 'W_ADJ_VALUES', {}).get(role, 0.0))
            if ablated(ROLE_ABLATION_NAME.get(role, '')):
                w_adj[0] = 0.0        # 该调整策略失效
    except Exception:
        w_adj = np.zeros(1, dtype=np.float64)

    normalize = not ablated('nonorm')

    if role is not None and ablated(ROLE_ABLATION_NAME.get(role, '')):
        slot = ABLATION_ADJ_SLOT.get(role, 0)
        if slot < w_adj.size:
            w_adj[slot] = 0.0          # 该调整策略失效（列特征被压掉）
    return w, w_adj, normalize


def sigmoid_scope():
    """cfg.SIGMOID_SCOPE：'all'（旧行为）| 'task_only'（论文式(16) 口径）

    论文只对**任务选择智能体**的 PDR 权重做 Sigmoid（式(16)：因为 P 里每条 PDR
    都对降低 TTC 有正向作用，所以要把 a_TS(t) 变成正权重向量）；机器/AGV 的选择
    直接把原始输出 a_MS(t)/a_AS(t) 与 PDR 点乘（Algorithm 1 line 9/16），三个调整
    权重 w_TS/w_MS/w_AS 也都是原值。惰性读取，便于脚本运行时切换做对照。
    """
    try:
        import config
        return str(getattr(config, 'SIGMOID_SCOPE', 'all'))
    except Exception:
        return 'all'


def score_agg():
    """cfg.SCORE_AGG：'wavg'（默认，梯度不退化）| 'minmax'（论文式(18)）|
    'softminmax'（可微归一化，argmax 与 minmax 完全一致）

    说明见 config.SCORE_AGG —— 惰性读取，便于脚本运行时切换做消融对照。
    """
    try:
        import config
        return str(getattr(config, 'SCORE_AGG', 'wavg'))
    except Exception:
        return 'wavg'


def soft_norm_tau():
    """cfg.SOFT_NORM_TAU：'softminmax' 的温度（惰性读取）"""
    try:
        import config
        return float(getattr(config, 'SOFT_NORM_TAU', 1.0))
    except Exception:
        return 1.0


def task_candidate_mask(env):
    """任务候选的**有效性掩码**（1=有效候选），长度 == len(env.task_pool)

    两种失效情形：
      1) 任务所需机器**全部故障**（论文 Algorithm 1 line 4：remove unavailable
         tasks）—— 与 cfg.TASK_CANDIDATES_READY_ONLY 无关，永远生效；
      2) cfg.TASK_CANDIDATES_READY_ONLY=True 时，"现在还不能取料"的任务
         （= task_ready_flags，与决策点门控 REQUIRE_READY_TASK 用同一硬判据）。

    只掩码、不改变特征行数与列数，所以：
      - decode_task_action / candidate_logits 共用同一份掩码，二者严格等价；
      - actor 输出维度不变，旧模型可以直接加载。
    """
    n = len(env.task_pool)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    valid = task_schedulable_flags(env)
    # "提前释放、到点指派"协议：任务可以提前进池（SEAT 才有意义），但**同一工件
    # 同时只允许一个在途运输**。否则规则会把"下一段"也派给 AGV，而工件还在上一道
    # 工序，AGV 一到位就干等 25 min；车一多反而互相抢未来的任务，实测 assign 释放
    # + 无此约束时 120 件 0 完工。
    if getattr(env.cfg, 'TASK_ASSIGN_ONE_INFLIGHT', True):
        owned = np.array([1.0 if getattr(t['job'], 'assigned_count', 0) == 0 else 0.0
                          for t in env.task_pool], dtype=np.float64)
        valid = valid * owned
    if ready_only_candidates():
        valid = valid * task_ready_flags(env)
    if getattr(env.cfg, 'DECODE_FILTER_ORDER', 'before_priority') == 'after_priority':
        # -1: real but unavailable candidate; 0 is reserved for batch padding.
        return np.where(valid > 0, 1., -1.).astype(np.float32)
    return valid.astype(np.float32)


def task_schedulable_flags(env):
    """任务池里每个任务"所需机器是否还有可用的"（1/0）

    论文 Algorithm 1 line 4："Consider machine breakdown and remove unavailable
    tasks" —— 所需机器全故障的任务此刻无法执行，必须移出候选（否则会停在决策点
    空转、或把任务派给停机机器）。
    """
    if not hasattr(env, 'task_schedulable'):
        return np.ones(len(env.task_pool), dtype=np.float64)
    return np.array([1.0 if env.task_schedulable(t) else 0.0
                     for t in env.task_pool], dtype=np.float64)


def task_ready_flags(env):
    """任务池里每个任务"现在能否真的取料"（1/0）

    刻意复用 env._task_ready —— 与决策点门控 REQUIRE_READY_TASK 用的是**同一个
    硬判据**。这样两件事才自洽：
      - 开 REQUIRE_READY_TASK 时，池里至少有一个 flag=1 的候选（动作永远可行）；
      - 选中 flag=1 的候选 = 工件确实在取料点就绪 = AGV 到点即可取，零等待。
    若这里改用 _job_ready_time 那种乐观估计，就会出现"flag 说就绪、硬约束说没
    就绪"的裂缝，AGV 仍要干等（本脚本第 1 节一度因此偏慢）。
    """
    return np.array([1.0 if env._task_ready(t["job"], t) else 0.0
                     for t in env.task_pool], dtype=np.float64)


def task_candidate_features(env):
    """任务智能体的候选特征 [n, 6]；任务池为空时返回 None

    列顺序: 0-4 = BEWT/LWKR/CR/EDD/S-RT ∈[0,1]，5 = SEAT ∈[0,1]（都是越大越好）。
    论文 Table II 没有"就绪"这一列，readiness 由 SEAT/EATP 表达。
    """
    n = len(env.task_pool)
    if n == 0:
        return None

    pdr = score_pdr_tasks(env)                                   # [n,5]，越大越好
    mode = seat_mode()
    if mode == 'eatp':
        # 论文式(6)：EATP_g = Σ_{a≤Jth}(TDLT−FTDLT) + Σ_{j≤Jth}(TPT−FTPT)
        #   即"到本任务取料为止"的剩余加工 + 剩余运输，见 _job_eatp()。
        eatps = np.array([_job_eatp(env, t["job"], t) for t in env.task_pool],
                         dtype=np.float64)
    elif mode == 'wait':
        # 只含加工侧的中间口径（保留用于对照，不是论文口径）
        eatps = np.array([max(0.0, env._job_ready_time(t["job"], t)
                              - env.current_time) for t in env.task_pool],
                         dtype=np.float64)
    else:
        # 历史口径：整件剩余总工时（**不是**论文式(6)，仅用于复现旧结果）
        eatps = np.array([t["job"].remaining_processing_time for t in env.task_pool],
                         dtype=np.float64)
    seat = _minmax(eatps, larger_better=False)                   # SEAT：EATP 越小越好
    # 论文动作维度是 6：5 个 PDR 权重 + w_TS。就绪性不再作为一列特征，
    # 交给 SEAT（EATP 越小越优先）表达。
    return np.concatenate([pdr, seat[:, None]], axis=1).astype(np.float32)


def machine_candidate_features(env, task):
    """机器智能体的候选特征 (machine_ids, [n, 4])；无候选机器时返回 (None, None)"""
    ids, pdr = score_pdr_machines(env, task)
    if ids is None:
        return None, None
    return ids, np.concatenate([pdr, pdr[:, 2:3]], axis=1).astype(np.float32)


def agv_candidate_features(env, task):
    """AGV智能体的候选特征 (agv_ids, [n, 4])"""
    ids, pdr = score_pdr_agvs(env, task)
    return ids, np.concatenate([pdr, pdr[:, 1:2]], axis=1).astype(np.float32)


def candidate_final_scores(raw_weights, feats, k_pdr=None, role=None):
    """原始权重 + 候选特征 → 每个候选的最终分数（越大越好）

    raw_weights: [K + J]，前 K 个是 PDR 权重，后 J 个是各调整项权重
    feats:       [n, K + J]（见 *_candidate_features）
    k_pdr:       K；默认 feats.shape[1] - 1（只有一个调整项时的旧行为）
    role:        'task' | 'machine' | 'agv'；消融时用来定位要压掉哪个调整列

    聚合方式见 config.SCORE_AGG：
      'wavg'      : y = Σ_k w_k·S_k / Σ_k w_k（加权平均，值域 [0,1]，对 w 光滑）
      'minmax'    : y = minmax_c(Σ_k w_k·S_k)（论文式(18)；极差归一化，梯度死）
      'softminmax': y = 软 Min-Max_c(Σ_k w_k·S_k)（可微归一化，见 _soft_minmax）
    三者 **argmax 完全相同**（都是 x 的严格单调变换），所以解码/基线数值一致。
    四个消融策略的作用点见 decode_weights（train_mappo.candidate_logits 严格同式）。
    """
    feats = np.asarray(feats, dtype=np.float64)
    if k_pdr is None:
        k_pdr = feats.shape[1] - 1

    weights, adj_w, normalize = decode_weights(raw_weights, k_pdr, role)

    x = feats[:, :k_pdr] @ weights                        # [n]
    agg = score_agg()
    if agg == 'minmax':
        y = _minmax(x, larger_better=True)
    elif agg == 'softminmax':
        # 先化到尺度不变的"加权平均"，再软 Min-Max（见 soft_minmax_input）
        y = _soft_minmax(soft_minmax_input(x, weights), soft_norm_tau())
    elif normalize:
        # 用 |Σw|：权重都是 sigmoid 时 Σw>0，与原来完全一致；而 SIGMOID_SCOPE=
        # 'task_only' 下 PDR 权重可能是负的，除以负的 Σw 会翻转符号、除以近 0
        # 的 Σw 会爆炸，取绝对值才是"加权平均"的本意。
        y = x / max(abs(float(weights.sum())), 1e-6)
    else:
        y = x                                             # 'nonorm'：不除以 Σw
    return y + feats[:, k_pdr:] @ adj_w                   # final


# ============ 动作解码（确定性策略 = argmax(final)）============

def decode_task_action(raw_weights, env):
    """任务选择动作解码（论文 Algorithm 1 line 2-5）
    raw_weights: 7个原始值（5个PDR权重 + w_ts + w_ready）；返回选中的 task_idx

    候选集按 task_candidate_mask 过滤（论文口径：只保留可立即取料的任务）。
    打分只在有效候选上做 min-max，与 train_mappo.candidate_logits 的
    masked_minmax 严格同式，所以"argmax(final)" == 采样分布取 argmax。
    """
    feats = task_candidate_features(env)
    if feats is None:
        return 0
    valid = np.flatnonzero(task_candidate_mask(env) > 0)
    if len(valid) == 0:                    # 理论上被 env 门控挡住
        return 0
    if getattr(env.cfg, 'DECODE_FILTER_ORDER', 'before_priority') == 'after_priority':
        scores = candidate_final_scores(raw_weights, feats, CAND_PDR_K['task'], role='task')[valid]
    else:
        scores = candidate_final_scores(raw_weights, feats[valid], CAND_PDR_K['task'], role='task')
    return int(valid[int(np.argmax(scores))])


def decode_machine_action(raw_weights, env, task):
    """机器选择动作解码（论文 Algorithm 1 line 8-11）
    raw_weights: 4个原始值（3个PDR权重 + 1个w_ms）；返回 machine_id
    """
    ids, feats = machine_candidate_features(env, task)
    if ids is None:
        return None
    scores = candidate_final_scores(raw_weights, feats, CAND_PDR_K["machine"],
                                    role="machine")
    scores = np.where([env.machine_available(mid) for mid in ids], scores, -np.inf)
    if not np.isfinite(scores).any():
        return None
    return ids[int(np.argmax(scores))]


def decode_agv_action(raw_weights, env, task):
    """AGV选择动作解码（论文 Algorithm 1 line 15-17）
    raw_weights: 4个原始值（3个PDR权重 + 1个w_as）；返回 agv_id
    """
    ids, feats = agv_candidate_features(env, task)
    scores = candidate_final_scores(raw_weights, feats, CAND_PDR_K["agv"],
                                    role="agv")
    return ids[int(np.argmax(scores))]


if __name__ == "__main__":
    from env.shop_env import ShopEnv

    env = ShopEnv(seed=42)
    env.reset()
    env.step()

    dims = get_state_dims()
    print(f"状态维度: {dims}")
    print(f"动作维度: task={CAND_W_DIM['task']}, "
          f"machine={CAND_W_DIM['machine']}, agv={CAND_W_DIM['agv']}")

    if env.task_pool:
        print(f"\n任务池: {len(env.task_pool)} 个任务")
        print(f"PDR打分矩阵形状: {score_pdr_tasks(env).shape}")
        print(f"任务候选特征形状: {task_candidate_features(env).shape}")
        raw_w = np.array([1.0, -0.5, 0.8, -1.0, 0.3, 0.2, 0.0], dtype=np.float32)
        print(f"解码选中任务: {decode_task_action(raw_w, env)}")
