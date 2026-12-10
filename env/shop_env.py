# -*- coding: utf-8 -*-
"""车间仿真环境（离散事件仿真）"""
import random
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import *
from env.job import Job, generate_job
from env.machine import Machine
from env.agv import AGV
from env.rescheduling import PaperReschedulingMixin
import env.agv as _agv  # 模糊运输时间开关（set_fuzzy）


# ============ 论文实测运输时间矩阵（补充材料 Section I / Table S-Ⅷ）============
# 位置编号语义：1~20 = 机器，21 = 原材料区，22 = 成品区，23 = AGV 区（0-based 存）
TRANSPORT_LOC_INDEX = {'raw_material': 20, 'finished': 21, 'agv_area': 22}
for _k in range(20):
    TRANSPORT_LOC_INDEX[f'machine_{_k}'] = _k

_TMATRIX_CACHE = {}


def load_transport_matrix(path):
    """惰性加载并按路径缓存；文件缺失或形状不符时返回 None（调用方回退近似）"""
    if not path:
        return None
    if path in _TMATRIX_CACHE:
        return _TMATRIX_CACHE[path]
    mat = None
    try:
        import numpy as np
        if os.path.isfile(path):
            m = np.load(path)
            if m.shape == (23, 23):
                mat = m
    except Exception:
        mat = None
    _TMATRIX_CACHE[path] = mat
    return mat


class ShopEnv(PaperReschedulingMixin):
    def __init__(self, cfg=None, seed=None):
        self.cfg = cfg if cfg else self._default_config()
        # 保存 seed：reset() 会重新调用 __init__（见 reset 第 307 行），若不在此
        # 记录，reset 里的 __init__(self.cfg) 不会带 seed → random.seed() 不重播
        # → 实例生成依赖全局 random 状态 → **同 seed 在不同调用序列下会生成不同实例**。
        # 实测证据：同 seed 20002 的 R1 基线 TTC，在"先跑基线"与"直接跑"两种调用
        # 顺序下分别是 16288.2 与 15886.6（其余 4 个实例完全一致），
        # 导致 5-seed 复算均值出现 0.17~0.23pp 的不可复现漂移。
        self.seed = seed
        self._attribute_cache = {}
        self.rng = random.Random(seed)

        # 任务释放时刻协议（说明见 config.TASK_RELEASE_MOMENT）：
        #   'process_finish' -> 上一道工序**加工完成**时释放下一段运输任务（默认）
        #   'transport_done' -> 上一段运输**送达**时就释放下一段运输任务
        self.task_release_moment = getattr(self.cfg, 'TASK_RELEASE_MOMENT',
                                           'process_finish')
        # 诊断打点：AGV 因"工件未就绪"退回任务的次数与累计空等时长
        self.n_dropped = 0
        self.drop_wait_total = 0.0
        self.agv_wait_total = 0.0      # 旧口径下 AGV 原地等待的累计时长

        # 初始化机器
        self.machines = []
        mid = 0
        for mt, count in enumerate(self.cfg.MACHINES_PER_TYPE):
            for _ in range(count):
                self.machines.append(Machine(mid, mt, queue_mode=getattr(self.cfg,'MACHINE_QUEUE_MODE','assignment_fcfs')))
                mid += 1
        self.num_machines = len(self.machines)

        # 初始化AGV
        self.agvs = [AGV(i,reserve_without_wait=getattr(self.cfg,'AGV_RESERVE_WITHOUT_WAIT',False))
                     for i in range(self.cfg.NUM_AGVS)]

        # 工件和任务池
        self.jobs = []
        self.task_pool = []        # 待分配的任务
        self.next_job_id = 0

        # 时间
        self.current_time = 0
        self.done = False

        # 统计
        self.total_tardiness_cost = 0

        # 累计机器空闲时长（min），用于论文 Algorithm 2 的奖励第二项
        # ITM_xk 表示机器 M_xk 在 [t, t+1] 之间的空闲时长
        self.cum_machine_idle_time = 0.0

        # 扰动事件状态/统计
        self.n_rescheduled = 0
        self.n_breakdowns = 0     # 累计机器故障次数
        self.n_repairs = 0        # 累计修复次数
        self.jobs_interrupted = 0  # 因故障被打断（从头再来）的工件次数
        self.jobs_reworked = 0    # 返工计数

        # 车间布局 + 运输时间矩阵 t(L1,L2)（论文 Section V-A / Fig.4）
        self.layout = self._build_layout()
        self._d_min, self._d_max = self._layout_distance_range()

        # 每实例的新工件数（论文 Jnew ~ randi[100,200]，在 reset() 里采样）
        self.n_dynamic_jobs = getattr(self.cfg, "DYNAMIC_JOBS_TOTAL", 80)
        self.n_total_jobs = self.cfg.INITIAL_JOBS + self.n_dynamic_jobs

    def _build_layout(self):
        """给车间各位置定坐标，用于计算运输时间 t(L1,L2)

        论文用 Tecnomatix Plant Simulation 量出位置间的运输时间矩阵 t(L1,L2)，
        并给出取值范围 [17, 204] 秒。这里用等价替代：位置坐标 -> 曼哈顿距离
        -> 线性映射到 [17, 204] 秒（见 config.TRANSPORT_TIME_*_SEC）。
        """
        pos = {
            "raw_material": (0.0, 0.0),
            "agv_area": (1.5, 5.0),
            "finished": (0.0, 10.0),
        }
        mid = 0
        for cnt in self.cfg.MACHINES_PER_TYPE:
            for _ in range(cnt):
                col = 3.0 + (mid % 10) * 1.0
                row = 0.0 if mid < 10 else 10.0
                pos[f"machine_{mid}"] = (col, row)
                mid += 1
        return pos

    def _layout_distance_range(self):
        """布局中所有位置对的距离范围（用于把距离映射到 [17,204] 秒）"""
        keys = list(self.layout)
        dmin, dmax = float("inf"), 0.0
        for i in range(len(keys)):
            x1, y1 = self.layout[keys[i]]
            for j in range(i + 1, len(keys)):
                x2, y2 = self.layout[keys[j]]
                d = abs(x1 - x2) + abs(y1 - y2)     # 曼哈顿距离
                dmin = min(dmin, d)
                dmax = max(dmax, d)
        return dmin, dmax

    def _matrix_transport(self, loc_from, loc_to):
        """查论文 Table S-Ⅷ 的实测运输时间（秒）；未启用/不可用时返回 None"""
        if not getattr(self.cfg, 'USE_TRANSPORT_MATRIX', False):
            return None
        mat = load_transport_matrix(
            getattr(self.cfg, 'TRANSPORT_MATRIX_PATH', None))
        if mat is None:
            return None
        i = TRANSPORT_LOC_INDEX.get(loc_from)
        j = TRANSPORT_LOC_INDEX.get(loc_to)
        if i is None or j is None:
            return None
        return float(mat[i, j])

    def leg_transport(self, loc_from, loc_to):
        """单段运输时间 t(L1,L2)（min）

        优先使用论文补充材料 Table S-Ⅷ 的**实测矩阵**（Plant Simulation 测得，
        因单向环形通道而不对称，非对角 17~204 秒，对角 0）；
        未启用时退回历史的"曼哈顿距离线性映射"近似。
        """
        a_min = self.cfg.TRANSPORT_TIME_MIN_SEC
        a_max = self.cfg.TRANSPORT_TIME_MAX_SEC
        t_sec = self._matrix_transport(loc_from, loc_to)
        if t_sec is None:
            if loc_from == loc_to:
                t_sec = a_min
            else:
                p1 = self.layout.get(loc_from, self.layout["agv_area"])
                p2 = self.layout.get(loc_to, self.layout["agv_area"])
                d = abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])
                span = max(self._d_max - self._d_min, 1e-9)
                frac = min(max((d - self._d_min) / span, 0.0), 1.0)
                t_sec = a_min + frac * (a_max - a_min)
        # 论文：模糊运输时间——波动概率约 10%、幅度 [0,10%]（IV-B 4)）
        if (self._disruption_on('transport')
                and self.rng.random() < getattr(self.cfg, 'TRANSPORT_VARIANCE_PROB', 0.1)):
            t_sec *= 1.0 + self.rng.uniform(0.0, getattr(self.cfg, 'TRANSPORT_VARIANCE', 0.1))
        return t_sec / 60.0

    # ============ 扰动事件开关与机器故障（论文 IV-B 2)、式(4)）============

    def _disruption_on(self, kind):
        """四类扰动各自的开关（总开关 ENABLE_DISRUPTIONS + 分项开关）

        Fig.7 的三个子图分别是"故障 / 返工 / 模糊运输时间"三组扰动，必须能单独开：
          kind = 'breakdown' | 'rework' | 'transport'
        """
        cfg = self.cfg
        if not getattr(cfg, 'ENABLE_DISRUPTIONS', False):
            return False
        flag = {
            'breakdown': 'DISRUPTION_MACHINE_BREAKDOWN',
            'rework': 'DISRUPTION_REWORK',
            'transport': 'DISRUPTION_VARIABLE_TRANSPORT',
            'arrival': 'ENABLE_DYNAMIC_ARRIVAL',
        }.get(kind)
        return bool(getattr(cfg, flag, False)) if flag else False

    def _mttr(self):
        """论文：MTTR = 3·TPT（TPT 取加工时间均值）"""
        tpt = (getattr(self.cfg, 'MIN_PROCESS_TIME', 10)
               + getattr(self.cfg, 'MAX_PROCESS_TIME', 30)) / 2.0
        return float(getattr(self.cfg, 'BREAKDOWN_DURATION', 3.0 * tpt))

    def _mtbf(self):
        """论文式(4)：Ag = MTTR/(MTBF+MTTR)  =>  MTBF = MTTR·(1-Ag)/Ag"""
        ag = float(getattr(self.cfg, 'BREAKDOWN_LEVEL', 0.05))
        ag = min(max(ag, 1e-4), 0.9)          # 防退化
        return self._mttr() * (1.0 - ag) / ag

    def _schedule_next_failure(self, m, t):
        """按 exp(1/MTBF) 采样该机器下次故障时刻"""
        m.next_failure_time = t + self.rng.expovariate(1.0 / self._mtbf())

    def _break_machine(self, m, t):
        """机器故障：立即停机；正在加工的工件按论文"从零开始 + 打断重排"退回输入缓冲区

        论文 IV-B 2)："When a machine fails, it needs to stop processing immediately"
        且对正在加工的工件采用 from scratch with the interrupt-repeat mode
        （即这道工序不算数、修好后重新加工）。
        """
        m.n_breakdowns += 1
        m.next_failure_time = float('inf')    # 修好之后再排下一次
        repair = self.rng.expovariate(1.0 / self._mttr())
        m.broken_since = t
        m.current_repair_time = repair
        m.broken_until = t + repair
        m.total_repair_time += repair
        self.n_breakdowns += 1
        if m.current_job is not None:
            self.jobs_interrupted += 1
        self._reschedule_machine_queue([m], 'machine_failure', include_running=True)
        self._restart_idle_agvs()

    def _repair_machine(self, m, t):
        """机器修复：恢复加工能力，并重新排下一次故障"""
        m.broken_until = 0.0
        self.n_repairs += 1
        self._schedule_next_failure(m, t)
        self._reschedule_machine_queue([x for x in self.machines if x.machine_type == m.machine_type],
                                      "machine_repair", include_running=False)
        self._restart_idle_agvs()

    def machine_available(self, machine_id, t=None):
        """该机器当前是否可用（未故障）"""
        t = self.current_time if t is None else t
        return not self.machines[machine_id].is_broken(t)

    def candidate_machines(self, machine_type, t=None):
        """同类型且**未故障**的机器（论文 Algorithm 1 line 4/10：剔除故障机器）"""
        t = self.current_time if t is None else t
        return [m for m in self.machines
                if m.machine_type == machine_type and not m.is_broken(t)]

    def task_schedulable(self, task):
        """论文 Algorithm 1 line 4：把"所需机器全故障"的任务视为不可用、移出候选

        to_finished（运回成品区）不占机器，只要 AGV 空闲就可执行。
        """
        if task["type"] != 'to_machine':
            return True
        return bool(self.candidate_machines(task["machine_type"]))

    def _agv_projected_location(self, agv):
        """AGV 执行完已排队任务后的预期位置（pickup 段的起点，论文式(11) 的 L1）"""
        if agv.task_list:
            return agv.task_list[-1].get("to_loc", "finished")
        if agv.current_task is not None:
            return (agv.current_task["from"] if agv.current_task.get("cancelled")
                    else agv.current_task.get("to_loc", "finished"))
        return agv.location

    def _agv_projected_free_time(self, agv):
        """AGV 完成已排队任务后的空闲时刻（论文式(10) 的 CTA_y）

        CTA_y = RTINGA_y + Σ TLT_ye = 当前任务剩余时间 + 已排队各任务的运输时间。
        对空闲 AGV 就是"现在"，对忙的 AGV 是"它还要忙多久" —— 这正是 SCTA 的语义，
        也是为什么候选集必须是**全部AGV**（只看空闲AGV时这一列恒为常数）。
        """
        t = max(self.current_time, agv.busy_until)
        nominal = getattr(self.cfg,'TRANSPORT_FORECAST_MODE','nominal') == 'nominal'
        if agv.current_task and agv.current_task.get('cancelled'):
            tk=agv.current_task
            end=(tk['pickup_start']+tk['pickup_time']) if nominal else tk['pickup_end']
            t = max(self.current_time,end)
        elif agv.current_task and getattr(agv,'phase','delivery') == 'delivery' and nominal:
            tk=agv.current_task
            t=max(self.current_time,tk['delivery_start']+tk['delivery_time'])
        elif agv.current_task and getattr(agv, 'phase', 'delivery') != 'delivery':
            tk = agv.current_task
            arrival = (tk['pickup_start']+tk['pickup_time']) if nominal else tk.get('pickup_end',self.current_time)
            t = max(self.current_time, arrival, self._job_ready_time(tk['job'], tk)) + tk['delivery_time']
        for tk in agv.task_list:
            t += tk["pickup_time"] + tk["delivery_time"]
        return t

    def _default_config(self):
        """用config.py的默认值

        注意：必须直接从 config 模块读取。之前是逐个手写赋值，而本文件顶部用了
        `from config import *`，那是在 import 时刻做的名字拷贝 —— 既导致运行期
        修改 config 无效，也把 ENABLE_DISRUPTIONS / TRANSPORT_VARIANCE /
        BREAKDOWN_RATE / REWORK_RATE 等属性漏掉了，于是 step()/_advance_time()
        里所有 `hasattr(self.cfg, ...)` 的判断全部为 False，四类扰动事件实际上
        从未生效过。
        """
        import config as C

        class Cfg:
            pass

        c = Cfg()
        for key in dir(C):
            if key.isupper() and not key.startswith('_'):
                setattr(c, key, getattr(C, key))
        return c

    def reset(self):
        """重置环境，生成初始工件"""
        # 重新走 __init__ 时**必须带上 seed**，否则 random.seed() 不重播，
        # 实例生成会依赖调用点的全局 random 状态（同 seed ≠ 同实例）。
        # 见 __init__ 里 self.seed 的说明与实测证据。
        self.__init__(self.cfg, getattr(self, 'seed', None)) if hasattr(self, 'cfg') else None
        # 重新初始化
        self.machines = []
        mid = 0
        for mt, count in enumerate(self.cfg.MACHINES_PER_TYPE):
            for _ in range(count):
                self.machines.append(Machine(mid, mt, queue_mode=getattr(self.cfg,'MACHINE_QUEUE_MODE','assignment_fcfs')))
                mid += 1
        self.agvs = [AGV(i,reserve_without_wait=getattr(self.cfg,'AGV_RESERVE_WITHOUT_WAIT',False))
                     for i in range(self.cfg.NUM_AGVS)]
        # 论文 Fuzzy Transportation Time（拥塞效应）：按 config 启用。amp=0 严格退化到原环境（bit-exact）。
        # 用 ShopEnv 种子初始化模糊 RNG，保证每集可复现、且跨参数（amp）同实例可比。
        _agv.set_fuzzy(
            amp=getattr(self.cfg, 'MAPPO_FUZZY_AMP', 0.0),
            prob=getattr(self.cfg, 'MAPPO_FUZZY_PROB', 1.0),
            seed=(getattr(self.cfg,'EVALUATION_FUZZY_SEED',None)
                  if getattr(self.cfg,'EVALUATION_FUZZY_SEED',None) is not None
                  else getattr(self, 'seed', 0) or 0),
            scope=getattr(self.cfg,'FUZZY_SCOPE','task'))
        self.jobs = []
        self.task_pool = []
        self.next_job_id = 0
        self.current_time = 0
        self.done = False
        self.total_tardiness_cost = 0
        self.jobs_arrived = 0       # 已到达的工件数
        self.next_arrival_time = 0  # 下一个工件到达时间

        # 论文 Section V-A：2) Number of new job arrivals Jnew: randi[100,200]
        # 每个实例采样一次（必须放在重新初始化之后、生成初始工件之前）
        self.n_dynamic_jobs = self.rng.randint(self.cfg.DYNAMIC_JOBS_MIN,
                                            self.cfg.DYNAMIC_JOBS_MAX)
        self.n_total_jobs = self.cfg.INITIAL_JOBS + self.n_dynamic_jobs

        # 生成初始工件（全部在原材料区）
        for _ in range(self.cfg.INITIAL_JOBS):
            job = generate_job(self.next_job_id, 0, self.cfg, self.rng)
            self.next_job_id += 1
            self.jobs.append(job)
            self._release_next_task(job)
            self.jobs_arrived += 1

        # Freeze exogenous job arrivals independently of scheduling/disturbance draws.
        from collections import deque
        self.future_jobs = deque()
        arrival = 0.0
        if self.cfg.ENABLE_DYNAMIC_ARRIVAL:
            for i in range(self.n_dynamic_jobs):
                arrival += self.rng.expovariate(1.0 / self.cfg.ARRIVAL_INTERVAL_MEAN)
                self.future_jobs.append(generate_job(self.next_job_id + i, arrival, self.cfg, self.rng))
        self.next_arrival_time = self.future_jobs[0].arrival_time if self.future_jobs else float('inf')

        # 每台机器按 exp(1/MTBF) 排定首次故障时刻（论文式(4)：Ag = MTTR/(MTBF+MTTR)）
        self.n_breakdowns = 0
        self.n_repairs = 0
        self.jobs_interrupted = 0
        self.jobs_reworked = 0
        for m in self.machines:
            m.broken_until = 0.0
            m.broken_since = 0.0
            m.current_repair_time = 0.0
            m.n_breakdowns = 0
            m.total_repair_time = 0.0
            if self._disruption_on('breakdown'):
                self._schedule_next_failure(m, 0.0)
            else:
                m.next_failure_time = float('inf')

        return self._get_state()

    def _release_next_task(self, job):
        """释放该工件的下一个运输任务（论文 IV-D 2a 任务释放时刻）

        具体在什么事件上调用由 self.task_release_moment 决定（见 config）。

        任务下标 i：i < N 表示"运到第 i 道工序所用机器"，i == N 表示运回成品区。
        取料点 = 上一个运输任务的目的机器；i == 0 时取料点是原材料区。
        """
        N = len(job.operations)
        i = job.tasks_released
        if job.pending_released:
            return
        if i == 0:
            src = "raw_material"
            machine_type = job.operations[0]["machine_type"]
            task_type = "to_machine"
        elif i < N:
            src = f"machine_{job.transport_dst}"
            machine_type = job.operations[i]["machine_type"]
            task_type = "to_machine"
        elif i == N:
            src = f"machine_{job.transport_dst}"
            machine_type = None
            task_type = "to_finished"
        else:
            job.pending_released = True      # 该工件的运输任务已全部释放完
            return

        self.task_pool.append({
            "job": job,
            "type": task_type,
            "machine_type": machine_type,
            # 取料位置：用于按论文 t(L1,L2) 计算 pickup / delivery 两段运输时间
            "from": src,
            "op_idx": i,          # 该任务对应第 i 道工序的运输（i==N 时为成品运输）
        })
        job.tasks_released += 1
        job.pending_released = True

    def _maybe_release_task(self, job):
        """释放条件：该工件当前没有"已指派给AGV且未完成"的运输任务时，释放下一个。

        两种协议共用这个 helper，只是在**不同的触发点**调用它：
          - 'process_finish'（默认）：工序**加工完成**时调用 —— 池里的任务都是
            "工件已就绪等车"，任务选择几乎没有余地（实测 98.5% 决策点只有 1 候选）。
          - 'transport_done'：上一段运输**送达**时调用（更早），池子里会长期存在
            "工件还在机器前排队/正在加工"的任务 —— 这正是论文 SEAT/EATP 要处理的
            "AGV 长时间等待"场景，但**没有 SEAT 项的复合PDR基线会因此崩掉**（实测
            R8 的 TTC 涨 21 倍），所以默认不启用。

        注意：不能进一步提前到"运输任务被指派时"释放 —— 实测那样每个工件会同时
        挂 2 段在途运输，AGV 队列被"工件还没准备好"的任务毒住，TTC 直接爆 44 倍。
        """
        # 论文补充材料 B 节："when the job only has one task that has been
        # assigned an AGV but is not finished, it releases its next task"
        #   -> 允许在途未完成数达到 1 时释放下一段（config.TASK_RELEASE_MAX_INFLIGHT）。
        # 历史实现是 == 0（即必须等前一段彻底完成），比论文晚一个任务。
        _max_inflight = int(getattr(self.cfg, 'TASK_RELEASE_MAX_INFLIGHT', 0))
        if job.assigned_count <= _max_inflight and not job.pending_released:
            self._release_next_task(job)

    def _machine_by_loc(self, loc):
        """按位置字符串取机器（'machine_3' -> Machine(id=3)）"""
        if isinstance(loc, str) and loc.startswith("machine_"):
            try:
                return self.machines[int(loc.split("_")[1])]
            except (ValueError, IndexError):
                return None
        return None

    def _remaining_resource_maps(self):
        key = '_resources'
        if key not in self._attribute_cache:
            running = {m.current_job.job_id: m for m in self.machines if m.current_job}
            delivery = {}
            for a in self.agvs:
                for tk in a.task_list:
                    delivery[(tk['job'].job_id, tk['op_idx'])] = tk['delivery_time']
                if a.current_task and not a.current_task.get("cancelled"):
                    tk = a.current_task
                    nominal = getattr(self.cfg,'TRANSPORT_FORECAST_MODE','nominal') == 'nominal'
                    remaining=(max(0.0,tk['delivery_time']-max(0.0,self.current_time-tk['delivery_start']))
                               if nominal else min(tk['delivery_time'],max(0.0,a.busy_until-self.current_time)))
                    delivery[(tk['job'].job_id, tk['op_idx'])] = (remaining
                        if getattr(a, 'phase', 'delivery') == 'delivery' else tk['delivery_time'])
            self._attribute_cache[key] = running, delivery
        return self._attribute_cache[key]

    def remaining_processing(self, job, stop=None):
        """式(5)/(6)：指定工序范围内尚未完成的加工量。"""
        stop = len(job.operations) if stop is None else min(stop, len(job.operations))
        key = ('processing', job.job_id, stop)
        if key in self._attribute_cache:
            return self._attribute_cache[key]
        running_map, _ = self._remaining_resource_maps()
        total = 0.0
        for idx in range(job.current_op_idx, stop):
            op = job.operations[idx]
            mid = op.get('machine_id')
            pt = (op.get('processing_times') or {}).get(mid, op['processing_time'])
            running = running_map.get(job.job_id) if idx == job.current_op_idx else None
            total += max(0.0, running.busy_until - self.current_time) if running else pt
        self._attribute_cache[key] = total
        return total

    def remaining_delivery(self, job, stop=None):
        """剩余配送量；不把排队、取料空驶或等待时间当成配送量。"""
        stop = len(job.operations) + 1 if stop is None else stop
        key = ('delivery', job.job_id, stop)
        if key in self._attribute_cache:
            return self._attribute_cache[key]
        _, delivery_map = self._remaining_resource_maps()
        total = 0.0
        for idx in range(job.deliveries_completed, stop):
            duration = delivery_map.get((job.job_id, idx), float(self.cfg.TLT_SEC) / 60.0)
            total += duration
        self._attribute_cache[key] = total
        return total

    def _pt_on_machine(self, machine, job):
        """job 的当前工序在 machine 上的加工时间"""
        idx = machine.queue_operations.get(job.job_id, job.current_op_idx)
        op = job.operations[idx] if idx < len(job.operations) else None
        if op is None:
            return 0.0
        pts = op.get("processing_times")
        if pts and machine.machine_id in pts:
            return pts[machine.machine_id]
        return op["processing_time"]

    def _task_ready(self, job, task):
        """工件是否已经可在取料点被取走 = 前一道工序已加工完（论文的"任务可执行性"）

        提前指派的任务在工件还没加工完时不可执行，AGV 必须等 —— 这是硬约束，
        否则会把还没加工完的工件"运走"，仿真就错了。
        """
        if task["type"] == "to_finished":
            return job.current_op_idx >= len(job.operations)
        i = task.get("op_idx", 0)
        if i == 0:
            return True
        return job.current_op_idx >= i

    def _job_ready_time(self, job, task):
        """工件在 task 取料点就绪的时刻（AGV 实际取料时刻 = max(到达, 它)）

        它是"乐观估计"：若估早了，_advance_time 里的安全网会在运输完成事件处
        发现工件还没就绪，把 busy_until 往后推并重新等待（不会提前运走工件）。
        """
        if self._task_ready(job, task) or task.get("op_idx", 0) == 0:
            return self.current_time
        i = task["op_idx"]
        if job.completed or job.current_op_idx >= i:
            return self.current_time
        m = self._machine_by_loc(task.get("from"))
        if m is None:
            return self.current_time
        op = job.operations[i - 1]
        pts = op.get("processing_times")
        p_self = pts[m.machine_id] if (pts and m.machine_id in pts) else op["processing_time"]
        if m.current_job is job:
            # 正被加工：加工结束（busy_until）即可取料，不能再加 p_self ——
            # busy_until 已经是"本道工序加工完"的时刻，再加一次会白等一整道工序。
            return m.busy_until
        if job in m.input_buffer:
            t = max(self.current_time, m.busy_until)
            for other in m.input_buffer:
                if other is job:
                    break
                t += self._pt_on_machine(m, other)
            return t + p_self
        # 工件还不在这台机器上（前一段运输/之前的工序未完成）：乐观估计，
        # 由安全网在后续事件里逐步纠正
        return max(self.current_time, m.busy_until) + p_self

    def _has_ready_task(self):
        """任务池里是否存在"现在就能取料"的任务（见 env._task_ready）

        同时要求该任务可调度（所需机器未全故障）——见 task_schedulable。
        """
        for t in self.task_pool:
            if self._task_ready(t["job"], t) and self.task_schedulable(t):
                return True
        return False

    def _is_decision_point(self):
        """判断当前是否为决策点：有**可调度**任务 + 有空闲AGV

        改动（配合机器故障）：判据从"任务池非空"改成"存在可调度任务"
        （论文 Algorithm 1 line 4：把所需机器全故障的任务视为不可用）。否则当池里
        只剩"机器全坏了"的任务时会永远停在决策点、时间推不动。

        cfg.REQUIRE_READY_TASK 打开时，还要求池里至少有一个"可立即取料"的任务 ——
        否则不该占用一辆 AGV 去干等（等待会把空闲 AGV 变成占用的 AGV）。
        """
        if not any(self.task_schedulable(t) for t in self.task_pool):
            return False
        if (getattr(self.cfg, 'REQUIRE_READY_TASK', False)
                and not self._has_ready_task()):
            return False
        # 预约制：只要有车还能再挂任务就构成决策点（车不必空闲——它可以把
        # 未来任务排进队列，到点再执行）。AGV_RESERVE_CAP=0 时退回"必须有空闲车"。
        cap = int(getattr(self.cfg, 'AGV_RESERVE_CAP', 0) or 0)
        if cap > 0:
            return any(len(agv.task_list) < cap for agv in self.agvs)
        for agv in self.agvs:
            if agv.is_idle:
                return True
        return False

    def step(self, action=None):
        """执行一步

        action = (task_idx, machine_id, agv_id) 时分配一个任务。
        action = None 时 **只推进时间到下一个决策点，不做任何分配**。

        ⚠️ 旧实现在 action=None 时会用内部的 FCFS(_default_pdr_action) 兜底分配。
        由于 _advance_time() 总是恰好停在决策点上，这会导致：上层调度器先调
        step() 想"仅推进时间"，结果环境自己已经把任务分掉了，把当时唯一的空闲
        AGV 用掉；等上层再调 step(action) 时已经没有决策点了。实测 556 次任务
        分配里只有 32 次来自上层策略，另外 524 次（94%）是环境自己用 FCFS 做掉的
        —— 于是 DRL/PDR/复合PDR 全都只控制不到 6% 的决策，彼此当然只差 1%。
        """

        if self.done:
            return self._get_state(), 0, True, {}

        # 先推进时间，直到到达决策点（有空闲AGV+任务池非空）或全部完成
        self._advance_time()

        # 检查是否全部完成（所有工件已到达 + 全部完成）
        all_arrived = True
        if hasattr(self.cfg, 'ENABLE_DYNAMIC_ARRIVAL') and self.cfg.ENABLE_DYNAMIC_ARRIVAL:
            all_arrived = self.jobs_arrived >= self.n_total_jobs

        if all_arrived and all(j.completed for j in self.jobs):
            self.done = True
            self.finalize()
            return self._get_state(), self._compute_reward(), True, {}

        # 如果不在决策点（任务池空或没有空闲AGV），继续推进
        if not self._is_decision_point():
            return self._get_state(), self._compute_reward(), False, {}

        # action=None：只停在决策点，把决策权交回调用方
        if action is None:
            return self._get_state(), self._compute_reward(), False, {}

        task_idx, machine_id, agv_id = action
        if task_idx >= len(self.task_pool):
            return self._get_state(), self._compute_reward(), False, {}

        task = self.task_pool[task_idx]

        # === 故障机器剔除（论文 Algorithm 1 line 4/10）===
        # 决策与执行之间机器可能刚故障，此刻必须拒绝执行、把任务留在池里等维修，
        # 否则会把任务派给停机机器（并且 pop 掉就再也回不来）。
        if task["type"] == "to_machine":
            if not self.task_schedulable(task):
                return self._get_state(), self._compute_reward(), False, {}
            if machine_id is None or not self.machine_available(machine_id):
                return self._get_state(), self._compute_reward(), False, {}

        # 预约容量：一辆车最多挂 AGV_RESERVE_CAP 个"未来任务"。超了就换一辆；
        # 全都满了就拒绝本次指派（任务留在池里），避免 t=0 无限派单。
        cap = int(getattr(self.cfg, 'AGV_RESERVE_CAP', 0) or 0)
        if cap > 0 and len(self.agvs[agv_id].task_list) >= cap:
            alt = next((a.agv_id for a in self.agvs if len(a.task_list) < cap), None)
            if alt is None:
                return self._get_state(), self._compute_reward(), False, {}
            agv_id = alt

        # 校验通过才真正出池
        self._attribute_cache.clear()
        self.task_pool.pop(task_idx)
        job = task["job"]

        # 分配机器
        if task["type"] == "to_machine" and machine_id is not None:
            machine = self.machines[machine_id]
            op_idx = int(task['op_idx'])
            if machine.machine_type != job.operations[op_idx]['machine_type']:
                raise ValueError('Selected machine has the wrong operation type')
            job.operations[op_idx]["machine_id"] = machine_id
            machine.reserve_operation(job, op_idx)
            agv = self.agvs[agv_id]
            # 运输时间由位置决定（论文 t(L1,L2)，物流任务含 pickup + delivery 两段）：
            #   pickup 段   = t(AGV预期位置, 取料位置)   -> 与"选哪辆 AGV"有关
            #   delivery 段 = t(取料位置, 目标机器)      -> 与"选哪个任务/哪台机器"有关
            src = task.get("from") or job.location
            dst = f"machine_{machine_id}"
            pickup_time = self.leg_transport(self._agv_projected_location(agv), src)
            delivery_time = self.leg_transport(src, dst)
            # 分配AGV任务
            agv.add_task({
                "job": job,
                "from": src,
                "to": machine_id,
                "to_loc": dst,
                "pickup_time": pickup_time,
                "delivery_time": delivery_time,
                "type": "to_machine",
                "op_idx": task.get("op_idx", 0),
                # 指派前的位置：AGV 到达时若工件仍不可取（AGV_DROP_UNREADY），
                # 要靠它把工件放回原处，否则状态会被写坏。
                "prev_loc": job.location,
            })
            # 预约下一道运输不移动仍在加工/运输中的工件。
            job.transport_dst = machine_id          # 下一个运输任务的取料点
            job.assigned_count += 1
            job.pending_released = False
            if self.task_release_moment == 'assign':
                # "指派即释放下一段"（论文 B 节的字面规则）：任务一被指派就释放
                # 该工件的下一段运输任务，池子更深、可以提前给下一道工序派车。
                self._maybe_release_task(job)
            # AGV如果空闲，立即开始任务。
            #   AGV_DROP_UNREADY=True：**立刻出发**，到了取料点若工件还没就绪就把
            #       任务退回池子（不在这里把 busy_until 推到就绪时刻，否则 AGV 等于
            #       原地被占住一整道工序，正是"未就绪任务长期占住 AGV"的根源）。
            #   False：旧行为，等到就绪时刻再出发。
            if agv.is_idle:
                _rdy = self._task_ready(job, task)
                if _rdy or not getattr(self.cfg, 'AGV_RESERVE_WITHOUT_WAIT', True):
                    agv.start_next_task(
                        self.current_time,
                        self.current_time if _rdy else self._job_ready_time(job, task))
                # 否则：任务只进队（预约），车继续接别的活；工件就绪后由
                # _advance_time 的"触发段"自动开工。
        elif task["type"] == "to_finished":
            # 运回成品区
            agv = self.agvs[agv_id]
            src = task.get("from") or job.location
            pickup_time = self.leg_transport(self._agv_projected_location(agv), src)
            delivery_time = self.leg_transport(src, "finished")
            agv.add_task({
                "job": job,
                "from": src,
                "to": "finished",
                "to_loc": "finished",
                "pickup_time": pickup_time,
                "delivery_time": delivery_time,
                "type": "to_finished",
                "op_idx": task.get("op_idx", len(job.operations)),
                "prev_loc": job.location,
            })
            # 实际位置由运输完成和加工事件更新。
            job.assigned_count += 1
            job.pending_released = False
            if self.task_release_moment == 'assign':
                self._maybe_release_task(job)
            if agv.is_idle:
                _rdy = self._task_ready(job, task)
                if _rdy or not getattr(self.cfg, 'AGV_RESERVE_WITHOUT_WAIT', True):
                    agv.start_next_task(
                        self.current_time,
                        self.current_time if _rdy else self._job_ready_time(job, task))

        # 工件已被AGV取走，从**取料机器**的输出缓冲区移除。
        # 注意必须按 task["from"] 取机器，不能用 job.last_machine_id：任务现在是
        # 提前释放/指派的，指派时工件可能早已在别的机器上（last_machine_id 已被
        # start_processing 改写），按它去删会删错机器、留下永远清不掉的陈旧条目
        # （实测结束时输出缓冲区里能积 300+ 条，而它的长度正是 SF2 的特征之一）。
        # ⚠️ 不在**指派**时就删：AGV_DROP_UNREADY 下任务可能被退回，工件若已被
        # 从缓冲区摘掉就再也回不去（实测所有工件都不完工、TTC=0）。改为送达时删。

        # 计算奖励
        reward = self._compute_reward()

        return self._get_state(), reward, False, {}

    def _default_pdr_action(self):
        """默认PDR：FCFS（简单的先到先服务）"""
        if not self.task_pool:
            return None

        # 选第一辆空闲的AGV
        agv_id = None
        for agv in self.agvs:
            if agv.is_idle:
                agv_id = agv.agv_id
                break
        if agv_id is None:
            return None  # 没有空闲AGV，不分配

        # 选任务池第一个**可调度**的任务（所需机器全故障的任务跳过）
        task_idx = next((i for i, t in enumerate(self.task_pool)
                         if self.task_schedulable(t)), None)
        if task_idx is None:
            return None
        task = self.task_pool[task_idx]

        # 选机器：同类型第一台空闲且未故障的；否则同类型任意未故障的
        machine_id = None
        if task["type"] == "to_machine":
            mt = task["machine_type"]
            cands = self.candidate_machines(mt)
            for m in cands:
                if m.is_idle:
                    machine_id = m.machine_id
                    break
            if machine_id is None and cands:
                machine_id = cands[0].machine_id

        return (task_idx, machine_id, agv_id)

    def _begin_ready_deliveries(self):
        for a in self.agvs:
            if not a.current_task:
                continue
            tk = a.current_task
            if a.phase == 'pickup' and a.busy_until <= self.current_time:
                a.location = tk['from']
                if tk.get('cancelled'):
                    a.current_task = None
                    a.busy_until = self.current_time
                    self._refresh_agv_queue(a)
                    if a.task_list:a.start_next_task(self.current_time,self.current_time)
                    self._attribute_cache.clear()
                    continue
                a.phase = 'waiting'
                a.busy_until = float('inf')
            if a.phase == 'waiting' and self._task_ready(tk['job'], tk):
                self.agv_wait_total += max(0.0, self.current_time-tk['pickup_end'])
                a.phase = 'delivery'
                tk['delivery_start'] = self.current_time
                a.busy_until = self.current_time + tk['delivery_duration']
                self._attribute_cache.clear()

    def _advance_time(self):
        """推进时间，处理所有事件直到下一个决策点"""
        max_steps = 10000
        step = 0

        while step < max_steps:
            all_arrived = (not self.cfg.ENABLE_DYNAMIC_ARRIVAL or self.jobs_arrived >= self.n_total_jobs)
            if all_arrived and all(job.completed for job in self.jobs):
                break  # Future failures must not extend an already completed order.
            self._begin_ready_deliveries()
            # 当前时刻已经满足"任务池非空 + 有空闲AGV"，就不要再推进时间。
            # 旧实现只在每次事件处理完之后才检查决策点，于是当多台AGV同时空闲时，
            # 每到达一个事件（如一次6分钟的运输完成）才允许上层分配 1 个任务，
            # 其余空闲AGV只能干等 —— 实测 AGV利用率被压到 8%，机器利用率压到 9%。
            if self._is_decision_point():
                break

            step += 1

            t_prev = self.current_time

            # 找下一个事件时间
            next_event_time = float('inf')

            # 机器完成加工事件
            for m in self.machines:
                if m.current_job and m.busy_until > self.current_time:
                    next_event_time = min(next_event_time, m.busy_until)

            # AGV完成运输事件
            for agv in self.agvs:
                if agv.current_task and agv.phase == "delivery":
                    next_event_time = min(next_event_time, max(self.current_time, agv.busy_until))
                elif agv.current_task and agv.busy_until > self.current_time:
                    next_event_time = min(next_event_time, agv.busy_until)

            # 机器故障/修复事件（必须算进事件集，否则车间会"冻住"）
            #   - 修复时刻：若所需机器类型的机器全故障、其它机器又无事可做，
            #     事件集里就只剩"维修完成"这一件事；漏掉它会让 next_event_time=inf，
            #     _advance_time 直接返回、时间推不动，剩余工件永远等不到维修 ——
            #     实测表现为 episode 跑不完（而 TTC 停在旧值/0，被误读成完美解）。
            #   - 故障时刻：把它当事件，故障就发生在采样的 exp(1/MTBF) 时刻本身，
            #     而不是"下一个别的事件"到来时才补发生。
            if self._disruption_on('breakdown'):
                for m in self.machines:
                    if m.broken_until > self.current_time:
                        next_event_time = min(next_event_time, m.broken_until)
                    if m.next_failure_time > self.current_time:
                        next_event_time = min(next_event_time, m.next_failure_time)

            # 动态工件到达事件
            if hasattr(self.cfg, 'ENABLE_DYNAMIC_ARRIVAL') and self.cfg.ENABLE_DYNAMIC_ARRIVAL:
                if self.jobs_arrived < self.n_total_jobs:
                    next_event_time = min(next_event_time, self.next_arrival_time)

            if next_event_time == float('inf'):
                # 没有未来事件了
                break

            # 推进时间
            self.current_time = next_event_time
            self._attribute_cache.clear()

            # 累计 [t_prev, t_new] 区间内各机器的空闲时长（论文式(20) 的 ITM_xk）。
            # 此刻事件尚未处理，m.current_job 反映的正是该区间内的机器状态。
            #
            # ⚠️ 故障/维修停机**不算空闲**：维修中的机器 current_job 同样是 None，
            #    若照此计入，式(20) 的"机器空着等活"就被污染成"停机惩罚"，而停机
            #    时长完全由 MTBF/MTTR 决定、与智能体的动作无关 —— 在 Fig.7(a) 这种
            #    故障密集的场景里，这一项会占掉奖励相当一部分量级且方向与目标不一致
            #    （见 config.py 里 ALPHA_IDLE 的实测记录）。这里把 [t_prev, t_new]
            #    与 [broken_since, broken_until] 的重叠部分扣掉。
            #    未开故障时 broken_until 恒为 0，本式退化成原实现（逐位相同）。
            dt = self.current_time - t_prev
            if dt > 0:
                for m in self.machines:
                    if m.current_job is not None:
                        continue
                    down = 0.0
                    if m.broken_until > t_prev:          # 该区间内处于故障/维修
                        down = min(m.broken_until, self.current_time) - t_prev
                    idle_dt = dt - max(0.0, down)
                    if idle_dt > 0:
                        m.idle_time += idle_dt
                        self.cum_machine_idle_time += idle_dt

            # === 扰动事件：机器故障 / 修复（论文 IV-B 2)、式(4)）===
            # 每台机器按 exp(1/MTBF) 排定的 next_failure_time 触发故障，停机
            # exp(1/MTTR) 后修复；Ag = MTTR/(MTBF+MTTR) 控制故障等级。
            if self._disruption_on('breakdown'):
                for m in self.machines:
                    if self.current_time >= m.next_failure_time:
                        self._break_machine(m, self.current_time)
                for m in self.machines:
                    if m.broken_until and self.current_time >= m.broken_until:
                        self._repair_machine(m, self.current_time)

            # 处理动态工件到达
            if hasattr(self.cfg, 'ENABLE_DYNAMIC_ARRIVAL') and self.cfg.ENABLE_DYNAMIC_ARRIVAL:
                if self.jobs_arrived < self.n_total_jobs:
                    if self.current_time >= self.next_arrival_time:
                        # 生成新工件
                        job = self.future_jobs.popleft()
                        self.next_job_id += 1
                        self.jobs.append(job)
                        self._release_next_task(job)
                        self.jobs_arrived += 1
                        # 设置下一个到达时间
                        self.next_arrival_time = self.future_jobs[0].arrival_time if self.future_jobs else float('inf')

            # 处理机器完成加工
            for m in self.machines:
                if m.current_job and m.busy_until <= self.current_time:
                    job = m.current_job

                    # === 扰动事件：返工（论文 IV-B 3)：质量不合格需返工）===
                    rework = False
                    if self._disruption_on('rework'):
                        if self.rng.random() < self.cfg.REWORK_RATE:
                            rework = True

                    m.finish_processing(self.current_time)
                    if rework:
                        job.current_op_idx -= 1
                        job.location = f"machine_{m.machine_id}"
                        self._reschedule_operation(job, job.current_op_idx, 'job_rework')
                        self._restart_idle_agvs()
                        self.jobs_reworked += 1
                    elif self.task_release_moment == 'process_finish':
                        # 默认协议：工序加工完成、工件已进输出缓冲区，此时才释放
                        # 下一段运输任务 —— 池中的任务都是"工件已就绪等车"。
                        self._maybe_release_task(job)
                    if not rework:
                        # B 节的任务完成包括该工序的加工；仅运输送达不算完成。
                        job.assigned_count = max(job.assigned_count - 1, 0)
                        if self.task_release_moment == 'assign':
                            self._maybe_release_task(job)

            self._begin_ready_deliveries()
            # Actual pickup -> waiting -> delivery events. Readiness forecasts
            # are for observations only and never control physical completion.
            for agv in self.agvs:
                if agv.current_task:
                    cur = agv.current_task
                    cur_job = cur['job']
                    if agv.phase == 'pickup' and agv.busy_until <= self.current_time:
                        agv.location = cur['from']
                        agv.phase = 'waiting'
                        agv.busy_until = float('inf')
                    if agv.phase == 'waiting' and self._task_ready(cur_job, cur):
                        self.agv_wait_total += max(0.0, self.current_time-cur['pickup_end'])
                        agv.phase = 'delivery'
                        cur['delivery_start'] = self.current_time
                        agv.busy_until = self.current_time + cur['delivery_duration']
                    if agv.phase != 'delivery' or agv.busy_until > self.current_time:
                        continue
                    task = agv.finish_task(self.current_time)
                    if task:
                        job = task["job"]
                        if task["type"] == "to_machine":
                            # 工件到达机器输入缓冲区
                            machine = self.machines[task["to"]]
                            machine.add_to_input_buffer(job)
                            job.location = f"machine_{task['to']}"
                            # 送达时再从取料机器的输出缓冲区移除（见指派处的说明）
                            src_m = self._machine_by_loc(task.get("from"))
                            if src_m is not None:
                                src_m.remove_from_output_buffer(job)
                        elif task["type"] == "to_finished":
                            job.location = "finished"
                        # 该工件少了一个"已指派未完成"的运输任务
                        if task['type'] == 'to_finished':
                            job.assigned_count = max(job.assigned_count - 1, 0)
                        job.deliveries_completed += 1
                        if (task['type'] == 'to_machine' and self.machines[task['to']].is_broken(self.current_time)):
                            self._reschedule_operation(job, task['op_idx'], 'arrived_at_failed_machine')
                        if self.task_release_moment == 'transport_done':
                            # 提前释放协议：送达即释放下一段（更早，留给 SEAT 处理）
                            self._maybe_release_task(job)

                    # AGV执行下一个任务（同上：AGV_DROP_UNREADY 下立即出发）
                    if agv.task_list:
                        nxt = agv.task_list[0]
                        _hint = self.current_time \
                            if getattr(self.cfg, 'AGV_DROP_UNREADY', True) \
                            else self._job_ready_time(nxt["job"], nxt)
                        agv.start_next_task(self.current_time, _hint)

            # 预约而不占用：空闲 AGV 的队首任务一旦"就绪"，立刻开工。
            # 没有这一段，被预约的未来任务永远等不到执行（AGV 空闲但队列不动）。
            for agv in self.agvs:
                if agv.is_idle and agv.task_list:
                    head = agv.task_list[0]
                    if self._task_ready(head["job"], head):
                        agv.start_next_task(self.current_time, self.current_time)

            self._restart_idle_agvs()
            # 处理机器开始加工（如果空闲且输入缓冲区有工件；故障机器不能开工）
            for m in self.machines:
                if m.is_idle and m.input_buffer and not m.is_broken(self.current_time):
                    job = m.pick_next_job()
                    if job:
                        m.start_processing(job, self.current_time)

            # 检查是否到了决策点
            if self._is_decision_point():
                break

    def _compute_reward(self):
        """计算奖励：负的总拖期（简化版）"""
        total_ewt = 0
        for job in self.jobs:
            if job.completed:
                ewt = max(0, job.completion_time - job.due_date) * job.weight
            else:
                remaining = job.remaining_processing_time
                ewt = max(0, self.current_time + remaining - job.due_date) * job.weight
            total_ewt += ewt
        return -total_ewt  # 拖期越少奖励越高

    def _get_state(self):
        """获取当前状态（简化版，后面完善六种特征）"""
        state = {
            "time": self.current_time,
            "num_tasks": len(self.task_pool),
            "machines": [(m.is_idle, len(m.input_buffer), len(m.output_buffer)) for m in self.machines],
            "agvs": [(a.is_idle, len(a.task_list)) for a in self.agvs],
            "jobs": len(self.jobs),
            "completed": sum(1 for j in self.jobs if j.completed),
        }
        return state

    def finalize(self):
        """把 TTC 刷新为当前时刻的真实值（提前结束的 episode 必须调用）

        total_tardiness_cost 原先只在 step() 判定 done 时赋值，于是任何提前退出
        （决策上限 / stall 保护）的 episode 都会留下 0 —— 看起来像"零拖期的完美解"，
        在 SP=(TTC_Y−TTC_X)/TTC_X 里还会直接变成 inf。所有评估入口都必须用这个值。
        """
        self.total_tardiness_cost = (sum(j.weighted_tardiness() for j in self.jobs)
                                     if self.done else float('inf'))
        return self.total_tardiness_cost

    def completion_stats(self):
        """(是否全部完成, 已完成工件数, 总工件数) —— 用于标记提前结束的 episode"""
        return (self.done, sum(1 for j in self.jobs if j.completed), len(self.jobs))

    def run_episode(self, decide_fn, max_decisions=20000, max_stall=200):
        """用给定的决策函数跑完一个 episode，返回总拖期成本 TTC

        decide_fn(env) -> (task_idx, machine_id, agv_id)，返回 None 表示提前结束。
        这是所有 PDR / 智能体评估的统一入口，保证"每一步都由决策函数决定"。
        """
        self.reset()
        decisions = 0
        stall = 0
        while not self.done and decisions < max_decisions:
            t_before = self.current_time
            self.step()                       # 只推进时间，不做分配
            if self.done:
                break
            if not self._is_decision_point() or not self.task_pool:
                if t_before == self.current_time:   # 时间推不动了，防死循环
                    stall += 1
                    if stall > max_stall:
                        break
                continue
            action = decide_fn(self)
            if action is None:
                break
            self.step(action)
            decisions += 1
            stall = 0
        return self.finalize()

    def render(self):
        """打印当前车间状态"""
        print(f"\n===== 时间: {self.current_time} =====")
        print(f"任务池: {len(self.task_pool)} 个任务")
        for m in self.machines:
            print(f"  {m}")
        for a in self.agvs:
            print(f"  {a}")
        print(f"工件: {sum(1 for j in self.jobs if j.completed)}/{len(self.jobs)} 完成")


if __name__ == "__main__":
    # 测试：用内置的 FCFS 决策函数跑一个 episode
    env = ShopEnv(seed=42)
    env.reset()
    env.render()

    ttc = env.run_episode(lambda e: e._default_pdr_action())

    print("\n===== 仿真结束 =====")
    print(f"总拖期成本: {ttc:.2f}")
    print(f"完工时间轴: {env.current_time:.0f} min")
    print(f"完成工件: {sum(1 for j in env.jobs if j.completed)}/{len(env.jobs)}")
    print(f"累积机器空闲时长: {env.cum_machine_idle_time:.0f} min")
    for job in env.jobs[:10]:
        t = job.tardiness()
        print(f"  JOB{job.job_id}: 完工={job.completion_time}, 交货期={job.due_date:.0f}, 拖期={t:.0f}, 权重={job.weight}")
