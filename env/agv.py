# -*- coding: utf-8 -*-
"""AGV类"""
from collections import deque

# ============ AGV 模糊运输时间（论文方法，忠实复现拥塞效应）============
# 论文 Section III.4「Fuzzy Transportation Time」：实际运输时间 = 预定（矩阵）时间 × (1+δ)，
# δ 为随机波动（来源：路径拥塞、AGV 加减速）。拥塞只增不减 → 实际时间 ≥ 预定时间（δ∈[0,a]）。
# 关键分离：
#   - 调度侧（SCTA/SCPT 等 PDR、MAPPO 状态特征）使用【预定时间】做决策与 CTA 估计；
#   - 只有 AGV 实际执行（start_next_task 里算 busy_until）才叠加 δ。
# 于是"预定 CTA"与"实际 CTA"出现偏差，正是论文里拥塞使基线/SCPT 退化、而 MAPPO 因在
# 拥塞环境训练而鲁棒的机制。amp=0（默认）：完全关闭，行为与原环境 bit-exact。
import random as _rnd
_FUZZY_AMP = 0.0      # 波动幅度 a：实际 ∈ [预定, 预定×(1+a)]
_FUZZY_PROB = 1.0      # 该腿叠加波动的概率 p（否则 δ=0）
_FUZZY_RNG = _rnd.Random()
_FUZZY_SCOPE = 'task'


def set_fuzzy(amp=0.0, prob=1.0, seed=0, scope='task'):
    """设置模糊运输时间参数（论文 Fuzzy Transportation Time）。amp<=0 视为关闭。"""
    global _FUZZY_AMP, _FUZZY_PROB, _FUZZY_SCOPE
    if scope not in ('task','leg'):raise ValueError('Unknown fuzzy scope')
    _FUZZY_SCOPE = scope
    _FUZZY_AMP = 0.0 if (amp is None or float(amp) <= 0) else float(amp)
    _FUZZY_PROB = 0.0 if (prob is None) else float(prob)
    _FUZZY_RNG.seed(seed)


def _fuzzy_factor():
    """返回 (1+δ)：δ∈[0,a] 以概率 p，否则 δ=0。仅对实际执行（busy_until）生效。"""
    if _FUZZY_AMP <= 0 or _FUZZY_RNG.random() >= _FUZZY_PROB:
        return 1.0
    return 1.0 + _FUZZY_RNG.uniform(0.0, _FUZZY_AMP)


class AGV:
    def __init__(self, agv_id, reserve_without_wait=False):
        self.agv_id = agv_id
        self.reserve_without_wait = bool(reserve_without_wait)
        self.task_list = deque()       # 待执行的物流任务列表
        self.current_task = None       # 当前正在执行的任务
        self.busy_until = 0            # 忙到什么时间
        self.location = "agv_area"     # 当前位置
        self.total_transport_time = 0  # 累计运输时间

    @property
    def is_idle(self):
        return self.current_task is None

    def add_task(self, task):
        """分配一个物流任务给AGV
        task = {
            'job': job对象,
            'from': 起点位置,
            'to': 终点位置,
            'pickup_time': 取料时间,
            'delivery_time': 配送时间,
            'type': 'to_machine' / 'to_finished'
        }
        """
        self.task_list.append(task)

    def start_next_task(self, current_time, ready_time=None):
        """开始执行下一个任务

        ready_time = 工件在取料点就绪（可被取走）的时刻。论文里任务是**提前指派**的
        （上一个运输任务一被指派就释放下一个，见论文 IV-D 2a），所以 AGV 可能先到
        取料点等工件加工完。这一段等待同样占用 AGV，正是论文里 SEAT（EATP）要避免的
        "AGV 长时间等待"。
            AGV 到达取料点 = current_time + pickup_time
            实际取料      = max(到达, ready_time)
            完成          = 实际取料 + delivery_time
        """
        if self.task_list:
            task = self.task_list[0]
            # "预约而不占用"：工件还没就绪时不要开始执行，让 AGV 保持空闲
            # （任务留在队列里，就绪后由 env 重新触发）。否则 AGV 会在取料点
            # 干等到前道工序结束（实测每单 25~113 min），整条线被拖死。
            if (ready_time is not None and float(ready_time) > current_time + 1e-9
                    and self.reserve_without_wait):
                return False
            self.task_list.popleft()
            self.current_task = task
            self.phase = 'pickup'
            # 论文 Fuzzy Transportation Time：实际运输时间 = 预定时间 ×(1+δ)。
            # 调度（SCTA/SCPT/MAPPO 状态）用的是上面的「预定时间」(arrival/depart)；
            # 这里只对【实际执行】叠加波动：busy_until 用实际时间，使预定 CTA 与实际 CTA 出现偏差。
            # δ∈[0,a] ≥0 → 实际时间只增不减（拥塞只加延迟，不伪造提速）。amp=0 时退回原逻辑。
            f1 = _fuzzy_factor()
            f2 = f1 if _FUZZY_SCOPE == 'task' else _fuzzy_factor()
            # 实际执行：取料到达 = current_time + pickup×f1（若需等工件则取 max）；完成 = 取料到达 + delivery×f2。
            # 注意：delivery 段【始终】计入，不能因 ready_time 为 None 而漏掉（否则会伪造提速）。
            # 调度侧用的是「预定时间」(arrival/depart)，故预定 CTA 与实际 CTA 出现偏差（论文机制）。
            pickup_arrival = current_time + task["pickup_time"] * f1
            task['pickup_start'] = current_time
            task['pickup_duration'] = task['pickup_time'] * f1
            # Only the empty trip is scheduled now. The environment starts delivery
            # at the actual processing completion event, never at a forecast.
            self.busy_until = pickup_arrival
            task['pickup_end'] = pickup_arrival
            task['delivery_start'] = float('inf')
            task['delivery_duration'] = task['delivery_time'] * f2
            self.total_transport_time += task["pickup_time"] * f1 + task["delivery_time"] * f2
            return True
        return False

    def utilization(self, current_time):
        if current_time <= 0:
            return 0.0
        remaining = 0.0
        if self.current_task:
            tk = self.current_task
            remaining += max(0.0, tk['pickup_duration'] - max(0.0, current_time-tk['pickup_start']))
            if not tk.get('cancelled'):
                remaining += max(0.0, tk['delivery_duration'] - max(0.0, current_time-tk['delivery_start']))
        return max(0.0, self.total_transport_time-remaining) / current_time

    def finish_task(self, current_time):
        """完成当前运输任务，返回任务信息"""
        if self.current_task:
            task = self.current_task
            job = task["job"]
            # 工件到达终点
            if task["type"] == "to_machine":
                # 运到机器输入缓冲区
                machine_id = task["to"]
                job.location = f"machine_{machine_id}"
            elif task["type"] == "to_finished":
                # 运到成品区
                job.location = "finished"
                job.completion_time = current_time
                job.completed = True
            # AGV 位置的跟踪：论文里 PUTyg = t(L1,L2) 的 L1 就是"AGV 当前所在位置"，
            # 只有把位置更新掉，AGV 选择才真正影响运输时间（否则所有空闲 AGV 等价，
            # AGV 智能体就是个 no-op）。
            self.location = task.get("to_loc") or (
                f"machine_{task['to']}" if task["type"] == "to_machine" else "finished")
            self.current_task = None
            return task
        return None

    def __repr__(self):
        status = f"忙碌到{self.busy_until}" if self.current_task else "空闲"
        return f"AGV{self.agv_id}({status}, 待办={len(self.task_list)})"
