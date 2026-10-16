# -*- coding: utf-8 -*-
"""AGV类"""
from collections import deque


class AGV:
    def __init__(self, agv_id):
        self.agv_id = agv_id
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
            self.current_task = self.task_list.popleft()
            task = self.current_task
            arrival = current_time + task["pickup_time"]
            depart = arrival if ready_time is None else max(arrival, float(ready_time))
            self.busy_until = depart + task["delivery_time"]
            self.total_transport_time += task["pickup_time"] + task["delivery_time"]
            return True
        return False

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
