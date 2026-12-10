# -*- coding: utf-8 -*-
"""机器类"""
from collections import deque


class Machine:
    def __init__(self, machine_id, machine_type, queue_mode='assignment_fcfs'):
        self.machine_id = machine_id
        self.machine_type = machine_type
        self.queue_mode = queue_mode
        self.input_buffer = deque()     # 输入缓冲区（等待加工的工件）
        self.output_buffer = deque()    # 输出缓冲区（加工完等AGV运走）
        self.queue_operations = {}      # 已指派工序；入队顺序是资源分配顺序
        self.queue_arrivals = {}
        self.arrival_counter = 0
        self.current_job = None         # 正在加工的工件
        self.busy_until = 0             # 忙到什么时间
        self.idle_time = 0               # 累计空闲时间
        self.total_busy_time = 0        # 累计加工时间

        # === 扰动事件：机器故障（论文 IV-B 2)、式(4)）===
        # 两次故障的间隔 ~ exp(1/MTBF)、修复时间 ~ exp(1/MTTR)，Ag = MTTR/(MTBF+MTTR)。
        # next_failure_time 在 env.reset() 里按 MTBF 采样；broken_until=0 表示正常。
        self.next_failure_time = float('inf')
        self.broken_until = 0.0
        self.broken_since = 0.0
        self.current_repair_time = 0.0
        self.n_breakdowns = 0
        self.total_repair_time = 0.0

    @property
    def is_idle(self):
        return self.current_job is None

    def is_broken(self, current_time):
        """当前时刻是否处于故障（停机）状态"""
        return self.broken_until > current_time

    def start_processing(self, job, current_time):
        """开始加工一个工件"""
        self.current_job = job
        # 同类型不同机器的加工时间不同，取本台机器对应的那一项
        op = job.current_operation()
        pts = op.get("processing_times")
        pt = pts[self.machine_id] if pts and self.machine_id in pts else op["processing_time"]
        self.busy_until = current_time + pt
        self.total_busy_time += pt
        job.location = f"machine_{self.machine_id}"
        job.last_machine_id = self.machine_id

    def finish_processing(self, current_time):
        """完成加工，工件移到输出缓冲区"""
        if self.current_job:
            job = self.current_job
            job.advance_operation(current_time)
            # 工件可能已被提前指派了下一段运输（location == "waiting_agv"）：
            # 那就直接交给 AGV，不进输出缓冲区 —— 否则它在派车时不在缓冲区里
            # （remove_from_output_buffer 空转），之后又永远留在缓冲区，把 SF2 顶大。
            if job.location != "waiting_agv":
                self.output_buffer.append(job)
            self.current_job = None

    def add_to_input_buffer(self, job):
        """工件到达输入缓冲区"""
        if job not in self.input_buffer:
            self.input_buffer.append(job)
        self.queue_operations.setdefault(job.job_id, job.current_op_idx)
        key = (job.job_id, self.queue_operations[job.job_id])
        if key not in self.queue_arrivals:
            self.queue_arrivals[key] = self.arrival_counter
            self.arrival_counter += 1

    def reserve_operation(self, job, op_idx):
        if job not in self.input_buffer:
            self.input_buffer.append(job)
        self.queue_operations[job.job_id] = int(op_idx)

    def pick_next_job(self):
        """从输入缓冲区选一个工件加工（FCFS）"""
        if self.queue_mode == 'arrival_fcfs':
            ready = []
            for job in self.input_buffer:
                idx = self.queue_operations.get(job.job_id, job.current_op_idx)
                key = (job.job_id, idx)
                if (key in self.queue_arrivals and job.current_op_idx == idx
                        and job.deliveries_completed > idx
                        and job.location == f'machine_{self.machine_id}'):
                    ready.append(job)
            if not ready:
                return None
            job = min(ready, key=lambda j: self.queue_arrivals[(j.job_id, self.queue_operations[j.job_id])])
            idx = self.queue_operations.pop(job.job_id)
            self.queue_arrivals.pop((job.job_id, idx), None)
            self.input_buffer.remove(job)
            return job
        if self.input_buffer:
            job = self.input_buffer[0]
            idx = self.queue_operations.get(job.job_id, job.current_op_idx)
            if (job.current_op_idx != idx or job.deliveries_completed <= idx
                    or job.location != f'machine_{self.machine_id}'):
                return None
            self.queue_operations.pop(job.job_id, None)
            self.queue_arrivals.pop((job.job_id, idx), None)
            return self.input_buffer.popleft()
        return None

    def remove_from_output_buffer(self, job):
        """AGV从输出缓冲区运走工件"""
        try:
            self.output_buffer.remove(job)
        except ValueError:
            pass

    def utilization(self, current_time):
        """利用率"""
        if current_time == 0:
            return 0
        future = max(0.0, self.busy_until-current_time) if self.current_job else 0.0
        return max(0.0, self.total_busy_time-future) / current_time

    def __repr__(self):
        status = "忙碌" if self.current_job else "空闲"
        return f"M{self.machine_id}(type{self.machine_type}, {status}, in={len(self.input_buffer)}, out={len(self.output_buffer)})"
