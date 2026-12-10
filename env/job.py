# -*- coding: utf-8 -*-
"""工件类"""
import random


class Job:
    def __init__(self, job_id, arrival_time, due_date, weight, operations):
        self.job_id = job_id
        self.arrival_time = arrival_time       # 到达时间
        self.due_date = due_date              # 交货期
        self.weight = weight                   # 工件权重
        # 工序列表 [{machine_type, processing_times:{机器id:加工时间}, processing_time:均值, machine_id}]
        self.operations = operations
        self.current_op_idx = 0               # 当前加工到第几道工序
        self.completed = False                 # 是否全部完成
        self.deliveries_completed = 0          # 包括送往首工序和成品区的物流任务
        self.completion_time = None           # 实际完工时间
        self.location = "raw_material"         # 当前位置: raw_material / machine_id / finished
        self.last_machine_id = None            # 最近一次加工本工件的机器（用于释放其输出缓冲区）

        # ---- 任务释放协议（论文 IV-D 2a "improved task release moment"）的记账 ----
        # 论文：初始释放第一道工序的运输任务；之后"当该工件只有一个已指派给AGV
        # 但尚未完成的运输任务时"，释放它的下一个运输任务（即每指派一个就提前释放
        # 下一个，让任务池里始终有"工件还没加工完"的任务，SEAT 才有意义）。
        self.tasks_released = 0     # 已经释放过几个运输任务（= 下一个要释放的任务下标）
        self.assigned_count = 0     # 已指派给AGV但未完成的运输任务数
        self.pending_released = False   # 当前是否已有一个"已释放但未指派"的任务在池子里
        self.transport_dst = None   # 最近一次被指派的运输任务的目的地机器id（下一个任务的取料点）

    @property
    def remaining_operations(self):
        """剩余工序数"""
        return len(self.operations) - self.current_op_idx

    @property
    def remaining_processing_time(self):
        """剩余加工时间总和

        已分配机器的工序用该机器的实际加工时间；未分配的用该工序的均值估计。
        """
        total = 0.0
        for i in range(self.current_op_idx, len(self.operations)):
            op = self.operations[i]
            mid = op.get("machine_id")
            pts = op.get("processing_times")
            if mid is not None and pts and mid in pts:
                total += pts[mid]
            else:
                total += op["processing_time"]
        return total

    def current_operation(self):
        """返回当前工序"""
        if self.current_op_idx < len(self.operations):
            return self.operations[self.current_op_idx]
        return None

    def advance_operation(self, current_time):
        """完成一道工序，前进一步"""
        self.current_op_idx += 1
        if self.current_op_idx >= len(self.operations):
            # 加工结束不等于订单完工；送到成品区后才计算 C_i。
            self.completion_time = None

    def tardiness(self):
        """拖期时间"""
        if self.completed:
            return max(0, self.completion_time - self.due_date)
        return 0

    def weighted_tardiness(self):
        """加权拖期"""
        return self.tardiness() * self.weight

    def __repr__(self):
        return f"Job(id={self.job_id}, op={self.current_op_idx}/{len(self.operations)}, loc={self.location})"


def _machine_ids_by_type(cfg):
    """返回 {机器类型: 该类型所有机器的全局id列表}"""
    out, mid = [], 0
    for cnt in cfg.MACHINES_PER_TYPE:
        out.append(list(range(mid, mid + cnt)))
        mid += cnt
    return out


def generate_job(job_id, arrival_time, cfg, rng=None):
    """随机生成一个工件

    注意：论文里"每道工序可以在指定类型的任意一台机器上加工，且加工时间不同"，
    所以这里为同类型内的每台机器分别抽取一个加工时间。若同类型机器加工时间相同，
    机器选择规则 SDPT 会彻底退化（所有候选打分相同），机器分配也就不是真正的决策了。
    """
    rng = random if rng is None else rng
    num_ops = rng.randint(cfg.MIN_OPERATIONS, cfg.MAX_OPERATIONS)
    mids_by_type = _machine_ids_by_type(cfg)
    operations = []
    prev_mt = None
    for _ in range(num_ops):
        # 论文 line 173-174: "Two successive operations correspond to different
        # machine types." —— 相邻两道工序的机器类型必须不同
        if prev_mt is None:
            mt = rng.randint(0, cfg.NUM_MACHINE_TYPES - 1)
        else:
            mt = rng.randint(0, cfg.NUM_MACHINE_TYPES - 2)
            if mt >= prev_mt:
                mt += 1
        prev_mt = mt
        pts = {mid: rng.randint(cfg.MIN_PROCESS_TIME, cfg.MAX_PROCESS_TIME)
               for mid in mids_by_type[mt]}
        operations.append({
            "machine_type": mt,
            "processing_times": pts,                          # {机器id: 加工时间}
            "processing_time": sum(pts.values()) / len(pts),  # 均值，用于估算/交货期
            "machine_id": None,                               # 还没分配具体机器
        })

    # 论文式(3)：Di = Ai + DDTi·Σ_j(Σ_k TPT_ijxk/Nx) + DDTi·(Ni+1)·TLT
    #   ⚠️ 加工项与运输项**都要乘 DDTi**（DDTi ~ randf[1, DDTH]）。
    #   历史实现漏乘了加工项，交期被系统性压紧 (DDTi−1)·ΣTPT，TTC 整体偏高。
    total_pt = sum(op["processing_time"] for op in operations)
    tlt_min = getattr(cfg, "TLT_SEC", 221.0) / 60.0
    ddt = rng.uniform(cfg.DDT_MIN, cfg.DDT_MAX)
    due_date = arrival_time + ddt * total_pt + ddt * (num_ops + 1) * tlt_min

    # 随机权重
    weight = rng.choices(cfg.WEIGHTS, weights=cfg.WEIGHT_PROBS)[0]

    return Job(job_id, arrival_time, due_date, weight, operations)
