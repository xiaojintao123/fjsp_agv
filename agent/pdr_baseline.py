# -*- coding: utf-8 -*-
"""PDR基线方法：FCFS、SPT、EDD、LWKR等"""
import random
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.shop_env import ShopEnv


class PDRScheduler:
    """用优先分派规则做调度决策"""

    def __init__(self, rule_name="FCFS"):
        self.rule_name = rule_name

    def select_task(self, env):
        """从任务池选一个任务，返回task_idx"""
        if not env.task_pool:
            return 0

        tasks = env.task_pool

        if self.rule_name == "FCFS":
            # 先到先服务：选第一个
            return 0

        elif self.rule_name == "SPT":
            # Shortest Processing Time：选加工时间最短的
            best_idx = 0
            best_pt = float('inf')
            for i, t in enumerate(tasks):
                if t["type"] == "to_machine":
                    pt = t["job"].current_operation()["processing_time"]
                    if pt < best_pt:
                        best_pt = pt
                        best_idx = i
            return best_idx

        elif self.rule_name == "EDD":
            # Earliest Due Date：选交货期最早的
            best_idx = 0
            best_dd = float('inf')
            for i, t in enumerate(tasks):
                dd = t["job"].due_date
                if dd < best_dd:
                    best_dd = dd
                    best_idx = i
            return best_idx

        elif self.rule_name == "LWKR":
            # Least Work Remaining：选剩余加工时间最少的
            best_idx = 0
            best_wr = float('inf')
            for i, t in enumerate(tasks):
                wr = t["job"].remaining_processing_time
                if wr < best_wr:
                    best_wr = wr
                    best_idx = i
            return best_idx

        elif self.rule_name == "CR":
            # Critical Ratio：选临界比最小的 (剩余可用时间/剩余工作时间)
            best_idx = 0
            best_cr = float('inf')
            for i, t in enumerate(tasks):
                job = t["job"]
                remaining_time = job.due_date - env.current_time
                remaining_work = job.remaining_processing_time
                if remaining_work > 0:
                    cr = remaining_time / remaining_work
                    if cr < best_cr:
                        best_cr = cr
                        best_idx = i
            return best_idx

        return 0

    def select_machine(self, env, task):
        """选机器：同类型中忙得最晚的（SURM：利用率最小的优先）"""
        if task["type"] != "to_machine":
            return None

        mt = task["machine_type"]
        candidates = [m for m in env.machines if m.machine_type == mt]

        if self.rule_name == "FCFS" or self.rule_name == "SPT" or self.rule_name == "EDD":
            # 选第一台空闲的
            for m in candidates:
                if m.is_idle:
                    return m.machine_id
            # 没有空闲的，选忙到最晚的（SURM）
            best = min(candidates, key=lambda m: m.busy_until)
            return best.machine_id

        elif self.rule_name == "LWKR" or self.rule_name == "CR":
            # SCTM：选最早能开始加工的
            best = min(candidates, key=lambda m: m.busy_until)
            return best.machine_id

        return candidates[0].machine_id

    def select_agv(self, env, task, machine_id):
        """选AGV：选空闲的AGV（SCTA：最早能到的）"""
        available_agvs = [a for a in env.agvs if a.is_idle]
        if not available_agvs:
            return 0

        # 简化：选第一辆空闲的
        return available_agvs[0].agv_id

    def get_action(self, env):
        """获取一个完整的调度决策"""
        task_idx = self.select_task(env)
        task = env.task_pool[task_idx]
        machine_id = self.select_machine(env, task)
        agv_id = self.select_agv(env, task, machine_id)
        return (task_idx, machine_id, agv_id)


def run_episode(rule_name, seed=42, verbose=False):
    """跑一个episode，返回总拖期成本"""
    env = ShopEnv(seed=seed)
    env.reset()
    scheduler = PDRScheduler(rule_name)

    step = 0
    while not env.done and step < 2000:
        # 先推进时间
        state, reward, done, _ = env.step()
        if done:
            break

        # 到达决策点时做决策
        if env._is_decision_point() and env.task_pool:
            action = scheduler.get_action(env)
            if action:
                env.step(action)
        step += 1

    return env.total_tardiness_cost


def compare_pdr_rules(num_runs=10):
    """对比多种PDR规则"""
    rules = ["FCFS", "SPT", "EDD", "LWKR", "CR"]
    results = {r: [] for r in rules}

    for run in range(num_runs):
        seed = run * 100 + 42
        for rule in rules:
            ttc = run_episode(rule, seed=seed)
            results[rule].append(ttc)
            print(f"  [{rule}] Run {run+1}: TTC = {ttc:.1f}")

    print("\n===== PDR规则对比结果 =====")
    print(f"{'规则':<8} {'平均TTC':<12} {'最小':<10} {'最大':<10}")
    print("-" * 45)
    for rule in rules:
        ttcs = results[rule]
        avg = sum(ttcs) / len(ttcs)
        print(f"{rule:<8} {avg:<12.1f} {min(ttcs):<10.1f} {max(ttcs):<10.1f}")

    return results


if __name__ == "__main__":
    print("对比5种PDR规则，各跑10次...\n")
    compare_pdr_rules(num_runs=10)
