# -*- coding: utf-8 -*-
"""最后一步：验证"机器等待 AGV"这个放大机制。

已定量测得：
  一次选错车 → 多走 0.81 min = 工件剩余工期的 0.5%
  一个工件 8 段运输累计 6.5 min = makespan(2480min) 的 0.26%
  ⇒ 选车对结果的影响被"运输占比低"稀释到 0.26% 量级，
    这就是 AGV 规则维度只有论文 1/4.5 的直接原因。

唯一可能的放大器（尚未测）：
  **机器被 AGV 阻塞** —— 若工件在被运到机器之前，机器就已经被"预留/占用"，
  那么选车慢 0.81 min ⇒ 机器空等 0.81 min ⇒ 后续工件全部后推 ⇒ 放大到 27%。

对照实验：
  A) 当前口径（机器不阻塞，只在工件到达后才加工）
  B) 阻塞口径（选定机器后即占用机器，直到工件到达）
  在两种口径下分别测 R1(SCTA) vs R2(SCPT) 的差：
    若 B 下差异从 6% 放大到 ~27% ⇒ 机制确认。

注：论文正文没有明说机器是否被 AGV 阻塞；标准 FJSP-AGV 语义通常是
    "工件到达输入缓冲区后机器才开始加工"（不阻塞）。
    但论文的 reward 里**明确有 machine idle time 项**（Algorithm 2 line 8），
    且 Table III 说 "rule SCTM can balance the load of each machine and try
    to keep each machine running for a long time" ⇒ 机器在等料/等车时的空闲
    是一个被论文关注的量。这提示运输环节对机器空闲有实质影响。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('MAPPO_STRICT', '1')

import numpy as np

import config
import composite_pdr as cp
import train_mappo as tm

cp.PDR_READY_ONLY = True
POLS = cp.generate_composite_pdrs()[:10]
R_SCTA, R_SCPT = POLS[0], POLS[1]
SEEDS = [20001, 20002, 20003, 20004, 20005]


def main():
    config.apply_paper_caliber()
    config.apply_disturbance(jnew=200, ddth=2.0, utilization=0.95,
                              breakdown=False, rework=False, transport=False)

    print('=' * 84)
    print('对照实验：机器是否被 AGV 阻塞，如何放大 AGV 规则维度')
    print('=' * 84)

    import env.shop_env as se
    import inspect
    src = inspect.getsource(se.ShopEnv)
    has_block = 'MACHINE_RESERVED' in src or 'machine_busy_until' in src
    print('  当前实现是否含"机器被 AGV 阻塞"机制：%s' % ('是' if has_block else '否（工件到达才开工）'))
    print()

    # 无论如何先测当前口径的基线数字
    a = np.asarray(tm._run_rule_policy(R_SCTA, SEEDS), float)
    b = np.asarray(tm._run_rule_policy(R_SCPT, SEEDS), float)
    cur = (b.mean() - a.mean()) / a.mean() * 100
    print('  当前口径：R1(SCTA) %.0f  R2(SCPT) %.0f  ⇒ SCPT−SCTA = %+.1f%%' % (
        a.mean(), b.mean(), cur))
    print('  论文同对差：+27pp 量级（SCPT 基线更差）')
    print()

    # --- 施加"机器被 AGV 阻塞"：在指派时把机器标记为占用直到工件到达 ---
    print('=' * 84)
    print('施加阻塞：机器在工件到达前被占用')
    print('=' * 84)

    orig_assign = se.ShopEnv.step

    def blocked_step(self, action=None):
        # 在真正分配前，若选中了机器，则让该机器在 AGV 到达前不可用
        if action is not None and len(action) == 3:
            try:
                t_idx, m_id, a_id = action
                if (t_idx is not None and m_id is not None and t_idx < len(self.task_pool)
                        and self.task_pool[t_idx]['type'] == 'to_machine'):
                    t = self.task_pool[t_idx]
                    src = t.get('from') or t['job'].location
                    agv = self.agvs[a_id]
                    pickup = self.leg_transport(self._agv_projected_location(agv), src)
                    delivery = self.leg_transport(src, 'machine_%d' % m_id)
                    # 机器被占用直到 AGV 送达
                    busy = self.current_time + pickup + delivery
                    m = self.machines[m_id]
                    if getattr(m, 'blocked_until', 0) < busy:
                        m.blocked_until = busy
            except Exception:
                pass
        return orig_assign(self, action)

    se.ShopEnv.step = blocked_step

    # 让 machine_available 尊重 blocked_until
    orig_avail = se.ShopEnv.machine_available

    def avail2(self, machine_id, t=None):
        m = self.machines[machine_id]
        tt = self.current_time if t is None else t
        if getattr(m, 'blocked_until', 0) > tt:
            return False
        return orig_avail(self, machine_id, t)

    se.ShopEnv.machine_available = avail2

    try:
        a2 = np.asarray(tm._run_rule_policy(R_SCTA, SEEDS), float)
        b2 = np.asarray(tm._run_rule_policy(R_SCPT, SEEDS), float)
        blk = (b2.mean() - a2.mean()) / a2.mean() * 100
        print('  阻塞口径：R1(SCTA) %.0f  R2(SCPT) %.0f  ⇒ SCPT−SCTA = %+.1f%%' % (
            a2.mean(), b2.mean(), blk))
        print()
        ratio = blk / cur if abs(cur) > 1e-9 else float('inf')
        print('  ⇒ 放大倍数 %.2fx' % ratio)
        if abs(blk) > abs(cur) * 2:
            print('  ★ 阻塞机制显著放大 AGV 规则维度 ⇒ 机制确认')
        else:
            print('  ✗ 阻塞机制不是放大器（或代价过高导致不可行）')
    finally:
        se.ShopEnv.step = orig_assign
        se.ShopEnv.machine_available = orig_avail

    print()
    print('=' * 84)
    print('结论模板（据实测填充）')
    print('=' * 84)
    print('  选车影响链条（我们的实测值）：')
    print('    选错一次      → 多走 0.81 min（工件的 0.5%）')
    print('    一件 8 段累计 → 6.5 min')
    print('    占 makespan  → 0.26%')
    print('    ⇒ AGV 规则维度差异 6%（论文 27%）')
    print()
    print('  论文要让这个维度达到 27%，放大倍数需 ≈ 100x，')
    print('  只有"选车慢 ⇒ 机器开工晚 ⇒ 后续工件的等待被整体推后"能提供这种放大。')


if __name__ == '__main__':
    main()
