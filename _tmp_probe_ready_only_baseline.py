# -*- coding: utf-8 -*-
"""★★★ 第 6 处自创实现的验证：基线的 ready_only 过滤

论文 Algorithm 1 Step 1 原文：
  "Through action decoding and removing unavailable tasks
   (all machine candidates of the task are faulty), a task is selected
    from the task pool."
  ⇒ 论文剔除任务的条件**只有"该任务所有候选机器都故障"**，
    **没有"工件尚未就绪"这一条**。

我们的基线 composite_pdr.PDR_READY_ONLY = True 额外做了"工件未就绪"过滤
（注释说：不加会让 R8 比 R1 差 2.6 倍、与论文 Table S-Ⅲ 不符）。

★ 关键洞察：这个过滤把【AGV 规则维度的作用链】切断了：
   论文：任务池含未就绪任务 → 选它 → AGV 要【等工件就绪】（"a long-time wait of AGV"）
        → 等多久取决于【你选了哪台车、它手上还有多少活】= CTA 的队列项
        ⇒ 选车规则直接决定"任务何时能被搬走" ⇒ AGV 规则维度有巨大影响
   我们：未就绪任务被过滤掉 → 选中的任务必然立即可取料 → AGV 立即出发
        ⇒ 等车时间为 0 ⇒ 选哪台车只差"多走 0.8 min" ⇒ AGV 规则维度被压扁

这与此前所有实测完全吻合：
  · EATP 跨度 31.3~31.8（有未就绪任务才有等待）
  · SEAT 有效（论文 Table III 的 SEAT 正是为了避开未就绪任务）
  · AGV 队列深度均值仅 0.24（几乎不排队）
  · 选错车只损失 0.81 min = 工件的 0.5%
  · SCPT 相对 SCTA 只差 6%（论文 27%）

本实验：把基线的 ready_only 关掉（回到论文字面语义），测
  ① 10 条基线的 TTC 与离散度（对比论文 std 15.95 / 极差比 2.99x）
  ② SCTA→SCPT 的 4 对配对差（论文 +23~+33pp、4/4 同号）
  ③ AGV 队列深度是否形成
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('MAPPO_STRICT', '1')

import numpy as np

import config
import composite_pdr as cp
import train_mappo as tm
from env.shop_env import ShopEnv

SEEDS = [20001, 20002, 20003, 20004, 20005]
NAMES = ['R1 BEWT+SCTA', 'R2 BEWT+SCPT', 'R3 LWKR+SCPT', 'R4 CR+SCTA',
         'R5 CR+SCPT', 'R6 EDD+SCTA', 'R7 EDD+SCPT', 'R8 WSPT+SCPT',
         'R9 S/RT+SCTA', 'R10 S/RT+SCPT']
PAPER = np.array([33.6, 59.2, 44.5, 27.1, 50.6, 26.7, 52.0, 41.1, 46.8, 79.8])


def run_all():
    """跑 10 条基线，返回 TTC 均值数组"""
    out = []
    for p in cp.generate_composite_pdrs()[:10]:
        v = np.asarray(tm._run_rule_policy(p, SEEDS), float)
        out.append(v.mean())
    return np.array(out)


def queue_depth():
    env = ShopEnv(seed=SEEDS[0])
    env.reset()
    pol = cp.generate_composite_pdrs()[0]
    d = []
    for _ in range(3000):
        env.step()
        if env.done:
            break
        if not env._is_decision_point() or not env.task_pool:
            continue
        a = pol.get_action(env)
        if a is None:
            break
        env.step(a)
        for ag in env.agvs:
            d.append(len(ag.task_list))
    d = np.array(d)
    return d.mean(), np.mean(d >= 1) * 100, np.mean(d >= 2) * 100


def main():
    config.apply_paper_caliber()
    config.apply_disturbance(jnew=200, ddth=2.0, utilization=0.95,
                              breakdown=False, rework=False, transport=False)

    print('=' * 86)
    print('基线 ready_only 开关对照（论文字面语义 = 只剔故障任务）')
    print('=' * 86)
    print('  %-8s %-10s %-10s %-10s %-10s %-12s' % (
        'ready_only', '逐基线std', '极差比', 'AGV规则std', '方向一致', '队列深>=2%'))
    print('  %-8s %-10s %-10s %-10s %-10s %-12s' % (
        '(论文)', '15.95', '2.99x', '≈27pp', '4/4', '—'))
    print()

    results = {}
    for ro in (True, False):
        cp.PDR_READY_ONLY = ro
        # 重新生成策略（内部会读 PDR_READY_ONLY）
        try:
            tt = run_all()
            qm, qn1, qn2 = queue_depth()
            # AGV 规则维度：4 对配对的 TTC 相对差
            pairs = [(0, 1), (3, 4), (5, 6), (8, 9)]
            d = [(tt[j] - tt[i]) / tt[i] * 100 for i, j in pairs]
            same = sum(1 for x in d if x > 0)
            results[ro] = (tt, d, qn2)
            print('  %-8s %-10.1f %-10.2f %-10.1f %-10s %-12.1f' % (
                'True' if ro else 'False',
                tt.std(ddof=1), tt.max() / tt.min(), np.std(d, ddof=1),
                '%d/4' % same, qn2))
        except Exception as e:
            print('  %-8s 失败: %s' % (ro, str(e)[:60]))
    print()

    if False in results:
        tt, d, _ = results[False]
        print('=' * 86)
        print('基线全池（论文字面语义）下的逐基线 TTC')
        print('=' * 86)
        for i in range(10):
            print('  %-16s TTC %9.0f   (paper SP %5.1f)' % (NAMES[i], tt[i], PAPER[i]))
        print()
        print('  逐基线 std %.1f (paper 15.95)   极差比 %.2fx (paper 2.99x)' % (
            tt.std(ddof=1), tt.max() / tt.min()))
        print()
        print('  AGV 规则维度 4 对配对（ours 相对差 %）：')
        for (i, j), nm in zip([(0, 1), (3, 4), (5, 6), (8, 9)],
                               ['BEWT', 'CR', 'EDD', 'S/RT']):
            print('    %-6s %+7.1f%%   (paper %+6.1f pp)' % (
                nm, (tt[j] - tt[i]) / tt[i] * 100, PAPER[j] - PAPER[i]))
        print('  同号数 %d/4   std %.1f' % (
            sum(1 for x in d if x > 0), np.std(d, ddof=1)))


if __name__ == '__main__':
    main()
