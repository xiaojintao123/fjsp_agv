# -*- coding: utf-8 -*-
"""判定：基线离散度 ours 6.64 vs paper 14.67 的根因。

已确认：我们的基线在**就绪集**上决策，就绪任务均值 1.24、97.5% 决策点单候选
        ⇒ 10 条规则无选择余地。

本探针检验 3 个可区分"就绪定义"是否不同的假设：
  H1 论文的"就绪"= 工件已加工完（不管车到没到）—— 我们的 _task_ready 就是这个
      （job.current_op_idx >= i），所以若成立，两者应一致
  H2 论文的机器/AGV 侧区分度贡献更多差异 —— 拆开看 10 条规则里，
      **任务规则相同**的那些对（如 R1 vs R2：同 BEWT+SCTM，只差 SCTA/SCPT），
      它们的 TTC 差值就是"AGV 规则维度"的贡献；同 AGV 规则的对则是"任务规则维度"。
  H3 论文基线面对的候选集更大 —— 若基线也用全池，10 条规则的区分度会变大，
      但全池下基线会因机器断料崩掉（已实测 TTC≈0）。这里测的是**不崩**的折中：
      放开"一工件多段在途"限制（TASK_ASSIGN_ONE_INFLIGHT=False）+ 全池。

关键量化：**配对差分法**。R1(BEWT+SCTA) vs R2(BEWT+SCPT) 只差 AGV 规则；
      R4(CR+SCTA) vs R5(CR+SCPT)、R6 vs R7、R9 vs R10 同理。
      4 组配对的差值跨度 = AGV 规则维度的贡献。
      而 R1(BEWT) vs R3(LWKR) vs R4(CR) vs R6(EDD) vs R8(WSPT) vs R9(S/RT)
      中，SCTA 系的 R1/R4/R6/R9 只差任务规则。
"""
import sys
sys.path.insert(0, '.')
import itertools
import numpy as np
import config
import train_mappo as tm
import composite_pdr as cp

GRID = list(itertools.product([100, 150, 200], [1.5, 2.0], [0.9, 0.95]))
N_PER = 2
SEED0 = 50001

# 论文 Table S-Ⅲ 第 1 组逐基线真值
paper_g1 = np.array([37.3, 58.9, 39.5, 33.5, 55.0, 32.5, 58.0, 39.0, 49.2, 78.8])
# SCTA 系：R1(BEWT) R4(CR) R6(EDD) R9(S/RT)；SCPT 系：R2 R3 R5 R7 R8 R10
SCTA = [0, 3, 5, 8]
SCPT = [1, 2, 4, 6, 7, 9]
# 同 AGV 规则、只差任务规则的对（SCTA 系内部）
SCTA_PAIRS = [('BEWT', 0, 'CR', 3), ('BEWT', 0, 'EDD', 5), ('CR', 3, 'EDD', 5),
              ('CR', 3, 'S/RT', 8), ('BEWT', 0, 'S/RT', 8)]
# 同任务规则、只差 AGV 规则的对
AGV_PAIRS = [('BEWT', 0, 1), ('CR', 3, 4), ('EDD', 5, 6), ('S/RT', 8, 9)]


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float); ra -= ra.mean()
    rb = np.argsort(np.argsort(b)).astype(float); rb -= rb.mean()
    d = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / d) if d > 0 else 0.0


def measure(label, ready_only, one_inflight):
    config.apply_paper_caliber(score_agg='minmax', sigmoid_scope='task_only',
                               ready_only=ready_only, require_ready=True,
                               release_moment='assign', seat_mode='eatp')
    config.TASK_CANDIDATES_READY_ONLY = ready_only
    config.TASK_ASSIGN_ONE_INFLIGHT = one_inflight
    cp.PDR_READY_ONLY = ready_only
    pdrs = cp.generate_composite_pdrs()[:10]
    T = np.zeros((len(GRID), 10))
    for gi, (J, D, U) in enumerate(GRID):
        config.apply_disturbance(jnew=J, ddth=D, utilization=U,
                                  breakdown=False, rework=False, transport=False)
        seeds = [SEED0 + i for i in range(N_PER)]
        for ri, p in enumerate(pdrs):
            v = np.asarray(tm._run_rule_policy(p, seeds), dtype=np.float64)
            T[gi, ri] = v.mean()
    m = T.mean(0)
    if not np.all(m > 0):     # 有规则崩了（TTC=0）→ 不可用
        print(f'{label:34s} 崩（部分规则 TTC=0），跳过')
        return
    print(f'\n=== {label} ===')
    print(f'  逐基线 12 格均值: ' + ' '.join(f'{v:.0f}' for v in m))
    print(f'  逐基线 std {m.std(ddof=1):.0f}   极差比 {m.max() / m.min():.2f}x')
    g1 = (T[0] - T[0].min()) / T[0].min() * 100
    print(f'  与论文第1组排序 Spearman {spearman(paper_g1, g1):+.3f}')
    scta, scpt = m[SCTA].mean(), m[SCPT].mean()
    print(f'  SCTA系 {scta:.0f}  SCPT系 {scpt:.0f}  差 {scta - scpt:+.0f}  '
          f'(论文 -16.8pp 同号)')
    # 维度贡献
    agv_d = np.mean([m[b] - m[a] for _, a, b in AGV_PAIRS])
    task_d = np.mean([abs(m[b] - m[a]) for _, a, _, b in SCTA_PAIRS])
    print(f'  AGV规则维度贡献(SCTA−SCPT 对，均值) {agv_d:+.0f}   '
          f'任务规则维度贡献(SCTA系内部两两差均值) {task_d:+.0f}')


measure('基线=就绪集（当前）', True, False)
measure('基线=全池 + 放开一工件多在途', False, False)
