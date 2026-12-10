# -*- coding: utf-8 -*-
"""判定：论文 SEAT 语义下的基线强度 —— SP 能否落在论文区间。

候选组合（论文语义）：
  释放协议 = 'assign'（补充材料 B 节的"指派即释放下一段"）
  候选集   = 全池（含提前释放但未就绪的任务）→ SEAT/EATP 才有区分度
  require_ready = True（决策点仍要求池里有可取料任务，AGV 不无谓干等）
基线 R1~R10 在同一环境下的 TTC 分布 —— 与论文 Table S-Ⅲ 的量级对比。
"""
import sys
sys.path.insert(0, '.')
import numpy as np
import config
import train_mappo as tm
import composite_pdr as cp

SEEDS = list(range(10001, 10009))   # 8 个报表实例

for release, ro, rr in [('assign', False, True), ('assign', True, True),
                        ('transport_done', False, True)]:
    config.apply_paper_caliber(score_agg='minmax', sigmoid_scope='task_only',
                               ready_only=ro, require_ready=rr,
                               release_moment=release, seat_mode='eatp')
    config.TASK_CANDIDATES_READY_ONLY = ro
    config.REQUIRE_READY_TASK = rr
    config.TASK_RELEASE_MOMENT = release
    pdrs = cp.generate_composite_pdrs()
    means = []
    for p in pdrs:
        v = np.asarray(tm._run_rule_policy(p, SEEDS), float)
        means.append(v.mean())
    means = np.array(means)
    print(f'\n=== release={release} ready_only={ro} require_ready={rr} ===')
    print('  R1~R10 TTC均值: ' + ' '.join(f'{m:.0f}' for m in means))
    print(f'  极差比 = {means.max() / means.min():.2f}x   '
          f'（论文 Table IV 基线极差约 2.18x）')
    print(f'  均值区间 {means.min():.0f} ~ {means.max():.0f}')
