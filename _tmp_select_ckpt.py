# -*- coding: utf-8 -*-
"""临时：在**独立选点集**上给快照选点

为什么必须用独立的选点集：训练只把"最后一个 episode"写成正式检查点，而实测策略
会在中途最优、末期劣化（本轮 650 ep：ep450 在 set c 上 11874/14354/19267，最终
22854/29989/34417），所以必须挑。但挑点用的实例**不能**同时是报数用的实例
（config.EVAL_SEEDS）——否则等于在一部分评测集上选模型，报出去的 SP 会被选点高估。

因此这里默认用 SELECT_SEED_BASE（默认 11000）起的 4 个实例，与 EVAL_SEEDS
（10001..10008）和 Fig.7 的 20001+ 都不重叠，但口径 + 扰动设置与训练收尾评估一致。

用法: python _tmp_select_ckpt.py models_x/ep150 models_x/ep300 ... models_x
      SELECT_SEED_BASE=12000 python _tmp_select_ckpt.py ...   # 换一段选点实例
"""
import sys
import os

sys.path.insert(0, '.')
import numpy as np
import torch
import config

import train_mappo as tm
from agent.state_action import set_norm_training, load_state_norm
from config import EVAL_SEEDS

# 选点实例集 == 报表实例集是方法论错误（会高估 SP）。这里另起一段种子。
SELECT_SEED_BASE = int(os.environ.get('SELECT_SEED_BASE', '11000'))
SELECT_SEEDS = [SELECT_SEED_BASE + i for i in range(4)]
_overlap = set(SELECT_SEEDS) & set(EVAL_SEEDS)
if _overlap:
    raise SystemExit(f'选点实例 {sorted(_overlap)} 与报表 EVAL_SEEDS 重叠，'
                     f'请换一个 SELECT_SEED_BASE（当前 {SELECT_SEED_BASE}）')
print(f'选点实例集 SELECT_SEEDS={SELECT_SEEDS}（报表集 EVAL_SEEDS={EVAL_SEEDS}，已分离）')

dirs = sys.argv[1:]
dims = tm.get_state_dims()
config.apply_disturbance()                     # 与重训一致的四类扰动
set_norm_training(False)

rows = []
for d in dirs:
    cal = config.apply_saved_caliber(d)        # 恢复该检查点训练时的口径
    ck = torch.load(os.path.join(d, 'state_norm.pth'), map_location='cpu', weights_only=False)
    load_state_norm(ck['norm'])
    ags = {n: tm.PPOAgent(dims[n], ad, 'cpu', n)
           for n, ad in [('task', 7), ('machine', 4), ('agv', 4)]}
    for n, a in ags.items():
        a.actor.load_state_dict(torch.load(os.path.join(d, f'{n}_actor.pth'),
                                           map_location='cpu', weights_only=True))
    ttc = tm.evaluate_policy(ags['task'], ags['machine'], ags['agv'], SELECT_SEEDS)
    m = float(np.mean(ttc))
    rows.append((m, d, [int(x) for x in ttc]))
    print(f'  {d:48s} 口径={cal["SCORE_AGG"]}  选点评估均值={m:9.0f}  {[int(x) for x in ttc]}',
          flush=True)

print(f'\n=== 选点排序（独立选点集 {SELECT_SEEDS}，越小越好）===')
for m, d, ttc in sorted(rows):
    print(f'  {m:9.0f}  {d}')
