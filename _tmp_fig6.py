# -*- coding: utf-8 -*-
"""Fig.6：奖励函数消融（论文 Section V-C 2)）。

论文口径：
  X = 完整奖励（EWT 差 + 机器空闲项，ALPHA_IDLE=2）
  Y = 只用 EWT 差（ALPHA_IDLE=0）
  SP^X_Y = (TTC_Y - TTC_X) / TTC_X * 100%，在 30 个随机实例上逐实例计算。
论文结果：83.3% 的实例上 X 更优，30 个 SP 的平均 5.66%。
"""
import os
import sys

sys.path.insert(0, '.')
import numpy as np
import torch

import config
from agent.state_action import get_state_dims, load_state_norm, set_norm_training
from train_mappo import PPOAgent, evaluate_policy

SEEDS = list(range(20001, 20031))          # 30 个实例（与训练/选点实例都不重叠）


def eval_dir(d):
    """在 SEEDS 上确定性评估一个检查点目录，返回逐实例 TTC"""
    config.apply_saved_caliber(d, verbose=False)
    dims_now = get_state_dims()
    ck = torch.load(os.path.join(d, 'state_norm.pth'),
                    map_location='cpu', weights_only=False)
    assert ck['dims'] == dims_now, f'{d}: 维度不匹配'
    load_state_norm(ck['norm'])
    set_norm_training(False)
    ags = {}
    for name, ad in [('task', 7), ('machine', 4), ('agv', 4)]:
        a = PPOAgent(dims_now[name], ad, 'cpu', name)
        a.actor.load_state_dict(
            torch.load(os.path.join(d, f'{name}_actor.pth'),
                       map_location='cpu', weights_only=True))
        ags[name] = a
    return np.asarray(evaluate_policy(ags['task'], ags['machine'], ags['agv'], SEEDS),
                      dtype=float)


PAIRS = [
    ('models_legacy600_wavg_swk20/best', 'models_legacy600_wavg_swkA0a/best', 'seed30'),
    ('models_legacy600_wavg_swk21/best', 'models_legacy600_wavg_swkA0b/best', 'seed31'),
    ('models_legacy600_wavg_swk22/best', 'models_legacy600_wavg_swkA0c/best', 'seed32'),
]

print(f'实例数={len(SEEDS)}   {SEEDS[0]}~{SEEDS[-1]}\n')
all_sp = []
for xdir, ydir, tag in PAIRS:
    if not (os.path.isdir(xdir) and os.path.isdir(ydir)):
        print(f'{tag}: 目录缺失，跳过 ({xdir} / {ydir})')
        continue
    x = eval_dir(xdir)
    y = eval_dir(ydir)
    sp = (y - x) / x * 100.0
    all_sp.append(sp)
    win = float((y > x).mean() * 100.0)
    print(f'{tag}  X(alpha=2)={x.mean():8.0f}  Y(alpha=0)={y.mean():8.0f}  '
          f'SP均值={sp.mean():+6.2f}%  中位={np.median(sp):+6.2f}  '
          f'X更优比例={win:5.1f}%')

if all_sp:
    a = np.concatenate(all_sp)
    print(f'\n合并 {a.size} 个 SP：均值={a.mean():+.2f}%  中位={np.median(a):+.2f}  '
          f'X更优比例={float((a > 0).mean() * 100):.1f}%')
    print('论文：胜率 83.3%，平均 SP +5.66%')
