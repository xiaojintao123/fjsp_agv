# -*- coding: utf-8 -*-
"""评估脚本共用：模型加载 / 口径恢复 / 工况设置

三个"补图"脚本（Table S-VII、Fig.9、Fig.5）共用这里的加载逻辑，避免各自
复制一遍 apply_saved_caliber → 维度断言 → 权重加载的样板代码。
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ⚠️ 必须在 import config 之前定好 STRICT：这批检查点（models_P4main_s*/best）
# 是 MAPPO_STRICT=1 训出来的，而 STRICT 除了网络宽度还改了两个**环境**语义
# （TASK_RELEASE_MAX_INFLIGHT=1、USE_TRANSPORT_MATRIX=1）。caliber.json 不记这两项，
# 不补上的话 release 口径退回 0 → 任务不提前进池 → 环境在 120 次决策后死锁
# （实测 0 工件完工、TTC=0，看起来像"完美解"，其实是坏集）。
os.environ.setdefault('MAPPO_STRICT', '1')

import config
import train_mappo
from agent.state_action import (get_state_dims, load_state_norm,
                               set_norm_training, CAND_W_DIM)
from train_mappo import PPOAgent


def _infer_hidden(sd):
    """从 actor 的 state_dict 推断网络宽度（config.NET_HIDDEN 依 STRICT 变化，
    caliber.json 里没记，必须从权重本身读，否则 strict 检查点会维度报错）"""
    hs = []
    i = 0
    while f'net.{i}.weight' in sd:
        hs.append(int(sd[f'net.{i}.weight'].shape[0]))
        i += 2
    return hs[:-1]        # 最后一层是输出层


def load_agents(model_dir, verbose=False):
    """按 models_<tag>/ 的 caliber.json 恢复口径后载入三个 actor

    返回 {'task':PPOAgent,'machine':...,'agv':...}（确定性解码用 actor 均值）。
    """
    assert os.path.isdir(model_dir), f'模型目录不存在: {model_dir}'
    cal = config.apply_saved_caliber(model_dir, verbose=verbose)
    import json
    with open(os.path.join(model_dir, 'caliber.json'), encoding='utf8') as stream:
        record = json.load(stream)
    if record.get('METHOD_VERSION', 1) < 2:
        raise ValueError('Legacy checkpoint: evaluate with its archived source snapshot; corrected simulation requires a v2 model')
    dims_now = get_state_dims()
    ck = torch.load(os.path.join(model_dir, 'state_norm.pth'),
                    map_location='cpu', weights_only=False)
    assert ck['dims'] == dims_now, f'维度不一致 {ck["dims"]} vs {dims_now}'
    load_state_norm(ck['norm'])
    set_norm_training(False)
    ags = {}
    for name in ('task', 'machine', 'agv'):
        sd = torch.load(os.path.join(model_dir, f'{name}_actor.pth'),
                        map_location='cpu', weights_only=True)
        hidden = _infer_hidden(sd)
        if hidden != list(train_mappo.NET_HIDDEN):
            # 让 PPOAgent 按检查点真实的宽度建网络（strict 检查点是 128-64-64）
            train_mappo.NET_HIDDEN = hidden
            if verbose:
                print(f'  [net] {name}: NET_HIDDEN -> {hidden}')
        a = PPOAgent(dims_now[name], CAND_W_DIM[name], 'cpu', name)
        a.actor.load_state_dict(sd)
        a.actor.eval()
        ags[name] = a
    return ags, cal


def set_case(jnew, ddth=1.5, utilization=0.9, fuzzy_amp=None):
    """固定单一工况（Table IV 的 (Jnew, DDTH, U) 之一），关掉分项扰动

    与 _eval_table_iv.py 完全同口径：Table IV/V/Fig.5/Fig.9 都只考虑
    "新工件到达"这一扰动，机器故障/返工/旧运输扰动一律关闭。
    """
    config.apply_disturbance(jnew=jnew, ddth=ddth, utilization=utilization)
    config.DISRUPTION_MACHINE_BREAKDOWN = False
    config.DISRUPTION_REWORK = False
    config.DISRUPTION_VARIABLE_TRANSPORT = False
    if fuzzy_amp is not None:
        config.MAPPO_FUZZY_AMP = float(fuzzy_amp)


def mean_ci90(vals):
    """均值与 90% 置信区间半宽（t 分布小样本，n<30 用近似 t 值）"""
    v = np.asarray(vals, dtype=np.float64)
    n = v.size
    if n < 2:
        return float(v.mean()) if n else float('nan'), 0.0
    se = v.std(ddof=1) / np.sqrt(n)
    t = {2: 6.31, 3: 2.92, 4: 2.35, 5: 2.13, 6: 2.02, 7: 1.94, 8: 1.90,
         9: 1.86, 10: 1.83}.get(n, 1.645)
    return float(v.mean()), float(t * se)
