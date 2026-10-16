# -*- coding: utf-8 -*-
"""临时诊断：critic 的回报预测质量 + 训练曲线分块趋势"""
import sys, os, csv
sys.path.insert(0, '.')
import numpy as np
import torch
from config import *
from agent.state_action import get_state_dims, load_state_norm, set_norm_training
from train_mappo import PPOAgent, collect_episode, GAMMA, GAE_LAMBDA

print('=== 1. 训练曲线分块趋势 (logs/train_curve.csv) ===')
rows = []
with open(os.path.join(LOG_DIR, 'train_curve.csv'), encoding='utf-8') as f:
    for r in csv.DictReader(f):
        rows.append((int(r['episode']), float(r['ttc']), float(r['moving_avg_20'])))
print(f'共 {len(rows)} 个 episode')
block = 150
for i in range(0, len(rows), block):
    seg = rows[i:i + block]
    t = np.array([x[1] for x in seg])
    print(f'  ep {seg[0][0]:5d}-{seg[-1][0]:5d}: 平均TTC={t.mean():8.0f}  中位数={np.median(t):8.0f}  '
          f'最好={t.min():7.0f}  最差={t.max():8.0f}')

ev_path = os.path.join(LOG_DIR, 'eval_curve.csv')
if os.path.exists(ev_path):
    print('\n=== 留出实例评估曲线 (logs/eval_curve.csv) ===')
    with open(ev_path, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            print(f"  ep {int(r['episode']):5d}: 评估平均TTC = {float(r['eval_mean_ttc']):.0f}")

print('\n=== 2. Critic 的回报预测质量（解释方差 EV）===')
ck = torch.load(os.path.join(MODEL_DIR, 'state_norm.pth'), map_location='cpu', weights_only=False)
dims = ck['dims']
load_state_norm(ck['norm'])
set_norm_training(False)

agents = {}
for name, dim, adim in [('task', dims['task'], 7), ('machine', dims['machine'], 4), ('agv', dims['agv'], 4)]:
    a = PPOAgent(dim, adim, 'cpu', name)
    a.actor.load_state_dict(torch.load(os.path.join(MODEL_DIR, f'{name}_actor.pth'),
                                       map_location='cpu', weights_only=True))
    a.critic.load_state_dict(torch.load(os.path.join(MODEL_DIR, f'{name}_critic.pth'),
                                        map_location='cpu', weights_only=True))
    agents[name] = a

torch.manual_seed(1)
rand_agents = {name: PPOAgent(dims[name], ad, 'cpu', name)
               for name, ad in [('task', 7), ('machine', 4), ('agv', 4)]}

seeds = EVAL_SEEDS[:4]
for tag, ags in [('已训练', agents), ('随机初始化', rand_agents)]:
    print(f'\n  [{tag}]')
    for name in ['task', 'machine', 'agv']:
        EVs, rew_stds, ret_stds, v_stds = [], [], [], []
        for sd in seeds:
            _, _, tb, mb, ab, _ = collect_episode(
                ags['task'], ags['machine'], ags['agv'], seed=sd,
                training=False, collect=True)
            buf = {'task': tb, 'machine': mb, 'agv': ab}[name]
            if len(buf) < 2:
                continue
            r = np.array(buf.rewards, dtype=np.float64)
            v = np.array(buf.values, dtype=np.float64)
            # 关键：GAE 必须在与 critic 相同的尺度上算。
            # 训练时奖励被除以滑动标准差，而 critic 学的是那个尺度的价值函数，
            # 所以这里也要用同样的尺度（用本 buffer 的 std 近似）。
            scale = r.std() + 1e-8
            rs = r / scale
            R = np.zeros_like(rs)
            gae = 0.0
            for i in reversed(range(len(rs))):
                nv = 0.0 if (i == len(rs) - 1 or buf.dones[i]) else v[i + 1]
                delta = rs[i] + GAMMA * nv - v[i]
                gae = delta + GAMMA * GAE_LAMBDA * gae
                R[i] = gae + v[i]
            resid = R - v
            ev = 1.0 - resid.var() / max(R.var(), 1e-9)
            EVs.append(ev)
            rew_stds.append(scale)
            ret_stds.append(R.std())
            v_stds.append(v.std())
        print(f'    {name:8s}: 解释方差EV={np.mean(EVs):+.3f}  奖励std={np.mean(rew_stds):7.2f}  '
              f'回报std(同尺度)={np.mean(ret_stds):7.3f}  价值输出std={np.mean(v_stds):7.3f}  '
              f'残差std={np.sqrt(max(np.mean(resid.var()),0)):.3f}')

print('\n解释: EV<=0 表示 critic 完全没学到，优势估计基本是噪声。')
print('      价值输出std 远小于 回报std 也说明 critic 退化成常数输出。')
