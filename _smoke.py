# -*- coding: utf-8 -*-
"""临时：训练链路冒烟测试"""
import sys, time
sys.path.insert(0, '.')
import numpy as np
from agent.state_action import get_state_dims, set_norm_training, state_norm_state_dict
from train_mappo import PPOAgent, collect_episode, evaluate_policy, compute_ewt, compute_reward

device = 'cpu'
dims = get_state_dims()
print('dims =', dims)
ta = PPOAgent(dims['task'], 7, device, 'task')
ma = PPOAgent(dims['machine'], 4, device, 'machine')
aa = PPOAgent(dims['agv'], 4, device, 'agv')

t0 = time.time()
set_norm_training(True)
for ep in range(3):
    ttc, dec, tb, mb, ab, info = collect_episode(ta, ma, aa, seed=ep, training=True)
    print(f'ep{ep}: TTC={ttc:.0f} 决策={dec} makespan={info["makespan"]:.0f} '
          f'奖励均值={info["reward_mean"]:+.2f} 奖励范围=[{min(tb.rewards):.0f},{max(tb.rewards):.0f}] '
          f'buffer={len(tb)}')
print(f'3 episodes 用时 {time.time()-t0:.1f}s')

print('\n--- 更新测试 ---')
for name, ag, buf in [('task', ta, tb), ('machine', ma, mb), ('agv', aa, ab)]:
    out = ag.update(buf)
    print(f'  {name}: {out}')
print('norm stats (task) 前6维 mean =', np.round(state_norm_state_dict()['task']['mean'][:6], 3))

print('\n--- 确定性评估测试 ---')
t0 = time.time()
res = evaluate_policy(ta, ma, aa, [10001, 10002])
print(f'  eval TTC={res}  用时 {time.time()-t0:.1f}s')
