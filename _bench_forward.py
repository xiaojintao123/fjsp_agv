# -*- coding: utf-8 -*-
"""微基准：把 Table S-VII 的 8.5ms 拆到算子级

目的：回答"为什么比论文的 1.795ms 慢 4~5 倍"。
act() 里做的事其实是四件：构造 state tensor、actor 前向、critic 前向、候选打分
（candidate_logits）。其中 **critic 只有训练时需要**，推理时本该跳过。
"""
import sys
import time

import numpy as np
import torch

sys.path.insert(0, '.')
from _eval_kit import load_agents, set_case          # noqa: E402
import train_mappo as tm                             # noqa: E402
from agent.state_action import get_state_dims        # noqa: E402

torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
ags, _ = load_agents('models_P4main_s50/best')
dims = get_state_dims()


def bench(fn, n=300):
    for _ in range(20):          # warmup
        fn()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t0) / n * 1000.0


print(f'torch threads = {torch.get_num_threads()}')
for role in ('task', 'machine', 'agv'):
    agent = ags[role]
    s = torch.randn(1, dims[role])
    cand = torch.randn(1, 35, 6 if role == 'task' else 5)
    mask = torch.ones(1, 35)

    t_actor = bench(lambda: agent.actor(s))
    t_critic = bench(lambda: agent.critic(agent._critic_in(s)))
    t_logit = bench(lambda: tm.candidate_logits(role, agent.actor(s)[0], cand,
                                                mask, agent.logit_scale))
    print(f'  {role:8s} actor {t_actor:.3f} ms   critic {t_critic:.3f} ms   '
          f'候选打分(含前向) {t_logit:.3f} ms')
