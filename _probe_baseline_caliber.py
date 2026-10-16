# -*- coding: utf-8 -*-
"""诊断：论文口径基线(R1~R10)在两种"任务候选集口径"下的表现

口径开关 = config.TASK_CANDIDATES_READY_ONLY
  False -> 旧行为：候选 = 任务池全量（含提前释放但未就绪的任务）
  True  -> 论文口径：候选 = 可立即取料的任务（与 env 门控 REQUIRE_READY_TASK 同一判据）

回答 4 个问题：
  Q1 决策点处任务池有多大？其中可立即取料的几个？
  Q2 旧口径下，R1 选中未就绪任务的比例是多少？（= 崩塌机制）
  Q3 两种口径下 R1~R13 的 TTC 各是多少？（论文口径下应当与论文同量级）
  Q4 修复后 torch 采样分布取 argmax 与 numpy decode_* 是否仍然严格一致？

运行: python _probe_baseline_caliber.py [n_seeds]   （默认 4，seed 从 10001 起）
"""
import sys
sys.path.insert(0, '.')
import numpy as np

import config
from env.shop_env import ShopEnv
from agent.state_action import (
    task_candidate_features, task_candidate_mask, task_ready_flags,
    decode_task_action, candidate_final_scores, CAND_PDR_K)
from composite_pdr import generate_composite_pdrs

N_SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 4
SEEDS = list(range(10001, 10001 + N_SEEDS))


def set_ready_only(flag):
    config.TASK_CANDIDATES_READY_ONLY = flag
    import agent.state_action as sa
    sa.TASK_CANDIDATES_READY_ONLY = flag          # 模块内若有缓存也一并同步
    return flag


def run(decide_fn, seeds):
    vals = []
    for s in seeds:
        env = ShopEnv(seed=s)
        vals.append(env.run_episode(decide_fn))
    return np.array(vals)


def spy_stats(pdr, seeds):
    """统计池大小/可执行数，以及选中任务是否就绪"""
    st = {'pool': [], 'ready': [], 'n': 0, 'bad': 0, 'ms': []}

    def spy(env):
        st['pool'].append(len(env.task_pool))
        st['ready'].append(float(task_ready_flags(env).sum()))
        res = pdr.get_action(env)
        st['n'] += 1
        if res is not None and not env._task_ready(env.task_pool[res[0]]['job'],
                                                  env.task_pool[res[0]]):
            st['bad'] += 1
        st['ms'].append(env.current_time)
        return res

    run(spy, seeds)
    return st


def show_struct(tag, st):
    pool = np.array(st['pool'])
    ready = np.array(st['ready'])
    print(f'--- 候选结构（{tag}，R1 轨迹）---')
    print(f'  决策点数        : {len(pool)}')
    print(f'  池大小 均值      : {pool.mean():7.2f}  (min {pool.min()}, max {pool.max()})')
    print(f'  可执行 均值      : {ready.mean():7.2f}  (min {ready.min()}, max {ready.max()})')
    print(f'  可执行=1 的比例  : {(ready == 1).mean() * 100:6.1f}%')
    print(f'  可执行>=2 的比例 : {(ready >= 2).mean() * 100:6.1f}%')
    print(f'  选中未就绪比例   : {st["bad"] / max(st["n"], 1) * 100:6.1f}%'
          f'  ({st["bad"]}/{st["n"]})')
    print(f'  结束时 makespan  : {pool.shape and max(st["ms"]):.0f} min\n')


if __name__ == '__main__':
    pdrs = generate_composite_pdrs()
    names = [f'R{i+1}' for i in range(len(pdrs))]
    print(f'seeds = {SEEDS}\n')

    # ---------- Q1 / Q2：两种口径下的候选结构与崩塌机制 ----------
    set_ready_only(True)
    st_new = spy_stats(pdrs[0], SEEDS)
    set_ready_only(False)
    st_old = spy_stats(pdrs[0], SEEDS)
    show_struct('论文口径：候选=可执行', st_new)
    show_struct('旧口径：候选=全池', st_old)

    # ---------- Q3：两种口径下的全部基线 ----------
    print(f'\n--- Q3 全部复合PDR：两种候选集口径（{len(SEEDS)} seeds）---')
    print(f'  {"规则":6s} {"旧口径(全池)":>14s} {"论文口径(可执行)":>16s} {"比值":>8s}')
    rows = []
    for nm, p in zip(names, pdrs):
        set_ready_only(False)
        v_old = float(run(p.get_action, SEEDS).mean())
        set_ready_only(True)
        v_new = float(run(p.get_action, SEEDS).mean())
        rows.append((nm, v_old, v_new))
        print(f'  {nm:6s} {v_old:14.0f} {v_new:16.0f} {v_old / v_new:7.2f}x')

    best = min(rows, key=lambda r: r[2])
    print(f'\n  论文口径下最强基线: {best[0]} = {best[2]:.0f}')

    # ---------- Q4：等价性（掩码下 torch argmax == numpy decode） ----------
    print('\n--- Q4 掩码下 torch 采样分布 argmax == decode_* ? ---')
    import torch
    from torch.distributions import Categorical
    import train_mappo as tm
    set_ready_only(True)
    bad = 0
    checked = 0
    for sd in [7, 11, 13]:
        env = ShopEnv(seed=sd)
        env.reset()
        n_dec = 0
        while not env.done and n_dec < 60:
            env.step()
            if env.done or not env._is_decision_point() or not env.task_pool:
                continue
            feats = task_candidate_features(env)
            mask = task_candidate_mask(env)
            raw = np.random.randn(7).astype(np.float32)
            f = torch.from_numpy(feats).unsqueeze(0)
            m = torch.from_numpy(mask).unsqueeze(0)
            logits = tm.candidate_logits('task', torch.from_numpy(raw).unsqueeze(0),
                                         f, m, 6.0)
            t_idx = int(torch.argmax(logits, -1).item())
            n_idx = decode_task_action(raw, env)
            checked += 1
            bad += int(t_idx != n_idx)
            res = pdrs[0]
            env.step((n_idx, None, 0))
            n_dec += 1
    print(f'  比对了 {checked} 个决策点，不一致 {bad} 个 -> '
          f'{"OK" if bad == 0 else "不一致！"}')
