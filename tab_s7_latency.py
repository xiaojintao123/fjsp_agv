# -*- coding: utf-8 -*-
"""Table S-VII：实时性测试（论文补充材料 Section G / Table S-VII）

论文口径：
  "When the workshop situation meets the condition of a decision point, each agent
   needs to perform neural network based calculation and action decoding, which
   incurs a certain amount of time consumption. The sum of time consumption of
   three agents is defined as the algorithm response time at this decision point.
   ... we calculate the average algorithm response time for these decision points.
   ... The mean of algorithm response time on 30 instances is 0.001795s."

本脚本用 monkeypatch 打点，不改动 env / 训练代码：
    t_act   = PPOAgent.act 的墙钟时间（actor 前向 + 候选打分/argmax）
    t_logit = 其中 candidate_logits（≈ 动作解码）的部分
    t_nn    = t_act - t_logit（≈ 神经网络前向）
    t_state = 全局状态 + 三个智能体的状态/候选特征构造（"观察"部分）
论文的"算法响应时间"取 **三个智能体 t_act 之和**；t_state 单独统计，
因为论文没把它算进响应时间，但工程上它才是本实现的大头。

30 个实例 = 3 个规模 × 10 个实例（DDTH / U 交替，覆盖 Table IV 的 12 格）。
用法: python tab_s7_latency.py [模型目录] [每规模实例数=10]
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# ⚠️ 必须先 import _eval_kit：它在 import config 之前固定 MAPPO_STRICT=1，
# 否则 train_mappo 先被导入，release 口径退回 0，环境会在"每工件一次决策"后死锁
# （decisions == 工件数、TTC=0、0 工件完工），耗时统计全部失真。
from _eval_kit import load_agents, set_case               # noqa: E402
import train_mappo as tm                                  # noqa: E402
import torch                                              # noqa: E402

# torch 默认按物理核数开 intra-op 线程池。这里的每次前向都是 batch=1 的
# [1,153]×[153,128] 小矩阵，线程池是否划算要实测：24 线程 7.96ms / 单线程 8.44ms
# （30 实例均值，差 6%，噪声量级）——即瓶颈不是线程调度，而是每次决策的固定开销。
# 默认 0 = 不动 torch 的默认设置（跑出来就是仓库开箱的数值）；
# 设 MAPPO_TORCH_THREADS=1 可强制单线程做对照。
THREADS = int(os.environ.get('MAPPO_TORCH_THREADS', '0'))
if THREADS > 0:
    torch.set_num_threads(THREADS)

MODEL = sys.argv[1] if len(sys.argv) > 1 else 'models_P4main_s50/best'
N_PER = int(sys.argv[2]) if len(sys.argv) > 2 else 10
OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        'tab_s7_latency.json')
SCALES = [100, 150, 200]
CASES = [(1.5, 0.9), (1.5, 0.95), (2.0, 0.9), (2.0, 0.95)]

ACC = {'act': {'task': [], 'machine': [], 'agv': []}, 'logit': [], 'state': []}


def instrument():
    """给 train_mappo 里的 act / candidate_logits / 状态构造函数装计时器"""
    act0 = tm.PPOAgent.act

    def act_timed(self, *a, **kw):
        t0 = time.perf_counter()
        out = act0(self, *a, **kw)
        ACC['act'][self.name].append(time.perf_counter() - t0)
        return out

    tm.PPOAgent.act = act_timed

    logit0 = tm.candidate_logits

    def logit_timed(*a, **kw):
        t0 = time.perf_counter()
        out = logit0(*a, **kw)
        ACC['logit'].append(time.perf_counter() - t0)
        return out

    tm.candidate_logits = logit_timed

    for fn in ('get_global_state', 'build_task_state', 'build_machine_state',
               'build_agv_state', 'task_candidate_features',
               'machine_candidate_features', 'agv_candidate_features'):
        orig = getattr(tm, fn)

        def wrap(*a, _f=orig, **kw):
            t0 = time.perf_counter()
            out = _f(*a, **kw)
            ACC['state'].append(time.perf_counter() - t0)
            return out

        setattr(tm, fn, wrap)


def reset():
    ACC['logit'] = []
    ACC['state'] = []
    for k in ACC['act']:
        ACC['act'][k] = []


def main():
    instrument()
    ags, _ = load_agents(MODEL, verbose=True)

    # 预热：第一次决策含着首次前向的初始化开销，单独跑一集丢掉
    set_case(100, 1.5, 0.9)
    tm.collect_episode(ags['task'], ags['machine'], ags['agv'],
                       seed=999, training=False, collect=False)
    print('预热完成\n')

    rows = []
    for J in SCALES:
        for i in range(N_PER):
            ddth, u = CASES[i % len(CASES)]
            set_case(J, ddth, u)
            seed = 20001 + i
            reset()
            t0 = time.perf_counter()
            ttc, dec, _, _, _, info = tm.collect_episode(
                ags['task'], ags['machine'], ags['agv'],
                seed=seed, training=False, collect=False)
            wall = time.perf_counter() - t0

            t_act = {k: float(np.sum(v)) for k, v in ACC['act'].items()}
            n_act = {k: len(v) for k, v in ACC['act'].items()}
            # 死锁保护：正常实例的决策点数是工件数的 7~9 倍，且必须全部完工
            if not info['done'] or info['completed_jobs'] < info['n_jobs']:
                raise RuntimeError(
                    f'实例未跑完（J={J} seed={seed} decisions={dec} '
                    f'completed={info["completed_jobs"]}/{info["n_jobs"]}）'
                    '—— 检查 MAPPO_STRICT / release 口径，此时耗时统计无效')
            t_act_sum = sum(t_act.values())
            t_logit = float(np.sum(ACC['logit']))
            t_state = float(np.sum(ACC['state']))
            row = {
                'jnew': J, 'ddth': ddth, 'u': u, 'seed': seed,
                'ttc': float(ttc), 'decisions': int(dec), 'wall_s': wall,
                'resp_ms': t_act_sum / dec * 1000.0,        # 论文口径
                'nn_ms': (t_act_sum - t_logit) / dec * 1000.0,
                'decode_ms': t_logit / dec * 1000.0,
                'state_ms': t_state / dec * 1000.0,
                'total_ms': (t_act_sum + t_state) / dec * 1000.0,
                'act_ms': {k: v / dec * 1000.0 for k, v in t_act.items()},
                'n_act_task': n_act['task'], 'n_act_machine': n_act['machine'],
                'n_act_agv': n_act['agv'],
                'ttc_check': info['done'],
            }
            rows.append(row)
            print(f'  J={J:3d} inst={i+1:2d} DDTH={ddth} U={u}  '
                  f'决策={dec:4d}  响应={row["resp_ms"]:.2f}ms  '
                  f'(NN {row["nn_ms"]:.2f} + 解码 {row["decode_ms"]:.2f})  '
                  f'观察={row["state_ms"]:.2f}ms  合计={row["total_ms"]:.2f}ms')

    resp = np.array([r['resp_ms'] for r in rows])
    total = np.array([r['total_ms'] for r in rows])
    nn = np.array([r['nn_ms'] for r in rows])
    dec_ = np.array([r['decode_ms'] for r in rows])
    print(f'\n=== Table S-VII（{len(rows)} 个实例）===')
    print(f'  论文口径响应时间（三智能体 NN+解码）: 均值 {resp.mean():.4f} ms  '
          f'区间 {resp.min():.3f}~{resp.max():.3f}  sd {resp.std(ddof=1):.4f}')
    print(f'    其中 NN 前向 {nn.mean():.4f} ms / 动作解码 {dec_.mean():.4f} ms')
    print(f'  含观察构造的端到端决策耗时        : 均值 {total.mean():.4f} ms')
    print(f'  论文报告值 0.001795 s = 1.795 ms，本实现为其 '
          f'{resp.mean()/1.795:.1f} 倍')

    for J in SCALES:
        sub = [r for r in rows if r['jnew'] == J]
        print(f'  Jnew={J}: 响应均值 {np.mean([r["resp_ms"] for r in sub]):.3f} ms  '
              f'合计 {np.mean([r["total_ms"] for r in sub]):.2f} ms  '
              f'平均决策点 {np.mean([r["decisions"] for r in sub]):.0f}')

    out = {'model': MODEL, 'paper_s': 0.001795,
           'threads': int(torch.get_num_threads()), 'rows': rows,
           'summary': {'resp_ms_mean': float(resp.mean()),
                       'resp_ms_min': float(resp.min()),
                       'resp_ms_max': float(resp.max()),
                       'resp_ms_sd': float(resp.std(ddof=1)),
                       'nn_ms_mean': float(nn.mean()),
                       'decode_ms_mean': float(dec_.mean()),
                       'total_ms_mean': float(total.mean()),
                       'act_ms_mean': {
                           k: float(np.mean([r['act_ms'][k] for r in rows]))
                           for k in ('task', 'machine', 'agv')}}}
    with open(OUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(f'\n已写入 {OUT_JSON}')


if __name__ == '__main__':
    main()
