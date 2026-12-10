# -*- coding: utf-8 -*-
"""Fig.9：三个智能体在三个实例上的动作权重热图（论文 Section V-F / Fig.9）

论文口径：
  "We tested the trained DNN models on three instances (100 jobs, 150 jobs,
   200 jobs), and collected the PDR weight vectors output by agents. Its heatmap
   is shown in Fig. 9, where the output of task selection agent has been
   reprocessed by Sigmoid operation."

因此这里画的是**解码真正用的权重**（agent/state_action.decode_weights）：
    任务智能体：sigmoid(a_TS) ∈ (0,1)，5 条任务规则（论文式(16)）
    机器智能体：a_MS 原值（Algorithm 1 line 9，不过 sigmoid）
    AGV  智能体：a_AS 原值（Algorithm 1 line 16）
横轴 = 决策点序号（按进度等分 100 个箱，箱内取均值），纵轴 = PDR 规则。

输出: fig9_weights.json（含三张矩阵）+ 后续 plot_figs.py 出图
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _eval_kit import load_agents, set_case          # noqa: E402
from train_mappo import collect_episode              # noqa: E402
from agent.state_action import (CAND_PDR_K, decode_weights)  # noqa: E402

MODEL = sys.argv[1] if len(sys.argv) > 1 else 'models_P4main_s50/best'
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 10001
NBIN = int(sys.argv[3]) if len(sys.argv) > 3 else 100
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fig9_weights.json')

ROLES = {
    'task':    ['BEWT', 'LWKR', 'CR', 'EDD', 'S/RT'],
    'machine': ['SURM', 'SDPT', 'SCTM'],
    'agv':     ['SPUT', 'SCTA', 'SCPT'],
}


def bin_mean(mat, nbin):
    """(n_dec, k) -> (k, nbin)：按决策进度等分取箱内均值"""
    n = mat.shape[0]
    edges = np.linspace(0, n, nbin + 1).astype(int)
    out = np.zeros((mat.shape[1], nbin))
    for b in range(nbin):
        lo, hi = edges[b], max(edges[b + 1], edges[b] + 1)
        out[:, b] = mat[lo:hi].mean(axis=0)
    return out


def main():
    ags, _ = load_agents(MODEL, verbose=True)
    print(f'模型 {MODEL}  实例 seed={SEED}  (Table IV 网格 (Jnew,1.5,0.9))')
    data = {'model': MODEL, 'seed': SEED, 'nbin': NBIN,
            'rules': ROLES, 'cases': {}}

    for J in (100, 150, 200):
        set_case(J, 1.5, 0.9)
        ttc, dec, _, _, _, info = collect_episode(
            ags['task'], ags['machine'], ags['agv'],
            seed=SEED, training=False, collect=False)
        case = {'jnew': J, 'ttc': float(ttc), 'decisions': int(dec), 'agents': {}}
        for role in ('task', 'machine', 'agv'):
            raw = np.asarray(info['weights'][role], dtype=np.float64)
            # 解码真正用的权重（task 过 sigmoid，machine/agv 取原值）
            eff = np.stack([decode_weights(r, CAND_PDR_K[role], role=role)[0]
                            for r in raw])
            case['agents'][role] = {
                'raw_mean': raw.mean(axis=0).round(4).tolist(),
                'eff_mean': eff.mean(axis=0).round(4).tolist(),
                'eff_std': eff.std(axis=0).round(4).tolist(),
                'heat': bin_mean(eff, NBIN).round(4).tolist(),   # [k, nbin]
            }
            print(f'  J={J} {role:8s} 有效权重均值='
                  + ' '.join(f'{n}={v:+.3f}' for n, v in
                             zip(ROLES[role], eff.mean(axis=0))))
        data['cases'][str(J)] = case
        print(f'  J={J} TTC={ttc:.0f} 决策点={dec}')

    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
    print(f'\n已写入 {OUT}')


if __name__ == '__main__':
    main()
