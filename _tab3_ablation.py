# -*- coding: utf-8 -*-
"""Table III：动作解码四策略消融（不需要重训）

论文 Section V-C 1)：10 个 MAPPO 模型 + 20 个随机实例；X = 完整方法，
Y = 去掉某一个策略；单元格 = SP^X_Y = (TTC_Y − TTC_X)/TTC_X × 100% 的 mean/std。

四个被消融的策略与论文 Algorithm 1 / 式(16)(18)(20) 的对应关系：
  Sigmoid : 式(16) 对任务智能体的 PDR 权重做 sigmoid（去掉 = 恒等映射）
  TS      : line 3 的 w_TS·PV_SEAT（去掉 = w_TS 置 0）
  MS      : line 9 的 w_MS·PV_SCTM（去掉 = w_MS 置 0）
  AS      : line 16 的 w_AS·PV_SCTA（去掉 = w_AS 置 0）

为什么不用重训：消融只改"权重 → 分数"的映射，不改 actor 输出维度，
同一份检查点同时给出 X 与 Y，所以论文这张表也没有"完整模型列"。

实例生成：论文说"randomly generated"，本脚本从 Table IV 的 12 格
(Jnew, DDTH, U) 网格里按固定 RNG 随机取 20 个，只开"新工件到达"这一扰动
（与 Table IV/Fig.5/Fig.9 同口径），种子 40001.. 与训练/留出都不重叠。

用法:
    python _tab3_ablation.py                       # 5 个检查点 × 20 实例 × 5 条件
    python _tab3_ablation.py --models models_P4main_s50 --instances 3   # 冒烟
"""
import os
import sys
import json
import argparse
import itertools

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('MAPPO_STRICT', '1')      # strict 检查点（见 _eval_kit.py）

import numpy as np
import torch

import config
import agent.state_action as sa
import train_mappo as tm
from _eval_kit import load_agents

torch.set_num_threads(1)

GRID = list(itertools.product([100, 150, 200], [1.5, 2.0], [0.9, 0.95]))
CONDS = [('X', ()), ('Sigmoid', ('sigmoid',)), ('TS', ('ts',)),
         ('MS', ('ms',)), ('AS', ('as',))]
COLS = [c[0] for c in CONDS[1:]]


def make_instances(n, seed=7):
    """从 12 格网格随机抽 n 个实例（固定 RNG，可复现）"""
    rng = np.random.RandomState(seed)
    out = []
    for i in range(n):
        J, D, U = GRID[int(rng.randint(len(GRID)))]
        out.append(dict(name=f'Ins{i + 1:02d}', jnew=int(J), ddth=float(D),
                        u=float(U), seed=40001 + i))
    return out


def set_case(ins):
    """只考虑新工件到达：机器故障/返工/旧运输扰动全关（同 Table IV 口径）"""
    config.apply_disturbance(jnew=ins['jnew'], ddth=ins['ddth'],
                             utilization=ins['u'],
                             breakdown=False, rework=False, transport=False)



def run_one(ags, seed):
    ttc, dec, _, _, _, info = tm.collect_episode(
        ags['task'], ags['machine'], ags['agv'],
        seed=seed, training=False, collect=False)
    return float(ttc), bool(info['done']), int(dec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='*',
                    default=[f'experiments/corrected_20261028/seed_{s}/best' for s in range(50,55)])
    ap.add_argument('--instances', type=int, default=20)
    ap.add_argument('--seed', type=int, default=7, help='抽实例用的 RNG 种子')
    ap.add_argument('--caliber', default='paper', choices=['ready', 'paper'],
                    help="ready=任务候选只保留“可立即取料”（去 TS 后仍可执行，能出数值）；"
                         "paper=全任务池候选集（支持提前指派与等待，"
                         "记录 TTC 和完工状态）")
    ap.add_argument('--tag', default='', help='输出文件后缀')
    ap.add_argument('--conditions', default='',
                    help='只跑这些条件（逗号分隔，默认全部）。'
                         '所有条件使用相同的完整任务池')
    ap.add_argument('--max-dec', type=int, default=0,
                    help='覆盖 MAX_DECISIONS（死锁诊断时调小）')
    args = ap.parse_args()

    # 候选集口径：论文的候选含“工件还在机床上”的任务，靠 SEAT 调整项避让；
    # 本实现的 env 对不可执行任务是**硬拒绝**（原地不动），所以一旦去掉 SEAT
    # 就会在同一个决策点上反复被拒 → 排程死锁（实测 20/20 实例）。
    # 因此数值消融在 ready 口径下跑：候选集只留“可立即取料”，四条件都可行。
    config.TASK_CANDIDATES_READY_ONLY = (args.caliber == 'ready')
    global CONDS, COLS
    if args.conditions:
        want = [c.strip() for c in args.conditions.split(',') if c.strip()]
        CONDS = [c for c in CONDS if c[0] in want]
        COLS = [c[0] for c in CONDS if c[0] != 'X']
    if args.max_dec:
        tm.MAX_DECISIONS = args.max_dec

    # 失效条件（如去掉 TS）会在同一个决策点上反复被拒、一路记到 MAX_DECISIONS，
    # 20000 次决策纯属空转。正常 episode 最多 ~2000 决策，4000 足够且能省 5 倍时间。
    tm.MAX_DECISIONS = min(int(tm.MAX_DECISIONS), 4000)

    insts = make_instances(args.instances, args.seed)
    print('=== Table III 动作解码四策略消融 ===')
    print(f'  检查点 : {args.models}')
    print(f'  实例   : {len(insts)} 个，从 12 格网格随机抽（seed={args.seed}）')
    print('  条件   : ' + ' / '.join(c[0] for c in CONDS))
    print(f'  候选集 : ' + ('只含可立即取料（ready）' if args.caliber == 'ready'
                            else '论文口径（含未就绪任务）'))
    print('  单元格 : SP^X_Y = (TTC_Y - TTC_X)/TTC_X*100 的 mean/std')

    out = {}
    print(f'\n{"模型":<20}{"X(TTC)":>9}' + ''.join(f'{c:>16}' for c in COLS)
          + f'{"失效":>6}')
    print('-' * 78)
    for model in args.models:
        ags = load_agents(model)[0]
        config.TASK_CANDIDATES_READY_ONLY = (args.caliber == 'ready')
        # 逐实例逐条件记录（有效性按"格"判：某个策略失效不该连坐其他列）
        ttc = {c[0]: [] for c in CONDS}
        okk = {c[0]: [] for c in CONDS}
        for ins in insts:
            set_case(ins)
            for name, flags in CONDS:
                sa.set_ablations(flags)
                v, done, dec = run_one(ags, ins['seed'])
                ttc[name].append(v)
                okk[name].append(bool(done) and v > 0)
            sa.set_ablations(())
        res = {c: {'ttc': ttc[c], 'ok': okk[c]} for c in ttc}
        out[model] = res
        cell = []
        for c in COLS:
            x = np.asarray(ttc['X']); y = np.asarray(ttc[c])
            ok = np.asarray(okk['X']) & np.asarray(okk[c])
            if ok.sum() == 0:
                cell.append(f'失效{len(insts)}/{len(insts)}')
            else:
                sp = (y[ok] - x[ok]) / x[ok] * 100.0
                cell.append(f'{sp.mean():.1f}/{sp.std():.1f}')
        bad = len(insts) - int(np.sum(okk['X']))
        print(f'{model:<20}{np.mean(np.asarray(ttc["X"])[np.asarray(okk["X"])]):>9.0f}'
              + ''.join(f'{v:>16}' for v in cell) + f'{bad:>6}')
        sys.stdout.flush()

    # 模型间均值（论文 Table III 最后一行是 10 个模型的均值）
    print('-' * 78)
    avg = []
    for c in COLS:
        v = []
        for model, res in out.items():
            x = np.asarray(res['X']['ttc']); y = np.asarray(res[c]['ttc'])
            ok = np.asarray(res['X']['ok']) & np.asarray(res[c]['ok'])
            if ok.any():
                v.append(((y[ok] - x[ok]) / x[ok] * 100.0).mean())
        avg.append(f'{np.mean(v):.1f}' if v else 'n/a')
    print(f'{"均值(模型间)":<20}{"":>9}' + ''.join(f'{v:>16}' for v in avg))

    os.makedirs(config.LOG_DIR, exist_ok=True)
    p = os.path.join(config.LOG_DIR,
                     f'table_iii_ablation{args.tag}.json')
    with open(p, 'w', encoding='utf-8') as f:
        json.dump({'instances': insts, 'conditions': COLS,
                   'caliber': args.caliber, 'models': args.models,
                   'results': out},
                  f, indent=1, ensure_ascii=False)
    print(f'\n已写入 {p}')


if __name__ == '__main__':
    main()
