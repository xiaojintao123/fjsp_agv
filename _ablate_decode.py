# -*- coding: utf-8 -*-
"""动作解码四策略消融（论文 Section V-C 1) / Table III）

论文 Table III "Ablation of Four Strategies in Action Decoding"：论文 Section V-C 1)
原文 —— "10 MAPPO models and 20 instances were randomly generated for ablation
experiments. Here X is the proposed method, and Y is method X without one strategy.
... the SP^X_Y of each MAPPO model on 20 instances is shown in Table III, which is
represented by mean/standard deviation." 即单元格 =
    SP^X_Y = (TTC_Y − TTC_X) / TTC_X × 100%   在该模型的每个实例上算，再报 mean/std。

四个策略在本实现里的落点（见 agent.state_action.decode_weights；与论文
Algorithm 1 line 3/9/16 与式(16)(18)(20) 一一对应）：
  Sigmoid        : 论文式(16) 对**任务智能体**的 PDR 权重做 sigmoid（"all PDRs
                   have a positive effect"）。去掉 = 权重改恒等映射（raw 直接用）。
                   ⚠️ 论文的聚合 Norm=候选上 Min-Max（式 18），所以论文口径下
                   "去掉 sigmoid"只换权重映射、归一化照旧；本仓库默认的 'wavg'
                   口径（除以 Σw）下则额外多出一个变体（连归一化一起去），故
                   'Sigmoid+noNorm' 只在 --agg 非 minmax 时跑。
  TS adjustment  : 论文式(20) 的 w_TS·PV_SEAT（任务候选调整列）。去掉 = w_TS 置 0。
  MS adjustment  : 论文 Algorithm 1 line 9 的 w_MS·PV_SCTM。去掉 = w_MS 置 0。
  AS adjustment  : 论文 Algorithm 1 line 16 的 w_AS·PV_SCTA。去掉 = w_AS 置 0。

因为消融只改"权重 → 分数"的映射而不改 actor 输出维度，所以**不需要重训**：
同一份训练好的权重同时用于 X（完整）与 Y（去掉某策略），这也是论文列标题只有
四个消融列、没有"完整模型列"的原因。

⚠️ 口径提示：论文的解码是 Min-Max（'minmax'），而本仓库的检查点是用
'score_agg=wavg' 训出来的（wavg 是为了救梯度后加的）。所以：
    --agg minmax  → 论文公式口径（Table III 的直接复现）
    --agg wavg    → 本仓库训练口径（同一套消融开关，但 X 的语义不同）

用法:
    python _ablate_decode.py --agg minmax models_wavg models_wavg_seed1 ...
    python _ablate_decode.py                                  # 默认本仓库口径
    python _ablate_decode.py --seeds 4 models_wavg            # 只用前 4 个实例（快）
"""
import sys
import os
import json
import glob
import argparse

sys.path.insert(0, '.')
import numpy as np
import torch

import config
import agent.state_action as sa
import train_mappo as tm
from config import EVAL_SEEDS


def build_conditions(agg):
    """(显示名, 要**去掉**的策略集合)；'Sigmoid+noNorm' 只在非 minmax 口径下有意义"""
    conds = [
        ('X', ()),
        ('Sigmoid', ('sigmoid',)),   # 论文列：只换权重映射（恒等），归一化照旧
    ]
    if agg != 'minmax':
        conds.append(('Sigmoid+noNorm', ('sigmoid', 'nonorm')))
    conds += [('TS', ('ts',)), ('MS', ('ms',)), ('AS', ('as',))]
    return conds


CONDITIONS = build_conditions('wavg')      # main() 里按 --agg 重建
ABL_COLS = [c[0] for c in CONDITIONS[1:]]



def verify_equivalence(trials=200):
    """逐个消融配置校验：argmax(candidate_logits) == argmax(candidate_final_scores)

    torch 训练路径与 numpy 解码路径必须**逐配置**同式，否则"评估用 torch、
    论文表用 numpy"两条口径会给出不同的消融结果。
    """
    rng = np.random.RandomState(0)
    bad = []
    for name, flags in CONDITIONS:
        sa.set_ablations(flags)
        for role, dim in [('task', 7), ('machine', 4), ('agv', 4)]:
            for _ in range(trials):
                n = int(rng.randint(1, 10))
                nv = int(rng.randint(1, n + 1))
                feats = rng.rand(1, n, dim).astype(np.float32)
                mask = np.zeros((1, n), np.float32)
                mask[0, :nv] = 1.0
                raw = (rng.randn(1, dim) * 3).astype(np.float32)
                logits = tm.candidate_logits(role, torch.from_numpy(raw),
                                             torch.from_numpy(feats),
                                             torch.from_numpy(mask),
                                             float(tm.ACTION_LOGIT_SCALE))
                i_t = int(torch.argmax(logits, dim=-1))
                i_n = int(np.argmax(sa.candidate_final_scores(
                    raw[0], feats[0][:nv], tm.CAND_PDR_K[role], role=role)))
                if i_t != i_n:
                    bad.append((name, role, n, nv, i_t, i_n))
    sa.set_ablations(())
    if bad:
        raise AssertionError(f'消融配置下两条路径不等价: {bad[:5]}')
    print(f'[校验] {len(CONDITIONS)} 个配置 × 3 角色 × {trials} 组随机候选：'
          f'torch/numpy argmax 完全等价')


def load_agents(model_dir, dims):
    """装载某个检查点的归一化统计量 + 三个 actor（顺序见 _eval_saved.load_agents）"""
    ck = torch.load(os.path.join(model_dir, 'state_norm.pth'),
                    map_location='cpu', weights_only=False)
    assert ck['dims'] == dims, f'{model_dir}: 模型维度 {ck["dims"]} != 当前 {dims}'
    sa.load_state_norm(ck['norm'])
    sa.set_norm_training(False)
    ags = {}
    for name, ad in [('task', 7), ('machine', 4), ('agv', 4)]:
        a = tm.PPOAgent(dims[name], ad, 'cpu', name)
        a.actor.load_state_dict(torch.load(os.path.join(model_dir, f'{name}_actor.pth'),
                                          map_location='cpu', weights_only=True))
        ags[name] = a
    return ags


def logged_eval(model_dir):
    """读同名 logs_*/eval_curve.csv 的最后一个评估值，作为口径自检的参照"""
    tag = os.path.basename(model_dir).replace('models', '', 1).lstrip('_')
    for cand in ([f'logs_{tag}'] if tag else []) + ['logs']:
        p = os.path.join(cand, 'eval_curve.csv')
        if os.path.exists(p):
            try:
                with open(p, encoding='utf-8') as f:
                    last = [ln for ln in f.read().strip().split('\n')[1:] if ln.strip()]
                return float(last[-1].split(',')[1]), p
            except Exception:
                return None, None
    return None, None


def main():
    global CONDITIONS, ABL_COLS
    ap = argparse.ArgumentParser()
    ap.add_argument('dirs', nargs='*', help='模型目录（默认 models_wavg*）')
    ap.add_argument('--seeds', type=int, default=len(EVAL_SEEDS),
                    help='用前 N 个留出实例（默认全部）')
    ap.add_argument('--agg', default='keep',
                    choices=['keep', 'wavg', 'minmax', 'softminmax'],
                    help="解码聚合口径：minmax=论文式(18)的口径；softminmax=可微归一化"
                         "（argmax 与 minmax 在 adj 关闭时完全一致）；keep=用 config 现值"
                         "（注意：检查点若是 softminmax 训出来的，这里要显式给 --agg，"
                         "否则解码口径与训练不一致）")
    ap.add_argument('--sigmoid-scope', default='keep', choices=['keep', 'all', 'task_only'],
                    help="sigmoid 作用范围：task_only=论文式(16)口径（只有任务PDR权重）")
    ap.add_argument('--no-verify', action='store_true')
    args = ap.parse_args()

    dirs = args.dirs or sorted(d for d in glob.glob('models_wavg*')
                               if os.path.isdir(d))

    if args.agg != 'keep':
        config.SCORE_AGG = args.agg
        tm.SCORE_AGG = args.agg               # candidate_logits 读的是模块级快照
    else:
        # --agg keep：优先按检查点自带的 caliber.json 恢复**训练时**的口径。
        # 口径不一致时归一化的含义就变了（adj 开启时不同聚合的 argmax 会分叉，
        # 见 _probe_softnorm.py），消融表的数字也就不可比；旧检查点没有
        # caliber.json 时行为不变（= config 现值）。
        cals = {d: config.apply_saved_caliber(d) for d in dirs}
        got = {c['SCORE_AGG'] for c in cals.values() if c}
        if len(got) > 1:
            raise SystemExit(f'多个检查点的 SCORE_AGG 不一致 {sorted(got)}：请显式 --agg 指定')
        if got:
            print(f'  [caliber] --agg keep：按检查点恢复口径 {got.pop()}'
                  f'（SOFT_NORM_TAU={config.SOFT_NORM_TAU}）')
            tm.SCORE_AGG = config.SCORE_AGG
            tm.SIGMOID_SCOPE = config.SIGMOID_SCOPE
    if args.sigmoid_scope != 'keep':
        config.SIGMOID_SCOPE = args.sigmoid_scope
        tm.SIGMOID_SCOPE = args.sigmoid_scope
    agg = config.SCORE_AGG
    scope = getattr(config, 'SIGMOID_SCOPE', 'all')
    CONDITIONS = build_conditions(agg)
    ABL_COLS = [c[0] for c in CONDITIONS[1:]]

    seeds = EVAL_SEEDS[:args.seeds]

    print('=== 动作解码四策略消融（论文 Table III）===')
    print(f'  检查点   : {dirs}')
    print(f'  实例     : {seeds}  (共 {len(seeds)} 个；论文用 20 个)')
    print(f'  SCORE_AGG: {agg}   SIGMOID_SCOPE: {scope}   '
          f'任务候选集: {"只含可立即取料" if config.TASK_CANDIDATES_READY_ONLY else "全池"}')
    print(f'  单元格   : SP^X_Y = (TTC_Y - TTC_X)/TTC_X*100% 的 mean/std')
    if not args.no_verify:
        verify_equivalence()

    dims = sa.get_state_dims()
    rows = []
    for d in dirs:
        ags = load_agents(d, dims)
        res = {}
        for name, flags in CONDITIONS:
            sa.set_ablations(flags)
            res[name] = np.asarray(
                tm.evaluate_policy(ags['task'], ags['machine'], ags['agv'], seeds),
                dtype=np.float64)
        sa.set_ablations(())
        ref, refp = logged_eval(d)
        rows.append((d, res, ref, refp))
        print(f'\n[{d}]  X(TTC)={res["X"].mean():9.0f}'
              + (f'   训练日志评估={ref:9.0f} ({refp}, 差 '
                 f'{res["X"].mean() - ref:+.0f})' if ref is not None else ''))
        for name, _ in CONDITIONS[1:]:
            sp = (res[name] - res['X']) / res['X'] * 100.0
            print(f'   - {name:15s} TTC={res[name].mean():9.0f}   '
                  f'SP = {sp.mean():+9.1f}% / {sp.std():7.1f}   '
                  f'ΔTTC={res[name].mean() - res["X"].mean():+9.0f}')

    # ---- Table III 格式（行=模型，列=四个策略，单元格 = SP^X_Y 的 mean/std）----
    print(f'\n=== Table III 复现（SCORE_AGG={agg}）：单元格 = SP^X_Y (%) 的 mean/std ===')
    head = f'{"MAPPO Model":<22}{"X(TTC)":>10}' + ''.join(f'{c:>18}' for c in ABL_COLS)
    print(head)
    print('-' * len(head))
    for d, res, _, _ in rows:
        cells = []
        for c in ABL_COLS:
            sp = (res[c] - res['X']) / res['X'] * 100.0
            cells.append(f'{sp.mean():.1f}/{sp.std():.1f}')
        print(f'{d:<22}{res["X"].mean():>10.0f}' + ''.join(f'{c:>18}' for c in cells))
    print('-' * len(head))
    if len(rows) > 1:
        avg = []
        for c in ABL_COLS:
            v = [((res[c] - res['X']) / res['X'] * 100.0).mean() for _, res, _, _ in rows]
            avg.append(f'{np.mean(v):.1f}')
        print(f'{"均值(模型间)":<22}{"":>10}' + ''.join(f'{c:>18}' for c in avg))

    out = {d: {k: [float(x) for x in v] for k, v in res.items()}
           for d, res, _, _ in rows}
    os.makedirs(config.LOG_DIR, exist_ok=True)
    suffix = f'{agg}' + ('' if scope == 'all' else f'_{scope}')
    p = os.path.join(config.LOG_DIR, f'ablation_decode_{suffix}.json')
    merged = {}
    if os.path.exists(p):                      # 多次分批跑时合并，不要互相覆盖
        try:
            with open(p, encoding='utf-8') as f:
                merged = json.load(f).get('results', {})
        except Exception:
            merged = {}
    merged.update(out)
    with open(p, 'w', encoding='utf-8') as f:
        json.dump({'agg': agg, 'sigmoid_scope': scope, 'seeds': seeds,
                   'conditions': [c[0] for c in CONDITIONS],
                   'results': merged}, f, indent=1, ensure_ascii=False)
    print(f'\n已写入 {p}（累计 {len(merged)} 个检查点）')


if __name__ == '__main__':
    main()
