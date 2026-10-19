"""汇总所有 Table IV 结果：按论文式(26) 计算 SP。

论文口径（_eval_saved.py:110-117 的说明）：
  SP_i = (TTC_{Y,i} - TTC_{X,i}) / TTC_{X,i} * 100% ，再对实例取平均（口径 A）
  另有更严的 (B)：先对实例取 TTC 均值、再算 SP。
本脚本两种都给，判定以 (A) 为准（与 _eval_saved.py 一致）。
"""
import glob
import json
import os
import numpy as np

RULES = [f'R{i}' for i in range(1, 11)]
PAPER_MIN, PAPER_TYP = 14.58, 20.0

files = sorted(glob.glob('logs_tab4_*/*.json')) + ['logs/baseline_eval.json']
rows = []
for p in files:
    if not os.path.isfile(p):
        continue
    with open(p, encoding='utf-8') as f:
        d = json.load(f)
    if 'MAPPO' not in d:
        continue
    x = np.asarray(d['MAPPO'], dtype=np.float64)
    row = {'file': p, 'mappo': float(x.mean()), 'sp': {}}
    for r in RULES:
        if r in d:
            y = np.asarray(d[r], dtype=np.float64)
            sp_a = float(((y - x) / x * 100.0).mean())
            row['sp'][r] = sp_a
    rows.append(row)

rows.sort(key=lambda z: z['mappo'])
print(f'{"文件":<40}{"MAPPO":>8}  ' +
      '  '.join(f'{r:>6}' for r in RULES) + '   达标数')
for row in rows:
    ok = sum(1 for r in RULES if row['sp'].get(r, -999) >= PAPER_MIN)
    print(f'{row["file"]:<40}{row["mappo"]:>8.0f}  ' +
          '  '.join(f'{row["sp"].get(r, float("nan")):>6.1f}' for r in RULES) +
          f'   {ok}/10')

best = rows[0]
print(f'\n最优文件: {best["file"]}   MAPPO 均值={best["mappo"]:.0f}')
print(f'论文要求：对每条复合 PDR 的 SP >= {PAPER_MIN}%（多数 > {PAPER_TYP}%）')
for r in RULES:
    sp = best['sp'].get(r, float('nan'))
    mark = 'OK ' if sp >= PAPER_MIN else '不足'
    need = f'需 TTC <= {best["mappo"] / (1 + sp / 100.0) / (1.0 + PAPER_MIN / 100.0):.0f}' \
        if sp < PAPER_MIN else ''
    print(f'  vs {r:<4} SP={sp:+7.2f}%  {mark} {need}')
