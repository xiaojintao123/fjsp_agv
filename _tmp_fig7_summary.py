"""汇总 Fig.7 三个子图，按论文式(26) 计算 SP。

SP_i = (TTC_{Y,i} - TTC_{X,i}) / TTC_{X,i} * 100%，X=MAPPO，Y=基线；对实例取平均。
论文 Fig.7 的判读是"多数情形 SP > 20%"。
"""
import json
import numpy as np

RULES = [f'R{i}' for i in range(1, 11)]
NAME = {'a': 'a) 机器故障', 'b': 'b) 工件返工', 'c': 'c) 工件数量'}

import sys
PATH = sys.argv[1] if len(sys.argv) > 1 else 'logs/fig7_disturbance.json'
print(f'数据文件: {PATH}')
with open(PATH, encoding='utf-8') as f:
    d = json.load(f)

all_sp = []
for sub in ('a', 'b', 'c'):
    print(f'\n{"="*92}\n{NAME.get(sub, sub)}   （SP 口径：式(26) 逐实例再平均）\n{"="*92}')
    print(f'{"参数":<18}{"MAPPO":>8}  ' + '  '.join(f'{r:>6}' for r in RULES) + '   >20%数量')
    for setting, vals in d['results'][sub].items():
        x = np.asarray(vals['MAPPO'], dtype=np.float64)
        sps, ok = [], 0
        for r in RULES:
            y = np.asarray(vals[r], dtype=np.float64)
            sp = float(((y - x) / x * 100.0).mean())
            sps.append(sp)
            all_sp.append((sub, setting, r, sp))
            if sp > 20.0:
                ok += 1
        print(f'{setting:<18}{x.mean():>8.0f}  ' +
              '  '.join(f'{s:>6.0f}' for s in sps) + f'   {ok}/10')

arr = np.array([z[3] for z in all_sp])
print(f'\n{"="*92}\n全局：{len(all_sp)} 个 (情形, 基线) 组合')
print(f'  SP > 20%   的比例: {float((arr > 20).mean() * 100):.1f}%')
print(f'  SP > 14.58% 的比例: {float((arr > 14.58).mean() * 100):.1f}%')
print(f'  均值={arr.mean():.1f}  中位数={np.median(arr):.1f}')
print('  按基线（15 个情形）：')
for r in RULES:
    v = np.array([z[3] for z in all_sp if z[2] == r])
    print(f'    {r:<4} SP均值={v.mean():>7.1f}   >20% 的情形={int((v > 20).sum())}/15'
          f'   最差={v.min():>7.1f}')
