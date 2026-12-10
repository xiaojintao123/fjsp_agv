# -*- coding: utf-8 -*-
"""解析三个 seed 的 Table IV 网格 log，输出 3-seed 平均结果。"""
import re, numpy as np, os

LOGS = {
    50: 'logs_sweep/table_iv_full.log',   # Bmain50
    51: 'logs_sweep/table_iv_51.log',
    52: 'logs_sweep/table_iv_52.log',
}
GRID_RE = re.compile(r'group\s+(\d+)\s+Jnew=(\d+)\s+DDTH=([\d.]+)\s+U=([\d.]+).*SP@R1~R10\(A\)=\[([-\d.,\s]+)\]')
grids = {}
for seed, path in LOGS.items():
    grids[seed] = []
    for line in open(path, encoding='gb18030', errors='replace'):
        m = GRID_RE.search(line)
        if m:
            vals = [float(v) for v in m.group(5).replace(' ', '').split(',') if v != '']
            grids[seed].append(vals)
    print(f'seed {seed}: 解析到 {len(grids[seed])} 组')

arr = np.array([grids[s] for s in (50, 51, 52)], dtype=np.float64)  # (3, 12, 10)
mean3 = arr.mean(axis=0)   # (12, 10)
print('\n=== 3-seed 平均 Table IV（行=基线 R1~R10，列=12 组，值=mean SP^X_Y %）===')
hdr = 'R\\grp | ' + ' '.join(f'J{J}_D{D}_U{U}' for (J, D, U) in [
    (100,1.5,0.9),(100,1.5,0.95),(100,2.0,0.9),(100,2.0,0.95),
    (150,1.5,0.9),(150,1.5,0.95),(150,2.0,0.9),(150,2.0,0.95),
    (200,1.5,0.9),(200,1.5,0.95),(200,2.0,0.9),(200,2.0,0.95)])
print(hdr)
for ri in range(10):
    print(f'R{ri+1:2d}   | ' + ' '.join(f'{mean3[gi,ri]:+5.1f}' for gi in range(12)))

ok = (mean3 >= 14.58)
print(f'\n达标(>=14.58%) 单元格: {ok.sum()}/{12*10}')
print(f'  每组平均达标基线数: {ok.sum(1).tolist()}')
print(f'  每条基线平均达标组数: {ok.sum(0).tolist()}')
print(f'  全网格 3-seed SP 均值(逐实例口径): {mean3.mean():.2f}%')
print(f'  各 seed 逐实例均值: ' +
      ', '.join(f'{s}:{arr[i].mean():.2f}%' for i,s in enumerate((50,51,52))))
print(f'  各 seed 均值比口径: 50:{np.mean([float(l.split()[-1].rstrip("%")) for l in open(LOGS[50], encoding="gb18030", errors="replace") if "均值比口径" in l]):.2f} '
      f'(仅作参考, 未在脚本内重算)')

import json
out = {
    'grid': [(100,1.5,0.9),(100,1.5,0.95),(100,2.0,0.9),(100,2.0,0.95),
             (150,1.5,0.9),(150,1.5,0.95),(150,2.0,0.9),(150,2.0,0.95),
             (200,1.5,0.9),(200,1.5,0.95),(200,2.0,0.9),(200,2.0,0.95)],
    'per_seed': {s: grids[s] for s in (50,51,52)},
    'mean3': mean3.tolist(),
    'meet_bar_cells': int(ok.sum()),
    'mean_sp': float(mean3.mean()),
}
with open('logs/table_iv_sp_3seed.json', 'w', encoding='utf-8') as f:
    json.dump(out, f, indent=1)
print('已写入 logs/table_iv_sp_3seed.json')
