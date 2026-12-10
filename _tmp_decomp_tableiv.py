# -*- coding: utf-8 -*-
"""Table IV 残差二维分解：把 ours-vs-paper 的差距拆成
   行效应（基线侧，环境/规则保真度） + 列效应（工况侧，MAPPO 在该 regime 的水平） + 交互残差。
只读现有 3 个评测日志，不训练。
"""
import re, numpy as np

PAPER = {
 'R1':[37.3,14.6,37.5,30.5,35.7,22.6,50.5,46.1,44.6,32.5,19.0,31.8],
 'R2':[58.9,28.0,56.6,58.1,63.0,43.5,96.2,76.7,71.4,50.3,45.6,62.6],
 'R3':[39.5,24.9,43.9,46.9,45.6,25.9,77.6,70.2,42.8,38.5,38.3,39.8],
 'R4':[33.5,15.8,24.8,19.3,29.3,20.6,43.0,32.3,30.4,28.5,19.8,28.0],
 'R5':[55.0,29.1,40.8,45.1,50.6,32.8,74.2,66.0,64.5,47.6,45.8,55.1],
 'R6':[32.5,17.0,23.0,25.5,26.8,19.0,41.3,29.7,33.8,29.1,17.2,24.9],
 'R7':[58.0,27.3,41.1,47.6,66.1,32.4,75.6,62.0,69.6,49.5,45.8,48.9],
 'R8':[39.0,25.7,33.8,34.4,40.2,23.8,58.6,72.5,52.0,39.1,36.3,37.8],
 'R9':[49.2,29.8,45.8,40.8,52.3,34.7,67.5,54.7,56.9,46.2,34.3,49.4],
 'R10':[78.8,55.4,71.1,60.6,82.7,55.7,117.9,113.5,102.5,68.5,71.8,79.4],
}
GROUPS = ['J100_1.5_0.9','J100_1.5_0.95','J100_2.0_0.9','J100_2.0_0.95',
          'J150_1.5_0.9','J150_1.5_0.95','J150_2.0_0.9','J150_2.0_0.95',
          'J200_1.5_0.9','J200_1.5_0.95','J200_2.0_0.9','J200_2.0_0.95']
LOGS = ['logs_sweep/table_iv_50b.log','logs_sweep/table_iv_51b.log','logs_sweep/table_iv_52b.log']

def parse(p):
    g = {}
    for line in open(p, encoding='gb18030', errors='replace'):
        m = re.search(r'group\s+(\d+).*SP@R1~R10\(A\)=\[([-\d.,\s]+)\]', line)
        if m:
            g[int(m.group(1)) - 1] = [float(x) for x in m.group(2).split(',')]
    return np.array([g[i] for i in range(12)])

ours = np.mean([parse(p) for p in LOGS], axis=0)      # [12,10]
paper = np.array([PAPER[f'R{i}'] for i in range(1, 11)]).T   # [12,10]
D = ours - paper

mu_o, mu_p = ours.mean(), paper.mean()
row_o = ours.mean(0) - mu_o
row_p = paper.mean(0) - mu_p
col_o = ours.mean(1) - mu_o
col_p = paper.mean(1) - mu_p
row_D = D.mean(0) - D.mean()
col_D = D.mean(1) - D.mean()

def show(title, arr, fmt='%+7.1f'):
    print(f'  {title:12s}' + ''.join(fmt % v for v in arr))

print('=' * 78)
print(f'全网格  ours={mu_o:.2f}%  paper={mu_p:.2f}%  gap={mu_o-mu_p:+.2f}pp')
print(f'行效应(基线侧) 标准差 = {row_D.std():.2f}pp   → 解释 gap 的方差份额 {row_D.var()/D.var()*100:.1f}%')
print(f'列效应(工况侧) 标准差 = {col_D.std():.2f}pp   → 解释 gap 的方差份额 {col_D.var()/D.var()*100:.1f}%')
print(f'交互残差       标准差 = {(D - D.mean() - row_D[None,:] - col_D[:,None]).std():.2f}pp')

print('\n--- 行效应：每条基线相对全网格均值的偏移（ours / paper / 差）---')
print('  基线      ours    paper     diff')
for i in range(10):
    print(f'  R{i+1:<3d}  {row_o[i]:+7.1f}  {row_p[i]:+7.1f}  {row_D[i]:+7.1f}')
print(f'  基线离散度 ours={row_o.std():.2f} paper={row_p.std():.2f}   (越大=基线间越有区分度)')

print('\n--- 列效应：每个工况相对全网格均值的偏移（ours / paper / 差）---')
print('  工况                ours    paper     diff')
for j in range(12):
    print(f'  {GROUPS[j]:16s} {col_o[j]:+7.1f}  {col_p[j]:+7.1f}  {col_D[j]:+7.1f}')

print('\n--- 按 DDTH 聚合（列效应均值）---')
for d,idx in [(1.5,[0,1,4,5,8,9]),(2.0,[2,3,6,7,10,11])]:
    print(f'  DDTH={d}: ours {col_o[idx].mean():+6.1f}  paper {col_p[idx].mean():+6.1f}  diff {col_D[idx].mean():+6.1f}')
print('--- 按 U 聚合 ---')
for u,idx in [(0.9,[0,2,4,6,8,10]),(0.95,[1,3,5,7,9,11])]:
    print(f'  U={u}: ours {col_o[idx].mean():+6.1f}  paper {col_p[idx].mean():+6.1f}  diff {col_D[idx].mean():+6.1f}')

print('\n--- 每格 10 条基线均值（MAPPO 在该工况的净优势）---')
print('  工况                ours    paper     diff')
for j in range(12):
    print(f'  {GROUPS[j]:16s} {ours[j].mean():+7.1f}  {paper[j].mean():+7.1f}  {ours[j].mean()-paper[j].mean():+7.1f}')

print('\n--- 关键：每格被几条基线击败（SP<0 的基线数，ours vs paper）---')
for j in range(12):
    n_lose = int((ours[j] < 0).sum()); n_lose_p = int((paper[j] < 0).sum())
    print(f'  {GROUPS[j]:16s} ours {n_lose:2d}/10   paper {n_lose_p:2d}/10')

print('\n--- 配对检验：同一任务规则下 SCTA 与 SCPT 的强弱（行效应差 = SCTA行 − SCPT行）---')
print('  （行效应越正 = 该基线越弱、越好打）')
pairs = [('BEWT','R1','R2'),('CR','R4','R5'),('EDD','R6','R7'),('S/RT','R9','R10')]
print('  任务规则    ours(SCTA−SCPT)   paper(SCTA−SCPT)')
for nm,a,b in pairs:
    ia,ib = int(a[1:])-1, int(b[1:])-1
    print(f'  {nm:8s}    {row_o[ia]-row_o[ib]:+10.1f}        {row_p[ia]-row_p[ib]:+10.1f}')
SCTA=[0,3,5,8]; SCPT=[1,2,4,6,7,9]
print(f'\n  SCTA 组(R1,R4,R6,R9) 行效应均值:  ours {row_o[SCTA].mean():+6.1f}   paper {row_p[SCTA].mean():+6.1f}')
print(f'  SCPT 组(R2,R3,R5,R7,R8,R10) 均值: ours {row_o[SCPT].mean():+6.1f}   paper {row_p[SCPT].mean():+6.1f}')
print(f'  → SCTA−SCPT 间距: ours {row_o[SCTA].mean()-row_o[SCPT].mean():+6.1f}pp   paper {row_p[SCTA].mean()-row_p[SCPT].mean():+6.1f}pp')
