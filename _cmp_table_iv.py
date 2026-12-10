# -*- coding: utf-8 -*-
"""3-seed 平均 Table IV vs 论文 Table 2 (docx) 逐格对比。
论文 Table 2 每行 = (Jnew, DDTH, U)，列为 R1..R10 的 mean(SP)/std，这里只取 mean。
"""
import re, numpy as np

# ---- 论文 Table 2 真值 (mean SP %)，按 docx 提取，顺序同 12 组 ----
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
LOGS = {
 50:'logs_sweep/table_iv_50b.log',
 51:'logs_sweep/table_iv_51b.log',
 52:'logs_sweep/table_iv_52b.log',
}

def parse(path):
    """返回 grids[seed][group_idx][10] 的 SP 数组"""
    g = {}
    for line in open(path, encoding='gb18030', errors='replace'):
        m = re.search(r'group\s+(\d+).*SP@R1~R10\(A\)=\[([-\d.,\s]+)\]', line)
        if m:
            gi = int(m.group(1)) - 1
            vals = [float(x) for x in m.group(2).split(',')]
            g[gi] = vals
    # 按 group 顺序排成 [12,10]
    return np.array([g[i] for i in range(12)])

grids = {s: parse(p) for s, p in LOGS.items()}
mean3 = np.mean(list(grids.values()), axis=0)   # [12,10]

def block(name, idx):
    our = mean3[:, idx]
    pap = np.array(PAPER[name])
    diff = our - pap
    print(f'\n=== {name} ===')
    print('group                ' + ''.join(f'{g[1:]:>9}' for g in GROUPS))
    print('ours  ' + ''.join(f'{v:9.1f}' for v in our))
    print('paper ' + ''.join(f'{v:9.1f}' for v in pap))
    print('diff  ' + ''.join(f'{v:9.1f}' for v in diff))
    print(f'  mean ours={our.mean():.1f}  paper={pap.mean():.1f}  diff={diff.mean():+.1f}')

for n,i in [('R4',3),('R5',4),('R8',7),('R9',8),('R10',9)]:
    block(n,i)

print('\n=== 全网格概况 ===')
print(f'ours  mean(SP)={mean3.mean():.2f}%   达标(>=14.58%)单元格={int((mean3>=14.58).sum())}/120')
allp = np.array([PAPER[n] for n in PAPER]).T  # [12,10]
print(f'paper mean(SP)={allp.mean():.2f}%   达标单元格={int((allp>=14.58).sum())}/120')
print(f'ours 均值比口径也一并参考: 见各 log 末行"均值比口径"')
