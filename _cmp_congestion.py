# -*- coding: utf-8 -*-
"""对比两份 Table IV 评测日志（基线 k=0 vs 拥塞 k），量化拥塞代理效果。
用法: python _cmp_congestion.py <base_log> <cong_log>
检查三件事：
  (1) 各基线平均 SP 变化（期望 R5/R10(SCPT系) 下降、R4/R9(SCTA系) 相对变化）；
  (2) SCTA−SCPT 间距 [R1-R2, R4-R5, R6-R7, R9-R10] 是否从 ours(+18.5) 移向 paper(-21)；
  (3) 总均值 SP 是否从 ours 31.6% 移向 paper 46.1%。
论文基线均值(对照): R1~R10 = [60.6,81.8,27.1,50.6,33.8,40.5,41.7,46.8,79.8,46.1] (SP%)
"""
import re, sys, numpy as np

PAPER = [60.6, 81.8, 27.1, 50.6, 33.8, 40.5, 41.7, 46.8, 79.8, 46.1]
PAIRS = [(0, 1), (3, 4), (5, 6), (8, 9)]  # SCTA vs SCPT 同任务规则配对

def parse(path):
    d = {}
    for line in open(path, encoding='utf-8', errors='ignore'):
        m = re.search(r'group\s+(\d+).*MAPPO均TTC=\s*([\d.]+).*SP@R1~R10\(A\)=\[([-\d.,\s]+)\]', line)
        if m:
            g = int(m.group(1)); sp = [float(x) for x in m.group(3).split(',')]
            d[g] = sp
    return d

base = parse(sys.argv[1]); cong = parse(sys.argv[2])
groups = sorted(set(base) & set(cong))
print(f'共有 {len(groups)} 组。')
print('\n=== (1) 各基线平均 SP 变化 (拥塞 - 基线) ===')
base_arr = np.array([base[g] for g in groups])
cong_arr = np.array([cong[g] for g in groups])
for i in range(10):
    print(f'  R{i+1:2d}: base={base_arr[:,i].mean():6.1f}  cong={cong_arr[:,i].mean():6.1f}  '
          f'Δ={cong_arr[:,i].mean()-base_arr[:,i].mean():+6.1f}  论文={PAPER[i]:5.1f}')

print('\n=== (2) SCTA−SCPT 间距 (per group)  vs ours=+18.5 / paper=−21 ===')
for (a, b) in PAIRS:
    name = f'R{a+1}-R{b+1}'
    sp = [base[g][a]-base[g][b] for g in groups]
    cp = [cong[g][a]-cong[g][b] for g in groups]
    print(f'  {name}: base间距={np.mean(sp):+6.1f}  cong间距={np.mean(cp):+6.1f}')

print('\n=== (3) 总均值 SP ===')
print(f'  base={base_arr.mean():6.2f}%  cong={cong_arr.mean():6.2f}%  论文=46.13%')
