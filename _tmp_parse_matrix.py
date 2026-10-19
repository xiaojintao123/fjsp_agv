# -*- coding: utf-8 -*-
"""从补充材料 Table S-Ⅷ 解析运输时间矩阵（23x23，单位秒）。

位置语义（补充材料注）：
  1~20 = 对应机器；21 = 原材料区；22 = 成品区；23 = AGV 区。
输出 data/transport_matrix_23.npy，供 env/shop_env.py 替换曼哈顿距离近似。
"""
import os
import re

import numpy as np

SRC = 'logs/_supp.txt'
DST = 'data/transport_matrix_23.npy'
N = 23

with open(SRC, encoding='utf-8') as f:
    lines = [ln.rstrip('\n') for ln in f]

# 定位 "Transportation Time Matrix" 之后的表头
start = None
for i, ln in enumerate(lines):
    if ln.strip() == 'Transportation Time Matrix':
        start = i
        break
if start is None:
    raise SystemExit('未找到表标题')

# 标题行之后第一个 "Location"
i = start
while lines[i].strip() != 'Location':
    i += 1
i += 1

# 跳过 23 个列头
headers = [lines[i + t].strip() for t in range(N)]
assert headers == [str(k) for k in range(1, N + 1)], f'列头异常: {headers[:5]}'
i += N

num = re.compile(r'^-?\d+(\.\d+)?$')
mat = np.zeros((N, N), dtype=np.float64)
for r in range(N):
    label = lines[i].strip()
    assert label == str(r + 1), f'第 {r+1} 行标签异常: {label!r} (line {i+1})'
    i += 1
    for c in range(N):
        v = lines[i].strip()
        assert num.match(v), f'值异常: {v!r} (line {i+1}, r={r+1}, c={c+1})'
        mat[r, c] = float(v)
        i += 1

print(f'解析成功: {mat.shape}')
print(f'  取值范围 [{mat.min():.0f}, {mat.max():.0f}]   论文正文 [17, 204]')
print(f'  对角线全 0: {bool((np.diag(mat) == 0).all())}')
print(f'  对称: {bool(np.allclose(mat, mat.T))}')
print(f'  非对角最小: {mat[~np.eye(N, dtype=bool)].min():.0f}')
print(f'  第1行前6个: {mat[0, :6].astype(int).tolist()}')

os.makedirs(os.path.dirname(DST), exist_ok=True)
np.save(DST, mat)
print(f'已保存 -> {DST}')
