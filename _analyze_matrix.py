# -*- coding: utf-8 -*-
"""分析 23x23 运输矩阵：重点检查 20 台机器子矩阵是否构成单向环道。"""
import numpy as np
mat = np.load('data/transport_matrix_23.npy').astype(float)
M = mat[:20, :20]   # 机器 0..19
print('=== 机器子矩阵 (20x20) ===')
print('shape', M.shape, '非对角范围', M[~np.eye(20,dtype=bool)].min(), M[~np.eye(20,dtype=bool)].max())
print('|M-M^T| 最大', np.abs(M-M.T).max(), '平均', np.abs(M-M.T)[~np.eye(20,dtype=bool)].mean())
poff = (M + M.T)[~np.eye(20,dtype=bool)]
print('M[i,j]+M[j,i] 范围', poff.min(), poff.max(), 'std', poff.std())

# 用更短方向作为"环上前向"距离, 重建环序: 从0出发, 反复走到 forward 最短的未访问邻居
order = [0]; used = {0}; cur = 0
for _ in range(19):
    cands = [(min(M[cur,j], M[j,cur]), j) for j in range(20) if j not in used]
    if not cands: break
    cands.sort(); nxt = cands[0][1]
    order.append(nxt); used.add(nxt); cur = nxt
print('机器环序:', order)
# 沿环序相邻 forward 距离(取短向)
seq=[]
for a,b in zip(order, order[1:]+[order[0]]):
    seq.append(min(M[a,b], M[b,a]))
print('环上相邻段时长(短向):', [round(x,1) for x in seq], '总和', round(sum(seq),1))

# 验证: 任意两机器沿环序的累积短向距离是否匹配 min(M[i,j],M[j,i])
ok=True; worst=0
for i in range(20):
    for j in range(20):
        if i==j: continue
        # 沿环序从 i 到 j 的短向累积
        dist=0; k=order.index(i); steps=0
        while order[k]!=j and steps<25:
            a,b=order[k], order[(k+1)%20]
            dist += min(M[a,b], M[b,a]); k=(k+1)%20; steps+=1
        target = min(M[order.index(i) if False else i, j], M[j, i])
        # 用索引 i,j 直接
        target = min(M[i,j], M[j,i])
        worst=max(worst, abs(dist-target))
        if abs(dist-target)>1e-6: ok=False
print('环序是否复现任意两机器短向距离:', ok, 'worst', round(worst,2))

# 同时验证前向(守恒): 沿环序单向累积是否匹配 M[i,j] 的某一方向
# 若纯环, M[i,j] 应等于沿环序从 order.index(i) 到 order.index(j) 的单向累积(一种方向)
okf=True; worstf=0
for i in range(20):
    for j in range(20):
        if i==j: continue
        dist=0; ii=order.index(i); jj=order.index(j); k=ii; steps=0
        while order[k]!=jj and steps<25:
            a,b=order[k], order[(k+1)%20]
            dist += M[a,b]; k=(k+1)%20; steps+=1
        # 比较是否等于 M[i,j] 或 M[j,i]
        worstf=max(worstf, min(abs(dist-M[i,j]), abs(dist-M[j,i])))
        if min(abs(dist-M[i,j]), abs(dist-M[j,i]))>1e-6: okf=False
print('环序单向累积是否匹配矩阵某方向:', okf, 'worst', round(worstf,2))
