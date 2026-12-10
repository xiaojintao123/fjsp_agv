# -*- coding: utf-8 -*-
"""(B) 层归因诊断：把 U/DDTH 引起的 SP 变化拆到 MAPPO_TTC 侧还是 baseline_TTC 侧。
只读 3 个评测日志（含 MAPPO_TTC 与逐基线 SP），反推 baseline_TTC = MAPPO_TTC*(1+SP/100)。
若 U=0.9 劣势来自 MAPPO_TTC/jnew 在 U=0.9 偏高 -> MAPPO 侧弱 -> 分层重训可能有效(B);
若来自 baseline_TTC/jnew 在 U=0.9 偏低 -> 基线偏强(环境) -> 真杠杆是(A)拥塞, 重训无效。
"""
import re, numpy as np

GROUPS = [('J100',1.5,0.9,100),('J100',1.5,0.95,100),('J100',2.0,0.9,100),('J100',2.0,0.95,100),
          ('J150',1.5,0.9,150),('J150',1.5,0.95,150),('J150',2.0,0.9,150),('J150',2.0,0.95,150),
          ('J200',1.5,0.9,200),('J200',1.5,0.95,200),('J200',2.0,0.9,200),('J200',2.0,0.95,200)]
LOGS = ['logs_sweep/table_iv_50b.log','logs_sweep/table_iv_51b.log','logs_sweep/table_iv_52b.log']

def parse(p):
    d={}
    for line in open(p, encoding='gb18030', errors='replace'):
        m=re.search(r'group\s+(\d+).*MAPPO均TTC=\s*([\d.]+).*SP@R1~R10\(A\)=\[([-\d.,\s]+)\]', line)
        if m:
            g=int(m.group(1))-1
            mapp=float(m.group(2)); sp=[float(x) for x in m.group(3).split(',')]
            d[g]=(mapp,sp)
    return d

# per group: mean over seeds of MAPPO_TTC, and mean over seeds of baseline TTC per R
M={}; B={}
for p in LOGS:
    d=parse(p)
    for g in range(12):
        mapp,sp=d[g]
        bt=[mapp*(1+s/100.0) for s in sp]
        if g not in M: M[g]=[]; B[g]=[]
        M[g].append(mapp); B[g].append(bt)
Mm=np.array([np.mean(M[g]) for g in range(12)])            # [12] MAPPO_TTC
Bm=np.array([np.mean(B[g],axis=0) for g in range(12)])     # [12,10] baseline TTC
Bmean=Bm.mean(1)                                          # [12] mean baseline TTC
jnew=np.array([x[3] for x in GROUPS])
Mn=Mm/jnew; Bn=Bmean/jnew                                 # 归一化到"每初始工件时长"

print('='*82)
print('工况            MAPPO_TTC   M/jnew    Bmean_TTC  B/jnew    meanSP')
for g,(nm,dd,u,j) in enumerate(GROUPS):
    sp=(Bmean[g]-Mm[g])/Mm[g]*100
    print(f'  {nm}/{dd}/{u:>4}  {Mm[g]:9.0f} {Mn[g]:8.2f}  {Bmean[g]:9.0f} {Bn[g]:8.2f}  {sp:+7.1f}')

print('\n--- 按 U 聚合 (mean over DDTH/JobSize) ---')
for u,idx in [(0.9,[0,2,4,6,8,10]),(0.95,[1,3,5,7,9,11])]:
    print(f'  U={u}: M/jnew={Mn[idx].mean():.2f}  B/jnew={Bn[idx].mean():.2f}  '
          f'meanSP={((Bmean[idx]-Mm[idx])/Mm[idx]*100).mean():+.1f}')

print('\n--- 按 DDTH 聚合 ---')
for dd,idx in [(1.5,[0,1,4,5,8,9]),(2.0,[2,3,6,7,10,11])]:
    print(f'  DDTH={dd}: M/jnew={Mn[idx].mean():.2f}  B/jnew={Bn[idx].mean():.2f}  '
          f'meanSP={((Bmean[idx]-Mm[idx])/Mm[idx]*100).mean():+.1f}')

print('\n--- 关键: U=0.9 vs U=0.95 的归一化差 (正=该侧在 U=0.9 更"差") ---')
i09=[0,2,4,6,8,10]; i095=[1,3,5,7,9,11]
print(f'  Δ(M/jnew)  U0.9-U0.95 = {Mn[i09].mean()-Mn[i095].mean():+.3f}  (正=MAPPO在U0.9更慢/更差)')
print(f'  Δ(B/jnew)  U0.9-U0.95 = {Bn[i09].mean()-Bn[i095].mean():+.3f}  (负=基线在U0.9更强)')

# 归因: SP差 = (B-M)/M. 在 U0.9 比 U0.95 低(更差)多少? 拆成 M 贡献 vs B 贡献
# 用有限差分: dSP ≈ (dB*B0/M0 - dM*B0/M0^2) ... 直接比较两因子的相对变化
m0=Mm.mean(); 
dM=(Mn[i09].mean()-Mn[i095].mean()); dB=(Bn[i09].mean()-Bn[i095].mean())
print(f'\n  量纲无关的相对变化: dM/M≈{dM/Mn.mean():+.3f}   dB/B≈{dB/Bn.mean():+.3f}')
print('  (若 |dM/M| >> |dB/B| -> U效应主要在MAPPO侧; 反之在基线侧)')
