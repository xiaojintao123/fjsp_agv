# -*- coding: utf-8 -*-
"""论文 vs 我们：同口径的离散度对比（修正此前的口径错配）。

发现（2026-10-22）：
  论文 Table IV / Table S-Ⅲ 的每个格是 **mean/std** 格式（如 `37.3/13.3`），
  此前只取了 mean，**丢掉了论文给出的 std**。并且此前报告里的
  「paper 逐基线 std 14.67 / 极差比 2.18x」其实是**论文第 1 行
  （J100/DDTH1.5/U0.9）10 个值的 std 与极差比**，而我们的对应量是
  **12 格平均**——两者口径错配。

正确口径（全部基于 12 格 × 10 基线完整表）：
  A. 逐基线 12 格均值 的 std / max-min      → 基线间离散度
  B. 逐格 12 基线均值 的 std                  → 工况间离散度
  C. 每格 5 实例的 SP 标准差（实例级波动）    → 论文的 std 列直接给出

用法：python _tmp_cmp_disp_caliber.py <ours_5seed_json>
"""
import sys
import json
import numpy as np

OURS = sys.argv[1] if len(sys.argv) > 1 else 'logs/table_iv_5seed.json'
PAPER = 'logs/paper_table_iv_full.json'

pm = np.array(json.load(open(PAPER, encoding='utf-8'))['mean'])   # 12x10
ps = np.array(json.load(open(PAPER, encoding='utf-8'))['std'])    # 12x10

od = json.load(open(OURS, encoding='utf-8'))
om = np.array(od['sp_A'])                                        # 12x10
per_seed = np.array(od.get('per_seed_sp', []))                   # [S,12,10]


def disp_row(tag, v):
    return (f'{tag:26s} std {v.std(ddof=1):6.2f}   max/min {v.max()/v.min():5.2f}x'
            f'   极差/均值 {(v.max()-v.min())/v.mean():.3f}')


print('=' * 78)
print('A. 逐基线 12 格均值（基线间离散度）')
print('=' * 78)
pb, ob = pm.mean(0), om.mean(0)
print(disp_row('paper（12 格完整）', pb))
print(disp_row('ours（12 格完整）', ob))
print(f'{"std 比 ours/paper":26s} {ob.std(ddof=1)/pb.std(ddof=1):.3f}'
      f'   max/min 比 {(ob.max()/ob.min())/(pb.max()/pb.min()):.3f}')
print()
print('  paper 逐基线 12 格均值: ' + ' '.join(f'{v:.1f}' for v in pb))
print('  ours  逐基线 12 格均值: ' + ' '.join(f'{v:.1f}' for v in ob))
print('  逐基线 差值 ours-paper:  ' + ' '.join(f'{ob[i]-pb[i]:+.1f}' for i in range(10)))

print()
print('=' * 78)
print('B. 逐格 12 基线均值（工况间离散度）')
print('=' * 78)
pg, og = pm.mean(1), om.mean(1)
print(disp_row('paper', pg))
print(disp_row('ours', og))
print()
print('  paper 逐格: ' + ' '.join(f'{v:.1f}' for v in pg))
print('  ours  逐格: ' + ' '.join(f'{v:.1f}' for v in og))

print()
print('=' * 78)
print('C. 实例级波动（每格 5 实例的 SP 标准差）—— 论文的 std 列直接给出')
print('=' * 78)
print(f'{"paper 逐格 std 均值":26s} {ps.mean():6.2f}   '
      f'相对波动 {ps.mean()/pm.mean()*100:.1f}%')
print(f'{"paper 逐格 std 范围":26s} {ps.min():.1f} ~ {ps.max():.1f}')
if per_seed.size:
    print()
    print('  ours 逐格实例级 std（由 5 实例 SP 直接算）:')
    # 需逐实例 SP；json 里只有格均值，故这里用 per_seed 的 seed 间 std 作下界参考
    ps_seed = per_seed.std(axis=0)          # [12,10] seed 间 std
    print(f'  {"ours seed 间 std 均值":26s} {ps_seed.mean():6.2f}   '
          f'相对波动 {ps_seed.mean()/om.mean()*100:.1f}%')
    print('  注：seed 间 std 是**训练随机性**的波动，与论文的**实例难度**波动')
    print('      含义不同，不能直接相减；但量级可作参照。')
    print(f'  ours 逐 seed 全网格 SP: '
          + ' '.join(f'{per_seed[i].mean():.1f}' for i in range(len(per_seed))))

print()
print('=' * 78)
print('D. 此前报告里的口径错配（记录用）')
print('=' * 78)
print('  论文第 1 行（J100/DDTH1.5/U0.9）10 值的 std = '
      f'{pm[0].std(ddof=1):.2f}   max/min = {pm[0].max()/pm[0].min():.2f}x')
print('  → 这正是此前误当作"论文离散度"的 14.67 / 2.18x（它们属于第 1 行，')
print('    与我们"12 格平均"的 7.19 / 1.36x 口径不同，不能直接比）。')
