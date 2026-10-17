"""临时诊断：SEAT 列在 'wait' 与 'remaining' 两种口径下的实际取值与区分度。

目的：确认 'wait' 模式（env._job_ready_time - current_time）不是一个常数，
      否则 SEAT 修正实验毫无意义，应及时停掉。
"""
import numpy as np

import config
from config import apply_paper_caliber

apply_paper_caliber(score_agg='softminmax', sigmoid_scope='task_only',
                    ready_only=False, require_ready=True,
                    release_moment='transport_done')

import agent.state_action as sa          # noqa: E402
from env.shop_env import ShopEnv          # noqa: E402

snap_w, snap_r, snap_ready = [], [], []


def decide(env):
    """沿路采样两种口径下的 SEAT 列，动作仍走默认 PDR（不影响环境语义）"""
    if len(env.task_pool) >= 2:
        config.SEAT_MODE = 'wait'
        fw = sa.task_candidate_features(env)
        config.SEAT_MODE = 'remaining'
        fr = sa.task_candidate_features(env)
        if fw is not None and fr is not None:
            snap_w.append(fw[:, 5].astype(np.float64))
            snap_r.append(fr[:, 5].astype(np.float64))
            snap_ready.append(sa.task_ready_flags(env))
    return env._default_pdr_action()


env = ShopEnv(cfg=config, seed=10001)
ttc = env.run_episode(decide, max_decisions=20000)
print(f'TTC={ttc:.0f}   episode是否跑完={env.done}   '
      f'完成工件={getattr(env, "completed_jobs", "?")}   有效快照数={len(snap_w)}')

if not snap_w:
    print('没有采到快照')
    raise SystemExit(1)

stats = {}
for name, snaps in (('wait', snap_w), ('remaining', snap_r)):
    v = np.concatenate(snaps)
    stats[name] = v
    print(f'\n--- SEAT({name}) ---')
    print(f'  样本数={v.size}  范围=[{v.min():.4f}, {v.max():.4f}]  '
          f'唯一值个数={len(np.unique(v))}')
    print(f'  均值={v.mean():.4f}  标准差={v.std():.4f}')

w = np.concatenate(snap_w)
rd = np.concatenate(snap_ready)
print('\n--- wait 与就绪标志的关系 ---')
print(f'  总样本 n={rd.size}   就绪={int((rd > 0).sum())}   未就绪={int((rd <= 0).sum())}')
if (rd > 0).any():
    print(f'  就绪样本   wait均值={w[rd > 0].mean():.4f}  最大={w[rd > 0].max():.4f}')
if (rd <= 0).any():
    print(f'  未就绪样本 wait均值={w[rd <= 0].mean():.4f}  最大={w[rd <= 0].max():.4f}')
    print(f'  未就绪中 wait 严格大于就绪均值的比例='
          f'{(w[rd <= 0] > (w[rd > 0].mean() if (rd > 0).any() else 0)).mean():.3f}')

# 关键点：每个快照内部是否有区分度（整列常数 -> 对 argmax 完全无影响）
frac_const = np.mean([len(np.unique(s)) <= 1 for s in snap_w])
print(f'\n  wait 列在单个决策点上**退化为常数**的比例 = {frac_const:.3f}')
frac_const_r = np.mean([len(np.unique(s)) <= 1 for s in snap_r])
print(f'  remaining 列退化为常数的比例 = {frac_const_r:.3f}')
