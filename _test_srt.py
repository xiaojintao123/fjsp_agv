import config
import composite_pdr as cp
from composite_pdr import generate_composite_pdrs
from train_mappo import _run_rule_policy
from env.shop_env import ShopEnv

config.apply_disturbance(jnew=100, ddth=1.5, utilization=0.9)
seeds = list(range(20001, 20006))

# R4 = CR + SCTM + SCTA (control, matches paper 33.5)
pdrs = generate_composite_pdrs()
r4 = pdrs[3]
ttc_r4 = _run_rule_policy(r4, seeds)
print('R4 (CR)        TTC:', [round(x) for x in ttc_r4], 'mean', round(float(ttc_r4.mean()),1))

# R9 with current _decide_task_srt (Ng denominator)
r9 = pdrs[8]
ttc_r9 = _run_rule_policy(r9, seeds)
print('R9 (S/RT Ng)   TTC:', [round(x) for x in ttc_r9], 'mean', round(float(ttc_r9.mean()),1))
print('R9==R4?', bool((ttc_r9 == ttc_r4).all()), '  R9 mean / R4 mean =', round(float(ttc_r9.mean()/ttc_r4.mean()),3))

# Variant b: denominator = current-op processing time
def srt_current_op(self, env):
    mask = cp.task_candidate_mask(env)
    ready, masked = [], []
    for i, t in enumerate(env.task_pool):
        if i < len(mask) and mask[i] <= 0:
            continue
        masked.append(i)
        if env._task_ready(t['job'], t):
            ready.append(i)
    best_i, best_v = 0, float('inf')
    for i in (ready or masked):
        t = env.task_pool[i]; job = t['job']; now = env.current_time
        w = job.remaining_processing_time
        op = job.current_operation()
        p = float(op.get('processing_time', 0.0)) if op else 0.0
        p = max(p, 1e-9)
        v = (job.due_date - now - w) / p
        if v < best_v:
            best_i, best_v = i, v
    return best_i

orig = cp.CompositePDR._decide_task_srt
cp.CompositePDR._decide_task_srt = srt_current_op
ttc_r9b = _run_rule_policy(r9, seeds)
print('R9 (S/RT pcur) TTC:', [round(x) for x in ttc_r9b], 'mean', round(float(ttc_r9b.mean()),1))
cp.CompositePDR._decide_task_srt = orig

# Variant c: denominator = (D-now) -> should collapse to CR (sanity check)
def srt_dnow(self, env):
    mask = cp.task_candidate_mask(env)
    ready, masked = [], []
    for i, t in enumerate(env.task_pool):
        if i < len(mask) and mask[i] <= 0:
            continue
        masked.append(i)
        if env._task_ready(t['job'], t):
            ready.append(i)
    best_i, best_v = 0, float('inf')
    for i in (ready or masked):
        t = env.task_pool[i]; job = t['job']; now = env.current_time
        w = job.remaining_processing_time
        rem = max(job.due_date - now, 1e-9)
        v = (job.due_date - now - w) / rem
        if v < best_v:
            best_i, best_v = i, v
    return best_i
cp.CompositePDR._decide_task_srt = srt_dnow
ttc_r9c = _run_rule_policy(r9, seeds)
print('R9 (S/RT D-now) TTC:', [round(x) for x in ttc_r9c], 'mean', round(float(ttc_r9c.mean()),1), '(should≈R4 if collapse)')
cp.CompositePDR._decide_task_srt = orig
