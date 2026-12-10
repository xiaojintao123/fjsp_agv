import numpy as np, config
import composite_pdr as cp
from composite_pdr import generate_composite_pdrs
from train_mappo import _run_rule_policy

config.apply_disturbance(jnew=100, ddth=1.5, utilization=0.9)
seeds = list(range(20001, 20006))
pdrs = generate_composite_pdrs()
r4 = pdrs[3]
r9 = pdrs[8]
a = np.array(_run_rule_policy(r4, seeds))
b = np.array(_run_rule_policy(r9, seeds))
print('R4 (CR)   TTC', a.tolist(), 'mean', round(float(a.mean()), 1))
print('R9 (Ng)   TTC', b.tolist(), 'mean', round(float(b.mean()), 1))
print('R9==R4?', bool((a == b).all()), ' ratio R9/R4 =', round(float(b.mean() / a.mean()), 3))
