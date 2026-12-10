"""One pre-registered frozen-network arm; every finished instance is recoverable."""
from pathlib import Path
import argparse
import math
import statistics
import fault_norm_agv_v12 as w


def run(name):
    w.verify();assert w.read(w.STAGE/'preflight_gate.json')['status']=='passed'
    plan=w.read(w.STAGE/'plan.json');agents,best,late=w.load()
    dest=w.STAGE/'evaluation'/name;dest.mkdir(parents=True,exist_ok=True)
    protocol=dict(arm=name,configuration=w.ARMS[name],plan_sha256=w.sha(w.STAGE/'plan.json'),
        cases=plan['cases'],seeds=plan['validation_seeds'],training_episodes_added=0,
        fixed_actors=str(w.MODEL),agv_normalizer='best',tie_policy='first',sigma=1,
        snapshots_are_counterfactual_diagnostics=True)
    if (dest/'protocol.json').exists():assert w.read(dest/'protocol.json')==protocol
    else:w.atomic(dest/'protocol.json',protocol)
    rows=[]
    for index,case in enumerate(plan['cases']):
        for seed in plan['validation_seeds']:
            path=dest/f'case_{index}_seed_{seed}.json'
            if path.exists():row=w.read(path)
            else:
                row=dict(case_index=index,case=case,seed=seed,arm=name,
                         **w.episode(agents,best,late,name,case,seed,True))
                w.atomic(path,row)
            assert row['done'] and row['accounting']['ttc_partition_verified']
            rows.append(row)
            w.atomic(dest/'progress.json',dict(status='running',completed=len(rows),total=30))
            print(f'{name} {len(rows)}/30 TTC={row["ttc"]:.4f}',flush=True)
    mean=statistics.mean(r['ttc'] for r in rows)
    if name=='tbest_mbest_learned':
        expected=w.read(w.MODEL.parent/'progress.json')['best_validation_ttc']
        assert math.isclose(mean,expected,rel_tol=0,abs_tol=1e-7),'Original full validation replay diverged'
    w.verify();w.atomic(dest/'results.json',dict(status='complete',mean_ttc=mean,
        protocol=protocol,rows=rows,schedules=30,training_episodes_added=0))
    w.atomic(dest/'progress.json',dict(status='complete',completed=30,total=30))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=list(w.ARMS),required=True)
    a=p.parse_args();run(a.arm)
