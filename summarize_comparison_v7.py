"""Validate complete candidate controls, including an unchanged v6 bridge."""
from pathlib import Path
import argparse, json
import numpy as np
from paper_v5_experiment import atomic


def main(stage):
    stage=Path(stage); rows=[]
    for i in range(3):
        data=json.loads((stage/f'comparison/shard_{i}/rows.json').read_text(encoding='utf8'))
        assert data['all_completed']; rows+=data['rows']
    assert len(rows)==3840 and len({(r['case_index'],r['seed'],r['queue_mode'],r['eligibility'],r['method']) for r in rows})==3840
    fingerprints={}; bridge=0
    old=json.loads((stage.parent/'paper_execution_fix_20261029/results/nominal/results.json').read_text(encoding='utf8'))
    groups={}; models={}
    for r in rows:
        assert r['done'] and np.isfinite(r['ttc']) and abs(r['ttc']-r['independent_ttc'])<1e-6
        key=(r['case_index'],r['seed']); fingerprints.setdefault(key,r['fingerprint'])
        assert fingerprints[key]==r['fingerprint']
        if r['method']=='v6_transfer': models[(r['queue_mode'],*key)]=r['ttc']
        elif r['method'].startswith('R'):
            groups.setdefault((r['queue_mode'],r['eligibility']),[]).append(r)
        if r['queue_mode']=='assignment_fcfs' and r['eligibility']=='full_pool':
            ci,sd=r['case_index'],r['seed']-20001
            if r['method'].startswith('R'):
                expected=old['baseline_ttc'][ci][int(r['method'][1:])-1][sd]
            elif r['method']=='v6_transfer': expected=old['models']['50']['ttc'][ci][sd]
            else: continue
            assert abs(expected-r['ttc'])<1e-5,(r['method'],expected,r['ttc']); bridge+=1
    assert bridge==660
    summary=[]
    for (queue,eligibility),group in groups.items():
        values=np.array([r['ttc'] for r in group]); costs=np.array([models[(queue,r['case_index'],r['seed'])] for r in group])
        summary.append(dict(queue_mode=queue,baseline_eligibility=eligibility,schedules=len(group),
            mean_baseline_ttc=float(values.mean()),mean_v6_transfer_ttc=float(costs.mean()),
            mean_sp=float(((values-costs)/costs*100).mean()),
            interpretation='baseline sensitivity versus frozen v6 actor evaluated in the same queue mode; not v7 training performance'))
    atomic(stage/'comparison_summary.json',dict(rows=summary,formal_v7_results=False))
    atomic(stage/'comparison_validation.json',dict(status='passed',schedules=3840,paired_instances=len(fingerprints),
        unchanged_v6_bridge_schedules=bridge,all_completed=True,independent_ttc_verified=True,
        source='frozen source_v7',gate_does_not_use_sp=True))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',required=True);main(p.parse_args().stage)
