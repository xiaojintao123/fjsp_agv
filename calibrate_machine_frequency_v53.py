"""Frequency calibration from frozen reference actions; never uses TTC."""
import collections
import gzip
import json
import machine_tie_confirmation_v51 as source

def build():
    source.verify();source.prior.verify()
    cells=collections.defaultdict(lambda:dict(eligible=0,changes=0,machine_calls=0))
    geometry=collections.defaultdict(lambda:dict(eligible=0,changes=0));refs=[];schedules=[]
    paths=sorted((source.STAGE/'results/main/inside').glob('seed_*/c*_i*_r*.json'));assert len(paths)==270
    for path in paths:
        row=source.read(path);trace=source.STAGE/row['trace'];assert source.sha(trace)==row['trace_sha256']
        refs.append(dict(path=str(path),sha256=source.sha(path),trace=str(trace),trace_sha256=row['trace_sha256']))
        with gzip.open(trace,'rt',encoding='utf8') as f:records=json.load(f)
        local=dict(seed=row['seed'],case_index=row['case_index'],instance=row['instance'],stream=row['rep'],machine_calls=0,eligible=0,changes=0)
        k=f"{row['seed']}/{row['case_index']}";cell=cells[k]
        for x in records:
            if x['role']!='machine':continue
            cell['machine_calls']+=1;local['machine_calls']+=1
            assert x['mean_top'][x['index']] and x['mean_top'][x['mean_choice']]
            if sum(x['mean_top'])<2:assert x['index']==x['mean_choice'];continue
            changed=int(x['index']!=x['mean_choice']);cell['eligible']+=1;cell['changes']+=changed
            local['eligible']+=1;local['changes']+=changed
            g=f"{k}/{sum(a>0 for a in x['mask'])}/{sum(a!=0 for a in x['mask'])}/{sum(x['mean_top'])}"
            geometry[g]['eligible']+=1;geometry[g]['changes']+=changed
        schedules.append(local)
    def rate(x):return dict(**x,rate=x['changes']/x['eligible'])
    groups={k:rate(v) for k,v in sorted(cells.items())};by_source={}
    for seed in source.SEEDS:
        cc=[v for k,v in groups.items() if k.startswith(f'{seed}/')]
        by_source[str(seed)]=rate({f:sum(x[f] for x in cc) for f in ['eligible','changes','machine_calls']})
    total=rate({f:sum(x[f] for x in groups.values()) for f in ['eligible','changes','machine_calls']})
    assert total['eligible']==90010 and total['changes']==12925 and total['machine_calls']==360893
    return dict(status='frozen_reference_action_calibration',definition='P(executed index differs from current original mean choice | original mean top set has at least two candidates). Uses original inside trajectories,not original mean-state analytic approximation.',
        ttc_used=False,source_schedules=270,global_counts=total,source_counts=by_source,source_case_counts=groups,
        geometry_counts={k:rate(v) for k,v in sorted(geometry.items())},per_schedule=schedules,source_rows=refs,
        new_simulation_episodes=0,new_training_episodes=0,optimizer_steps=0)

if __name__=='__main__':print(json.dumps(build(),ensure_ascii=False))
