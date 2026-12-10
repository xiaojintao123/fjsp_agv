"""Post-hoc stratification of already-replayed stochastic training caches."""
import argparse
import csv
import gzip
import json
from pathlib import Path
from statistics import mean
from math import sqrt

from .atomic_io import atomic_json
from .paired_common import digest


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))


def lines(p):
    with gzip.open(p,'rt',encoding='utf-8') as f:
        for line in f:yield json.loads(line)


def stats(rows):
    if not rows:return {'n':0}
    a=[r['advantage'] for r in rows];d=[r['task_logp_delta'] for r in rows]
    am,dm=mean(a),mean(d);den=sqrt(sum((x-am)**2 for x in a)*sum((x-dm)**2 for x in d))
    informative=[r for r in rows if abs(r['advantage'])>1e-6 and abs(r['task_logp_delta'])>1e-8]
    return {'n':len(rows),'mean_advantage':am,'mean_task_logp_delta':dm,
            'advantage_logp_delta_correlation':sum((x-am)*(y-dm) for x,y in zip(a,d))/den if den>1e-15 else None,
            'sign_informative_n':len(informative),
            'advantage_aligned_fraction':mean(float(r['advantage']*r['task_logp_delta']>0) for r in informative) if informative else None}


def run(root):
    root=Path(root).resolve();p=read(root/'plan.json');parent=Path(read(Path(p['previous'])/'plan.json')['previous_diagnosis'])
    prior=read(parent/'plan.json');jobs=[]
    for w in prior['windows']:
        for e in w['replays']:
            stem=f"s{w['seed']}_e{e['episode']:03d}"
            paths={k:parent/'credit'/f'{stem}_{k}.jsonl.gz' for k in ('cache','signals')}
            jobs.append({'seed':w['seed'],'episode':e['episode'],'files':{k:str(v) for k,v in paths.items()},
                         'sha256':{k:digest(v) for k,v in paths.items()},'prior_replay_record':str(parent/'credit'/f'{stem}.json')})
    path=root/'posthoc_training_credit_plan.json'
    plan={'purpose':'Post-hoc read-only check of actual committed updates, all4segments x allorders; not a new rollout or an independent validation',
          'source_diagnosis':str(parent),'jobs':jobs,'segments':p['segments'],'orders':['ALL','N01','N02','U01'],
          'inclusion':'Every cached decision with more than1eligible task. Preserve every segment/order group and each episode, no outcome-selected samples.',
          'limitation':'Displacement includes4PPO epochs and inherited Adam moments. Per-state logp need not follow that state advantage under shared parameters; correlation is descriptive, not proof of bug or causal TTC.',
          'optimizer_steps':0,'new_training_episodes':0}
    if path.exists() and read(path)!=plan:raise ValueError('Posthoc frozen input plan differs')
    if not path.exists():atomic_json(path,plan)
    by_episode=[];pooled={};decisions=0
    for job in jobs:
        for k,f in job['files'].items():
            if digest(f)!=job['sha256'][k]:raise ValueError('Replayed cache changed')
        original=read(job['prior_replay_record'])
        if not original['model_and_optimizer_unchanged'] or not original['original_record_reproduced']:raise ValueError('Source replay unverified')
        groups={};count=0
        cache=iter(lines(job['files']['cache']));signal=iter(lines(job['files']['signals']))
        while True:
            c=next(cache,None);s=next(signal,None)
            if c is None or s is None:
                if c is not None or s is not None:raise ValueError('Cache/signal coverage differs')
                break
            d=c['decision']
            if s['index']!=count or s['task']!=d['task_id'] or s['reward']!=c['reward'] or s['time_features']!=d['global_state']:raise ValueError('Cache/signal identity differs')
            count+=1
            if sum(d['task_mask'])<=1:continue
            q=next(q['id'] for q in p['segments'] if s['index']>=q['start'] and (q['end'] is None or s['index']<q['end']))
            oid=s['task'].split('/')[0]
            for order in ('ALL',oid):
                groups.setdefault((q,order),[]).append(s);pooled.setdefault((job['seed'],q,order),[]).append(s)
        if count!=original['cache']['decisions']:raise ValueError('Existing episode count differs')
        decisions+=count
        for q in p['segments']:
            for order in plan['orders']:
                by_episode.append({'seed':job['seed'],'episode':job['episode'],'segment':q['id'],'order':order,**stats(groups.get((q['id'],order),[]))})
    summary=[]
    for w in p['windows']:
        for q in p['segments']:
            for order in plan['orders']:
                summary.append({'seed':w['seed'],'segment':q['id'],'order':order,**stats(pooled.get((w['seed'],q['id'],order),[]))})
    result={'posthoc':True,'source_trajectories':15,'source_decisions':decisions,'summary':summary,'by_episode':by_episode,
            'optimizer_steps':0,'new_training_episodes':0,'limitations':plan['limitation']}
    atomic_json(root/'training_credit_by_segment.json',result)
    nonempty=[r for r in summary if r['n']]
    with (root/'training_credit_by_segment.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(nonempty[0]));writer.writeheader();writer.writerows(nonempty)
    print(json.dumps({'trajectories':15,'decisions':decisions,'segment2_ALL':[r for r in summary if r['segment']==2 and r['order']=='ALL'],
                      'segment2_N02':[r for r in summary if r['segment']==2 and r['order']=='N02']}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');run(p.parse_args().root)
