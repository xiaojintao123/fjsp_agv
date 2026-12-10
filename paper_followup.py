"""Frozen nominal-source experiments: decoder and reward ablations."""
from pathlib import Path
import os,sys,json,argparse,time,subprocess
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'experiments/paper_followup_20261028'
SOURCE=OUT/'nominal_source'
OLD=ROOT/'experiments/corrected_20261028'
sys.path.insert(0,str(SOURCE))
import numpy as np
import corrected_experiment as ce
from _tab3_ablation import make_instances

CONDITIONS=[('X',()),('Sigmoid',('sigmoid',)),('TS',('ts',)),('MS',('ms',)),('AS',('as',))]

def decoder(seed):
    ce.configure(); agents=ce.load(OLD/f'seed_{seed}/best')
    cases=make_instances(20); data={name:[] for name,_ in CONDITIONS}
    for case in cases:
        ce.config.apply_disturbance(jnew=case['jnew'],ddth=case['ddth'],utilization=case['u'],
                                    breakdown=False,rework=False,transport=False)
        for name,flags in CONDITIONS:
            ce.sa.set_ablations(flags)
            r=ce.tm.collect_episode(agents['task'],agents['machine'],agents['agv'],seed=case['seed'],training=False,collect=False)
            data[name].append(dict(ttc=r[0] if np.isfinite(r[0]) else None,done=r[-1]['done'],decisions=r[1]))
        ce.sa.set_ablations(())
        print(f'decoder seed={seed} case={case["name"]}/20',flush=True)
    result=dict(seed=seed,source_hash=ce.source_hash(),candidate_pool='full',cases=cases,results=data,summary={})
    for name,_ in CONDITIONS[1:]:
        ok=[x['done'] and y['done'] for x,y in zip(data['X'],data[name])]
        sp=[(y['ttc']-x['ttc'])/x['ttc']*100 for x,y,valid in zip(data['X'],data[name],ok) if valid]
        result['summary'][name]=dict(valid_pairs=sum(ok),total=20,mean_sp=float(np.mean(sp)) if sp else None,
                                    std_sp=float(np.std(sp)) if sp else None)
    ce.atomic_json(OUT/f'table_iii_seed_{seed}.json',result)

def alpha_train(seed):
    ce.OUT=OUT/'reward_alpha0'
    ce.config.ALPHA_IDLE=ce.tm.ALPHA_IDLE=0.0
    ce.train(seed,600,100)

def reward_eval(seed):
    ce.configure(); result=dict(seed=seed,cases=make_instances(30,seed=19),results={})
    # Keep reward cases distinct from decoder cases and model-selection instances.
    for i,c in enumerate(result['cases']):c['seed']=50001+i
    for alpha,md in [(10,OLD/f'seed_{seed}/best'),(0,OUT/f'reward_alpha0/seed_{seed}/best')]:
        agents=ce.load(md);rows=[]
        for c in result['cases']:
            ce.config.apply_disturbance(jnew=c['jnew'],ddth=c['ddth'],utilization=c['u'],breakdown=False,rework=False,transport=False)
            r=ce.tm.collect_episode(agents['task'],agents['machine'],agents['agv'],seed=c['seed'],training=False,collect=False)
            if not r[-1]['done']:raise RuntimeError('Reward evaluation did not finish')
            rows.append(r[0])
        result['results'][str(alpha)]=rows
    a=np.array(result['results']['10']);b=np.array(result['results']['0'])
    result['sp']=((b-a)/a*100).tolist()
    ce.atomic_json(OUT/f'reward_eval_seed_{seed}.json',result)

def pipeline():
    OUT.mkdir(exist_ok=True)
    for mode in ('decoder','alpha_train','reward_eval'):
        workers=[]
        for seed in range(50,55):
            log=(OUT/f'{mode}_{seed}.log').open('w',encoding='utf8')
            p=subprocess.Popen([sys.executable,'-u',__file__,mode,'--seed',str(seed)],cwd=ROOT,
                stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            workers.append((p,log))
        while any(p.poll() is None for p,_ in workers):time.sleep(10)
        for p,log in workers:
            log.close()
            if p.returncode:raise RuntimeError(f'{mode} worker failed; inspect logs')
        ce.atomic_json(OUT/'nominal_status.json',dict(status='running',completed_stage=mode))
        print(f'{mode} completed',flush=True)
    ce.atomic_json(OUT/'nominal_status.json',dict(status='complete'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['pipeline','decoder','alpha_train','reward_eval']);p.add_argument('--seed',type=int,default=50)
    a=p.parse_args()
    if a.mode=='pipeline':pipeline()
    else:globals()[a.mode](a.seed)
