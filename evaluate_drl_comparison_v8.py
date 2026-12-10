"""Paired formal comparison after training; tests never select checkpoints."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
import torch
import diagnose_v8_breakdown_ms as d

def hash_path(folder):
    h=hashlib.sha256()
    for path in sorted(Path(folder).glob('*')):
        if path.is_file():h.update(path.name.encode());h.update(path.read_bytes())
    return h.hexdigest()

def load_ppo(method,folder):
    if method=='Luo':import v8_luo_adapter as adapter
    else:import v8_lei_adapter as adapter
    adapter.install();adapter.ex.prepare()
    folder=Path(folder);record=d.read(folder/'caliber.json')
    assert record['COMPARISON_METHOD']==method and record['ADAPTER_HASH']==adapter.ADAPTER_HASH
    d.config.apply_saved_caliber(str(folder))
    dims=adapter.sa.get_state_dims()
    agents={role:adapter.tm.PPOAgent(dims[role],adapter.sa.CAND_W_DIM[role],name=role) for role in adapter.ex.ROLES}
    for role,agent in agents.items():
        agent.actor.load_state_dict(torch.load(folder/f'{role}_actor.pth',map_location='cpu',weights_only=True));agent.actor.eval()
        agent.critic.load_state_dict(torch.load(folder/f'{role}_critic.pth',map_location='cpu',weights_only=True));agent.critic.eval()
        training=torch.load(folder/f'{role}_training.pth',map_location='cpu',weights_only=False)
        agent.popart.rms.__dict__.update(training['popart']);agent.noise=training['noise']
    normal=torch.load(folder/'state_norm.pth',map_location='cpu',weights_only=False)
    assert normal['dims']==dims
    adapter.sa.load_state_norm(normal['norm']);adapter.sa.set_norm_training(False)
    return adapter,agents,record

def evaluate(method,family,model=None,output=None,preflight=False):
    base=d.STAGE/'comparison'/method/family/'seed_50'
    model=Path(model or (base/'best' if method in ('Luo','Lei') else base/'best.pth'))
    out=Path(output or d.STAGE/'comparison_evaluation'/method/family);out.mkdir(parents=True,exist_ok=True)
    d.runner.ex.prepare();main=d.read(d.V8/'results'/family/'results.json')
    d.configure(family,main['cases'][0])
    if method in ('Luo','Lei'):
        adapter,agents,record=load_ppo(method,model);fingerprint=hash_path(model)
        def one(case,seed,repeat):
            d.configure(family,case);d.config.EVALUATION_FUZZY_SEED=seed+1000000*repeat
            if method=='Luo':adapter.tm.ShopEnv=d.TraceEnv
            r=adapter.tm.collect_episode(agents['task'],agents['machine'],agents['agv'],seed=seed,training=False,collect=False)
            env=d.TraceEnv.last
            assert r[-1]['done'] and all(j.completed and j.location=='finished' for j in env.jobs)
            cost=sum(j.weight*max(0.,j.completion_time-j.due_date) for j in env.jobs)
            np.testing.assert_allclose(cost,r[0],rtol=0,atol=1e-7)
            return dict(ttc=cost,done=True,decisions=r[1],fingerprint=env.signature)
    else:
        import v8_offpolicy_comparators as adapter
        learner,saved=adapter.load(method,family,model);record=saved['spec'];fingerprint=hashlib.sha256(model.read_bytes()).hexdigest()
        def one(case,seed,repeat):return adapter.episode(learner,family,case,seed,repeat=repeat)
    assert record.get('FAMILY',record.get('family'))==family
    if not preflight:
        assert record.get('SEED',record.get('seed'))==50 and record.get('EPISODES',record.get('episodes'))==2000
    norms_before={k:{key:np.array(value).copy() for key,value in state.items()} for k,state in d.sa.state_norm_state_dict().items()}
    cases=main['cases'][:1] if preflight else main['cases']
    seeds=main['test_seeds'][:1] if preflight else main['test_seeds']
    repeats=1 if preflight else main['repetitions'];values=[]
    for ci,case in enumerate(cases):
        path=out/f'case_{ci}.json'
        if path.exists() and not preflight:
            old=d.read(path);assert old['checkpoint_hash']==fingerprint and old['case']==case and old['seeds']==seeds and old['repeats']==repeats
            current=old['rows']
        else:
            current=[]
            for seed in seeds:
                rows=[]
                for repeat in range(repeats):
                    row=one(case,seed,repeat)
                    d.configure(family,case);d.config.EVALUATION_FUZZY_SEED=seed+1000000*repeat
                    ref=d.TraceEnv(seed=seed);ref.reset()
                    assert row['fingerprint']==ref.signature
                    assert np.isfinite(row['ttc']) and row['done']
                    rows.append(row)
                current.append(rows)
            d.atomic(path,dict(checkpoint_hash=fingerprint,case=case,seeds=seeds,repeats=repeats,rows=current))
        values.append([[r['ttc'] for r in rows] for rows in current])
        d.atomic(out/'progress.json',dict(status='evaluating',completed=sum(np.asarray(v).size for v in values),total=len(cases)*len(seeds)*repeats))
        print(f'{method} {family} evaluation case {ci+1}/{len(cases)} complete',flush=True)
    y=np.asarray(values);mean=y.mean(axis=-1)
    x=np.asarray(main['models']['50']['ttc'])[:len(cases),:len(seeds)]
    sp=(mean-x)/x*100
    norms_after=d.sa.state_norm_state_dict()
    assert norms_before.keys()==norms_after.keys()
    for k,state in norms_before.items():
        for key,value in state.items():np.testing.assert_array_equal(value,norms_after[k][key])
    result=dict(status='complete',method=method,family=family,checkpoint_hash=fingerprint,model_record=record,
        cases=cases,test_seeds=seeds,repeats=repeats,ttc_repeats=y.tolist(),ttc=mean.tolist(),main_ttc=x.tolist(),
        sp=sp.tolist(),mean_sp=float(sp.mean()),std_sp=float(sp.std()),mean_ttc=float(mean.mean()),
        complete_schedules=y.size,paired_instance_fingerprints_checked=True,independent_ttc_checked=True,
        local_definitions=True,preflight=preflight,evaluation_normalizers_frozen=True)
    d.atomic(out/'results.json',result);d.atomic(out/'progress.json',dict(status='complete',completed=y.size,total=y.size))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--method',choices=['Luo','Park','Li','Lei'],required=True)
    p.add_argument('--family',choices=['nominal','breakdown','rework','transport'],default='nominal')
    p.add_argument('--model',type=Path);p.add_argument('--output',type=Path);p.add_argument('--preflight',action='store_true');a=p.parse_args()
    evaluate(a.method,a.family,a.model,a.output,a.preflight)
