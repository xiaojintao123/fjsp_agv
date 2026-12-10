"""Frozen original Gaussian policy with two explicitly gated action channels."""
import argparse
import gzip
import json
import time

import machine_sampling_gate_v50 as c
import run_formal_sampling_confirmation_v49 as state
import run_formal_marginal_v48 as base

w,torch,np=base.w,base.torch,base.np
torch.set_num_threads(1)


def policy(arm,mu,f,m,scale,z):
    scores=w.tm.candidate_logits('machine',mu,f,m,scale)
    top=(m>0)&(scores==scores.max(-1,keepdim=True).values)
    mean=int(w.tm.select_candidate_indices('machine',mu,f,m,scale))
    sampled=mu+z
    proposed=int(w.tm.select_candidate_indices('machine',sampled,f,m,scale))
    inside=bool(top[0,proposed])
    accepted=arm=='full' or (arm=='inside' and inside) or (arm=='outside' and not inside)
    actual=proposed if accepted else mean
    used=sampled if accepted else mu
    assert bool(m[0,actual]>0)
    if arm=='inside':assert bool(top[0,actual])
    if arm=='outside' and actual!=mean:assert not bool(top[0,actual])
    assert int(w.tm.select_candidate_indices('machine',used,f,m,scale))==actual
    return actual,used,mean,proposed,top,accepted


class Observer:
    def __init__(self,core,arm,ci,instance,rep):
        self.core,self.arm=core,arm;self.records=[]
        self.gen=torch.Generator().manual_seed(49000000+ci*10000+100*instance+rep)
    def __enter__(self):
        self.previous=w.old.base.light_trace;w.old.base.light_trace=self;return self
    def __exit__(self,*_):w.old.base.light_trace=self.previous
    def __call__(self,agent,obs,feats,deterministic=False,mask=None,critic_state=None):
        assert deterministic
        env=w.legacy.prior.old.CheckedEnv.last
        record=dict(role=agent.name,clock=float(env.current_time),input_sha256=base.signature(obs,feats,mask,critic_state))
        if agent.name!='machine':result=self.previous(agent,obs,feats,deterministic,mask,critic_state)
        else:
            native=self.core(agent,obs,feats,True,mask,critic_state)
            mu=torch.as_tensor(native[0],dtype=torch.float32)[None];f,m=agent._feats_tensor(feats,mask)
            z=torch.randn(mu.shape,generator=self.gen)
            with torch.no_grad():chosen,used,mean,proposed,top,accepted=policy(self.arm,mu,f,m,agent.logit_scale,z)
            assert mean==native[1]
            result=(used[0].numpy(),chosen,0.,native[3])
            with torch.no_grad():
                score=w.tm.candidate_logits('machine',used,f,m,agent.logit_scale)
                tied=(m>0)&(score==score.max(-1,keepdim=True).values)
            env.machine_choices+=1;env.machine_ties+=int(int(tied.sum())>1)
            env.tie_choices_changed+=int(chosen!=int(score.argmax(-1)))
            record.update(state=np.asarray(obs,dtype=np.float32).tolist(),
                critic_state=None if critic_state is None else np.asarray(critic_state,dtype=np.float32).tolist(),
                features=f[0].tolist(),mask=m[0].tolist(),mu=mu[0].tolist(),z=z[0].tolist(),
                used=used[0].tolist(),mean_choice=mean,sampled_choice=proposed,mean_top=top[0].tolist(),
                accepted=accepted,logit_scale=agent.logit_scale,
                stratum=f'{int((m>0).sum())}/{int((m!=0).sum())}')
        record.update(index=int(result[1]),raw=np.asarray(result[0]).tolist(),value=float(result[3]))
        self.records.append(record);return result


def row(agents,core,arm,seed,ci,instance,rep):
    folder=c.dest(arm,seed);folder.mkdir(parents=True,exist_ok=True)
    with (folder/'attempts.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(dict(case_index=ci,instance=instance,rep=rep,status='started'))+'\n')
    w.prepare('pickup_prefix',agents);w.sa.set_norm_training(False)
    before=state.signature(state.capture(w,agents),torch,np);rng=state.rng(w);start=time.perf_counter()
    try:
        with Observer(core,arm,ci,instance,rep) as observer:
            result=w.checked_episode(agents,c.CASES[ci],instance,training=False,collect=False)
        assert result[-1]['done'] and abs(result[0]-result[-1]['independent_ttc'])<1e-7
        assert before==state.signature(state.capture(w,agents),torch,np)
    finally:state.restore_rng(w,rng)
    path=folder/'traces'/f'c{ci}_i{instance}_r{rep}.json.gz';path.parent.mkdir(exist_ok=True)
    temporary=path.with_suffix('.next.gz')
    with gzip.open(temporary,'wt',encoding='utf8') as f:json.dump(observer.records,f,separators=(',',':'))
    temporary.replace(path)
    return dict(arm=arm,seed=seed,case_index=ci,instance=instance,rep=rep,ttc=result[0],reward=result[-1]['reward_total'],
        independent_ttc=result[-1]['independent_ttc'],done=True,decisions=result[1],
        workload_fingerprint=result[-1]['workload_fingerprint'],trace=str(path.relative_to(c.STAGE)),trace_sha256=c.sha(path),
        model_state_unchanged=True,global_rng_restored=True,state_signature=before,wall_seconds=time.perf_counter()-start,cached=False)


def machines(row):
    path=c.STAGE/row['trace']
    if row.get('cached'):path=row['trace']
    with gzip.open(path,'rt',encoding='utf8') as f:rr=json.load(f)
    return [r for r in rr if r.get('role','machine')=='machine']


def check():
    c.verify();_,agents,core=state.load('main',90)
    rng=state.signature(state.rng(w),torch,np);checks=0
    f=torch.tensor([[[1.,0.,.2,0.],[0.,1.,.8,1.],[.4,.5,.5,.4]]]);mu=torch.tensor([[.2,-.1,.4]])
    gen=torch.Generator().manual_seed(500050)
    for mask in [[1.,1.,1.],[1.,-1.,1.],[1.,0.,0.],[0.,1.,1.]]:
        m=torch.tensor([mask])
        for _ in range(64):
            z=torch.randn(mu.shape,generator=gen)
            for arm in c.ARMS:
                actual,used,mean,g,top,accepted=policy(arm,mu,f,m,agents['machine'].logit_scale,z)
                assert mean==int(base.manual_select(mu,f,m,agents['machine'].logit_scale))
                assert g==int(base.manual_select(mu+z,f,m,agents['machine'].logit_scale))
                assert actual==int(base.manual_select(used,f,m,agents['machine'].logit_scale))
                if arm=='mean':assert actual==mean
                if arm=='full':assert actual==g
                checks+=1
    saved_checks=0
    for r in c.cache_rows():
        if r['arm']!='full':continue
        rr=machines(r)
        for j in sorted(set([0,len(rr)//2,len(rr)-1])):
            x=rr[j];mu=torch.tensor([x['mu']]);f=torch.tensor([x['features']]);m=torch.tensor([x['mask']]);z=torch.tensor([x['z']])
            actual,*_=policy('full',mu,f,m,x['logit_scale'],z);assert actual==x['index']
            for arm in ['inside','outside']:policy(arm,mu,f,m,x['logit_scale'],z)
            saved_checks+=1
    assert rng==state.signature(state.rng(w),torch,np)
    c.verify();c.atomic(c.STAGE/'preflight.json',dict(status='passed',synthetic_gate_checks=checks,saved_state_checks=saved_checks,
        native_full_mean_and_independent_selector_equal=True,inside_never_leaves_mean_top=True,
        outside_changes_only_outside_mean_top=True,no_global_RNG_consumption=True,additional_physical_schedules=0,optimizer_steps=0))
    print('preflight passed',checks,saved_checks,flush=True)


def execute(command,arm,seed):
    c.verify();_,agents,core=state.load('main',seed);folder=c.dest(arm,seed);folder.mkdir(parents=True,exist_ok=True)
    if command=='regress':
        rep=0 if arm=='mean' else 1
        expected=next(r for r in c.cache_rows() if r['arm']==arm and r['seed']==seed and r['case_index']==0 and r['instance']==151101 and r['rep']==rep)
        actual=row(agents,core,arm,seed,0,151101,rep)
        assert abs(actual['ttc']-expected['ttc'])<1e-7 and abs(actual['reward']-expected['reward'])<1e-7
        assert actual['workload_fingerprint']==expected['workload_fingerprint']
        aa,bb=machines(actual),machines(expected);assert len(aa)==len(bb)
        for x,y in zip(aa,bb):
            for k in ['state','critic_state','features','mask','mu','used','index','mean_choice']:assert x[k]==y[k],k
            if arm=='full':assert x['z']==y['z']
        c.atomic(folder/'regression.json',dict(status='passed',row=actual,machine_records_exact=len(aa)))
        print('regression passed',arm,seed,flush=True);return
    assert c.read(c.STAGE/'regression_gate.json')['status']=='passed' and arm in ['inside','outside']
    tasks=[(ci,i,r) for ci in range(6) for i in c.INSTANCES for r in [1,2,3]]
    for j,(ci,i,rep) in enumerate(tasks):
        target=folder/f'c{ci}_i{i}_r{rep}.json'
        if not target.exists():c.atomic(target,row(agents,core,arm,seed,ci,i,rep))
        c.atomic(folder/'progress.json',dict(completed=j+1,total=len(tasks),arm=arm,seed=seed))
        print(arm,seed,j+1,'/',len(tasks),flush=True)
    c.verify();c.atomic(folder/'complete.json',dict(status='complete',schedules=54,new_training_episodes=0,optimizer_steps=0))


def audit(seed):
    c.verify();_,agents,core=state.load('main',seed);actions=actorchecks=0
    for arm in ['inside','outside']:
        for path in sorted(c.dest(arm,seed).glob('c*_i*_r*.json')):
            r=c.read(path);trace=c.STAGE/r['trace'];assert c.sha(trace)==r['trace_sha256'];rr=machines(r)
            gen=torch.Generator().manual_seed(49000000+r['case_index']*10000+100*r['instance']+r['rep'])
            groups={}
            for x in rr:
                z=torch.randn((1,3),generator=gen)[0]
                torch.testing.assert_close(z,torch.tensor(x['z']),rtol=0,atol=0)
                groups.setdefault(len(x['mask']),[]).append(x)
            for group in groups.values():
                for start in range(0,len(group),1024):
                    batch=group[start:start+1024];mu=torch.tensor([x['mu'] for x in batch]);z=torch.tensor([x['z'] for x in batch])
                    f=torch.tensor([x['features'] for x in batch]);m=torch.tensor([x['mask'] for x in batch]);valid=m>0;normal=m!=0
                    scorex=(f[:,:,:3]*mu[:,None,:]).sum(-1)
                    lo=scorex.masked_fill(~normal,torch.inf).min(1,keepdim=True).values
                    hi=scorex.masked_fill(~normal,-torch.inf).max(1,keepdim=True).values
                    y=(scorex-lo)/(hi-lo+1e-12);y=torch.where(hi-lo<1e-6,normal.sum(1,keepdim=True).clamp_min(1).float().reciprocal(),y)
                    score=((y+f[:,:,3])*agents['machine'].logit_scale).masked_fill(~valid,-1e9)
                    top=valid&(score==score.max(1,keepdim=True).values)
                    means=base.manual_select(mu,f,m,agents['machine'].logit_scale)
                    proposed=base.manual_select(mu+z,f,m,agents['machine'].logit_scale)
                    inside=top.gather(1,proposed[:,None]).squeeze(1)
                    accept=inside if arm=='inside' else ~inside
                    expected=torch.where(accept,proposed,means)
                    assert expected.tolist()==[x['index'] for x in batch]
                    assert means.tolist()==[x['mean_choice'] for x in batch] and proposed.tolist()==[x['sampled_choice'] for x in batch]
                    assert top.tolist()==[x['mean_top'] for x in batch]
                    assert accept.tolist()==[x['accepted'] for x in batch]
                    torch.testing.assert_close(torch.where(accept[:,None],mu+z,mu),torch.tensor([x['used'] for x in batch]),rtol=0,atol=0)
            for j in sorted(set([0,len(rr)//2,len(rr)-1])):
                x=rr[j]
                with torch.no_grad():mu=agents['machine'].actor(torch.tensor([x['state']],dtype=torch.float32))[0]
                torch.testing.assert_close(mu[0],torch.tensor(x['mu']),rtol=0,atol=0);actorchecks+=1
            actions+=len(rr)
    c.verify();c.atomic(c.STAGE/'audits'/f'seed_{seed}.json',dict(status='passed',seed=seed,schedules=108,action_records=actions,
        source_actor_checks=actorchecks,new_simulation_episodes=0,optimizer_steps=0))
    print('audit passed',seed,actions,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['check','regress','evaluate','audit']);p.add_argument('--arm',choices=c.ARMS);p.add_argument('--seed',type=int)
    a=p.parse_args()
    if a.command=='check':check()
    elif a.command=='audit':audit(a.seed)
    else:execute(a.command,a.arm,a.seed)
