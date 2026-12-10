"""Original Gaussian policy only; all decoder changes are inference-side."""
import argparse
import copy
import gzip
import hashlib
import json
import time
from collections import Counter

import formal_marginal_v48 as c
import train_eatp_full_main_v25 as w
import train_candidate_v32 as driver
from check_candidate_v32 import equal

torch,np=w.torch,w.np
CORE=w.legacy.prior.old.ORIGINAL_ACT
torch.set_num_threads(1)


def bank(name='z512'):
    return torch.tensor(c.read(c.STAGE/'noise_banks.json')[name],dtype=torch.float32)


def manual_select(raw,f,m,scale=1.):
    """Independent reconstruction of the frozen hard-MinMax plus tie formula."""
    valid=m>0;norm=m!=0
    x=(f[:,:,:3]*raw[:,:3,None].transpose(1,2)).sum(-1)
    lo=x.masked_fill(~norm,torch.inf).min(-1,keepdim=True).values
    hi=x.masked_fill(~norm,-torch.inf).max(-1,keepdim=True).values
    y=(x-lo)/(hi-lo+1e-12)
    y=torch.where(hi-lo<1e-6,1./norm.sum(-1,keepdim=True).clamp_min(1),y)
    score=((y+f[:,:,3])*scale).masked_fill(~valid,w.tm.MASKNEG)
    top=valid&(score==score.max(-1,keepdim=True).values)
    return x.masked_fill(~top,-torch.inf).argmax(-1)


def frequencies(raw,f,m,z,scale):
    valid=m[0]>0
    if int(valid.sum())==1:return valid.to(torch.float32)[None]
    n=len(z)
    ids=w.tm.select_candidate_indices('machine',raw+z,f.expand(n,-1,-1),m.expand(n,-1),scale)
    return torch.bincount(ids,minlength=f.shape[1]).to(torch.float32)[None]/n


def mode_choice(p,mean_choice):
    top=p[0]==p[0].max()
    return mean_choice if bool(top[mean_choice]) else int(p.argmax(-1))


def signature(*items):
    h=hashlib.sha256()
    for item in items:
        if item is None:h.update(b'none');continue
        a=np.asarray(item,dtype=np.float32);h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()


def load(seed,epoch):
    plan=c.verify();w.verify();ref=plan['models'][f'{seed}/{epoch}']
    agents=w.load_model(ref['path'],'pickup_prefix');w.sa.set_norm_training(False)
    assert all(a.action_dist=='gaussian' and a.actor.log_std is None and float(a.actor.std_value)==1. for a in agents.values())
    assert w.config.W_ADJ_VALUES==dict(task=5.,machine=1.,agv=5.)
    assert w.config.SCORE_AGG=='minmax' and w.config.SIGMOID_SCOPE=='task_only' and w.config.MACHINE_TIE_POLICY=='learned_pdr'
    return agents


class Observer:
    def __init__(self,agents,mode,ci,instance,rep=0):
        self.agents,self.mode=agents,mode
        self.z=bank();self.records=[];self.calls=Counter();self.changes=Counter();self.shadow=Counter()
        self.gen=torch.Generator().manual_seed(48000000+ci*10000+100*instance+rep)
        self.rep=rep

    def __enter__(self):
        self.previous=w.old.base.light_trace;w.old.base.light_trace=self
        return self

    def __exit__(self,*_):w.old.base.light_trace=self.previous

    def __call__(self,agent,state,feats,deterministic=False,mask=None,critic_state=None):
        assert deterministic
        env=w.legacy.prior.old.CheckedEnv.last
        record=dict(role=agent.name,input_sha256=signature(state,feats,mask,critic_state),clock=float(env.current_time))
        if agent.name!='machine':
            result=self.previous(agent,state,feats,deterministic,mask,critic_state)
        else:
            result=CORE(agent,state,feats,True,mask,critic_state)
            raw=torch.as_tensor(result[0],dtype=torch.float32)[None]
            f,m=agent._feats_tensor(feats,mask)
            with torch.no_grad():
                native=w.tm.select_candidate_indices('machine',raw,f,m,agent.logit_scale)
                assert int(native)==result[1]
                assert int(manual_select(raw,f,m,agent.logit_scale))==result[1]
                mean_choice=result[1];used=raw
                p=frequencies(raw,f,m,self.z,agent.logit_scale) if self.mode!='sample' else None
                modal=mode_choice(p,mean_choice) if p is not None else None
                chosen=mean_choice if self.mode=='mean' else modal
                if self.mode=='sample':
                    z=torch.randn(raw.shape,generator=self.gen)
                    used=raw+z
                    chosen=int(w.tm.select_candidate_indices('machine',used,f,m,agent.logit_scale))
                    record['sample_z']=z[0].tolist()
                assert bool(m[0,chosen]>0)
                result=(used[0].numpy(),chosen,0.,result[3])
                scores=w.tm.candidate_logits('machine',used,f,m,agent.logit_scale)
                top=(m>0)&(scores==scores.max(-1,keepdim=True).values)
            env.machine_choices+=1
            env.machine_ties+=int(int(top.sum())>1) if self.mode!='mode512' else int((p==p.max()).sum()>1)
            env.tie_choices_changed+=int(chosen!=int(scores.argmax(-1))) if self.mode!='mode512' else int(chosen!=int(p.argmax(-1)))
            key=f'{int((m>0).sum())}/{int((m!=0).sum())}'
            self.calls[key]+=1;self.changes[key]+=int(chosen!=mean_choice)
            if modal is not None:self.shadow[key]+=int(modal!=mean_choice)
            record.update(mean=raw[0].tolist(),features=f[0].tolist(),mask=m[0].tolist(),
                state=np.asarray(state,dtype=np.float32).tolist(),
                critic_state=None if critic_state is None else np.asarray(critic_state,dtype=np.float32).tolist(),
                probabilities=None if p is None else p[0].tolist(),mean_choice=mean_choice,mode512_choice=modal,stratum=key)
        record.update(index=int(result[1]),raw=np.asarray(result[0]).tolist(),value=float(result[3]))
        self.records.append(record)
        return result


def trace_path(seed,epoch,ci,instance,mode,rep):
    return c.dest(seed,epoch)/'traces'/f'c{ci}_i{instance}_{mode}_{rep}.json.gz'


def run_row(agents,seed,epoch,ci,instance,mode,rep=0):
    dest=c.dest(seed,epoch);dest.mkdir(parents=True,exist_ok=True)
    with (dest/'attempts.jsonl').open('a',encoding='utf8') as out:
        out.write(json.dumps(dict(case_index=ci,instance=instance,mode=mode,rep=rep,status='started'))+'\n')
    w.prepare('pickup_prefix',agents);w.sa.set_norm_training(False)
    before=copy.deepcopy(driver.capture(w,agents));rng=driver.rng(w)
    start=time.perf_counter();cpu=time.process_time()
    with Observer(agents,mode,ci,instance,rep) as obs:
        result=w.checked_episode(agents,c.CASES[ci],instance,training=False,collect=False)
    assert result[-1]['done'] and abs(result[0]-result[-1]['independent_ttc'])<1e-7
    equal(before,driver.capture(w,agents),torch,np);equal(rng,driver.rng(w),torch,np)
    path=trace_path(seed,epoch,ci,instance,mode,rep);path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.next.gz')
    with gzip.open(tmp,'wt',encoding='utf8') as out:json.dump(obs.records,out,separators=(',',':'))
    tmp.replace(path)
    return dict(seed=seed,epoch=epoch,case_index=ci,instance=instance,mode=mode,rep=rep,ttc=result[0],
        reward=result[-1]['reward_total'],decisions=result[1],done=True,workload_fingerprint=result[-1]['workload_fingerprint'],
        machine_calls=dict(obs.calls),machine_changes_vs_mean=dict(obs.changes),trace=str(path.relative_to(c.STAGE)),trace_sha256=c.sha(path),
        shadow_mode512_changes=dict(obs.shadow),
        wall_seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu,numeric_state_and_RNG_unchanged=True)


def check():
    c.verify();z=bank();audit=bank('z4096')
    rng=torch.get_rng_state().clone();npstate=np.random.get_state();checks=0;maximum=0.
    for seed in c.SEEDS:
        for epoch in c.EPOCHS:
            agents=load(seed,epoch);agent=agents['machine'];source=copy.deepcopy(driver.capture(w,agents))
            snapshots=c.read(c.OLD/'diagnosis/main/pickup_prefix'/f'seed_{seed}'/'snapshots.json')['rows']
            snaps=[s for s in snapshots if s['role']=='machine' and s['origin_epoch']==epoch]
            for snap in snaps[:4]:
                w.sa.set_norm_training(False)
                state=w.sa.get_norm('machine',len(snap['raw_state']))(np.asarray(snap['raw_state'],dtype=np.float32))
                with torch.no_grad():raw,std=agent.actor(torch.as_tensor(state)[None])
                assert bool((std==1).all())
                f=torch.tensor(snap['features'],dtype=torch.float32)[None];m=torch.tensor(snap['mask'],dtype=torch.float32)[None]
                vector=w.tm.select_candidate_indices('machine',raw+z,f.expand(512,-1,-1),m.expand(512,-1),agent.logit_scale)
                independent=manual_select(raw+z,f.expand(512,-1,-1),m.expand(512,-1),agent.logit_scale)
                assert torch.equal(vector,independent)
                serial=torch.tensor([int(w.tm.select_candidate_indices('machine',raw+zz[None],f,m,agent.logit_scale)) for zz in z])
                assert torch.equal(vector,serial)
                p=frequencies(raw,f,m,z,agent.logit_scale)
                assert float(p.sum())==1. and bool((p[m<=0]==0).all()) and bool(torch.isfinite(p).all())
                native=CORE(agent,state,f[0].numpy(),True,m[0].numpy(),None)
                assert native[1]==int(manual_select(raw,f,m,agent.logit_scale))
                assert mode_choice(torch.tensor([[.5,.5]]),1)==1
                checks+=512
            equal(source,driver.capture(w,agents),torch,np)
    # Invalid candidates, broken candidates in normalization, and forced actions.
    f=torch.tensor([[[1.,0.,.2,1.],[0.,1.,.8,0.],[.4,.5,.5,.4]]])
    raw=torch.tensor([[.2,-.1,.4]])
    for mask in [[1.,1.,1.],[1.,-1.,1.],[1.,0.,0.],[0.,1.,1.]]:
        m=torch.tensor([mask]);p=frequencies(raw,f,m,z,1.)
        assert float(p.sum())==1. and bool((p[m<=0]==0).all())
        assert torch.equal(w.tm.select_candidate_indices('machine',raw+z,f.expand(512,-1,-1),m.expand(512,-1),1.),manual_select(raw+z,f.expand(512,-1,-1),m.expand(512,-1),1.))
        checks+=512
    # Bank/selector operations themselves must not consume any global RNG.
    rng=torch.get_rng_state().clone();npstate=np.random.get_state()
    frequencies(raw,f,torch.ones(1,3),z,1.);frequencies(raw,f,torch.ones(1,3),audit,1.)
    assert torch.equal(torch.get_rng_state(),rng)
    assert all(np.array_equal(a,b) for a,b in zip(np.random.get_state(),npstate))
    c.verify();c.atomic(c.STAGE/'preflight.json',dict(status='passed',selector_checks=checks,original_Gaussian=True,
        serial_vectorized_and_independent_formula_equal=True,forced_broken_invalid_masks=True,modal_tie_rule=True,
        no_global_RNG_in_selector=True,models_unchanged=True,new_simulation_episodes=0,optimizer_steps=0))
    print('preflight passed',checks,flush=True)


def regress(seed,epoch):
    agents=load(seed,epoch);dest=c.dest(seed,epoch);dest.mkdir(parents=True,exist_ok=True)
    ref=c.read(c.read(c.STAGE/'plan.json')['models'][f'{seed}/{epoch}']['regression'])
    row=run_row(agents,seed,epoch,2,83000,'mean')
    assert abs(row['ttc']-ref['ttc'])<1e-7 and abs(row['reward']-ref['reward_total'])<1e-7
    assert row['workload_fingerprint']==ref['workload_fingerprint']
    c.atomic(dest/'regression.json',dict(status='passed',row=row,ttc_error=row['ttc']-ref['ttc'],reward_error=row['reward']-ref['reward_total']))
    print('regression passed',seed,epoch,flush=True)


def evaluate(seed,epoch):
    assert c.read(c.STAGE/'regression_gate.json')['status']=='passed'
    agents=load(seed,epoch);dest=c.dest(seed,epoch);dest.mkdir(parents=True,exist_ok=True)
    tasks=[(ci,i,mode,0) for ci in range(6) for i in c.INSTANCES for mode in ['mean','mode512']]
    if epoch==2000:tasks += [(ci,i,'sample',rep) for ci in range(6) for i in c.INSTANCES for rep in [1,2]]
    for j,(ci,i,mode,rep) in enumerate(tasks):
        path=dest/f'c{ci}_i{i}_{mode}_{rep}.json'
        if not path.exists():
            row=run_row(agents,seed,epoch,ci,i,mode,rep);c.atomic(path,row)
        c.atomic(dest/'progress.json',dict(completed=j+1,total=len(tasks),last_mode=mode))
        print(seed,epoch,j+1,'/',len(tasks),mode,flush=True)
    c.verify();c.atomic(dest/'complete.json',dict(status='complete',schedules=len(tasks),new_training_episodes=0,optimizer_steps=0))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['check','regress','evaluate'])
    parser.add_argument('--seed',type=int);parser.add_argument('--epoch',type=int)
    args=parser.parse_args()
    if args.command=='check':check()
    else:globals()[args.command](args.seed,args.epoch)
