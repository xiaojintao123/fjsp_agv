"""Inference-only fixed-rate tie rules with isolated common action noise."""
import argparse
import gzip
import json
import math
import time
import machine_frequency_matching_v53 as c
import run_machine_tie_rule_ablation_v52 as legacy

w,torch,np,state=legacy.w,legacy.torch,legacy.np,legacy.state
torch.set_num_threads(1)

def uniforms(z):return tuple(.5*math.erfc(-float(z[0,j])/math.sqrt(2.)) for j in [0,1])
def policy(arm,mu,f,m,scale,z,p=None):
    if arm in ['mean','inside']:return legacy.policy(arm,mu,f,m,scale,z)
    assert arm in c.ARMS and p is not None and 0<=p<=1
    scores=w.tm.candidate_logits('machine',mu,f,m,scale);top=(m>0)&(scores==scores.max(-1,keepdim=True).values)
    mean=int(w.tm.select_candidate_indices('machine',mu,f,m,scale));others=[j for j in torch.where(top[0])[0].tolist() if j!=mean]
    u,v=uniforms(z);chosen=mean
    if others and u<p:chosen=others[min(len(others)-1,int(v*len(others)))]
    assert bool(top[0,chosen]);return chosen,mu,mean,chosen,top,True,u

class Observer(legacy.Observer):
    def __init__(self,core,arm,seed,ci,instance,rep):
        super().__init__(core,arm,ci,instance,rep)
        self.p=c.probability(c.read(c.STAGE/'calibration.json'),arm,seed,ci) if arm in c.ARMS else None
    def __call__(self,agent,obs,feats,deterministic=False,mask=None,critic_state=None):
        assert deterministic;env=w.legacy.prior.old.CheckedEnv.last
        record=dict(role=agent.name,clock=float(env.current_time),input_sha256=legacy.kernel.base.signature(obs,feats,mask,critic_state))
        if agent.name!='machine':result=self.previous(agent,obs,feats,deterministic,mask,critic_state)
        else:
            native=self.core(agent,obs,feats,True,mask,critic_state)
            mu=torch.as_tensor(native[0],dtype=torch.float32)[None];f,m=agent._feats_tensor(feats,mask);z=torch.randn(mu.shape,generator=self.gen)
            with torch.no_grad():chosen,used,mean,proposed,top,accepted,u=policy(self.arm,mu,f,m,agent.logit_scale,z,self.p)
            assert mean==native[1];result=(used[0].numpy(),chosen,0.,native[3])
            with torch.no_grad():
                score=w.tm.candidate_logits('machine',used,f,m,agent.logit_scale);tied=(m>0)&(score==score.max(-1,keepdim=True).values)
            env.machine_choices+=1;env.machine_ties+=int(int(tied.sum())>1);env.tie_choices_changed+=int(chosen!=int(score.argmax(-1)))
            record.update(state=np.asarray(obs,dtype=np.float32).tolist(),critic_state=None if critic_state is None else np.asarray(critic_state,dtype=np.float32).tolist(),
                features=f[0].tolist(),mask=m[0].tolist(),mu=mu[0].tolist(),z=z[0].tolist(),used=used[0].tolist(),mean_choice=mean,sampled_choice=proposed,
                mean_top=top[0].tolist(),accepted=accepted,logit_scale=agent.logit_scale,stratum=f'{int((m>0).sum())}/{int((m!=0).sum())}')
            if self.arm in c.ARMS:record.update(proposal_kind=self.arm,uniform_u=u,alternative_u=uniforms(z)[1],flip_probability=self.p,eligible_tie=int(top.sum())>1)
        record.update(index=int(result[1]),raw=np.asarray(result[0]).tolist(),value=float(result[3]));self.records.append(record);return result

def load(seed):
    c.verify();agents,core=legacy.load(seed);torch.set_num_threads(1);return agents,core
def row(agents,core,arm,seed,ci,instance,rep):
    folder=c.dest(arm,seed);folder.mkdir(parents=True,exist_ok=True)
    with (folder/'attempts.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(dict(case_index=ci,instance=instance,rep=rep,status='started'))+'\n')
    w.prepare('pickup_prefix',agents);w.sa.set_norm_training(False)
    before=state.signature(state.capture(w,agents),torch,np);rng=state.rng(w);started=time.perf_counter()
    try:
        with Observer(core,arm,seed,ci,instance,rep) as obs:result=w.checked_episode(agents,c.CASES[ci],instance,training=False,collect=False)
        assert result[-1]['done'] and abs(result[0]-result[-1]['independent_ttc'])<1e-7
        assert before==state.signature(state.capture(w,agents),torch,np)
    finally:state.restore_rng(w,rng)
    assert state.signature(rng,torch,np)==state.signature(state.rng(w),torch,np)
    path=folder/'traces'/f'c{ci}_i{instance}_r{rep}.json.gz';path.parent.mkdir(exist_ok=True);tmp=path.with_suffix('.next.gz')
    with gzip.open(tmp,'wt',encoding='utf8') as f:json.dump(obs.records,f,separators=(',',':'))
    tmp.replace(path)
    rr=[x for x in obs.records if x['role']=='machine'];geometry={}
    frequency=dict(machine_calls=len(rr),eligible=0,changes=0)
    for x in rr:
        if sum(x['mean_top'])<2:continue
        changed=int(x['index']!=x['mean_choice']);frequency['eligible']+=1;frequency['changes']+=changed
        key=f"{sum(a>0 for a in x['mask'])}/{sum(a!=0 for a in x['mask'])}/{sum(x['mean_top'])}"
        cell=geometry.setdefault(key,dict(eligible=0,changes=0));cell['eligible']+=1;cell['changes']+=changed
    return dict(method='main',arm=arm,seed=seed,case_index=ci,instance=instance,rep=rep,ttc=result[0],reward=result[-1]['reward_total'],independent_ttc=result[-1]['independent_ttc'],done=True,
        decisions=result[1],workload_fingerprint=result[-1]['workload_fingerprint'],model_state_unchanged=True,global_rng_restored=True,state_signature=before,
        trace=str(path.relative_to(c.STAGE)),trace_sha256=c.sha(path),wall_seconds=time.perf_counter()-started,cached=False,frequency_counts=frequency,frequency_geometry=geometry)
def check():
    agents,core=load(90);import run_formal_marginal_v48 as ref
    before=state.signature(state.rng(w),torch,np);gen=torch.Generator().manual_seed(530053);checks=0
    f=torch.tensor([[[1.,0.,.3,0.],[0.,1.,.8,1.],[.4,.5,.5,.4]]]);mu=torch.tensor([[.3,-.2,.5]])
    for mask in [[1.,1.,1.],[1.,-1.,1.],[1.,0.,0.],[0.,1.,1.]]:
        m=torch.tensor([mask])
        for _ in range(64):
            z=torch.randn(mu.shape,generator=gen)
            for arm in c.ARMS:
                for p in [0.,.14359515609376736,1.]:
                    chosen,used,mean,g,top,accepted,u=policy(arm,mu,f,m,6.,z,p)
                    assert mean==int(ref.manual_select(mu,f,m,6.)) and top[0,chosen]
                    ids=[j for j,v in enumerate(top[0].tolist()) if v and j!=mean];v=uniforms(z)[1]
                    expected=ids[min(len(ids)-1,math.floor(v*len(ids)))] if ids and u<p else mean
                    assert expected==chosen;torch.testing.assert_close(used,mu,rtol=0,atol=0);checks+=1
    for x in [-100.,100.]:
        r=policy('rate_global',mu,f,torch.ones(1,3),6.,torch.tensor([[x,x,0.]]),.5);assert r[4][0,r[0]];checks+=1
    assert before==state.signature(state.rng(w),torch,np)
    c.atomic(c.STAGE/'preflight.json',dict(status='passed',synthetic_checks=checks,all_choices_in_original_mean_top=True,probability_zero_one_and_CDF_endpoints=True,
        no_global_RNG_consumption=True,new_simulation_episodes=0,new_training_episodes=0,optimizer_steps=0));print('preflight passed',checks,flush=True)
def execute(command,arm,seed):
    agents,core=load(seed);folder=c.dest(arm,seed);folder.mkdir(parents=True,exist_ok=True)
    if command=='regress':
        ref=c.read(c.STAGE/'plan.json')['regressions'][f'{arm}/{seed}'];assert c.sha(ref['path'])==ref['sha256'];old=c.read(ref['path'])
        r=row(agents,core,arm,seed,0,153101,0 if arm=='mean' else 1)
        assert r['ttc']==old['ttc'] and r['reward']==old['reward'] and r['workload_fingerprint']==old['workload_fingerprint']
        with gzip.open(c.STAGE/r['trace'],'rt',encoding='utf8') as f:a=json.load(f)
        with gzip.open(c.prior.prior.STAGE/old['trace'],'rt',encoding='utf8') as f:b=json.load(f)
        assert a==b;c.atomic(folder/'regression.json',dict(status='passed',row=r,exact_trace_records=len(a)));print('regression passed',arm,seed,flush=True);return
    assert arm in c.ARMS and c.read(c.STAGE/'regression_gate.json')['status']=='passed'
    tasks=[(ci,i,r) for ci in range(6) for i in c.INSTANCES for r in [1,2,3]]
    for j,(ci,i,rep) in enumerate(tasks):
        target=folder/f'c{ci}_i{i}_r{rep}.json'
        if not target.exists():c.atomic(target,row(agents,core,arm,seed,ci,i,rep))
        c.atomic(folder/'progress.json',dict(completed=j+1,total=len(tasks),arm=arm,seed=seed));print(arm,seed,j+1,'/',len(tasks),flush=True)
    c.verify();c.atomic(folder/'complete.json',dict(status='complete',schedules=90,new_training_episodes=0,optimizer_steps=0))

def audit(seed):
    agents,core=load(seed);import run_formal_marginal_v48 as ref
    calibration=c.read(c.STAGE/'calibration.json');actions=actors=schedules=0;counts={}
    for arm in c.ARMS:
        cc=dict(machine_calls=0,eligible=0,changes=0)
        for path in sorted(c.dest(arm,seed).glob('c*_i*_r*.json')):
            r=c.read(path);assert c.sha(c.trace_path(r))==r['trace_sha256'];p=c.probability(calibration,arm,seed,r['case_index'])
            with gzip.open(c.trace_path(r),'rt',encoding='utf8') as f:rr=[x for x in json.load(f) if x['role']=='machine']
            actual=dict(machine_calls=len(rr),eligible=sum(sum(x['mean_top'])>1 for x in rr),changes=sum(x['index']!=x['mean_choice'] for x in rr))
            assert r['frequency_counts']==actual
            gen=torch.Generator().manual_seed(49000000+r['case_index']*10000+100*r['instance']+r['rep']);buckets={}
            for x in rr:
                torch.testing.assert_close(torch.randn((1,3),generator=gen)[0],torch.tensor(x['z']),rtol=0,atol=0)
                buckets.setdefault(len(x['mask']),[]).append(x)
            for bucket in buckets.values():
                for start in range(0,len(bucket),1024):
                    bb=bucket[start:start+1024];mu=torch.tensor([x['mu'] for x in bb]);f=torch.tensor([x['features'] for x in bb]);m=torch.tensor([x['mask'] for x in bb])
                    valid=m>0;normal=m!=0;raw=(f[:,:,:3]*mu[:,None,:]).sum(-1)
                    lo=raw.masked_fill(~normal,torch.inf).min(1,keepdim=True).values;hi=raw.masked_fill(~normal,-torch.inf).max(1,keepdim=True).values
                    y=(raw-lo)/(hi-lo+1e-12);y=torch.where(hi-lo<1e-6,normal.sum(1,keepdim=True).clamp_min(1).float().reciprocal(),y)
                    scores=((y+f[:,:,3])*6.).masked_fill(~valid,-1e9);top=valid&(scores==scores.max(1,keepdim=True).values)
                    means=ref.manual_select(mu,f,m,6.)
                    assert top.tolist()==[x['mean_top'] for x in bb] and means.tolist()==[x['mean_choice'] for x in bb]
                    for j,x in enumerate(bb):
                        u=.5*math.erfc(-x['z'][0]/math.sqrt(2.));v=.5*math.erfc(-x['z'][1]/math.sqrt(2.));mean=int(means[j])
                        alternatives=[k for k,t in enumerate(top[j].tolist()) if t and k!=mean];eligible=bool(alternatives)
                        expected=alternatives[min(len(alternatives)-1,math.floor(v*len(alternatives)))] if eligible and u<p else mean
                        assert x['uniform_u']==u and x['alternative_u']==v and x['flip_probability']==p and x['eligible_tie']==eligible
                        assert x['proposal_kind']==arm and x['accepted'] and x['index']==x['sampled_choice']==expected and top[j,expected]
                        cc['machine_calls']+=1;cc['eligible']+=eligible;cc['changes']+=expected!=mean
                    torch.testing.assert_close(mu,torch.tensor([x['used'] for x in bb]),rtol=0,atol=0);torch.testing.assert_close(mu,torch.tensor([x['raw'] for x in bb]),rtol=0,atol=0)
            for j in sorted(set([0,len(rr)//2,len(rr)-1])):
                with torch.no_grad():actual=agents['machine'].actor(torch.tensor([rr[j]['state']],dtype=torch.float32))[0]
                torch.testing.assert_close(actual[0],torch.tensor(rr[j]['mu']),rtol=0,atol=0);actors+=1
            actions+=len(rr);schedules+=1
        counts[arm]=cc
    c.verify();c.atomic(c.STAGE/'audits'/f'main_{seed}.json',dict(status='passed',seed=seed,schedules=schedules,machine_decoder_records_recomputed=actions,source_actor_state_checks=actors,
        arm_counts=counts,new_simulation_episodes=0,optimizer_steps=0));print('audit passed',seed,schedules,actions,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['check','regress','evaluate','audit']);p.add_argument('--arm');p.add_argument('--seed',type=int);a=p.parse_args()
    if a.command=='check':check()
    elif a.command=='audit':audit(a.seed)
    else:execute(a.command,a.arm,a.seed)
