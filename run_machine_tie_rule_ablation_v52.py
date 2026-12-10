"""Inference-only secondary-rule interventions; original roles and models frozen."""
import argparse
import gzip
import json
import math
import time
import machine_tie_rule_ablation_v52 as c
import run_formal_sampling_confirmation_v49 as state
import run_machine_sampling_gate_v50 as kernel

w,torch,np=kernel.w,kernel.torch,kernel.np
torch.set_num_threads(1)

def policy(arm,mu,f,m,scale,z):
    if arm in ['mean','inside']:return (*kernel.policy(arm,mu,f,m,scale,z),None)
    score=w.tm.candidate_logits('machine',mu,f,m,scale)
    top=(m>0)&(score==score.max(-1,keepdim=True).values)
    mean=int(w.tm.select_candidate_indices('machine',mu,f,m,scale));u=None
    if arm=='zero_inside':
        proposed=int(w.tm.select_candidate_indices('machine',z,f,m,scale));accepted=bool(top[0,proposed])
        chosen=proposed if accepted else mean;used=z if accepted else mu
    elif arm=='uniform_top':
        ids=torch.where(top[0])[0].tolist();u=.5*math.erfc(-float(z[0,0])/math.sqrt(2.))
        chosen=ids[min(len(ids)-1,int(u*len(ids)))];proposed=chosen;used=mu;accepted=True
    elif arm=='adjust_top':
        a=f[0,:,3];eligible=top[0]&(a==a.masked_fill(~top[0],-torch.inf).max())
        p=(f[0,:,:3]*mu[0,:3]).sum(-1)
        chosen=int(p.masked_fill(~eligible,-torch.inf).argmax());proposed=chosen;used=mu;accepted=True
    else:raise ValueError(arm)
    assert bool(top[0,chosen])
    return chosen,used,mean,proposed,top,accepted,u

class Observer(kernel.Observer):
    def __call__(self,agent,obs,feats,deterministic=False,mask=None,critic_state=None):
        assert deterministic
        env=w.legacy.prior.old.CheckedEnv.last
        record=dict(role=agent.name,clock=float(env.current_time),input_sha256=kernel.base.signature(obs,feats,mask,critic_state))
        if agent.name!='machine':result=self.previous(agent,obs,feats,deterministic,mask,critic_state)
        else:
            native=self.core(agent,obs,feats,True,mask,critic_state)
            mu=torch.as_tensor(native[0],dtype=torch.float32)[None];f,m=agent._feats_tensor(feats,mask)
            z=torch.randn(mu.shape,generator=self.gen)
            with torch.no_grad():chosen,used,mean,proposed,top,accepted,u=policy(self.arm,mu,f,m,agent.logit_scale,z)
            assert mean==native[1];result=(used[0].numpy(),chosen,0.,native[3])
            with torch.no_grad():
                score=w.tm.candidate_logits('machine',used,f,m,agent.logit_scale)
                tied=(m>0)&(score==score.max(-1,keepdim=True).values)
            env.machine_choices+=1;env.machine_ties+=int(int(tied.sum())>1)
            env.tie_choices_changed+=int(chosen!=int(score.argmax(-1)))
            record.update(state=np.asarray(obs,dtype=np.float32).tolist(),critic_state=None if critic_state is None else np.asarray(critic_state,dtype=np.float32).tolist(),
                features=f[0].tolist(),mask=m[0].tolist(),mu=mu[0].tolist(),z=z[0].tolist(),used=used[0].tolist(),mean_choice=mean,
                sampled_choice=proposed,mean_top=top[0].tolist(),accepted=accepted,logit_scale=agent.logit_scale,stratum=f'{int((m>0).sum())}/{int((m!=0).sum())}')
            if self.arm in c.ARMS:record.update(proposal_kind=self.arm,uniform_u=u)
        record.update(index=int(result[1]),raw=np.asarray(result[0]).tolist(),value=float(result[3]))
        self.records.append(record);return result

def load(seed):
    c.verify();w0,agents,core=state.load('main',seed);assert w0 is w
    w.sa.set_norm_training(False)
    assert w.config.W_ADJ_VALUES==dict(task=5.,machine=1.,agv=5.)
    assert w.config.SCORE_AGG=='minmax' and w.config.SIGMOID_SCOPE=='task_only' and w.config.MACHINE_TIE_POLICY=='learned_pdr'
    assert all(a.action_dist=='gaussian' and float(a.actor.std_value)==1. and a.actor.log_std is None for a in agents.values())
    assert float(agents['machine'].logit_scale)==6.
    return agents,core

def row(agents,core,arm,seed,ci,instance,rep):
    folder=c.dest(arm,seed);folder.mkdir(parents=True,exist_ok=True)
    with (folder/'attempts.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(dict(case_index=ci,instance=instance,rep=rep,status='started'))+'\n')
    w.prepare('pickup_prefix',agents);w.sa.set_norm_training(False)
    before=state.signature(state.capture(w,agents),torch,np);rng=state.rng(w);started=time.perf_counter()
    try:
        with Observer(core,arm,ci,instance,rep) as obs:result=w.checked_episode(agents,c.CASES[ci],instance,training=False,collect=False)
        assert result[-1]['done'] and abs(result[0]-result[-1]['independent_ttc'])<1e-7
        assert before==state.signature(state.capture(w,agents),torch,np)
    finally:state.restore_rng(w,rng)
    assert state.signature(rng,torch,np)==state.signature(state.rng(w),torch,np)
    path=folder/'traces'/f'c{ci}_i{instance}_r{rep}.json.gz';path.parent.mkdir(exist_ok=True);temporary=path.with_suffix('.next.gz')
    with gzip.open(temporary,'wt',encoding='utf8') as f:json.dump(obs.records,f,separators=(',',':'))
    temporary.replace(path)
    return dict(method='main',arm=arm,seed=seed,case_index=ci,instance=instance,rep=rep,ttc=result[0],reward=result[-1]['reward_total'],independent_ttc=result[-1]['independent_ttc'],
        done=True,decisions=result[1],workload_fingerprint=result[-1]['workload_fingerprint'],model_state_unchanged=True,global_rng_restored=True,state_signature=before,
        trace=str(path.relative_to(c.STAGE)),trace_sha256=c.sha(path),wall_seconds=time.perf_counter()-started,cached=False)

def check():
    agents,core=load(90);import run_formal_marginal_v48 as ref
    before=state.signature(state.rng(w),torch,np);gen=torch.Generator().manual_seed(520052);checks=0
    f=torch.tensor([[[1.,0.,.3,0.],[0.,1.,.8,1.],[.4,.5,.5,.4]]]);mu=torch.tensor([[.3,-.2,.5]])
    for mask in [[1.,1.,1.],[1.,-1.,1.],[1.,0.,0.],[0.,1.,1.]]:
        m=torch.tensor([mask])
        for _ in range(64):
            z=torch.randn(mu.shape,generator=gen)
            for arm in c.ARMS:
                chosen,used,mean,g,top,accept,u=policy(arm,mu,f,m,6.,z)
                assert mean==int(ref.manual_select(mu,f,m,6.)) and top[0,chosen]
                if arm=='zero_inside':
                    assert g==int(ref.manual_select(z,f,m,6.))
                    assert chosen==(g if top[0,g] else mean)
                    assert chosen==int(ref.manual_select(used,f,m,6.))
                elif arm=='uniform_top':
                    ids=top[0].nonzero().flatten().tolist();assert 0<=u<=1
                    assert chosen==ids[min(len(ids)-1,math.floor(u*len(ids)))]
                else:assert f[0,chosen,3]==f[0,:,3].masked_fill(~top[0],-torch.inf).max()
                checks+=1
    for t in [-100.,100.]:
        result=policy('uniform_top',mu,f,torch.ones(1,3),6.,torch.tensor([[t,0.,0.]]));assert result[4][0,result[0]];checks+=1
    assert before==state.signature(state.rng(w),torch,np)
    c.atomic(c.STAGE/'preflight.json',dict(status='passed',synthetic_checks=checks,all_new_rules_preserve_mean_top=True,CDF_endpoints_checked=True,
        no_global_RNG_consumption=True,new_simulation_episodes=0,new_training_episodes=0,optimizer_steps=0))
    print('preflight passed',checks,flush=True)

def execute(command,arm,seed):
    agents,core=load(seed);folder=c.dest(arm,seed);folder.mkdir(parents=True,exist_ok=True)
    if command=='regress':
        ref=c.read(c.STAGE/'plan.json')['regressions'][f'{arm}/{seed}'];assert c.sha(ref['path'])==ref['sha256'];expected=c.read(ref['path'])
        result=row(agents,core,arm,seed,0,153101,0 if arm=='mean' else 1)
        assert result['ttc']==expected['ttc'] and result['reward']==expected['reward'] and result['workload_fingerprint']==expected['workload_fingerprint']
        with gzip.open(c.STAGE/result['trace'],'rt',encoding='utf8') as f:a=json.load(f)
        with gzip.open(c.prior.STAGE/expected['trace'],'rt',encoding='utf8') as f:b=json.load(f)
        assert a==b;c.atomic(folder/'regression.json',dict(status='passed',row=result,exact_trace_records=len(a)))
        print('regression passed',arm,seed,flush=True);return
    assert c.read(c.STAGE/'regression_gate.json')['status']=='passed' and arm in c.ARMS
    tasks=[(ci,i,r) for ci in range(6) for i in c.INSTANCES for r in ([0] if arm=='adjust_top' else [1,2,3])]
    for j,(ci,i,rep) in enumerate(tasks):
        target=folder/f'c{ci}_i{i}_r{rep}.json'
        if not target.exists():c.atomic(target,row(agents,core,arm,seed,ci,i,rep))
        c.atomic(folder/'progress.json',dict(completed=j+1,total=len(tasks),arm=arm,seed=seed));print(arm,seed,j+1,'/',len(tasks),flush=True)
    c.verify();c.atomic(folder/'complete.json',dict(status='complete',schedules=len(tasks),new_training_episodes=0,optimizer_steps=0))

def audit(seed):
    agents,core=load(seed);import run_formal_marginal_v48 as ref
    actions=actorchecks=schedules=changes=0;groups_count={}
    for arm in c.ARMS:
        count=changed=0
        for path in sorted(c.dest(arm,seed).glob('c*_i*_r*.json')):
            r=c.read(path);assert c.sha(c.trace_path(r))==r['trace_sha256']
            with gzip.open(c.trace_path(r),'rt',encoding='utf8') as f:rr=[x for x in json.load(f) if x['role']=='machine']
            gen=torch.Generator().manual_seed(49000000+r['case_index']*10000+100*r['instance']+r['rep']);buckets={}
            for x in rr:
                torch.testing.assert_close(torch.randn((1,3),generator=gen)[0],torch.tensor(x['z']),rtol=0,atol=0)
                buckets.setdefault(len(x['mask']),[]).append(x)
            for bucket in buckets.values():
                for start in range(0,len(bucket),1024):
                    bb=bucket[start:start+1024];mu=torch.tensor([x['mu'] for x in bb]);z=torch.tensor([x['z'] for x in bb]);f=torch.tensor([x['features'] for x in bb]);m=torch.tensor([x['mask'] for x in bb])
                    valid=m>0;normal=m!=0;p=(f[:,:,:3]*mu[:,None,:]).sum(-1)
                    lo=p.masked_fill(~normal,torch.inf).min(1,keepdim=True).values;hi=p.masked_fill(~normal,-torch.inf).max(1,keepdim=True).values
                    y=(p-lo)/(hi-lo+1e-12);y=torch.where(hi-lo<1e-6,normal.sum(1,keepdim=True).clamp_min(1).float().reciprocal(),y)
                    scores=((y+f[:,:,3])*6.).masked_fill(~valid,-1e9);top=valid&(scores==scores.max(1,keepdim=True).values)
                    means=ref.manual_select(mu,f,m,6.)
                    if arm=='zero_inside':
                        proposed=ref.manual_select(z,f,m,6.);accept=top.gather(1,proposed[:,None]).squeeze(1);expected=torch.where(accept,proposed,means);used=torch.where(accept[:,None],z,mu)
                        assert all(x['uniform_u'] is None for x in bb)
                    elif arm=='uniform_top':
                        chosen=[]
                        for x,t in zip(bb,top.tolist()):
                            ids=[j for j,v in enumerate(t) if v];u=.5*math.erfc(-x['z'][0]/math.sqrt(2.));assert u==x['uniform_u']
                            chosen.append(ids[min(len(ids)-1,math.floor(u*len(ids)))])
                        expected=torch.tensor(chosen);proposed=expected;accept=torch.ones(len(bb),dtype=torch.bool);used=mu
                    else:
                        a=f[:,:,3];eligible=top&(a==a.masked_fill(~top,-torch.inf).max(1,keepdim=True).values)
                        expected=p.masked_fill(~eligible,-torch.inf).argmax(1);proposed=expected;accept=torch.ones(len(bb),dtype=torch.bool);used=mu
                        assert all(x['uniform_u'] is None for x in bb)
                    assert top.tolist()==[x['mean_top'] for x in bb] and means.tolist()==[x['mean_choice'] for x in bb]
                    assert proposed.tolist()==[x['sampled_choice'] for x in bb] and accept.tolist()==[x['accepted'] for x in bb]
                    assert expected.tolist()==[x['index'] for x in bb] and all(top[j,k] for j,k in enumerate(expected))
                    torch.testing.assert_close(used,torch.tensor([x['used'] for x in bb]),rtol=0,atol=0)
                    torch.testing.assert_close(used,torch.tensor([x['raw'] for x in bb]),rtol=0,atol=0)
                    changed+=int((expected!=means).sum())
            for j in sorted(set([0,len(rr)//2,len(rr)-1])):
                with torch.no_grad():actual=agents['machine'].actor(torch.tensor([rr[j]['state']],dtype=torch.float32))[0]
                torch.testing.assert_close(actual[0],torch.tensor(rr[j]['mu']),rtol=0,atol=0);actorchecks+=1
            count+=len(rr);schedules+=1
        groups_count[arm]=dict(machine_calls=count,changes_vs_current_mean=changed);actions+=count;changes+=changed
    c.verify();c.atomic(c.STAGE/'audits'/f'main_{seed}.json',dict(status='passed',seed=seed,schedules=schedules,machine_decoder_records_recomputed=actions,source_actor_state_checks=actorchecks,
        arm_counts=groups_count,changes_vs_current_mean=changes,new_simulation_episodes=0,optimizer_steps=0))
    print('audit passed',seed,schedules,actions,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['check','regress','evaluate','audit']);p.add_argument('--arm');p.add_argument('--seed',type=int);a=p.parse_args()
    if a.command=='check':check()
    elif a.command=='audit':audit(a.seed)
    else:execute(a.command,a.arm,a.seed)
