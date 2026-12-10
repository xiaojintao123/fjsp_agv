"""Isolated original-main or original-Lei inference worker, never both graphs."""
import argparse
import copy
import gzip
import hashlib
import json
import random
import time

import formal_sampling_confirmation_v49 as c


def signature(value,torch,np):
    h=hashlib.sha256()
    def visit(x):
        if torch.is_tensor(x):
            a=x.detach().cpu().numpy();h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
        elif isinstance(x,np.ndarray):
            h.update(str(x.dtype).encode());h.update(str(x.shape).encode());h.update(x.tobytes())
        elif isinstance(x,dict):
            for k in sorted(x,key=lambda t:(type(t).__name__,repr(t))):h.update(repr(k).encode());visit(x[k])
        elif isinstance(x,(tuple,list)):
            for v in x:visit(v)
        else:h.update(repr(x).encode())
    visit(value);return h.hexdigest()


def capture(w,agents):
    return dict(norm=w.sa.state_norm_state_dict(),agents={role:{
        **{n:getattr(a,n).state_dict() for n in ['actor','critic','opt_actor','opt_critic']},
        'noise':a.noise,'popart':vars(a.popart.rms),'rew_rms':vars(a.rew_rms)} for role,a in agents.items()})


def rng(w):return (w.torch.get_rng_state(),w.np.random.get_state(),random.getstate())


def restore_rng(w,state):
    w.torch.set_rng_state(state[0]);w.np.random.set_state(state[1]);random.setstate(state[2])


def load(method,seed):
    p=c.verify();ref=p['models'][f'{method}/{seed}']
    if method=='main':
        import run_formal_marginal_v48 as base
        w=base.w;agents=base.load(seed,2000)
        assert c.prior.read(c.prior.STAGE/'plan.json')['models'][f'{seed}/2000']['path']==ref['path']
        original=base.CORE
    else:
        import train_eatp_full_lei_v25 as w
        w.c.verify();agents=w.load_model(ref['path'],'pickup_prefix');original=w.ORIGINAL_ACT
    w.torch.set_num_threads(1);w.sa.set_norm_training(False)
    return w,agents,original


def choose(w,arm,mu,f,m,scale,gen,ugen):
    torch=w.torch
    if arm=='mean':return int(w.tm.select_candidate_indices('machine',mu,f,m,scale)),mu,None,None
    if arm=='uniform':
        valid=torch.where(m[0]>0)[0]
        j=int(torch.randint(len(valid),(1,),generator=ugen));return int(valid[j]),mu,None,j
    assert arm in ['gaussian','zero_gaussian']
    z=torch.randn(mu.shape,generator=gen)
    used=mu+z if arm=='gaussian' else z
    choice=int(w.tm.select_candidate_indices('machine',used,f,m,scale))
    return choice,used,z,None


class MainObserver:
    def __init__(self,w,core,arm,ci,instance,rep):
        self.w,self.core,self.arm=w,core,arm;self.records=[]
        self.seed=49000000+ci*10000+100*instance+rep
        self.gen=w.torch.Generator().manual_seed(self.seed)
        self.ugen=w.torch.Generator().manual_seed(self.seed+100000000)
    def __enter__(self):
        self.previous=self.w.old.base.light_trace;self.w.old.base.light_trace=self;return self
    def __exit__(self,*_):self.w.old.base.light_trace=self.previous
    def __call__(self,agent,state,feats,deterministic=False,mask=None,critic_state=None):
        w=self.w;torch=w.torch
        assert deterministic
        if agent.name!='machine':return self.previous(agent,state,feats,deterministic,mask,critic_state)
        native=self.core(agent,state,feats,True,mask,critic_state)
        mu=torch.as_tensor(native[0],dtype=torch.float32)[None];f,m=agent._feats_tensor(feats,mask)
        with torch.no_grad():
            chosen,used,z,uniform_index=choose(w,self.arm,mu,f,m,agent.logit_scale,self.gen,self.ugen)
            assert bool(m[0,chosen]>0)
            assert int(w.tm.select_candidate_indices('machine',mu,f,m,agent.logit_scale))==native[1]
            if self.arm=='mean':assert chosen==native[1]
            scores=w.tm.candidate_logits('machine',used,f,m,agent.logit_scale)
            top=(m>0)&(scores==scores.max(-1,keepdim=True).values)
        env=w.legacy.prior.old.CheckedEnv.last
        env.machine_choices+=1;env.machine_ties+=int(int(top.sum())>1)
        env.tie_choices_changed+=int(chosen!=int(scores.argmax(-1)))
        self.records.append(dict(state=w.np.asarray(state,dtype=w.np.float32).tolist(),
            critic_state=None if critic_state is None else w.np.asarray(critic_state,dtype=w.np.float32).tolist(),
            features=f[0].tolist(),mask=m[0].tolist(),mu=mu[0].tolist(),used=used[0].tolist(),
            z=None if z is None else z[0].tolist(),uniform_index=uniform_index,index=chosen,mean_choice=native[1],
            stratum=f'{int((m>0).sum())}/{int((m!=0).sum())}',logit_scale=agent.logit_scale))
        return used[0].numpy(),chosen,0.,native[3]


class LeiObserver:
    def __init__(self,w):self.w=w;self.records=[]
    def __enter__(self):
        w=self.w;self.previous=w.prior.w.LeiAgent.act
        def observe(agent,state,feats,deterministic=False,mask=None,critic_state=None):
            result=self.previous(agent,state,feats,deterministic,mask,critic_state)
            if agent.name=='machine':
                self.records.append(dict(state=w.np.asarray(state,dtype=w.np.float32).tolist(),
                    features=w.np.asarray(feats,dtype=w.np.float32).tolist(),mask=None if mask is None else w.np.asarray(mask,dtype=w.np.float32).tolist(),
                    critic_state=None if critic_state is None else w.np.asarray(critic_state,dtype=w.np.float32).tolist(),
                    raw=w.np.asarray(result[0]).tolist(),index=int(result[1]),value=float(result[3])))
            return result
        w.prior.w.LeiAgent.act=observe;return self
    def __exit__(self,*_):self.w.prior.w.LeiAgent.act=self.previous


def row(w,agents,core,method,arm,seed,ci,instance,rep):
    folder=c.dest(method,arm,seed);folder.mkdir(parents=True,exist_ok=True)
    with (folder/'attempts.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(dict(case_index=ci,instance=instance,rep=rep,status='started'))+'\n')
    if method=='main':w.prepare('pickup_prefix',agents)
    else:w.prepare('pickup_prefix')
    w.sa.set_norm_training(False)
    before=signature(capture(w,agents),w.torch,w.np);state=rng(w)
    observer=MainObserver(w,core,arm,ci,instance,rep) if method=='main' else LeiObserver(w)
    started=time.perf_counter()
    try:
        with observer as obs:
            result=(w.checked_episode if method=='main' else w.episode)(agents,c.CASES[ci],instance,training=False,collect=False)
        assert result[-1]['done'] and abs(result[0]-result[-1]['independent_ttc'])<1e-7
        assert before==signature(capture(w,agents),w.torch,w.np)
    finally:restore_rng(w,state)
    assert signature(state,w.torch,w.np)==signature(rng(w),w.torch,w.np)
    trace=folder/'traces'/f'c{ci}_i{instance}_r{rep}.json.gz';trace.parent.mkdir(exist_ok=True)
    temporary=trace.with_suffix('.next.gz')
    with gzip.open(temporary,'wt',encoding='utf8') as f:json.dump(obs.records,f,separators=(',',':'))
    temporary.replace(trace)
    return dict(method=method,arm=arm,seed=seed,case_index=ci,instance=instance,rep=rep,ttc=result[0],
        reward=result[-1]['reward_total'],done=True,decisions=result[1],independent_ttc=result[-1]['independent_ttc'],
        workload_fingerprint=result[-1]['workload_fingerprint'],model_state_unchanged=True,global_rng_restored=True,
        state_signature=before,trace=str(trace.relative_to(c.STAGE)),trace_sha256=c.sha(trace),wall_seconds=time.perf_counter()-started)


def check():
    w,agents,core=load('main',90);torch=w.torch;import run_formal_marginal_v48 as base
    before=signature(rng(w),torch,w.np);checks=0
    mu=torch.tensor([[.3,-.2,.5]]);f=torch.tensor([[[1.,0.,.3,1.],[0.,1.,.8,0.],[.4,.5,.5,.4]]])
    for mask in [[1.,1.,1.],[1.,-1.,1.],[1.,0.,0.],[0.,1.,1.]]:
        m=torch.tensor([mask])
        for arm in c.ARMS:
            gen=torch.Generator().manual_seed(49001);ug=torch.Generator().manual_seed(49002)
            for j in range(64):
                k,used,z,u=choose(w,arm,mu,f,m,agents['machine'].logit_scale,gen,ug)
                assert bool(m[0,k]>0)
                if arm!='uniform':assert k==int(base.manual_select(used,f,m,agents['machine'].logit_scale))
                if arm=='gaussian':torch.testing.assert_close(used,mu+z,rtol=0,atol=0)
                if arm=='zero_gaussian':torch.testing.assert_close(used,z,rtol=0,atol=0)
                checks+=1
    assert before==signature(rng(w),torch,w.np)
    c.verify();c.atomic(c.STAGE/'preflight.json',dict(status='passed',pure_action_checks=checks,global_rng_unconsumed=True,
        Gaussian_and_zero_formula=True,uniform_feasible_only=True,new_training_episodes=0,optimizer_steps=0,physical_schedules=0))
    print('preflight passed',checks,flush=True)


def execute(command,method,arm,seed):
    w,agents,core=load(method,seed);folder=c.dest(method,arm,seed);folder.mkdir(parents=True,exist_ok=True)
    if command=='regress':
        expected=c.read(c.read(c.STAGE/'plan.json')['models'][f'{method}/{seed}']['regression'])
        r=row(w,agents,core,method,arm,seed,2,83000,0)
        assert abs(r['ttc']-expected['ttc'])<1e-7 and abs(r['reward']-expected['reward_total'])<1e-7
        assert r['workload_fingerprint']==expected['workload_fingerprint']
        c.atomic(folder/'regression.json',dict(status='passed',row=r));print('regression passed',method,seed,flush=True);return
    assert c.read(c.STAGE/'regression_gate.json')['status']=='passed'
    streams=[0] if method=='Lei' or arm=='mean' else [1,2,3]
    tasks=[(ci,i,r) for ci in range(6) for i in c.INSTANCES for r in streams]
    for j,(ci,i,rep) in enumerate(tasks):
        target=folder/f'c{ci}_i{i}_r{rep}.json'
        if not target.exists():c.atomic(target,row(w,agents,core,method,arm,seed,ci,i,rep))
        c.atomic(folder/'progress.json',dict(completed=j+1,total=len(tasks),arm=arm,method=method,seed=seed))
        print(method,arm,seed,j+1,'/',len(tasks),flush=True)
    c.verify();c.atomic(folder/'complete.json',dict(status='complete',schedules=len(tasks),new_training_episodes=0,optimizer_steps=0))


def audit(method,seed):
    w,agents,core=load(method,seed);torch,np=w.torch,w.np
    arms=c.ARMS if method=='main' else ['native']
    actions=actor_checks=rows_checked=0
    if method=='main':import run_formal_marginal_v48 as base
    for arm in arms:
        folder=c.dest(method,arm,seed)
        for path in sorted(folder.glob('c*_i*_r*.json')):
            r=c.read(path);trace=c.STAGE/r['trace'];assert c.sha(trace)==r['trace_sha256']
            with gzip.open(trace,'rt',encoding='utf8') as f:records=json.load(f)
            assert records
            if method=='main':
                gen=torch.Generator().manual_seed(49000000+r['case_index']*10000+100*r['instance']+r['rep'])
                ug=torch.Generator().manual_seed(149000000+r['case_index']*10000+100*r['instance']+r['rep'])
                groups={}
                for rec in records:
                    assert rec['mask'][rec['index']]>0
                    if arm in ['gaussian','zero_gaussian']:
                        z=torch.randn((1,3),generator=gen)[0]
                        torch.testing.assert_close(z,torch.tensor(rec['z']),rtol=0,atol=0)
                        expected=torch.tensor(rec['mu'])+z if arm=='gaussian' else z
                        torch.testing.assert_close(expected,torch.tensor(rec['used']),rtol=0,atol=0)
                    if arm=='uniform':
                        valid=[j for j,v in enumerate(rec['mask']) if v>0]
                        j=int(torch.randint(len(valid),(1,),generator=ug))
                        assert rec['uniform_index']==j and rec['index']==valid[j]
                    else:groups.setdefault(len(rec['mask']),[]).append(rec)
                for group in groups.values():
                    for start in range(0,len(group),1024):
                        batch=group[start:start+1024]
                        raw=torch.tensor([v['used'] for v in batch],dtype=torch.float32)
                        f=torch.tensor([v['features'] for v in batch],dtype=torch.float32)
                        m=torch.tensor([v['mask'] for v in batch],dtype=torch.float32)
                        expected=base.manual_select(raw,f,m,agents['machine'].logit_scale)
                        assert expected.tolist()==[v['index'] for v in batch]
                for j in sorted(set([0,len(records)//2,len(records)-1])):
                    v=records[j]
                    with torch.no_grad():mu=agents['machine'].actor(torch.tensor([v['state']],dtype=torch.float32))[0]
                    torch.testing.assert_close(mu[0],torch.tensor(v['mu']),rtol=0,atol=0);actor_checks+=1
            else:
                for j in sorted(set([0,len(records)//2,len(records)-1])):
                    v=records[j]
                    actual=core(agents['machine'],np.asarray(v['state'],dtype=np.float32),np.asarray(v['features'],dtype=np.float32),True,
                        None if v['mask'] is None else np.asarray(v['mask'],dtype=np.float32),
                        None if v['critic_state'] is None else np.asarray(v['critic_state'],dtype=np.float32))
                    assert actual[1]==v['index'] and actual[3]==v['value']
                    np.testing.assert_array_equal(np.asarray(actual[0]),np.asarray(v['raw'],dtype=np.float32));actor_checks+=1
            actions+=len(records);rows_checked+=1
    c.verify();c.atomic(c.STAGE/'audits'/f'{method}_{seed}.json',dict(status='passed',method=method,seed=seed,
        schedules=rows_checked,action_records=actions,source_actor_checks=actor_checks,new_simulation_episodes=0,optimizer_steps=0))
    print('audit passed',method,seed,rows_checked,actions,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['check','regress','evaluate','audit']);p.add_argument('--method',choices=['main','Lei']);p.add_argument('--arm');p.add_argument('--seed',type=int)
    a=p.parse_args()
    if a.command=='check':check()
    elif a.command=='audit':audit(a.method,a.seed)
    else:execute(a.command,a.method,a.arm,a.seed)
