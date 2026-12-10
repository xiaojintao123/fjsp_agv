"""Fresh-instance harness; reuses the unchanged v50 Observer and policy."""
import argparse
import gzip
import json
import time

import machine_tie_confirmation_v51 as c
import run_formal_sampling_confirmation_v49 as state


def load(method,seed):
    p=c.verify();w,agents,core=state.load(method,seed)
    assert p['models'][f'{method}/{seed}']['path']==c.read(c.prior.prior.STAGE/'plan.json')['models'][f'{method}/{seed}']['path']
    w.torch.set_num_threads(1);w.sa.set_norm_training(False)
    if method=='main':
        import run_machine_sampling_gate_v50 as kernel
        assert kernel.w is w
        assert w.config.W_ADJ_VALUES==dict(task=5.,machine=1.,agv=5.)
        assert w.config.SCORE_AGG=='minmax' and w.config.SIGMOID_SCOPE=='task_only'
        assert w.config.MACHINE_TIE_POLICY=='learned_pdr'
        assert all(a.action_dist=='gaussian' and float(a.actor.std_value)==1. and a.actor.log_std is None for a in agents.values())
        assert float(agents['machine'].logit_scale)==6.
    return w,agents,core


def row(w,agents,core,method,arm,seed,ci,instance,rep):
    folder=c.dest(method,arm,seed);folder.mkdir(parents=True,exist_ok=True)
    with (folder/'attempts.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(dict(case_index=ci,instance=instance,rep=rep,status='started'))+'\n')
    if method=='main':
        import run_machine_sampling_gate_v50 as kernel
        w.prepare('pickup_prefix',agents);observer=kernel.Observer(core,arm,ci,instance,rep)
    else:w.prepare('pickup_prefix');observer=state.LeiObserver(w)
    w.sa.set_norm_training(False)
    before=state.signature(state.capture(w,agents),w.torch,w.np);rng=state.rng(w);started=time.perf_counter()
    try:
        with observer as obs:
            result=(w.checked_episode if method=='main' else w.episode)(agents,c.CASES[ci],instance,training=False,collect=False)
        assert result[-1]['done'] and abs(result[0]-result[-1]['independent_ttc'])<1e-7
        assert before==state.signature(state.capture(w,agents),w.torch,w.np)
    finally:state.restore_rng(w,rng)
    assert state.signature(rng,w.torch,w.np)==state.signature(state.rng(w),w.torch,w.np)
    path=folder/'traces'/f'c{ci}_i{instance}_r{rep}.json.gz';path.parent.mkdir(exist_ok=True)
    temporary=path.with_suffix('.next.gz')
    with gzip.open(temporary,'wt',encoding='utf8') as f:json.dump(obs.records,f,separators=(',',':'))
    temporary.replace(path)
    return dict(method=method,arm=arm,seed=seed,case_index=ci,instance=instance,rep=rep,ttc=result[0],reward=result[-1]['reward_total'],
        independent_ttc=result[-1]['independent_ttc'],done=True,decisions=result[1],workload_fingerprint=result[-1]['workload_fingerprint'],
        model_state_unchanged=True,global_rng_restored=True,state_signature=before,
        trace=str(path.relative_to(c.STAGE)),trace_sha256=c.sha(path),wall_seconds=time.perf_counter()-started)


def check():
    w,agents,core=load('main',90);torch=w.torch
    import run_machine_sampling_gate_v50 as kernel
    import run_formal_marginal_v48 as reference
    before=state.signature(state.rng(w),torch,w.np);gen=torch.Generator().manual_seed(510051);checks=0
    f=torch.tensor([[[1.,0.,.3,0.],[0.,1.,.8,1.],[.4,.5,.5,.4]]]);mu=torch.tensor([[.3,-.2,.5]])
    for mask in [[1.,1.,1.],[1.,-1.,1.],[1.,0.,0.],[0.,1.,1.]]:
        m=torch.tensor([mask])
        for _ in range(64):
            z=torch.randn(mu.shape,generator=gen)
            for arm in c.ARMS:
                actual,used,mean,g,top,accepted=kernel.policy(arm,mu,f,m,agents['machine'].logit_scale,z)
                assert actual==int(reference.manual_select(used,f,m,agents['machine'].logit_scale))
                assert mean==int(reference.manual_select(mu,f,m,agents['machine'].logit_scale))
                assert g==int(reference.manual_select(mu+z,f,m,agents['machine'].logit_scale))
                if arm=='inside':assert bool(top[0,actual])
                checks+=1
    assert before==state.signature(state.rng(w),torch,w.np)
    c.verify();c.atomic(c.STAGE/'preflight.json',dict(status='passed',pure_policy_checks=checks,
        reused_frozen_v50_policy_and_Observer=True,original_Gaussian_sigma1_scale6=True,
        forced_broken_invalid_masks=True,inside_preserves_mean_maximum=True,no_global_RNG_consumption=True,
        new_simulation_episodes=0,new_training_episodes=0,optimizer_steps=0))
    print('preflight passed',checks,flush=True)


def execute(command,method,arm,seed):
    assert (method=='main' and arm in c.ARMS) or (method=='Lei' and arm=='native')
    w,agents,core=load(method,seed);folder=c.dest(method,arm,seed);folder.mkdir(parents=True,exist_ok=True)
    if command=='regress':
        ref=c.read(c.STAGE/'plan.json')['regressions'][f'{method}/{arm}/{seed}']
        source=c.read(ref['path']);expected=source['row'] if ref['nested'] else source
        result=row(w,agents,core,method,arm,seed,0,151101,0 if arm in ['mean','native'] else 1)
        assert abs(result['ttc']-expected['ttc'])<1e-7 and abs(result['reward']-expected['reward'])<1e-7
        assert result['workload_fingerprint']==expected['workload_fingerprint']
        with gzip.open(c.STAGE/result['trace'],'rt',encoding='utf8') as f:a=json.load(f)
        with gzip.open(ref['trace'],'rt',encoding='utf8') as f:b=json.load(f)
        assert a==b
        c.atomic(folder/'regression.json',dict(status='passed',row=result,exact_trace_records=len(a)))
        print('regression passed',method,arm,seed,flush=True);return
    assert c.read(c.STAGE/'regression_gate.json')['status']=='passed'
    streams=[0] if method=='Lei' or arm=='mean' else [1,2,3]
    tasks=[(ci,i,r) for ci in range(6) for i in c.INSTANCES for r in streams]
    for j,(ci,i,rep) in enumerate(tasks):
        target=folder/f'c{ci}_i{i}_r{rep}.json'
        if not target.exists():c.atomic(target,row(w,agents,core,method,arm,seed,ci,i,rep))
        c.atomic(folder/'progress.json',dict(completed=j+1,total=len(tasks),method=method,arm=arm,seed=seed))
        print(method,arm,seed,j+1,'/',len(tasks),flush=True)
    c.verify();c.atomic(folder/'complete.json',dict(status='complete',schedules=len(tasks),new_training_episodes=0,optimizer_steps=0))


def audit(method,seed):
    w,agents,core=load(method,seed);torch,np=w.torch,w.np
    if method=='main':import run_formal_marginal_v48 as reference
    actions=actorchecks=schedules=0
    for arm in (c.ARMS if method=='main' else ['native']):
        for path in sorted(c.dest(method,arm,seed).glob('c*_i*_r*.json')):
            r=c.read(path);trace=c.STAGE/r['trace'];assert c.sha(trace)==r['trace_sha256']
            with gzip.open(trace,'rt',encoding='utf8') as f:records=json.load(f)
            rr=[x for x in records if x.get('role','machine')=='machine'];assert rr
            if method=='main':
                gen=torch.Generator().manual_seed(49000000+r['case_index']*10000+100*r['instance']+r['rep']);groups={}
                for x in rr:
                    z=torch.randn((1,3),generator=gen)[0];torch.testing.assert_close(z,torch.tensor(x['z']),rtol=0,atol=0)
                    groups.setdefault(len(x['mask']),[]).append(x)
                for group in groups.values():
                    for start in range(0,len(group),1024):
                        bb=group[start:start+1024];mu=torch.tensor([x['mu'] for x in bb]);z=torch.tensor([x['z'] for x in bb])
                        f=torch.tensor([x['features'] for x in bb]);m=torch.tensor([x['mask'] for x in bb]);valid=m>0;normal=m!=0
                        raw=(f[:,:,:3]*mu[:,None,:]).sum(-1)
                        lo=raw.masked_fill(~normal,torch.inf).min(1,keepdim=True).values;hi=raw.masked_fill(~normal,-torch.inf).max(1,keepdim=True).values
                        y=(raw-lo)/(hi-lo+1e-12);y=torch.where(hi-lo<1e-6,normal.sum(1,keepdim=True).clamp_min(1).float().reciprocal(),y)
                        score=((y+f[:,:,3])*agents['machine'].logit_scale).masked_fill(~valid,-1e9)
                        top=valid&(score==score.max(1,keepdim=True).values)
                        means=reference.manual_select(mu,f,m,agents['machine'].logit_scale)
                        proposed=reference.manual_select(mu+z,f,m,agents['machine'].logit_scale)
                        accept=(top.gather(1,proposed[:,None]).squeeze(1) if arm=='inside' else torch.full((len(bb),),arm=='full',dtype=torch.bool))
                        expected=torch.where(accept,proposed,means)
                        assert expected.tolist()==[x['index'] for x in bb]
                        assert means.tolist()==[x['mean_choice'] for x in bb] and proposed.tolist()==[x['sampled_choice'] for x in bb]
                        assert top.tolist()==[x['mean_top'] for x in bb] and accept.tolist()==[x['accepted'] for x in bb]
                        torch.testing.assert_close(torch.where(accept[:,None],mu+z,mu),torch.tensor([x['used'] for x in bb]),rtol=0,atol=0)
                for j in sorted(set([0,len(rr)//2,len(rr)-1])):
                    x=rr[j]
                    with torch.no_grad():mu=agents['machine'].actor(torch.tensor([x['state']],dtype=torch.float32))[0]
                    torch.testing.assert_close(mu[0],torch.tensor(x['mu']),rtol=0,atol=0);actorchecks+=1
            else:
                for j in sorted(set([0,len(rr)//2,len(rr)-1])):
                    x=rr[j]
                    actual=core(agents['machine'],np.asarray(x['state'],dtype=np.float32),np.asarray(x['features'],dtype=np.float32),True,
                        None if x['mask'] is None else np.asarray(x['mask'],dtype=np.float32),
                        None if x['critic_state'] is None else np.asarray(x['critic_state'],dtype=np.float32))
                    assert actual[1]==x['index'] and actual[3]==x['value']
                    np.testing.assert_array_equal(np.asarray(actual[0]),np.asarray(x['raw'],dtype=np.float32));actorchecks+=1
            actions+=len(rr);schedules+=1
    c.verify();c.atomic(c.STAGE/'audits'/f'{method}_{seed}.json',dict(status='passed',method=method,seed=seed,
        schedules=schedules,action_records=actions,source_actor_checks=actorchecks,new_simulation_episodes=0,optimizer_steps=0))
    print('audit passed',method,seed,schedules,actions,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['check','regress','evaluate','audit']);p.add_argument('--method',choices=['main','Lei']);p.add_argument('--arm');p.add_argument('--seed',type=int)
    a=p.parse_args()
    if a.command=='check':check()
    elif a.command=='audit':audit(a.method,a.seed)
    else:execute(a.command,a.method,a.arm,a.seed)
