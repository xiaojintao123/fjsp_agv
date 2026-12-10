"""AGV execution-policy interventions with frozen networks and normalization.

Only the AGV residual and execution sampler are changed. Other agents always
use their original greedy evaluation paths. Private keyed random streams never
consume environment RNG or update RMS. No optimizer steps or training occur.
"""
import argparse
import copy
import json
import math
from statistics import NormalDist
from types import MethodType
import agv_common_v33 as c
import train_candidate_v32 as driver


def load(arm,seed,plan):
    model,agents,cycle,episode,prepare=driver.setup('attention' if arm in ('attention','zero','bounded') else arm,seed)
    key=('attention' if arm in ('attention','zero','bounded') else arm)+f'/{seed}'
    ref=plan['checkpoints'][key]
    path=c.ROOT/ref['path']
    for name,digest in c.read(path/'checkpoint_manifest.json')['files'].items():assert c.sha(path/name)==digest
    state=model.torch.load(path/'model.pth',map_location='cpu',weights_only=False)
    driver.restore(model,agents,state)
    return model,agents,episode,ref


def parameter_hash(agents):
    import hashlib
    h=hashlib.sha256()
    for role,a in agents.items():
        for part in ('actor','critic'):
            for key,t in getattr(a,part).state_dict().items():
                h.update((role+part+key).encode());h.update(t.detach().cpu().numpy().tobytes())
        for opt in (a.opt_actor,a.opt_critic):
            for state in opt.state.values():
                for key in sorted(state):
                    v=state[key];h.update(key.encode())
                    h.update(v.detach().cpu().numpy().tobytes() if hasattr(v,'detach') else repr(v).encode())
    return h.hexdigest()


class Intervention:
    def __init__(self,model,agents,residual,sampler,key):
        import candidate_policy_v32 as policy
        self.model,self.agents,self.policy=model,agents,policy
        self.residual,self.sampler=residual,sampler
        self.rng=model.np.random.default_rng(model.np.random.SeedSequence(key))
        self.calls=self.nonforced=self.non_as=self.changed=0
        self.entropy_sum=0.

    def __enter__(self):
        a=self.agents['agv'];self.a=a;self.original_residual=a.actor.residual
        self.had_act='act' in a.__dict__;self.previous_act=a.__dict__.get('act')
        if self.residual=='off':
            a.actor.residual=lambda q,f,m:self.model.torch.zeros(f.shape[:2],device=f.device,dtype=f.dtype)
        elif self.residual=='bounded':
            def bounded(q,f,m):
                value=self.original_residual(q,f,m)
                valid=(m>0).to(value.dtype)
                center=(value*valid).sum(-1,keepdim=True)/valid.sum(-1,keepdim=True).clamp_min(1)
                return .25*self.model.torch.tanh(value-center)
            a.actor.residual=bounded
        else:assert self.residual=='on'
        a.act=MethodType(lambda agent,*args,**kwargs:self.act(agent,*args,**kwargs),a)
        return self

    def __exit__(self,*args):
        if self.residual!='on':del self.a.actor.residual
        if self.had_act:self.a.act=self.previous_act
        else:del self.a.act

    def act(self,a,state,feats,deterministic=False,mask=None,critic_state=None):
        # CORE_ACT is frozen v32 code. The original greedy branch remains exact,
        # including mixed-logit roundoff and all critic calculations.
        torch,np,policy=self.model.torch,self.model.np,self.policy
        original=policy.CORE_ACT(a,state,feats,deterministic=True,mask=mask,critic_state=critic_state)
        raw=original[0].copy();chosen=original[1];logp=original[2]
        uniforms=self.rng.random(4) # exactly one keyed block per AGV decision
        f,m=a._feats_tensor(feats,mask);valid=m>0
        k=self.model.sa.CAND_PDR_K['agv']
        with torch.no_grad():
            if self.sampler=='gaussian':
                noise=np.asarray([NormalDist().inv_cdf(float(x)) for x in np.clip(uniforms[:k],1e-15,1-1e-15)],dtype='float32')
                raw[:k]+=noise
                z=policy.logits('agv',torch.as_tensor(raw)[None],f,m,1.)
                chosen=int(z.argmax(-1).item())
                # Density of latent Gaussian weights, NOT a candidate probability.
                logp=float(-.5*np.square(noise.astype('float64')).sum()-.5*k*math.log(2*math.pi))
            elif self.sampler in ('softmax','mix5'):
                r=torch.as_tensor(raw)[None]
                if self.sampler=='mix5':z=policy.logits('agv',r,f,m,1.)
                else:
                    z=policy.ORIGINAL_LOGITS('agv',r[:,:k],f,m,1.)+a.actor.residual(r[:,k:],f,m)
                    z=z.masked_fill(~valid,self.model.tm.MASKNEG)
                probs=torch.distributions.Categorical(logits=z).probs[0].cpu().numpy().astype('float64')
                probs/=probs.sum();cumulative=np.cumsum(probs);cumulative[-1]=1.
                chosen=min(int(np.searchsorted(cumulative,uniforms[0],side='right')),len(probs)-1)
                logp=float(np.log(probs[chosen]))
                self.entropy_sum+=float(-(probs[probs>0]*np.log(probs[probs>0])).sum())
            else:assert self.sampler=='greedy'
            assert bool(valid[0,chosen])
            prior=policy.ORIGINAL_LOGITS('agv',torch.as_tensor(original[0])[None,:k],f,m,1.)
            if int(valid.sum())>1:
                self.nonforced+=1
                arr=np.asarray(feats)
                self.non_as+=int(float(arr[chosen,-1])<float(arr[np.asarray(m[0].cpu())>0,-1].max())-1e-6)
                self.changed+=int(chosen!=int(prior.argmax(-1).item()))
        self.calls+=1
        return raw,chosen,logp,original[3]

    def stats(self):
        return dict(agv_decisions=self.calls,nonforced=self.nonforced,
                    non_max_AS=self.non_as,changed_vs_rule_prior=self.changed,
                    mean_categorical_entropy=self.entropy_sum/max(1,self.calls))


def run_episode(model,agents,episode,case,instance,residual,sampler,key):
    from check_candidate_v32 import equal
    norms=copy.deepcopy(model.sa.state_norm_state_dict())
    versions=[(id(p),p._version) for a in agents.values() for module in (a.actor,a.critic) for p in module.parameters()]
    with Intervention(model,agents,residual,sampler,key) as intervention:
        result=driver.evaluate(model,agents,episode,[case],[instance])['rows'][0]
        stats=intervention.stats()
    equal(norms,model.sa.state_norm_state_dict(),model.torch,model.np)
    assert versions==[(id(p),p._version) for a in agents.values() for module in (a.actor,a.critic) for p in module.parameters()]
    return dict(**result,behavior=stats,frozen_parameters_and_RMS=True,optimizer_steps=0)


def unit():
    plan=c.verify()
    model,agents,episode,ref=load('attention',310,plan)
    import candidate_policy_v32 as policy
    t,np=model.torch,model.np
    a=agents['agv'];x=t.randn(8,a.actor.rule.net[0].in_features)
    f=t.rand(8,5,4);m=t.tensor([[1.,0.,1.,-1.,1.]]*8)
    with t.no_grad():
        raw,_=a.actor(x);prior=policy.ORIGINAL_LOGITS('agv',raw[:,:3],f,m,1.)
        scores=(prior+a.actor.residual(raw[:,3:],f,m)).masked_fill(m<=0,model.tm.MASKNEG)
        pure=t.distributions.Categorical(logits=scores).probs
        mixed=t.distributions.Categorical(logits=policy.logits('agv',raw,f,m,1.)).probs
        expected=.95*pure+.05*(m>0).float()/(m>0).sum(-1,keepdim=True)
        t.testing.assert_close(expected,mixed,rtol=1e-5,atol=1e-7)
        assert t.equal(pure.argmax(-1),mixed.argmax(-1))
        assert bool((mixed[m<=0]==0).all())
        for residual in ('off','bounded'):
            with Intervention(model,agents,residual,'greedy',[133,310,0,93001,0]):
                r=a.actor.residual(raw[:,3:],f,m)
                if residual=='off':assert bool((r==0).all())
                else:assert bool((r.abs()<=.25).all())
    a1=np.random.default_rng(np.random.SeedSequence([133,310,0,93001,0])).random((20,4))
    a2=np.random.default_rng(np.random.SeedSequence([133,310,0,93001,0])).random((20,4))
    np.testing.assert_array_equal(a1,a2)
    c.atomic(c.STAGE/'unit_gate.json',dict(status='passed',plan_sha256=c.sha(c.STAGE/'plan.json'),invalid_mask=True,mixed_policy_formula=True,
        greedy_uniform_mixture_rank_invariance=True,zero_and_bounded_residual=True,
        private_keyed_common_random_numbers=True,new_training_episodes=0))
    print('AGV v33 unit gates passed',flush=True)


def development(seed,limit=None):
    plan=c.verify();model,agents,episode,ref=load('attention',seed,plan)
    before=parameter_hash(agents)
    folder=c.old.folder('attention',seed)
    validations=[json.loads(s) for s in (folder/'validation.jsonl').read_text().splitlines()]
    expected=next(v for v in validations if v['episode']==ref['episode'])['rows']
    rows=completed=0
    for ci,case in enumerate(plan['cases']):
        for instance in plan['development_seeds']:
            if limit is not None and completed>=limit:break
            jobs=[(r,'greedy',0) for r in c.RESIDUALS]
            jobs += [(r,s,rep) for s in c.SAMPLERS if s!='greedy' for rep in range(plan['stochastic_repeats']) for r in c.RESIDUALS]
            jobs += [('bounded','greedy',0)]
            anchor=next(v for v in expected if v['case']==case and v['seed']==instance)
            for residual,sampler,rep in jobs:
                path=c.devpath(seed,ci,instance,residual,sampler,rep)
                if path.exists():
                    row=c.read(path);assert row['plan_sha256']==c.sha(c.STAGE/'plan.json')
                else:
                    result=run_episode(model,agents,episode,case,instance,residual,sampler,[133,seed,ci,instance,rep])
                    assert result['workload_fingerprint']==anchor['workload_fingerprint']
                    if residual=='on' and sampler=='greedy':
                        assert abs(result['ttc']-anchor['ttc'])<1e-7
                        assert abs(result['reward']-anchor['reward'])<1e-5
                        result['original_replay_passed']=True
                    row=dict(result,training_seed=seed,case_index=ci,residual=residual,sampler=sampler,repeat=rep,
                             checkpoint=ref,plan_sha256=c.sha(c.STAGE/'plan.json'))
                    c.atomic(path,row)
                rows+=1
                c.atomic(c.STAGE/'progress'/f'development_{seed}.json',dict(status='running',completed=rows,total=180,
                    case_index=ci,instance=instance,residual=residual,sampler=sampler))
                print(f'development seed{seed} c{ci} i{instance} {residual}/{sampler}/r{rep}: TTC={row["ttc"]:.2f}',flush=True)
            completed+=1
        if limit is not None and completed>=limit:break
    assert before==parameter_hash(agents)
    c.verify()
    c.atomic(c.STAGE/'progress'/f'development_{seed}.json',dict(status='complete' if completed==12 else 'partial',
        completed=rows,total=180,parameter_optimizer_hash=before,all_model_and_optimizer_values_unchanged=True))


def confirmation(arm,seed):
    plan=c.verify();selection=c.read(c.STAGE/'candidate_lock.json')
    assert selection['locked_before_confirmation']
    model,agents,episode,ref=load(arm,seed,plan)
    before=parameter_hash(agents);rows=0
    for ci,case in enumerate(plan['cases']):
        for instance in plan['confirmation_seeds']:
            path=c.confirmpath(arm,seed,ci,instance)
            if path.exists():
                row=c.read(path);assert row['plan_sha256']==c.sha(c.STAGE/'plan.json')
            else:
                if arm in ('attention','zero','bounded'):
                    residual={'attention':'on','zero':'off','bounded':'bounded'}[arm]
                    result=run_episode(model,agents,episode,case,instance,residual,'greedy',[133,seed,ci,instance,0])
                else:
                    result=driver.evaluate(model,agents,episode,[case],[instance])['rows'][0]
                row=dict(result,method=arm,training_seed=seed,case_index=ci,checkpoint=ref,
                         plan_sha256=c.sha(c.STAGE/'plan.json'),candidate_lock_sha256=c.sha(c.STAGE/'candidate_lock.json'))
                c.atomic(path,row)
            rows+=1
            c.atomic(c.STAGE/'progress'/f'confirmation_{arm}_{seed}.json',dict(status='running',completed=rows,total=30))
            print(f'confirmation {arm} seed{seed} c{ci} i{instance}: TTC={row["ttc"]:.2f}',flush=True)
    assert before==parameter_hash(agents)
    c.verify()
    c.atomic(c.STAGE/'progress'/f'confirmation_{arm}_{seed}.json',dict(status='complete',completed=rows,total=30,
        all_model_and_optimizer_values_unchanged=True,parameter_optimizer_hash=before))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['unit','development','confirmation'])
    p.add_argument('--seed',type=int);p.add_argument('--arm',choices=c.CONFIRM_ARMS);p.add_argument('--limit',type=int)
    a=p.parse_args()
    if a.phase=='unit':unit()
    elif a.phase=='development':development(a.seed,a.limit)
    else:confirmation(a.arm,a.seed)
