"""Recoverable finite on-policy arms; separate original-Gaussian inference."""
import argparse
import copy
import hashlib
import json
import math
import os
import random
import time
from types import MethodType

import factorial_mechanism_v47 as c
import joint_machine_policy_v41 as policy
import train_candidate_v32 as driver
import train_gaussian_pilot_v41 as density
from check_candidate_v32 import equal

torch,np=policy.torch,policy.np


def append(path,row):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a',encoding='utf8') as out:
        out.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');out.flush();os.fsync(out.fileno())


def signature(value):
    h=hashlib.sha256()
    def walk(v):
        if torch.is_tensor(v):h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.detach().cpu().numpy().tobytes())
        elif isinstance(v,np.ndarray):h.update(str(v.dtype).encode());h.update(str(v.shape).encode());h.update(v.tobytes())
        elif isinstance(v,dict):
            for k in sorted(v,key=lambda x:(type(x).__name__,repr(x))):h.update(repr(k).encode());walk(v[k])
        elif isinstance(v,(list,tuple)):
            for x in v:walk(x)
        else:h.update(repr(v).encode())
    walk(value);return h.hexdigest()


def setup(arm,seed):
    w,agents,_,episode,prepare=policy.setup('baseline',seed)
    source=c.prior.old.OLD/'capture'/f'seed_{seed}'
    initial=torch.load(source/'historical_post_MUC.pth',map_location='cpu',weights_only=False)
    driver.restore(w,agents,initial);prepare()
    equal(driver.capture(w,agents),initial,torch,np)
    native_logits=policy.base.logits
    def logits(role,raw,features,mask,scale):
        if role!='machine' or arm.startswith('hard'):return native_logits(role,raw,features,mask,scale)
        valid=mask>0;norm=mask!=0
        x=(features[:,:,:3]*raw[:,:3,None].transpose(1,2)).sum(-1)
        mn=x.masked_fill(~norm,torch.inf).min(-1,keepdim=True).values
        mx=x.masked_fill(~norm,-torch.inf).max(-1,keepdim=True).values
        span=mx-mn
        y=(x-mn)/(span+1e-12).clamp_min(.01)
        y=torch.where(span<1e-6,1./norm.sum(-1,keepdim=True).clamp_min(1),y)
        prior=((y+features[:,:,3])*scale).masked_fill(~valid,w.tm.MASKNEG)
        scores=prior+agents['machine'].actor.residual(raw[:,3:],features,mask)
        lp=torch.log_softmax(scores.masked_fill(~valid,w.tm.MASKNEG),-1)
        lu=-valid.sum(-1,keepdim=True).to(raw.dtype).log()
        return torch.logaddexp(lp+math.log1p(-policy.base.UNIFORM_MIX),lu+math.log(policy.base.UNIFORM_MIX)).masked_fill(~valid,w.tm.MASKNEG)
    policy.base.logits=logits;w.tm.candidate_logits=logits
    old_clip=torch.nn.utils.clip_grad_norm_;pairs=list(agents['machine'].actor.named_parameters())
    ids={id(p) for _,p in pairs};clip_rows=[]
    def clip(parameters,max_norm,*args,**kwargs):
        pp=list(parameters)
        if {id(p) for p in pp}!=ids:return old_clip(pp,max_norm,*args,**kwargs)
        energies=[sum(float((p.grad.detach().double()**2).sum()) for n,p in pairs if p.grad is not None and n.startswith('rule.')==(b==0)) for b in [0,1]]
        norm=math.sqrt(sum(energies))
        if arm.endswith('block'):
            old_clip([p for n,p in pairs if n.startswith('rule.')],max_norm,*args,**kwargs)
            old_clip([p for n,p in pairs if not n.startswith('rule.')],max_norm,*args,**kwargs)
        else:old_clip(pp,max_norm,*args,**kwargs)
        clip_rows.append(dict(norm=norm,rule_fraction=energies[0]/max(sum(energies),1e-30),
            rule_factor=min(1.,1./(math.sqrt(energies[0])+1e-6)) if arm.endswith('block') else min(1.,1./(norm+1e-6)),
            residual_factor=min(1.,1./(math.sqrt(energies[1])+1e-6)) if arm.endswith('block') else min(1.,1./(norm+1e-6))))
        return torch.tensor(norm)
    torch.nn.utils.clip_grad_norm_=clip
    def prepared():
        prepare();policy.base.logits=logits;w.tm.candidate_logits=logits
        assert w.config.W_ADJ_VALUES==dict(task=5.,machine=1.,agv=5.)
        assert w.config.SCORE_AGG=='minmax'
    return w,agents,episode,prepared,initial,clip_rows


def snapshot(w,agents,buffers,record,ep,updates):
    return dict(**driver.capture(w,agents),**driver.rng(w),record=record,episode=ep,updates=updates,
        buffers={r:vars(b) for r,b in buffers.items()})


def train(arm,seed,stop_after=None):
    plan=c.verify();w,agents,episode,prepare,initial,clip_rows=setup(arm,seed)
    dest=c.folder(arm,seed);dest.mkdir(parents=True,exist_ok=True)
    initial_signature=signature(driver.capture(w,agents))
    start_epoch=int(torch.load(c.prior.old.OLD/'capture'/f'seed_{seed}'/'MUC_input.pth',map_location='cpu',weights_only=False)['episode'])
    record=dict(arm=arm,seed=seed,total=20,initial_signature=initial_signature,source_epoch=start_epoch,
        source_sha256=c.sha(c.prior.old.OLD/'capture'/f'seed_{seed}'/'historical_post_MUC.pth'),plan_sha256=c.sha(c.STAGE/'plan.json'))
    buffers={r:w.tm.RolloutBuffer() for r in agents};start=updates=0
    torch.manual_seed(47000000+seed);np.random.seed(47000000+seed);random.seed(47000000+seed)
    if (dest/'runtime.pth').exists():
        saved=torch.load(dest/'runtime.pth',map_location='cpu',weights_only=False)
        assert saved['record']==record
        driver.restore(w,agents,saved);driver.restore_rng(w,saved)
        for role,b in buffers.items():b.__dict__.update(saved['buffers'][role])
        start=saved['episode'];updates=saved['updates']
        for name in ['history.jsonl','updates.jsonl']:
            path=dest/name
            if path.exists():
                rr=[json.loads(s) for s in path.read_text(encoding='utf8').splitlines() if s.strip()]
                tail=[r for r in rr if r['episode']>start]
                if tail:c.atomic(dest/(name+'.uncommitted.json'),tail)
                path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rr if r['episode']<=start),encoding='utf8')
    else:
        c.atomic(dest/'protocol.json',record)
        torch.save(dict(**driver.capture(w,agents),episode=0,record=record),dest/'model_0.pth')
    for ep in range(start,20):
        prepare();w.tm.prepare_training_episode(agents,start_epoch+ep,2000)
        ci=(ep+seed%6)%6;case=plan['cases'][ci];instance=plan['train_instances'][ep]
        append(dest/'attempts.jsonl',dict(episode=ep+1,case_index=ci,instance=instance,status='started'))
        before=time.perf_counter()
        result=episode(agents,case,instance,training=True,collect=True)
        assert result[-1]['done']
        for role,b in zip(agents,result[2:5]):buffers[role].extend(b)
        if len(buffers['task'])>=w.config.MEMORY_SIZE:
            check=density.validate_buffer(w,agents['machine'],buffers['machine'],'baseline')
            metrics={};steps={};clip_rows.clear()
            for role,a in agents.items():
                steps[role]=a.update_epochs*math.ceil(len(buffers[role])/w.tm.BATCH_SIZE)
                metrics[role]=a.update(buffers[role]);buffers[role].clear()
                assert all(math.isfinite(float(x)) for x in metrics[role].values())
                assert all(bool(torch.isfinite(p).all()) for module in [a.actor,a.critic] for p in module.parameters())
            updates+=1
            append(dest/'updates.jsonl',dict(episode=ep+1,update=updates,density=check,steps=steps,metrics=metrics,
                machine_clip=copy.deepcopy(clip_rows)))
        row=dict(episode=ep+1,ttc=result[0],decisions=result[1],reward=result[-1]['reward_total'],
            workload_fingerprint=result[-1]['workload_fingerprint'],case_index=ci,instance=instance,updates=updates,
            wall_seconds=time.perf_counter()-before)
        append(dest/'history.jsonl',row)
        saved=snapshot(w,agents,buffers,record,ep+1,updates)
        tmp=dest/'runtime.next.pth';torch.save(saved,tmp);os.replace(tmp,dest/'runtime.pth')
        if ep==0:
            reopened=torch.load(dest/'runtime.pth',map_location='cpu',weights_only=False)
            equal(saved,reopened,torch,np)
            if len(buffers['machine']):density.validate_buffer(w,agents['machine'],buffers['machine'],'baseline')
            c.atomic(dest/'preflight.json',dict(status='passed',roundtrip=True,cached_probabilities=True,extra_episodes=0))
        c.atomic(dest/'progress.json',dict(status='running',episode=ep+1,total=20,arm=arm,seed=seed,updates=updates))
        print(arm,seed,ep+1,'/20',f'{time.perf_counter()-before:.1f}s',flush=True)
        if stop_after is not None and ep+1>=stop_after:return
    torch.save(dict(**driver.capture(w,agents),episode=20,record=record),dest/'model_20.pth')
    c.verify();c.atomic(dest/'complete.json',dict(status='complete',episodes=20,updates=updates,
        initial_signature=initial_signature,model20_sha256=c.sha(dest/'model_20.pth'),formal_models_replaced=False))
    c.atomic(dest/'progress.json',dict(status='complete',episode=20,total=20,arm=arm,seed=seed,updates=updates))


def evaluate(arm,seed):
    plan=c.verify();lock=c.read(c.STAGE/'evaluation_lock.json');assert lock['locked_before_test']
    w,agents,episode,prepare,_,_=setup(arm,seed);dest=c.folder(arm,seed);outputs={}
    denom='hard' if arm.startswith('hard') else 'floor'
    for ep in [0,20]:
        ref=lock['models'][f'{arm}/{seed}/{ep}'];assert c.sha(ref['path'])==ref['sha256']
        cache=c.STAGE/'initial_evaluation'/f'{denom}_{seed}.json'
        if ep==0 and cache.exists():outputs[str(ep)]=c.read(cache);continue
        state=torch.load(ref['path'],map_location='cpu',weights_only=False);driver.restore(w,agents,state);prepare()
        before=copy.deepcopy(driver.capture(w,agents))
        result=driver.evaluate(w,agents,episode,plan['cases'],plan['test_instances'])
        equal(before,driver.capture(w,agents),torch,np)
        outputs[str(ep)]=result
        if ep==0:c.atomic(cache,result)
        print('evaluate',arm,seed,ep,result['mean_ttc'],flush=True)
    c.atomic(dest/'evaluation.json',dict(status='complete',arm=arm,seed=seed,endpoints=outputs,
        checkpoints={str(ep):lock['models'][f'{arm}/{seed}/{ep}'] for ep in [0,20]},plan_sha256=c.sha(c.STAGE/'plan.json')))


def formal(seed):
    plan=c.verify()
    # This command runs in its own process; no candidate setup is installed.
    import train_eatp_full_main_v25 as w
    torch.set_num_threads(1)
    path=plan['formal_models'][str(seed)];agents=w.load_model(path,'pickup_prefix');w.sa.set_norm_training(False)
    source=copy.deepcopy(driver.capture(w,agents));native_logits=w.tm.candidate_logits
    active_ms=1.
    def shifted(role,raw,features,mask,scale):
        result=native_logits(role,raw,features,mask,scale)
        if role=='machine':result=(result+(active_ms-1.)*features[:,:,3]*scale).masked_fill(mask<=0,w.tm.MASKNEG)
        return result
    w.tm.candidate_logits=shifted
    own_act=agents['machine'].act;stats={}
    def observe(agent,state,feats,deterministic=False,mask=None,critic_state=None):
        result=own_act(state,feats,deterministic,mask,critic_state)
        assert deterministic
        with torch.no_grad():
            f,m=agent._feats_tensor(feats,mask);raw=torch.as_tensor(result[0],dtype=torch.float32)[None]
            score=native_logits('machine',raw,f,m,agent.logit_scale)
            x=(f[:,:,:3]*raw[:,:3,None].transpose(1,2)).sum(-1)
            def choose(sc):
                tied=(m>0)&(sc==sc.max(-1,keepdim=True).values)
                return int(x.masked_fill(~tied,-torch.inf).argmax(-1))
            base=choose(score);actual=choose(score+(active_ms-1)*f[:,:,3]*agent.logit_scale)
            assert actual==result[1]
            stats['calls']+=1;stats['changes_vs_MS1']+=int(actual!=base)
            k=f'{int((m>0).sum())}/{int((m!=0).sum())}'
            stats.setdefault('strata',{}).setdefault(k,dict(calls=0,changes=0))
            stats['strata'][k]['calls']+=1;stats['strata'][k]['changes']+=int(actual!=base)
        return result
    agents['machine'].act=MethodType(observe,agents['machine'])
    rows=[]
    for setting in [1.,.999,1.001]:
        active_ms=setting
        for ci,case in enumerate(plan['cases']):
            for instance in plan['formal_instances']:
                stats.clear();stats.update(calls=0,changes_vs_MS1=0)
                w.prepare('pickup_prefix',agents)
                result=w.checked_episode(agents,case,instance,training=False,collect=False)
                assert result[-1]['done'] and abs(result[0]-result[-1]['independent_ttc'])<1e-7
                equal(source,driver.capture(w,agents),torch,np)
                rows.append(dict(seed=seed,MS=setting,case_index=ci,instance=instance,ttc=result[0],
                    workload_fingerprint=result[-1]['workload_fingerprint'],machine=copy.deepcopy(stats)))
                c.atomic(c.STAGE/'formal'/f'progress_{seed}.json',dict(completed=len(rows),total=36,last_MS=setting))
                print('formal',seed,setting,len(rows),'/36',flush=True)
    c.verify();c.atomic(c.STAGE/'formal'/f'seed_{seed}.json',dict(status='complete',rows=rows,
        source_unchanged=True,optimizer_steps=0,new_training_episodes=0))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['train','evaluate','formal'])
    parser.add_argument('--arm',choices=c.ARMS);parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--stop-after',type=int)
    args=parser.parse_args()
    if args.command=='formal':formal(args.seed)
    elif args.command=='train':train(args.arm,args.seed,args.stop_after)
    else:evaluate(args.arm,args.seed)
