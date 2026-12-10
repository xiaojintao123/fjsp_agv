"""Recoverable fresh300-episode training; no writes to prior experiments."""
import argparse
import copy
import hashlib
import json
import math
import os
import time
from pathlib import Path

import gaussian_pilot_v41 as c
import joint_machine_policy_v41 as policy
import train_candidate_v32 as driver
from check_candidate_v32 import equal


def append(path,row):
    with Path(path).open('a',encoding='utf8') as stream:
        stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');stream.flush();os.fsync(stream.fileno())


def signature(state):
    digest=hashlib.sha256()
    for key,value in state.items():
        digest.update(key.encode());digest.update(str(value.dtype).encode());digest.update(str(tuple(value.shape)).encode());digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def validate_buffer(w,agent,buffer,arm):
    torch,np=w.torch,w.np
    from machine_ppo_audit_v40 import tensors
    states,f,m,indices=tensors(w,buffer)
    with torch.no_grad():
        raw,_=agent.actor(states)
        if arm=='gaussian_joint':
            latent=torch.as_tensor(np.asarray([np.asarray(a,dtype=np.float32)[:3] for a in buffer.actions]))
            lp,_=policy.statistics(agent,raw,f,m,latent,indices)
        else:lp=torch.distributions.Categorical(logits=policy.base.logits('machine',raw,f,m,agent.logit_scale)).log_prob(indices)
    active=np.asarray(buffer.policy_masks)>0;stored=np.asarray(buffer.log_probs)
    error=float(np.abs(lp.numpy()[active]-stored[active]).max()) if active.any() else 0.
    assert error<=1e-4,(arm,'on-policy density mismatch',error)
    assert bool((m[torch.arange(len(indices)),indices]>0).all())
    return dict(rows=len(buffer),active_rows=int(active.sum()),max_logp_error=error)


def capture(w,agents,cycle,buffers,record,episode,updates,records):
    return dict(**driver.capture(w,agents),**driver.rng(w),cycle=vars(cycle),buffers={r:vars(b) for r,b in buffers.items()},
        record=record,episode=episode,updates=updates,validation_records=records)


def restore(w,agents,cycle,buffers,state):
    driver.restore(w,agents,state);cycle.__dict__.clear();cycle.__dict__.update(state['cycle'])
    for role,b in buffers.items():b.__dict__.clear();b.__dict__.update(state['buffers'][role])
    driver.restore_rng(w,state)


def bundle(w,agents,dest,episode,score,record):
    target=dest/'checkpoints'/f'ep_{episode}'
    if target.exists():
        target=target.with_name(f'ep_{episode}_recovery_{time.time_ns()}')
    target.mkdir(parents=True)
    w.torch.save(dict(**driver.capture(w,agents),episode=episode,record=record),target/'model.pth')
    c.atomic(target/'protocol.json',record)
    c.atomic(target/'checkpoint_manifest.json',dict(files={p.name:c.sha(p) for p in target.iterdir() if p.is_file()}))
    return dict(episode=episode,mean_ttc=score,path=target.relative_to(dest).as_posix(),manifest_sha256=c.sha(target/'checkpoint_manifest.json'))


def train(arm,seed,stop_after=None):
    plan=c.verify();assert seed in c.SEEDS
    w,agents,cycle,episode,prepare=policy.setup(arm,seed)
    if arm=='gaussian_joint':
        assert hashlib.sha256(policy.GENERATED_UPDATE.encode()).hexdigest()==plan['generated_update_sha256']
    tm,torch,np=w.tm,w.torch,w.np;dest=c.folder(arm,seed);roles=tuple(agents)
    initial={f'{role}/{part}':signature(getattr(a,part).state_dict()) for role,a in agents.items() for part in ('actor','critic')}
    record=dict(arm=arm,seed=seed,total=300,plan_sha256=c.sha(c.STAGE/'plan.json'),initial_signatures=initial,
        representation='categorical mean rule prior' if arm=='baseline' else 'Gaussian machine weights plus conditional categorical residual joint density',
        AGV_residual='off',machine_residual='on',sigma=1.,MS=1.,EATP_semantic='pickup_prefix',learning_rate_horizon=2000,
        validation_every=100,selection_eligible=[200,300],new_initialization=True,not_exact_author_implementation=True)
    buffers={r:tm.RolloutBuffer() for r in roles};start=updates=committed=0;records=[]
    if dest.exists():
        saved=None
        for name in ('runtime_latest.pth','runtime_previous.pth'):
            path=dest/name
            if path.exists():
                try:saved=torch.load(path,map_location='cpu',weights_only=False);break
                except (EOFError,RuntimeError,ValueError,OSError):continue
        assert saved is not None and saved['record']==record
        restore(w,agents,cycle,buffers,saved)
        start=committed=saved['episode'];updates=saved['updates'];records=saved['validation_records']
        for name in ('history.jsonl','updates.jsonl','validation.jsonl'):
            path=dest/name
            if path.exists():
                rows=c.previous.lines(path);tail=[r for r in rows if r['episode']>start]
                if tail:c.atomic(dest/f'uncommitted_{name}_{time.time_ns()}.json',tail)
                path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows if r['episode']<=start),encoding='utf8')
    else:dest.mkdir(parents=True);c.atomic(dest/'protocol.json',record)
    def publish(ep,status='running',phase='training',completed=0):
        c.atomic(dest/'progress.json',dict(status=status,arm=arm,seed=seed,episode=ep,total=300,committed_episode=committed,
            updates=updates,phase=phase,validation_completed=completed,validation_total=12,refs=c.refs(records)))
    def snapshot(ep):
        nonlocal committed
        state=capture(w,agents,cycle,buffers,record,ep,updates,records)
        temp=dest/f'runtime_next_{time.time_ns()}.tmp'
        with temp.open('wb') as stream:torch.save(state,stream);stream.flush();os.fsync(stream.fileno())
        if (dest/'runtime_latest.pth').exists():os.replace(dest/'runtime_latest.pth',dest/'runtime_previous.pth')
        os.replace(temp,dest/'runtime_latest.pth');committed=ep
        c.atomic(dest/'selection.json',dict(status='complete' if ep==300 else 'training',committed_episode=ep,refs=c.refs(records)))
    if start==0:snapshot(0)
    if stop_after is not None and start>=stop_after:return
    publish(start)
    try:
        for ep in range(start,300):
            prepare();tm.prepare_training_episode(agents,ep,2000)
            problem=dict(index=cycle.index,seed=cycle.problem_seed,case=dict(cycle.case))
            result=episode(agents,cycle.case,cycle.problem_seed,training=True,collect=True)
            for role,b in zip(roles,result[2:5]):buffers[role].extend(b)
            if len(buffers['task'])>=w.config.MEMORY_SIZE:
                density=validate_buffer(w,agents['machine'],buffers['machine'],arm)
                metrics={};steps={}
                for role,a in agents.items():
                    steps[role]=a.update_epochs*math.ceil(len(buffers[role])/tm.BATCH_SIZE)
                    metrics[role]=a.update(buffers[role]);buffers[role].clear()
                    assert all(math.isfinite(v) for v in metrics[role].values())
                    assert all(bool(torch.isfinite(p).all()) for module in (a.actor,a.critic) for p in module.parameters())
                updates+=1;cycle.after_update()
                append(dest/'updates.jsonl',dict(episode=ep+1,update=updates,machine_density_check=density,optimizer_steps_per_role=steps,metrics=metrics))
            append(dest/'history.jsonl',dict(episode=ep+1,ttc=result[0],reward=result[-1]['reward_total'],decisions=result[1],done=result[-1]['done'],
                updates=updates,problem=problem,workload_fingerprint=result[-1]['workload_fingerprint'],lr=agents['task'].opt_actor.param_groups[0]['lr']))
            if (ep+1)%100==0:
                publish(ep+1,phase='validation')
                score=driver.evaluate(w,agents,episode,plan['cases'],plan['validation_seeds'],callback=lambda n:publish(ep+1,phase='validation',completed=n))
                ref=bundle(w,agents,dest,ep+1,score['mean_ttc'],record);records.append(ref)
                append(dest/'validation.jsonl',dict(episode=ep+1,**score,checkpoint=ref))
            if (ep+1)%10==0 or ep+1 in (4,8) or ep+1==stop_after:snapshot(ep+1)
            if seed==410 and ep+1==4:
                saved=torch.load(dest/'runtime_latest.pth',map_location='cpu',weights_only=False)
                restore(w,agents,cycle,buffers,saved)
                actual=capture(w,agents,cycle,buffers,record,4,updates,records)
                equal(actual,saved,torch,np)
                if len(buffers['machine']):validate_buffer(w,agents['machine'],buffers['machine'],arm)
                c.atomic(dest/'roundtrip_check.json',dict(status='passed',episode=4,all_numeric_state_and_RNG_equal=True,pending_latent_buffer_preserved=True,
                    extra_physical_episodes=0,plan_sha256=c.sha(c.STAGE/'plan.json')))
            publish(ep+1)
            print(f'{arm} seed={seed} episode={ep+1}/300 updates={updates} TTC={result[0]:.2f}',flush=True)
            if ep+1==stop_after and ep+1<300:return
        c.verify();publish(300,status='complete',phase='complete')
    except Exception as error:publish(ep+1,status='failed',phase=repr(error));raise


def test(arm,seed):
    plan=c.verify();lock=c.read(c.STAGE/'test_lock.json');assert lock['locked_before_test_outcomes']
    w,agents,cycle,episode,prepare=policy.setup(arm,seed);dest=c.folder(arm,seed);cache={}
    for label in ('selected','final'):
        ref=lock['models'][f'{arm}/{seed}/{label}'];path=Path(ref['checkpoint'])
        assert c.sha(path/'checkpoint_manifest.json')==ref['ref']['manifest_sha256']
        for name,digest in c.read(path/'checkpoint_manifest.json')['files'].items():assert c.sha(path/name)==digest
        output=dest/f'test_{label}.json'
        if output.exists():
            previous=c.read(output);assert previous['checkpoint']==ref and previous['plan_sha256']==c.sha(c.STAGE/'plan.json')
            cache[str(path)]=previous;continue
        if str(path) in cache:result={k:v for k,v in cache[str(path)].items() if k in ('mean_ttc','rows')}
        else:
            state=w.torch.load(path/'model.pth',map_location='cpu',weights_only=False);driver.restore(w,agents,state);prepare()
            result=driver.evaluate(w,agents,episode,plan['cases'],plan['test_seeds'])
        value=dict(status='complete',arm=arm,seed=seed,label=label,checkpoint=ref,plan_sha256=c.sha(c.STAGE/'plan.json'),**result)
        c.atomic(output,value);cache[str(path)]=value
        print(f'test {arm} {seed} {label} {result["mean_ttc"]:.2f}',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['train','test']);parser.add_argument('--arm',choices=c.ARMS,required=True);parser.add_argument('--seed',type=int,choices=c.SEEDS,required=True);parser.add_argument('--stop-after',type=int);args=parser.parse_args()
    if args.command=='train':train(args.arm,args.seed,args.stop_after)
    else:test(args.arm,args.seed)
