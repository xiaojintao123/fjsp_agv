"""Complete-budget driver with immutable model bundles and exact rolling recovery."""
from pathlib import Path
import argparse
import copy
import json
import math
import os
import random
import time
import fault_full_budget_v14 as w

tm,sa,config,np,torch=w.tm,w.sa,w.config,w.np,w.torch


def choose_refs(records,start,budget):
    def best(rows):return min(rows,key=lambda r:(r['mean_ttc'],r['episode'])) if rows else None
    return dict(best_all=best(records),selected=best([r for r in records if r['episode']>=start]),
                final=next((r for r in records if r['episode']==budget),None))


def append(path,row):
    with path.open('a',encoding='utf8') as stream:
        stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush();os.fsync(stream.fileno())


def save_checkpoint(agents,dims,dest,episode,metric,record):
    folder=dest/'checkpoints';folder.mkdir(exist_ok=True)
    target=folder/f'ep_{episode}'
    retry=0
    while target.exists():retry+=1;target=folder/f'ep_{episode}_retry_{retry}'
    temp=folder/f'.staging_{episode}_{time.time_ns()}'
    assert temp.resolve().is_relative_to(dest.resolve()) and target.resolve().is_relative_to(dest.resolve())
    w.ex.save(agents,dims,temp,dict(record,SAVED_EPISODE=episode,VALIDATION_MEAN_TTC=metric))
    w.verify_checkpoint_bundle(temp)
    for attempt in range(100):
        try:temp.rename(target);break
        except PermissionError:
            if attempt==99:raise
            time.sleep(.03)
    return dict(episode=episode,mean_ttc=metric,path=target.relative_to(dest).as_posix(),
                manifest_sha256=w.sha(target/'checkpoint_manifest.json'))


def train(arm,seed,total=2000,validation_every=100,selection_start=1500,stop_after=None,out=None,
          validation_seeds=None,validation_cases=None,scope='full_budget_fault_trial'):
    w.verify();contract=w.prepare(arm);plan=w.read(w.STAGE/'plan.json')
    assert 1<=total<=2000 and 1<=selection_start<=total
    schedule_horizon=2000
    dest=Path(out or w.STAGE/'training')/arm/f'seed_{seed}'
    assert dest.resolve().is_relative_to(w.STAGE.resolve())
    cycle=w.ProblemCycle('breakdown',seed);w.configure('breakdown',cycle.case)
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed);sa._NORMS.clear()
    dims=sa.get_state_dims();agents={}
    for index,role in enumerate(w.ex.ROLES):
        torch.manual_seed(seed+104729*(index+1));agents[role]=tm.PPOAgent(dims[role],sa.CAND_W_DIM[role],name=role)
    torch.manual_seed(seed+1000000)
    signatures=w.initial_signatures(agents)
    buffers={role:tm.RolloutBuffer() for role in w.ex.ROLES}
    record=dict(**contract,SEED=seed,EPISODES=total,LEARNING_RATE_HORIZON=schedule_horizon,
        FAMILY='breakdown',RUN_SCOPE=scope,RECOVERY_DRIVER_SHA256=w.sha(Path(__file__)),
        VALIDATION_EVERY=validation_every,VALIDATION_SEEDS=validation_seeds or plan['validation_seeds'],
        VALIDATION_CASES=validation_cases or plan['cases'],PRIMARY_SELECTION_START=selection_start,
        CHECKPOINT_SELECTION='minimum fixed-validation TTC in pre-registered late interval; earlier episode breaks exact ties',
        PROBLEM_REFRESH='after_MUC_update',ROLE_SEED_SCHEME='seed+104729*(role_index+1); rollout seed+1000000',
        ACTION_DIST='gaussian',POPART_ENABLED=True,W_ADJ_VALUES=dict(config.W_ADJ_VALUES))
    first=updates=0;records=[];committed=0;last_ttc=None
    if dest.exists():
        saved=None
        for path in (dest/'runtime_latest.pth',dest/'runtime_previous.pth'):
            if not path.exists():continue
            try:saved=torch.load(path,map_location='cpu',weights_only=False);break
            except (EOFError,RuntimeError,ValueError,OSError):continue
        assert saved is not None,'Existing model directory has no recoverable runtime'
        assert saved['record']==record and saved['dims']==dims and saved['initial_signatures']==signatures
        first=committed=saved['episode'];updates=saved['updates'];records=saved['validation_records']
        cycle.__dict__.clear();cycle.__dict__.update(saved['cycle'])
        for role,agent in agents.items():
            state=saved['agents'][role]
            for name in ('actor','critic','opt_actor','opt_critic'):getattr(agent,name).load_state_dict(state[name])
            agent.noise=state['noise'];agent.popart.rms.__dict__.update(state['popart']);agent.rew_rms.__dict__.update(state['rew_rms'])
            buffers[role].__dict__.update(saved['buffers'][role])
        sa.load_state_norm(saved['norm'],expected_dims=dims)
        w.legacy.AUDIT_TOTALS.clear();w.legacy.AUDIT_TOTALS.update(saved['normalization_audit'])
        for name in ('history.jsonl','validation.jsonl','updates.jsonl'):
            path=dest/name
            if path.exists():
                rows=[json.loads(s) for s in path.read_text(encoding='utf8').splitlines() if s.strip()]
                path.write_text(''.join(json.dumps(r)+'\n' for r in rows if r['episode']<=first),encoding='utf8')
        for ref in records:
            path=dest/ref['path'];w.verify_checkpoint_bundle(path)
            assert w.sha(path/'checkpoint_manifest.json')==ref['manifest_sha256']
        torch.set_rng_state(saved['torch_rng']);np.random.set_state(saved['numpy_rng']);random.setstate(saved['python_rng'])
    else:
        dest.mkdir(parents=True);w.atomic(dest/'protocol.json',record)
        w.atomic(dest/'initial_parameters.json',dict(seed=seed,arm=arm,signatures=signatures))
        w.legacy.AUDIT_TOTALS.clear();w.legacy.AUDIT_TOTALS.update(active=0,inactive=0,skipped_updates=0)
    paired=dest.parent.parent/('B' if arm=='A' else 'A')/f'seed_{seed}/initial_parameters.json'
    if paired.exists():assert w.read(paired)['signatures']==signatures,'A/B initialization differs'

    def projection():
        w.atomic(dest/'selection.json',dict(status='complete' if committed==total else 'training',
            committed_episode=committed,primary_start=selection_start,refs=choose_refs(records,selection_start,total)))
        w.atomic(dest/'curve.json',dict(validation=[dict(episode=r['episode'],mean_ttc=r['mean_ttc']) for r in records]))

    def publish(ep,phase='training',validation_done=0):
        refs=choose_refs(records,selection_start,total)
        best=refs['best_all'];selected=refs['selected']
        w.atomic(dest/'progress.json',dict(status='complete' if committed==total else 'running',phase=phase,
            episode=ep,committed_episode=committed,total=total,updates=updates,
            best_validation_ttc=best['mean_ttc'] if best else None,
            best_episode=best['episode'] if best else None,
            selected_validation_ttc=selected['mean_ttc'] if selected else None,
            selected_episode=selected['episode'] if selected else None,
            validation_completed=validation_done,validation_total=len(record['VALIDATION_CASES'])*len(record['VALIDATION_SEEDS']),
            last_training_ttc=last_ttc,updated=time.time()))

    def snapshot(ep):
        nonlocal committed
        payload=dict(record=record,dims=dims,episode=ep,updates=updates,cycle=vars(cycle),initial_signatures=signatures,
            norm=sa.state_norm_state_dict(),buffers={role:vars(b) for role,b in buffers.items()},validation_records=records,
            normalization_audit=dict(w.legacy.AUDIT_TOTALS),torch_rng=torch.get_rng_state(),
            numpy_rng=np.random.get_state(),python_rng=random.getstate(),
            agents={role:dict(actor=a.actor.state_dict(),critic=a.critic.state_dict(),
                opt_actor=a.opt_actor.state_dict(),opt_critic=a.opt_critic.state_dict(),noise=a.noise,
                popart=vars(a.popart.rms),rew_rms=vars(a.rew_rms)) for role,a in agents.items()})
        temp=dest/f'runtime_next_{time.time_ns()}.tmp'
        with temp.open('wb') as stream:torch.save(payload,stream);stream.flush();os.fsync(stream.fileno())
        latest=dest/'runtime_latest.pth'
        if latest.exists():os.replace(latest,dest/'runtime_previous.pth')
        os.replace(temp,latest);committed=ep;projection()

    if not first:snapshot(0)
    else:projection()
    publish(first)
    current_episode=first
    try:
        for ep in range(first,total):
            current_episode=ep+1
            w.prepare(arm,agents);tm.prepare_training_episode(agents,ep,schedule_horizon)
            problem=dict(index=cycle.index,seed=cycle.problem_seed,case=dict(cycle.case))
            result=w.checked_episode(agents,cycle.case,cycle.problem_seed,training=True,collect=True)
            for role,buffer in zip(w.ex.ROLES,result[2:5]):buffers[role].extend(buffer)
            if len(buffers['task'])>=config.MEMORY_SIZE:
                metrics={}
                for role,agent in agents.items():
                    metrics[role]=agent.update(buffers[role]);buffers[role].clear()
                    assert all(math.isfinite(v) for v in metrics[role].values())
                    assert all(bool(torch.isfinite(p).all()) for p in list(agent.actor.parameters())+list(agent.critic.parameters()))
                updates+=1;cycle.after_update()
                append(dest/'updates.jsonl',dict(episode=ep+1,update=updates,metrics=metrics))
            last_ttc=result[0]
            append(dest/'history.jsonl',dict(episode=ep+1,ttc=last_ttc,done=result[-1]['done'],decisions=result[1],
                updates=updates,problem=problem,lr=agents['task'].opt_actor.param_groups[0]['lr'],
                normalization_population=result[-1]['normalization_population'],
                machine_choices=result[-1]['machine_choices'],machine_ties=result[-1]['machine_ties'],
                tie_choices_changed=result[-1]['tie_choices_changed']))
            if (ep+1)%validation_every==0 or ep+1==total:
                publish(ep+1,'validation',0)
                score=w.evaluate(agents,record['VALIDATION_SEEDS'],record['VALIDATION_CASES'],
                    callback=lambda count:publish(ep+1,'validation',count))
                ref=save_checkpoint(agents,dims,dest,ep+1,score['mean_ttc'],record)
                append(dest/'validation.jsonl',dict(episode=ep+1,**score,checkpoint=ref))
                records.append(ref)
            if (ep+1)%10==0 or (ep+1)%validation_every==0 or ep+1==total or stop_after==ep+1:snapshot(ep+1)
            publish(ep+1)
            print(f'{arm} seed={seed} episode={ep+1}/{total} updates={updates}',flush=True)
            if stop_after==ep+1 and ep+1<total:return dest
        w.verify()
        w.atomic(dest/'population_audit.json',dict(status='complete',counts=dict(w.legacy.AUDIT_TOTALS),
            final_normalizer_counts={role:n.count for role,n in sa._NORMS.items()},arm=arm))
        return dest
    except Exception as error:
        w.atomic(dest/'progress.json',dict(status='failed',error=str(error),episode=current_episode,
            committed_episode=committed,total=total,updated=time.time()))
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=['A','B'],required=True)
    p.add_argument('--seed',choices=[84,85,86],type=int,required=True);a=p.parse_args()
    assert w.read(w.STAGE/'preflight_gate.json')['status']=='passed'
    train(a.arm,a.seed)
