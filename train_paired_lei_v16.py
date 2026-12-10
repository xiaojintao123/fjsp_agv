"""Original frozen Lei learner; new matching validation and immutable recovery."""
from pathlib import Path
import argparse,copy,json,math,os,random,time
import paired_lei_common_v16 as c
import v8_lei_adapter as w
from main_followup_common_v15 import static_jobs,fingerprint,norm_equal

w.install()
tm,sa,torch,np,config,ex=w.tm,w.sa,w.torch,w.np,w.config,w.ex
from paper_v8_protocol import configure,ProblemCycle

ORIGINAL_ENV=w.HoldingEnv
class CheckedHolding(ORIGINAL_ENV):
    def reset(self):
        r=super().reset();self.original_inputs=copy.deepcopy(static_jobs(list(self.jobs)+list(self.future_jobs)));return r
w.HoldingEnv=CheckedHolding

def episode(agents,case,seed,training=False,collect=False):
    configure('breakdown',case);sa.set_norm_training(training)
    before=copy.deepcopy(sa.state_norm_state_dict()) if not training else None
    r=w.collect_episode(agents['task'],agents['machine'],agents['agv'],seed=seed,training=training,collect=collect)
    env=w.d.TraceEnv.last
    assert env.done and not env.held and all(j.completed and j.location=='finished' for j in env.jobs)
    assert static_jobs(env.jobs)==env.original_inputs
    cost=sum(j.weight*max(0.,j.completion_time-j.due_date) for j in env.jobs)
    assert math.isfinite(cost) and abs(cost-r[0])<=1e-7
    if before is not None:norm_equal(before,sa.state_norm_state_dict(),np)
    r[-1].update(workload_fingerprint=fingerprint(env.original_inputs),independent_ttc=cost)
    return r

def state_signatures(agents):
    import hashlib
    out={}
    for role,a in agents.items():
        for part in ('actor','critic'):
            digest=hashlib.sha256()
            for name,tensor in getattr(a,part).state_dict().items():
                digest.update(name.encode());digest.update(tensor.detach().cpu().numpy().tobytes())
            out[f'{role}_{part}']=digest.hexdigest()
    return out

def save_model(agents,dims,dest,ep,score,record):
    folder=dest/'checkpoints';folder.mkdir(exist_ok=True);target=folder/f'ep_{ep}';i=0
    while target.exists():i+=1;target=folder/f'ep_{ep}_retry_{i}'
    temp=folder/f'.staging_{ep}_{time.time_ns()}'
    assert temp.resolve().is_relative_to(dest.resolve()) and target.resolve().is_relative_to(dest.resolve())
    ex.save(agents,dims,temp,dict(record,SAVED_EPISODE=ep,VALIDATION_MEAN_TTC=score))
    c.atomic(temp/'checkpoint_manifest.json',dict(schema=1,files={p.name:c.sha(p) for p in temp.iterdir() if p.is_file() and p.name!='checkpoint_manifest.json'}))
    c.verify_bundle(temp)
    for attempt in range(100):
        try:temp.rename(target);break
        except PermissionError:
            if attempt==99:raise
            time.sleep(.03)
    return dict(episode=ep,mean_ttc=score,path=target.relative_to(dest).as_posix(),manifest_sha256=c.sha(target/'checkpoint_manifest.json'))

def train(seed,total=2000,every=100,start=1500,out=None,stop_after=None,cases=None,seeds=None):
    c.verify();plan=c.read(c.STAGE/'plan.json');ex.prepare();cycle=ProblemCycle('breakdown',seed);configure('breakdown',cycle.case)
    agents=w.make_agents(seed);random.seed(seed);dims=sa.get_state_dims();initial=state_signatures(agents)
    buffers={role:tm.RolloutBuffer() for role in ex.ROLES}
    dest=Path(out or c.STAGE/'training')/f'seed_{seed}'
    assert dest.resolve().is_relative_to(c.STAGE.resolve())
    record=dict(SEED=seed,EPISODES=total,FAMILY='breakdown',COMPARISON_METHOD='Lei',ADAPTER_HASH=w.ADAPTER_HASH,
        SOURCE_HASH=ex.core_hash(),ACTION_DIST='categorical',POPART_ENABLED=True,W_ADJ_VALUES=dict(config.W_ADJ_VALUES),
        HIERARCHICAL_DEFINITION=w.DEFINITION,DECODER_ADJUSTMENTS_USED=False,COMPARATOR_LOCAL_TRAINING_SETTINGS=True,
        VALIDATION_CASES=cases or plan['cases'],VALIDATION_SEEDS=seeds or plan['validation_seeds'],VALIDATION_EVERY=every,
        PRIMARY_SELECTION_START=start,LEARNING_RATE_HORIZON=2000,PROBLEM_REFRESH='after_MUC_update',
        PLAN_SHA256=c.sha(c.STAGE/'plan.json'),DRIVER_SHA256=c.sha(Path(__file__)),
        SEED_SCHEME='unchanged Lei adapter make_agents(seed); different architectures do not share network tensors',
        SCOPE='matched training seed, budget, validation and selection; frozen locally defined Lei algorithm')
    first=updates=0;records=[];committed=0;last=None
    if dest.exists():
        saved=None
        for path in (dest/'runtime_latest.pth',dest/'runtime_previous.pth'):
            if path.exists():
                try:saved=torch.load(path,map_location='cpu',weights_only=False);break
                except (EOFError,RuntimeError,ValueError,OSError):continue
        assert saved is not None and saved['record']==record and saved['dims']==dims and saved['initial_signatures']==initial
        first=committed=saved['episode'];updates=saved['updates'];records=saved['validation_records'];cycle.__dict__.update(saved['cycle'])
        for role,a in agents.items():
            state=saved['agents'][role]
            for name in ('actor','critic','opt_actor','opt_critic'):getattr(a,name).load_state_dict(state[name])
            a.noise=state['noise'];a.popart.rms.__dict__.update(state['popart']);a.rew_rms.__dict__.update(state['rew_rms'])
            buffers[role].__dict__.update(saved['buffers'][role])
        sa.load_state_norm(saved['norm'])
        for name in ('history.jsonl','validation.jsonl','updates.jsonl'):
            path=dest/name
            if path.exists():
                rows=[json.loads(x) for x in path.read_text(encoding='utf8').splitlines() if x.strip()]
                tail=[r for r in rows if r['episode']>first]
                if tail:c.atomic(dest/f'uncommitted_{name}_{time.time_ns()}.json',tail)
                path.write_text(''.join(json.dumps(r)+'\n' for r in rows if r['episode']<=first),encoding='utf8')
        for ref in records:
            c.verify_bundle(dest/ref['path']);assert c.sha(dest/ref['path']/'checkpoint_manifest.json')==ref['manifest_sha256']
        torch.set_rng_state(saved['torch_rng']);np.random.set_state(saved['numpy_rng']);random.setstate(saved['python_rng'])
    else:
        dest.mkdir(parents=True);c.atomic(dest/'protocol.json',record);c.atomic(dest/'initial_signatures.json',initial)
    def projection():
        c.atomic(dest/'selection.json',dict(status='complete' if committed==total else 'training',committed_episode=committed,
            refs=c.choose(records,start,total)))
        c.atomic(dest/'curve.json',dict(validation=[dict(episode=r['episode'],mean_ttc=r['mean_ttc']) for r in records]))
    def publish(ep,phase='training',validated=0):
        refs=c.choose(records,start,total)
        c.atomic(dest/'progress.json',dict(status='complete' if committed==total else 'running',episode=ep,
            committed_episode=committed,total=total,updates=updates,phase=phase,validation_completed=validated,
            validation_total=len(record['VALIDATION_CASES'])*len(record['VALIDATION_SEEDS']),last_training_ttc=last,
            best_validation=refs['best_all'],selected_validation=refs['selected'],updated=time.time()))
    def snapshot(ep):
        nonlocal committed
        payload=dict(record=record,dims=dims,episode=ep,updates=updates,cycle=vars(cycle),initial_signatures=initial,
            norm=sa.state_norm_state_dict(),buffers={r:vars(b) for r,b in buffers.items()},validation_records=records,
            torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate(),
            agents={r:dict(actor=a.actor.state_dict(),critic=a.critic.state_dict(),opt_actor=a.opt_actor.state_dict(),
                opt_critic=a.opt_critic.state_dict(),noise=a.noise,popart=vars(a.popart.rms),rew_rms=vars(a.rew_rms)) for r,a in agents.items()})
        temp=dest/f'runtime_next_{time.time_ns()}.tmp'
        with temp.open('wb') as f:torch.save(payload,f);f.flush();os.fsync(f.fileno())
        if (dest/'runtime_latest.pth').exists():os.replace(dest/'runtime_latest.pth',dest/'runtime_previous.pth')
        os.replace(temp,dest/'runtime_latest.pth');committed=ep;projection()
    if not first:snapshot(0)
    else:projection()
    publish(first);current=first
    try:
        for ep in range(first,total):
            current=ep+1;tm.prepare_training_episode(agents,ep,2000)
            problem=dict(index=cycle.index,seed=cycle.problem_seed,case=dict(cycle.case))
            r=episode(agents,cycle.case,cycle.problem_seed,training=True,collect=True)
            for role,b in zip(ex.ROLES,r[2:6]):buffers[role].extend(b)
            if len(buffers['task'])>=config.MEMORY_SIZE:
                metrics={}
                for role,a in agents.items():
                    metrics[role]=a.update(buffers[role]);buffers[role].clear()
                    assert all(math.isfinite(v) for v in metrics[role].values() if isinstance(v,(int,float)))
                    assert all(bool(torch.isfinite(p).all()) for p in list(a.actor.parameters())+list(a.critic.parameters()))
                updates+=1;cycle.after_update();c.append(dest/'updates.jsonl',dict(episode=ep+1,update=updates,metrics=metrics))
            last=r[0]
            c.append(dest/'history.jsonl',dict(episode=ep+1,ttc=r[0],decisions=r[1],done=True,updates=updates,
                problem=problem,admission=r[-1]['admission'],holding_wait=r[-1]['holding_wait'],lr=agents['task'].opt_actor.param_groups[0]['lr']))
            if (ep+1)%every==0 or ep+1==total:
                rows=[];publish(ep+1,'validation')
                for ci,case in enumerate(record['VALIDATION_CASES']):
                    for instance_seed in record['VALIDATION_SEEDS']:
                        v=episode(agents,case,instance_seed)
                        rows.append(dict(case_index=ci,seed=instance_seed,ttc=v[0],done=True,workload_fingerprint=v[-1]['workload_fingerprint']))
                        publish(ep+1,'validation',len(rows))
                mean=float(np.mean([x['ttc'] for x in rows]));configure('breakdown',cycle.case)
                ref=save_model(agents,dims,dest,ep+1,mean,record);records.append(ref)
                c.append(dest/'validation.jsonl',dict(episode=ep+1,mean_ttc=mean,rows=rows,checkpoint=ref))
            if (ep+1)%10==0 or (ep+1)%every==0 or ep+1==total or stop_after==ep+1:snapshot(ep+1)
            publish(ep+1);print(f'Lei seed={seed} episode={ep+1}/{total} updates={updates}',flush=True)
            if stop_after==ep+1 and ep+1<total:return dest
        c.verify();return dest
    except Exception as error:
        c.atomic(dest/'progress.json',dict(status='failed',error=str(error),episode=current,committed_episode=committed,total=total,updated=time.time()));raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=[84,85,86],required=True);a=p.parse_args()
    assert c.read(c.STAGE/'preflight_gate.json')['status']=='passed';train(a.seed)
