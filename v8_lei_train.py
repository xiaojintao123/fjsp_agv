"""Lei hierarchical candidate comparator on frozen v8, with full runtime recovery."""
from pathlib import Path
import argparse,hashlib,json,math,os,random,shutil,time
import v8_lei_adapter as worker
worker.install()
ex=worker.ex
tm=worker.tm
sa=worker.sa
config=worker.config
np=worker.np
torch=worker.torch
from paper_v8_protocol import configure,ProblemCycle
from paper_v5_protocol import test_cases
DRIVER_HASH=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

def rows(path):
    if not path.exists():return []
    result=[]
    for line in path.read_text(encoding='utf8').splitlines():
        try:result.append(json.loads(line))
        except ValueError:break
    return result

def train(seed,out,episodes=2000,validation_every=100,stop_after=None,family='nominal'):
    ex.prepare();cycle=ProblemCycle(family,seed);configure(family,cycle.case)
    torch.manual_seed(seed);np.random.seed(seed);sa._NORMS.clear()
    dest=Path(out)/family/f'seed_{seed}'
    fresh=not dest.exists()
    if fresh:dest.mkdir(parents=True)
    dims=sa.get_state_dims()
    agents={k:tm.PPOAgent(dims[k],sa.CAND_W_DIM[k],name=k) for k in ex.ROLES}
    buffers={k:tm.RolloutBuffer() for k in ex.ROLES}
    best=float('inf');best_ep=None;updates=0;first=0;elapsed=0.
    validation_cases=([dict(jnew=j,DDTH=1.5,U=.9) for j in (100,150,200)] if family=='nominal' else test_cases(family))
    record=dict(SEED=seed,EPISODES=episodes,SOURCE_HASH=ex.core_hash(),FAMILY=family,
        SCORE_AGG='minmax',SIGMOID_SCOPE='task_only',TASK_CANDIDATES_READY_ONLY=False,
        REQUIRE_READY_TASK=False,TASK_RELEASE_MOMENT='assign',SEAT_MODE='eatp',
        ACTION_DIST='categorical',POPART_ENABLED=True,W_ADJ_VALUES=dict(config.W_ADJ_VALUES),
        PROBLEM_REFRESH='after_MUC_update',VALIDATION_SEEDS=list(range(61000,61005)),
        TEST_SEEDS=(list(range(20001,20006)) if family=='nominal' else list(range(62001,62011))),VALIDATION_CASES=validation_cases,TRAIN_JNEW_RANGE=[100,200],
        RECOVERY_DRIVER_HASH=DRIVER_HASH,COMPARISON_METHOD='Lei',ADAPTER_HASH=worker.ADAPTER_HASH,COMPARATOR_LOCAL_TRAINING_SETTINGS=True,HIERARCHICAL_DEFINITION=worker.DEFINITION,DECODER_ADJUSTMENTS_USED=False)
    if not fresh:
        saved=None
        for path in (dest/'runtime_latest.pth',dest/'runtime_previous.pth'):
            if not path.exists():continue
            try:saved=torch.load(path,map_location='cpu',weights_only=False);break
            except (EOFError,RuntimeError,ValueError):continue
        if saved is None:raise RuntimeError('Incomplete legacy run without complete runtime snapshot; archive explicitly before restarting')
        assert saved['driver_hash']==DRIVER_HASH and saved['record']==record and saved['dims']==dims
        first=saved['episode'];best=saved['best'];best_ep=saved['best_ep'];updates=saved['updates'];elapsed=saved['elapsed']
        cycle.__dict__.clear();cycle.__dict__.update(saved['cycle'])
        for role,a in agents.items():
            state=saved['agents'][role]
            a.actor.load_state_dict(state['actor']);a.critic.load_state_dict(state['critic'])
            a.opt_actor.load_state_dict(state['opt_actor']);a.opt_critic.load_state_dict(state['opt_critic'])
            a.noise=state['noise'];a.popart.rms.__dict__.update(state['popart']);a.rew_rms.__dict__.update(state['rew_rms'])
            buffers[role].__dict__.update(saved['buffers'][role])
        sa.load_state_norm(saved['norm'])
        # Discard only log tails after the last committed snapshot, not past models/results.
        for name in ('history.jsonl','validation.jsonl'):
            kept=[r for r in rows(dest/name) if r['episode']<=first]
            (dest/name).write_text(''.join(json.dumps(r)+'\n' for r in kept),encoding='utf8')
        if best_ep:
            checkpoint=dest/f'checkpoints/ep_{best_ep}'
            for path in checkpoint.iterdir():
                if path.is_file():shutil.copy2(path,dest/'best'/path.name)
            cal=json.loads((dest/'best/caliber.json').read_text(encoding='utf8'))
            ex.atomic(dest/'best/caliber.json',dict(cal,BEST_EPISODE=best_ep))
        torch.set_rng_state(saved['torch_rng']);np.random.set_state(saved['numpy_rng']);random.setstate(saved['python_rng'])
        configure(family,cycle.case)
        print(f'restored seed={seed} episode={first} buffers={len(buffers["task"])} updates={updates}',flush=True)
    else:ex.atomic(dest/'protocol.json',record)
    started=time.time()

    def snapshot(ep):
        state=dict(driver_hash=DRIVER_HASH,record=record,dims=dims,episode=ep,best=best,best_ep=best_ep,updates=updates,
            elapsed=elapsed+time.time()-started,cycle=vars(cycle),norm=sa.state_norm_state_dict(),
            torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate(),
            buffers={k:vars(v) for k,v in buffers.items()},agents={})
        for role,a in agents.items():
            state['agents'][role]=dict(actor=a.actor.state_dict(),critic=a.critic.state_dict(),
                opt_actor=a.opt_actor.state_dict(),opt_critic=a.opt_critic.state_dict(),noise=a.noise,
                popart=vars(a.popart.rms),rew_rms=vars(a.rew_rms))
        tmp=dest/'runtime_next.tmp';latest=dest/'runtime_latest.pth';previous=dest/'runtime_previous.pth'
        with tmp.open('wb') as stream:
            torch.save(state,stream);stream.flush();os.fsync(stream.fileno())
        if latest.exists():os.replace(latest,previous)
        os.replace(tmp,latest)

    if fresh:snapshot(0)
    try:
        for ep in range(first,episodes):
            configure(family,cycle.case);sa.set_norm_training(True);tm.prepare_training_episode(agents,ep,episodes)
            problem=dict(index=cycle.index,seed=cycle.problem_seed,case=dict(cycle.case))
            r=tm.collect_episode(agents['task'],agents['machine'],agents['agv'],seed=cycle.problem_seed)
            assert r[-1]['done'] and np.isfinite(r[0])
            assert np.isclose(r[-1]['reward_total'],r[-1]['reward_expected'],rtol=1e-8,atol=1e-5)
            for role,b in zip(ex.ROLES,r[2:6]):buffers[role].extend(b)
            did_update=len(buffers['task'])>=config.MEMORY_SIZE
            if did_update:
                for role,a in agents.items():a.update(buffers[role]);buffers[role].clear()
                updates+=1;cycle.after_update()
            row=dict(episode=ep+1,ttc=r[0],decisions=r[1],done=True,updates=updates,
                problem=problem,admission=r[-1]['admission'],holding_wait=r[-1]['holding_wait'],updated=did_update,seconds=elapsed+time.time()-started)
            with (dest/'history.jsonl').open('a',encoding='utf8') as stream:stream.write(json.dumps(row)+'\n')
            if (ep+1)%validation_every==0 or ep+1==episodes:
                validation=[np.array(ex.model_score(agents,family,case,range(61000,61005))).mean() for case in validation_cases]
                v=float(np.mean(validation));vr=dict(episode=ep+1,mean_ttc=v,case_mean_ttc=[float(x) for x in validation],cases=validation_cases)
                with (dest/'validation.jsonl').open('a',encoding='utf8') as stream:stream.write(json.dumps(vr)+'\n')
                configure(family,cycle.case)
                if v<best:best=v;best_ep=ep+1;ex.save(agents,dims,dest/'best',dict(record,BEST_EPISODE=best_ep))
                ex.save(agents,dims,dest/f'checkpoints/ep_{ep+1}',record)
                print(f'{family} seed={seed} ep={ep+1}/{episodes} val={v:.1f} best={best:.1f}',flush=True)
            elif (ep+1)%10==0:print(f'{family} seed={seed} ep={ep+1}/{episodes} updates={updates}',flush=True)
            # Full state every ten completed episodes; also commit validation and requested test stop.
            if (ep+1)%10==0 or (ep+1)%validation_every==0 or ep+1==episodes or (stop_after and ep+1==stop_after):snapshot(ep+1)
            ex.atomic(dest/'progress.json',dict(status='training',episode=ep+1,total=episodes,
                best_episode=best_ep,best_validation_ttc=(best if math.isfinite(best) else None),updates=updates,
                recoverable=True,runtime_snapshot_every=10))
            if stop_after and ep+1==stop_after and ep+1<episodes:return
        configure(family,cycle.case);ex.save(agents,dims,dest/'last',record)
        ex.atomic(dest/'progress.json',dict(status='complete',episode=episodes,total=episodes,
            best_episode=best_ep,best_validation_ttc=best,updates=updates,recoverable=True))
    except Exception as err:
        ex.atomic(dest/'progress.json',dict(status='failed',error=str(err),recoverable=True));raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--out',type=Path,default=worker.d.STAGE/'comparison/Lei')
    p.add_argument('--family',choices=['nominal','breakdown','rework','transport'],default='nominal')
    p.add_argument('--episodes',type=int,default=2000);p.add_argument('--validation-every',type=int,default=100);p.add_argument('--stop-after',type=int)
    a=p.parse_args()
    gate=__import__('json').loads((worker.d.STAGE/'lei_preflight.json').read_text(encoding='utf8'))
    assert gate['status']=='passed' and gate['adapter_hash']==worker.ADAPTER_HASH
    assert __import__('json').loads((worker.d.STAGE/'lei_recovery_validation.json').read_text(encoding='utf8'))['status']=='passed'
    train(a.seed,a.out,a.episodes,a.validation_every,a.stop_after,a.family)
