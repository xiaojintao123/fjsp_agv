"""Recoverable fault factorial training with frozen v10 algorithms and a 128-episode limit."""
from pathlib import Path
import argparse,hashlib,json,math,os,random,time,shutil
import fault_factorial_v11 as w
tm,sa,config,np,torch=w.tm,w.sa,w.config,w.np,w.torch
DRIVER_HASH=w.sha(Path(__file__))

def train(family,variant,seed,episodes=2000,validation_every=100,stop_after=None,out=None):
    w.verify();contract=w.prepare(variant)
    dest=Path(out or w.STAGE/'training')/variant/family/f'seed_{seed}'
    cycle=w.ProblemCycle(family,seed);w.configure(family,cycle.case)
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed);sa._NORMS.clear()
    dims=sa.get_state_dims();agents={}
    for index,r in enumerate(w.ex.ROLES):
        torch.manual_seed(seed+104729*(index+1))
        agents[r]=tm.PPOAgent(dims[r],sa.CAND_W_DIM[r],name=r)
    torch.manual_seed(seed+1000000)
    buffers={r:tm.RolloutBuffer() for r in w.ex.ROLES}
    record=dict(**contract,SEED=seed,EPISODES=episodes,FAMILY=family,RECOVERY_DRIVER_HASH=DRIVER_HASH,
        ACTION_DIST='gaussian',POPART_ENABLED=True,W_ADJ_VALUES=dict(config.W_ADJ_VALUES),
        VALIDATION_CASES=w.validation_cases(family),VALIDATION_SEEDS=list(range(61000,61005)),
        PROBLEM_REFRESH='after_MUC_update',CHECKPOINT_SELECTION='fixed_validation_only',RUN_SCOPE='fault_factorial_short_screen',
        VALIDATION_EVERY=validation_every,PILOT_LIMIT=128 if episodes==2000 else episodes,ROLE_SEED_SCHEME='seed+104729*(role_index+1); rollout seed+1000000')
    first=updates=0;best=float('inf');best_ep=None
    if dest.exists():
        saved=None
        for path in (dest/'runtime_latest.pth',dest/'runtime_previous.pth'):
            if not path.exists():continue
            try:saved=torch.load(path,map_location='cpu',weights_only=False);break
            except (EOFError,RuntimeError,ValueError):continue
        if saved is None:raise RuntimeError('Existing run has no recoverable snapshot; refusing overwrite')
        assert saved['record']==record and saved['dims']==dims
        first,updates,best,best_ep=saved['episode'],saved['updates'],saved['best'],saved['best_ep']
        cycle.__dict__.clear();cycle.__dict__.update(saved['cycle'])
        for role,a in agents.items():
            s=saved['agents'][role]
            for name in ('actor','critic'):getattr(a,name).load_state_dict(s[name])
            for name in ('opt_actor','opt_critic'):getattr(a,name).load_state_dict(s[name])
            a.noise=s['noise'];a.popart.rms.__dict__.update(s['popart']);a.rew_rms.__dict__.update(s['rew_rms'])
            buffers[role].__dict__.update(saved['buffers'][role])
        sa.load_state_norm(saved['norm'],expected_dims=dims)
        for name in ('history.jsonl','validation.jsonl'):
            path=dest/name
            if path.exists():
                kept=[json.loads(line) for line in path.read_text(encoding='utf8').splitlines() if line.strip()]
                path.write_text(''.join(json.dumps(r)+'\n' for r in kept if r['episode']<=first),encoding='utf8')
        # A crash between best-save and runtime commit must not leave a future
        # best checkpoint paired with an older restored optimizer/normalizer.
        best_folder=dest/'best'
        if best_folder.exists():
            assert best_folder.resolve().is_relative_to(dest.resolve())
            os.replace(best_folder,dest/f'best_uncommitted_{time.time_ns()}')
        if best_ep:
            committed=dest/f'checkpoints/ep_{best_ep}'
            w.verify_checkpoint_bundle(committed)
            shutil.copytree(committed,best_folder)
            cal=w.read(best_folder/'caliber.json');cal['BEST_EPISODE']=best_ep
            w.atomic(best_folder/'caliber.json',cal)
            # caliber is part of the bundle, so commit its revised hash too.
            manifest=w.read(best_folder/'checkpoint_manifest.json')
            manifest['files']['caliber.json']=w.sha(best_folder/'caliber.json')
            w.atomic(best_folder/'checkpoint_manifest.json',manifest)
        torch.set_rng_state(saved['torch_rng']);np.random.set_state(saved['numpy_rng']);random.setstate(saved['python_rng'])
    else:dest.mkdir(parents=True);w.atomic(dest/'protocol.json',record)

    def snapshot(ep):
        payload=dict(record=record,dims=dims,episode=ep,updates=updates,best=best,best_ep=best_ep,
            cycle=vars(cycle),norm=sa.state_norm_state_dict(),buffers={r:vars(b) for r,b in buffers.items()},
            torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate(),
            agents={r:dict(actor=a.actor.state_dict(),critic=a.critic.state_dict(),
                opt_actor=a.opt_actor.state_dict(),opt_critic=a.opt_critic.state_dict(),
                noise=a.noise,popart=vars(a.popart.rms),rew_rms=vars(a.rew_rms)) for r,a in agents.items()})
        tmp=dest/'runtime_next.tmp'
        with tmp.open('wb') as stream:torch.save(payload,stream);stream.flush();os.fsync(stream.fileno())
        latest=dest/'runtime_latest.pth'
        if latest.exists():os.replace(latest,dest/'runtime_previous.pth')
        os.replace(tmp,latest)

    if not first:snapshot(0)
    for ep in range(first,episodes):
        w.prepare(variant,agents);tm.prepare_training_episode(agents,ep,episodes)
        problem=dict(index=cycle.index,seed=cycle.problem_seed,case=dict(cycle.case))
        r=w.checked_episode(agents,family,cycle.case,cycle.problem_seed,training=True,collect=True)
        for role,b in zip(w.ex.ROLES,r[2:5]):buffers[role].extend(b)
        updated=len(buffers['task'])>=config.MEMORY_SIZE
        if updated:
            for role,a in agents.items():a.update(buffers[role]);buffers[role].clear()
            updates+=1;cycle.after_update()
        row=dict(episode=ep+1,ttc=r[0],done=r[-1]['done'],decisions=r[1],problem=problem,updates=updates,
            machine_ties=r[-1]['machine_ties'],tie_choices_changed=r[-1]['tie_choices_changed'],
            **{key:r[-1][key] for key in ('machine_choices','pre_mean_norm_sum','mean_norm_sum',
                'pre_mean_over_one','scale_rounding_tie','tie_rule_disagreement')})
        with (dest/'history.jsonl').open('a',encoding='utf8') as stream:stream.write(json.dumps(row)+'\n')
        if (ep+1)%validation_every==0 or ep+1==episodes:
            evaluation=w.evaluate(agents,record['VALIDATION_SEEDS'])
            val=evaluation['mean_ttc']
            with (dest/'validation.jsonl').open('a',encoding='utf8') as stream:stream.write(json.dumps(dict(episode=ep+1,**evaluation))+'\n')
            w.ex.save(agents,dims,dest/f'checkpoints/ep_{ep+1}',record)
            if val<best:
                best,best_ep=val,ep+1
                w.ex.save(agents,dims,dest/'best',dict(record,BEST_EPISODE=best_ep))
        if (ep+1)%10==0 or ep+1==episodes or (stop_after and ep+1==stop_after) or (ep+1)%validation_every==0:snapshot(ep+1)
        w.atomic(dest/'progress.json',dict(status='complete' if ep+1==(stop_after or episodes) else 'training',episode=ep+1,
            total=stop_after or episodes,paper_schedule_horizon=episodes,best_episode=best_ep,best_validation_ttc=best if math.isfinite(best) else None,updates=updates))
        print(f'{variant} {family} seed={seed} episode={ep+1}/{episodes} updates={updates}',flush=True)
        if stop_after and ep+1==stop_after and ep+1<episodes:return dest
    return dest

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cell',choices=list(w.CELLS),required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--phase',choices=['screening','replication'],default='screening')
    a=p.parse_args();w.verify()
    assert w.read(w.STAGE/'preflight_gate.json')['status']=='passed'
    if a.phase=='screening':
        assert a.cell in ('cap_only','tie_only') and a.seed in (81,82)
        out=w.STAGE/'training'
    else:
        selection=w.read(w.STAGE/'selection.json')
        assert selection['screen_passed'] and a.seed==83
        assert a.cell in ('baseline',selection['selected_cell'])
        out=w.STAGE/'replication'
    train('breakdown',a.cell,a.seed,episodes=2000,validation_every=64,stop_after=128,out=out)
