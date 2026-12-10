"""Common recoverable pilot driver; main and Lei run in separate processes."""
from pathlib import Path
import argparse
import copy
import json
import math
import os
import random
import time
import candidate_common_v32 as c


def setup(arm, seed):
    if arm == 'Lei':
        import train_eatp_full_lei_v25 as model
        model.prepare('pickup_prefix')
        model.ex.prepare()
        module = model.prior
        cycle = module.ProblemCycle('breakdown', seed)
        model.configure('breakdown', cycle.case)
        agents = module.w.make_agents(seed)
        random.seed(seed)
        episode = module.episode
        prepare = lambda: model.prepare('pickup_prefix')
    else:
        import candidate_policy_v32 as policy
        model = policy.install(arm)
        cycle = model.ProblemCycle('breakdown', seed)
        model.configure('breakdown', cycle.case)
        model.torch.manual_seed(seed)
        model.np.random.seed(seed)
        random.seed(seed)
        model.sa._NORMS.clear()
        dims = model.sa.get_state_dims()
        agents = {}
        for index, role in enumerate(model.ex.ROLES):
            model.torch.manual_seed(seed + 104729 * (index + 1))
            agents[role] = model.tm.PPOAgent(dims[role], model.sa.CAND_W_DIM[role], name=role)
        model.torch.manual_seed(seed + 1000000)
        episode = model.checked_episode
        prepare = lambda: model.prepare('pickup_prefix')
    model.torch.set_num_threads(1)
    return model, agents, cycle, episode, prepare


def capture(model, agents):
    return dict(norm=copy.deepcopy(model.sa.state_norm_state_dict()),
        agents={role:dict(actor=a.actor.state_dict(), critic=a.critic.state_dict(),
            opt_actor=a.opt_actor.state_dict(), opt_critic=a.opt_critic.state_dict(),
            noise=a.noise, popart=vars(a.popart.rms), rew_rms=vars(a.rew_rms)) for role,a in agents.items()})


def restore(model, agents, saved):
    model.sa.load_state_norm(saved['norm'])
    for role, a in agents.items():
        s = saved['agents'][role]
        for name in ('actor','critic','opt_actor','opt_critic'):
            getattr(a, name).load_state_dict(s[name])
        a.noise = s['noise']
        a.popart.rms.__dict__.update(s['popart'])
        a.rew_rms.__dict__.update(s['rew_rms'])


def rng(model):
    return dict(torch_rng=model.torch.get_rng_state(), numpy_rng=model.np.random.get_state(),
                python_rng=random.getstate())


def restore_rng(model, state):
    model.torch.set_rng_state(state['torch_rng'])
    model.np.random.set_state(state['numpy_rng'])
    random.setstate(state['python_rng'])


def evaluate(model, agents, episode, cases, seeds, callback=None):
    saved_rng = rng(model)
    norms = copy.deepcopy(model.sa.state_norm_state_dict())
    rows = []
    try:
        for ci, case in enumerate(cases):
            for seed in seeds:
                result = episode(agents, case, seed, training=False, collect=False)
                info = result[-1]
                assert info['done'] and abs(info['independent_ttc'] - result[0]) < 1e-7
                rows.append(dict(case_index=ci, case=case, seed=seed, ttc=result[0],
                                 reward=info['reward_total'], done=True,
                                 workload_fingerprint=info['workload_fingerprint']))
                if callback:
                    callback(len(rows))
    finally:
        restore_rng(model, saved_rng)
        # Per-episode checks assert inference does not update any RMS values.
        # Restore the training flags too, so validation has no training side effect.
        model.sa.load_state_norm(norms)
    return dict(mean_ttc=float(model.np.mean([r['ttc'] for r in rows])), rows=rows)


def bundle(model, agents, dest, ep, score, record):
    target = dest / 'checkpoints' / f'ep_{ep}'
    # A crash may leave a prior uncommitted checkpoint: retain it explicitly.
    if target.exists():
        target = target.with_name(f'ep_{ep}_recovery_{time.time_ns()}')
    target.mkdir(parents=True)
    with (target/'model.pth').open('wb') as stream:
        model.torch.save(dict(**capture(model, agents), record=record, episode=ep), stream)
    c.atomic(target/'protocol.json', record)
    c.atomic(target/'checkpoint_manifest.json', dict(files={p.name:c.sha(p) for p in target.iterdir() if p.is_file()}))
    return dict(episode=ep, mean_ttc=score, path=target.relative_to(dest).as_posix(),
                manifest_sha256=c.sha(target/'checkpoint_manifest.json'))


def train(arm, seed, phase='training', total=300, every=100, start=200, stop_after=None,
          cases=None, seeds=None):
    plan = c.verify()
    model, agents, cycle, episode, prepare = setup(arm, seed)
    tm, sa, torch, np, config = model.tm, model.sa, model.torch, model.np, model.config
    cases = cases or plan['cases']
    seeds = seeds or plan['validation_seeds']
    dest = c.folder(arm, seed, phase)
    assert dest.resolve().is_relative_to(c.STAGE.resolve())
    dims = sa.get_state_dims()
    roles = tuple(agents)
    def tensor_signature(state):
        import hashlib
        digest = hashlib.sha256()
        for key,tensor in state.items():
            digest.update(key.encode())
            digest.update(str(tensor.dtype).encode())
            digest.update(str(tuple(tensor.shape)).encode())
            digest.update(tensor.detach().cpu().numpy().tobytes())
        return digest.hexdigest()
    initial = {f'{r}_{part}':tensor_signature(getattr(a,part).state_dict())
               for r,a in agents.items() for part in ('actor','critic')}
    record = dict(method=arm, seed=seed, total=total, validation_every=every,
        selection_start=start, cases=cases, validation_seeds=seeds, phase=phase,
        learning_rate_horizon=2000, plan_sha256=c.sha(c.STAGE/'plan.json'),
        EATP_semantic='pickup_prefix', reward='original EWT difference - 10 average machine idle increment',
        representation='Gaussian PDR' if arm=='original' else 'frozen local Lei' if arm=='Lei'
                       else 'categorical rule prior plus attention residual' if arm=='attention' else 'categorical rule prior',
        method_status='frozen local reproduction' if arm in ('original','Lei') else 'explicit methodological improvement',
        exact_author_implementation=False,
        author_code=False, critic_dims={r:a.critic_state_dim for r,a in agents.items()},
        initial_signatures=initial, problem_refresh='after_MUC_update', source_sha256=plan['source_sha256'])
    buffers = {r:tm.RolloutBuffer() for r in roles}
    first = committed = updates = 0
    records = []
    last = None
    if dest.exists():
        state = None
        for name in ('runtime_latest.pth','runtime_previous.pth'):
            if (dest/name).exists():
                try:
                    state = torch.load(dest/name, map_location='cpu', weights_only=False)
                    break
                except (EOFError, RuntimeError, ValueError, OSError):
                    continue
        assert state is not None and state['record'] == record
        restore(model, agents, state)
        first = committed = state['episode']
        updates = state['updates']
        records = state['validation_records']
        cycle.__dict__.clear()
        cycle.__dict__.update(state['cycle'])
        for r,b in buffers.items():
            b.__dict__.update(state['buffers'][r])
        restore_rng(model, state)
        for name in ('history.jsonl','validation.jsonl','updates.jsonl'):
            path = dest/name
            if path.exists():
                rows = [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]
                tail = [r for r in rows if r['episode'] > first]
                if tail:
                    c.atomic(dest/f'uncommitted_{name}_{time.time_ns()}.json', tail)
                path.write_text(''.join(json.dumps(r)+'\n' for r in rows if r['episode'] <= first), encoding='utf-8')
    else:
        dest.mkdir(parents=True)
        c.atomic(dest/'protocol.json', record)
    def publish(ep, status='running', phase_name='training', done=0):
        c.atomic(dest/'progress.json', dict(status=status, episode=ep, committed_episode=committed,
            total=total, method=arm, seed=seed, updates=updates, phase=phase_name,
            validation_completed=done, validation_total=len(cases)*len(seeds),
            last_training_ttc=last, refs=c.refs(records,start,total), updated=time.time()))
    def snapshot(ep):
        nonlocal committed
        state = dict(**capture(model,agents), **rng(model), record=record, dims=dims, episode=ep,
            updates=updates, cycle=vars(cycle), buffers={r:vars(b) for r,b in buffers.items()}, validation_records=records)
        temp = dest/f'runtime_next_{time.time_ns()}.tmp'
        with temp.open('wb') as stream:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        if (dest/'runtime_latest.pth').exists():
            os.replace(dest/'runtime_latest.pth', dest/'runtime_previous.pth')
        os.replace(temp, dest/'runtime_latest.pth')
        committed = ep
        c.atomic(dest/'selection.json', dict(status='complete' if ep==total else 'training',
                 committed_episode=ep, refs=c.refs(records,start,total)))
    if not first:
        snapshot(0)
    publish(first)
    try:
        for ep in range(first,total):
            prepare()
            tm.prepare_training_episode(agents,ep,2000)
            problem = dict(index=cycle.index, seed=cycle.problem_seed, case=dict(cycle.case))
            result = episode(agents,cycle.case,cycle.problem_seed,training=True,collect=True)
            for role,b in zip(roles,result[2:2+len(roles)]):
                buffers[role].extend(b)
            if len(buffers['task']) >= config.MEMORY_SIZE:
                metrics = {}
                for role,a in agents.items():
                    metrics[role] = a.update(buffers[role])
                    buffers[role].clear()
                    assert all(math.isfinite(v) for v in metrics[role].values() if isinstance(v,(int,float)))
                    assert all(bool(torch.isfinite(p).all()) for p in list(a.actor.parameters())+list(a.critic.parameters()))
                updates += 1
                cycle.after_update()
                c.append(dest/'updates.jsonl',dict(episode=ep+1, update=updates, metrics=metrics))
            last = result[0]
            c.append(dest/'history.jsonl',dict(episode=ep+1,ttc=last,decisions=result[1],done=result[-1]['done'],
                updates=updates,problem=problem,reward=result[-1]['reward_total'],
                lr=agents['task'].opt_actor.param_groups[0]['lr']))
            if (ep+1)%every == 0 or ep+1 == total:
                publish(ep+1,phase_name='validation')
                score = evaluate(model,agents,episode,cases,seeds,
                                 lambda n:publish(ep+1,phase_name='validation',done=n))
                ref = bundle(model,agents,dest,ep+1,score['mean_ttc'],record)
                records.append(ref)
                c.append(dest/'validation.jsonl',dict(episode=ep+1,**score,checkpoint=ref))
            if (ep+1)%10 == 0 or (ep+1)%every == 0 or ep+1 == total or ep+1 == stop_after:
                snapshot(ep+1)
            publish(ep+1)
            print(f'{arm} seed={seed} episode={ep+1}/{total} updates={updates} TTC={last:.2f}',flush=True)
            if ep+1 == stop_after and ep+1 < total:
                return dest
        c.verify()
        publish(total,status='complete',phase_name='complete')
        return dest
    except Exception as error:
        publish(ep+1,status='failed',phase_name=repr(error))
        raise


def test(arm, seed, phase='training'):
    plan = c.verify()
    dest = c.folder(arm,seed,phase)
    model,agents,cycle,episode,prepare = setup(arm,seed)
    refs = c.read(dest/'selection.json')['refs']
    for label, ref in refs.items():
        checkpoint = dest/ref['path']
        assert c.sha(checkpoint/'checkpoint_manifest.json') == ref['manifest_sha256']
        for name,digest in c.read(checkpoint/'checkpoint_manifest.json')['files'].items():
            assert c.sha(checkpoint/name)==digest
        state = model.torch.load(checkpoint/'model.pth',map_location='cpu',weights_only=False)
        restore(model,agents,state)
        result = evaluate(model,agents,episode,plan['cases'],plan['test_seeds'])
        c.atomic(dest/f'test_{label}.json',dict(status='complete',method=arm,training_seed=seed,
                    checkpoint=ref,**result))
        print(f'test {arm} {seed} {label} {result["mean_ttc"]:.2f}',flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arm',choices=c.ARMS,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--phase',default='training')
    p.add_argument('--total',type=int,default=300)
    p.add_argument('--every',type=int,default=100)
    p.add_argument('--start',type=int,default=200)
    p.add_argument('--stop-after',type=int)
    p.add_argument('--test',action='store_true')
    a=p.parse_args()
    if a.test:
        test(a.arm,a.seed,a.phase)
    else:
        train(a.arm,a.seed,a.phase,a.total,a.every,a.start,a.stop_after)
