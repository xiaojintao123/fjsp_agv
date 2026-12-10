"""Frozen factorial head diagnosis and replay of existing updates; no optimizer steps.

This is diagnostic reuse of validation data, never a new benchmark or selection.
"""
import argparse
from copy import deepcopy
from dataclasses import asdict
import gzip
from itertools import product
import json
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter, sleep
import traceback

from .atomic_io import atomic_json
from .paired_common import digest, fingerprint
from .runner import torch_runtime

WINDOWS = [(730, 0, 5), (731, 20, 25), (732, 10, 15)]
COMBOS = [''.join(map(str, bits)) for bits in product((0, 1), repeat=3)]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def checkpoint(parent, seed, ep):
    return parent/'models'/'task_work'/f'seed_{seed}'/('step0.pt' if ep == 0 else f'checkpoint_{ep:03d}.pt')


def dump_gz(path, rows):
    with gzip.open(path, 'wt', encoding='utf-8', compresslevel=3) as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False)+'\n')


def compose(before, after, bits):
    """Task base, work column, conditional crew; critic always stays before."""
    result = dict(before)
    for prefix, bit in zip(('task_actor.base.', 'task_actor.work_weight', 'worker_actor.'), bits):
        if bit == '1':
            result.update({k: v for k, v in after.items() if k.startswith(prefix)})
    return result


def verify(root):
    root = Path(root)
    if digest(root/'plan.json') != (root/'plan.sha256').read_text().strip():
        raise ValueError('Diagnostic plan changed')
    plan = read(root/'plan.json')
    for path, expected in plan['protected_files'].items():
        if digest(path) != expected:
            raise ValueError('Protected input changed: '+path)
    for name, expected in read(root/'source_manifest.json').items():
        if digest(root/'source'/'factory_worker'/name) != expected:
            raise ValueError('Frozen diagnostic code changed: '+name)
    return plan


def prepare(parent, root):
    parent, root = Path(parent).resolve(), Path(root).resolve()
    from .train_task_work_paired import verify_execution
    protocol = verify_execution(parent, True)
    if root.exists():
        raise ValueError('Choose a new diagnostic directory')
    root.mkdir(parents=True)
    shutil.copytree(parent/'execution'/'source'/'factory_worker', root/'source'/'factory_worker')
    shutil.copy2(__file__, root/'source'/'factory_worker'/Path(__file__).name)
    shutil.copy2(Path(__file__).parent/'audit_credit_readonly.py', root/'source'/'factory_worker'/'audit_credit_readonly.py')
    protected = list(parent.glob('models/*/seed_*/*.pt'))
    protected += list(parent.glob('models/*/seed_*/*.json'))
    protected += [parent/n for n in ('protocol.json', 'selection_lock.json', 'dataset_manifest.json',
                                   'test_dataset_manifest.json', 'training.jsonl', 'validation.jsonl', 'test.jsonl')]
    protected += list(parent.glob('datasets/*/*.json'))
    cases = []
    for c in protocol['cases']['validation']:
        path = parent/'datasets'/'validation'/f"case_{c['scenario']}_{c['data_seed']}.json"
        cases.append({**c, 'path': str(path)})
    windows = []
    for seed, a, b in WINDOWS:
        replays = []
        for ep in range(a+1, b+1):
            spec = protocol['cases']['train'][ep-1]
            replays.append({'episode': ep, 'before_checkpoint': str(checkpoint(parent, seed, ep-1)),
                            'after_checkpoint': str(checkpoint(parent, seed, ep)),
                            'case': str(parent/'datasets'/'train'/f"case_{spec['scenario']}_{spec['data_seed']}.json"),
                            'expected_row': str(parent/'models'/'task_work'/f'seed_{seed}'/f'episode_{ep:03d}.json')})
        windows.append({'seed': seed, 'before': a, 'after': b, 'replays': replays})
    plan = {'title': '固定模型：730/731退化与732改善的分支及更新对照',
            'date': '2026-11-24', 'parent': str(parent), 'cases': cases, 'windows': windows,
            'combos': COMBOS, 'bits': ['task_base', 'absolute_work_column', 'worker'],
            'critic_in_behavior': 'always before; critic cannot choose actions',
            'behavior_rollouts': len(cases)*len(COMBOS)*len(windows), 'existing_trajectory_replays': 15,
            'new_training_episodes': 0, 'optimizer_steps': 0,
            'head_crossover': '2x2x2 at each interval, conditional crew reacts to the actually chosen task and state',
            'controls': '000 and111 must exactly reproduce original validation deliveries and scores; files and state hashes stay fixed',
            'credit': 'Replay every existing training trajectory in each five-episode window from saved RNG; compare actual committed changes on that same cache and inspect first-minibatch policy/entropy/value gradients without steps',
            'limitations': 'Validation reuse, warm starts, 3 seeds, one template; sampled returns are not expected values; hybrid heads are off-training combinations; no new superiority, repair or selection claim',
            'protected_files': {str(p): digest(p) for p in sorted(set(protected))}}
    atomic_json(root/'plan.json', plan)
    (root/'plan.sha256').write_text(digest(root/'plan.json'), encoding='utf-8')
    atomic_json(root/'source_manifest.json', {p.name: digest(p) for p in sorted((root/'source'/'factory_worker').glob('*.py'))})
    launch = ('import sys\nfrom pathlib import Path\nsys.path.insert(0,str(Path(__file__).resolve().parent))\n'
              'sys.path.insert(1,'+repr(str(Path(protocol['project_root'])/'_pylib'))+')\n'
              'from factory_worker.audit_task_work_drift import main\nif __name__=="__main__": main()\n')
    (root/'source'/'launch.py').write_text(launch, encoding='utf-8')
    for d in ('behavior', 'traces', 'credit', 'worker_status'):
        (root/d).mkdir()
    atomic_json(root/'status.json', {'phase': 'prepared', 'behavior_total': 192, 'replay_total': 15,
                                    'optimizer_steps': 0, 'new_training_episodes': 0})
    print(json.dumps({'run_dir': str(root), 'behavior_rollouts': 192, 'existing_replays': 15, 'new_training_episodes': 0}))


def present_mask(batch, decisions):
    import torch
    present = torch.zeros_like(batch['task_mask'])
    for i, d in enumerate(decisions):
        present[i, :len(d.task_ids)] = True
    return present


def cached_outputs(model, batch, present):
    """Batch probabilities plus production float32 deterministic tie convention."""
    import torch
    from torch.distributions import Categorical
    from .task_work_cache import task_work_distributions
    fields = {k: [] for k in ('task_logp', 'crew_logp', 'task_entropy', 'crew_entropy', 'task_best', 'crew_best', 'task_margin', 'crew_margin', 'value')}
    with torch.no_grad():
        for ix in torch.arange(len(batch['old_joint'])).split(128):
            td, cd = task_work_distributions(model, batch, ix)
            logits = model.task_actor(batch['task'][ix], batch['extra'][ix]).squeeze(-1)
            rank = Categorical(logits=logits.masked_fill(~present[ix], -1e9)).logits.masked_fill(~batch['task_mask'][ix], -1e9)
            top = rank.topk(min(2, rank.shape[1]), dim=1).values
            ctop = cd.logits.topk(min(2, cd.logits.shape[1]), dim=1).values
            for name, value in [('task_logp', td.log_prob(batch['task_index'][ix])), ('crew_logp', cd.log_prob(batch['crew_index'][ix])),
                                ('task_entropy', td.entropy()), ('crew_entropy', cd.entropy()),
                                ('task_best', rank.argmax(1)), ('crew_best', cd.logits.argmax(1)),
                                ('task_margin', top[:, 0]-top[:, -1]), ('crew_margin', ctop[:, 0]-ctop[:, -1]),
                                ('value', model.critic(batch['global'][ix]).squeeze(-1))]:
                fields[name].append(value)
    result = {name: torch.cat(values) for name, values in fields.items()}
    # Padding/batching changes GEMM accumulation at float32 near-ties. Keep
    # probability summaries batched, but audit rankings through the original
    # per-state matrix shapes and Categorical normalization, including masking
    # only after the full-support task normalization used in production.
    exact = {key: [] for key in ('task_best','crew_best','task_margin','crew_margin')}
    with torch.no_grad():
        for i in range(len(batch['old_joint'])):
            nt, nc = int(present[i].sum()), int(batch['crew_mask'][i].sum())
            raw_t = model.task_actor(batch['task'][i,:nt],batch['extra'][i,:nt]).flatten()
            rank = Categorical(logits=raw_t).logits.masked_fill(~batch['task_mask'][i,:nt],-1e9)
            rank_c = Categorical(logits=model.worker_actor(batch['worker'][i,:nc]).flatten()).logits
            tv = rank.topk(min(2,nt)).values;cv = rank_c.topk(min(2,nc)).values
            exact['task_best'].append(rank.argmax());exact['crew_best'].append(rank_c.argmax())
            exact['task_margin'].append(tv[0]-tv[-1]);exact['crew_margin'].append(cv[0]-cv[-1])
    result.update({name:torch.stack(values) for name,values in exact.items()})
    return result


def vector_summary(x):
    import torch
    if not x.numel(): return {'n': 0}
    return {'n': int(x.numel()), 'mean': float(x.mean()), 'std': float(x.std(unbiased=False)),
            'rms': float(x.square().mean().sqrt()), 'min': float(x.min()), 'max': float(x.max())}


def correlation(a, b):
    import torch
    if len(a) < 2: return None
    a, b = a-a.mean(), b-b.mean()
    den = float(a.norm()*b.norm())
    return float((a@b)/den) if den > 1e-15 else None


def change_summary(before, after, batch, advantages=None):
    import torch
    result = {}
    for role, mask_key, log_key in [('task', 'task_mask', 'task_logp'), ('crew', 'crew_mask', 'crew_logp')]:
        multi = batch[mask_key].sum(1) > 1
        robust = multi & (before[role+'_margin'] > 1e-6)
        changed = before[role+'_best'] != after[role+'_best']
        delta = after[log_key]-before[log_key]
        result[role] = {'multiple_choice_states': int(multi.sum()), 'choice_flips': int((changed & multi).sum()),
                        'robust_states': int(robust.sum()), 'robust_flips': int((changed & robust).sum()),
                        'before_margin': vector_summary(before[role+'_margin'][multi]),
                        'after_margin': vector_summary(after[role+'_margin'][multi]),
                        'chosen_logp_change': vector_summary(delta[multi]),
                        'before_entropy': vector_summary(before[role+'_entropy'][multi]),
                        'after_entropy': vector_summary(after[role+'_entropy'][multi])}
        if advantages is not None:
            informative = multi & (advantages.abs() > 1e-6) & (delta.abs() > 1e-8)
            result[role].update(advantage_logp_change_correlation=correlation(advantages[multi], delta[multi]),
                                advantage_aligned_fraction=float((advantages[informative]*delta[informative] > 0).float().mean()) if informative.any() else None,
                                joint_surrogate_role_first_order=float((advantages[multi]*delta[multi]).mean()) if multi.any() else None)
    ratio = ((after['task_logp']+after['crew_logp'])-(before['task_logp']+before['crew_logp'])).exp()
    result['joint_ratio'] = vector_summary(ratio)
    result['joint_ratio_outside_0p8_1p2_fraction'] = float(((ratio < .8) | (ratio > 1.2)).float().mean())
    return result


def gradients(model, optimizer, batch, advantages, targets, first_indices):
    """The exact first minibatch objective, measured without backward or step."""
    import torch
    from .task_work_cache import task_work_distributions
    from .audit_credit_readonly import norm, cosine
    ix = first_indices
    td, cd = task_work_distributions(model, batch, ix)
    logp = td.log_prob(batch['task_index'][ix])+cd.log_prob(batch['crew_index'][ix])
    ratio = (logp-batch['old_joint'][ix]).exp()
    policy_loss = -torch.minimum(ratio*advantages[ix], ratio.clamp(.8, 1.2)*advantages[ix]).mean()
    entropy_loss = -.01*(td.entropy()+cd.entropy()).mean()
    value_loss = .5*(model.critic(batch['global'][ix]).squeeze(-1)-targets[ix]).square().mean()
    named = list(model.named_parameters()); ps = [p for _, p in named]
    def gs(loss, retain):
        raw = torch.autograd.grad(loss, ps, retain_graph=retain, allow_unused=True)
        return [torch.zeros_like(p) if g is None else g.detach() for p, g in zip(ps, raw)]
    pg, eg, vg = gs(policy_loss, True), gs(entropy_loss, True), gs(value_loss, False)
    total = [p+e+v for p, e, v in zip(pg, eg, vg)]; total_norm = norm(total)
    roles = {}
    for role, prefix in [('task_base', 'task_actor.base.'), ('work_column', 'task_actor.work_weight'), ('worker', 'worker_actor.'), ('critic', 'critic.')]:
        chosen = [i for i, (n, _) in enumerate(named) if n.startswith(prefix)]
        take = lambda x: [x[i] for i in chosen]
        roles[role] = {'policy_gradient_norm': norm(take(pg)), 'entropy_gradient_norm': norm(take(eg)),
                       'value_gradient_norm': norm(take(vg)), 'total_gradient_norm': norm(take(total)),
                       'policy_entropy_cosine': cosine(take(pg), take(eg)),
                       'value_squared_norm_share': norm(take(vg))**2/max(1e-30, total_norm**2)}
    return {'size': len(ix), 'indices': ix.tolist(), 'policy_loss': float(policy_loss.detach()),
            'entropy_loss': float(entropy_loss.detach()), 'value_loss': float(value_loss.detach()),
            'global_gradient_norm': total_norm, 'global_clip_multiplier': min(1., .5/(total_norm+1e-6)),
            'roles': roles, 'optimizer_steps': 0}


def behavior(root, window, plan):
    torch = torch_runtime()
    from .train_task_work_paired import load_model
    from .delivery_learning import episode
    from .task_work_cache import sample_task_work, pack_task_work
    from .diagnose_delivery import compare_original
    parent = Path(plan['parent']); seed = window['seed']; a = window['before']; b = window['after']
    payloads = {e: torch.load(checkpoint(parent, seed, e), map_location='cpu', weights_only=False) for e in (a, b)}
    models = {}
    for bits in COMBOS:
        model, _ = load_model(payloads[a], 'task_work')
        model.load_state_dict(compose(payloads[a]['state_dict'], payloads[b]['state_dict'], bits)); model.eval()
        models[bits] = model
    references = {e: {r['data_seed']: r for r in read(parent/'models'/'task_work'/f'seed_{seed}'/f'validation_{e:03d}.json')['results']} for e in (a, b)}
    for ci, spec in enumerate(plan['cases']):
        case = read(spec['path'])
        for bits in COMBOS:
            uid = f"s{seed}_d{spec['data_seed']}_B{bits}"; target = root/'behavior'/f'{uid}.json'
            if target.exists(): continue
            atomic_json(root/'worker_status'/f'{seed}.json', {'phase': 'factorial_rollout', 'case_index': ci, 'data_seed': spec['data_seed'], 'bits': bits})
            model = models[bits]; frozen = fingerprint(model.state_dict()); trace = []
            def sampler(m, env, deterministic=False):
                d = sample_task_work(m, env, deterministic)
                trace.append({'step': len(trace), 'time': env.t, 'task': d.task_id, 'workers': d.worker_ids,
                              'legal_tasks': sum(d.task_mask), 'crew_choices': len(d.crew_ids),
                              'work_minutes': d.task_work_minutes[d.task_index]})
                return d
            t0 = perf_counter(); endpoint = bits in ('000', '111')
            ds, rewards, result, env = episode(case, model, deterministic=True, collect=endpoint, sampler=sampler)
            result.update(seed=seed, before=a, after=b, bits=bits, elapsed_seconds=perf_counter()-t0,
                          schedule_sha256=fingerprint(env.records))
            if endpoint:
                compare_original(result, references[a if bits == '000' else b][spec['data_seed']])
                result['original_validation_reproduced'] = True
                # Check the batching path against the exact executed endpoint choices.
                batch = pack_task_work(ds); present = present_mask(batch, ds)
                outputs = {key: cached_outputs(m, batch, present) for key, m in models.items()}
                for role, index in [('task', 'task_index'), ('crew', 'crew_index')]:
                    if not torch.equal(outputs[bits][role+'_best'], batch[index]):
                        raise RuntimeError('Batched deterministic choices differ from production')
                result['same_state'] = {key: change_summary(outputs['000'], out, batch) for key, out in outputs.items()}
                dump_gz(root/'traces'/f'{uid}_schedule.jsonl.gz', env.records)
            if frozen != fingerprint(model.state_dict()): raise RuntimeError('Behavior audit changed model')
            dump_gz(root/'traces'/f'{uid}_decisions.jsonl.gz', trace)
            atomic_json(target, result)
        print(json.dumps({'seed': seed, 'completed_cases': ci+1, 'factorial_rollouts': (ci+1)*8}), flush=True)


def credit(root, window, plan):
    torch = torch_runtime()
    from .train_task_work_paired import load_model
    from .delivery_learning import episode
    from .task_work_cache import sample_task_work, pack_task_work, replay_task_work_batch
    from .task_work_update import advantages_and_targets
    from .masked_delivery import cache_summary
    from .diagnose_delivery import compare_original
    from .audit_credit_readonly import norm, cosine
    seed = window['seed']
    for job in window['replays']:
        ep = job['episode']; target = root/'credit'/f's{seed}_e{ep:03d}.json'
        if target.exists(): continue
        atomic_json(root/'worker_status'/f'{seed}.json', {'phase': 'existing_trajectory_replay', 'episode': ep})
        before_payload = torch.load(job['before_checkpoint'], map_location='cpu', weights_only=False)
        after_payload = torch.load(job['after_checkpoint'], map_location='cpu', weights_only=False)
        model, opt = load_model(before_payload, 'task_work', restore_rng=True); model.train()
        initial = fingerprint((model.state_dict(), opt.state_dict()))
        ds, rewards, r, env = episode(read(job['case']), model, collect=True, sampler=sample_task_work)
        expected = read(job['expected_row']); compare_original(r, expected)
        if cache_summary(ds) != expected['cache']: raise RuntimeError('Stochastic episode cache count differs')
        first_indices = torch.randperm(len(ds))[:128]  # Original first PPO minibatch; no updates follow.
        batch = pack_task_work(ds); present = present_mask(batch, ds)
        replay = replay_task_work_batch(model, batch)
        advantages, targets = advantages_and_targets(batch, rewards)
        raw_gae = targets-batch['old_value']; mc = torch.tensor(rewards).flip(0).cumsum(0).flip(0)
        old_outputs = cached_outputs(model, batch, present)
        newer, _ = load_model(after_payload, 'task_work'); newer.eval()
        new_outputs = cached_outputs(newer, batch, present)
        update = change_summary(old_outputs, new_outputs, batch, advantages)
        value = {'sampled_MC_residual': vector_summary(batch['old_value']-mc), 'raw_GAE': vector_summary(raw_gae),
                 'raw_GAE_MC_residual_correlation': correlation(raw_gae, mc-batch['old_value']),
                 'rewards_nonzero': sum(abs(r) > 1e-12 for r in rewards),
                 'deadline_penalty_steps': [i for i, r in enumerate(rewards) if r <= -1.],
                 'direct_penalty_GAE_weight_100_steps': .95**100, 'orders': {}}
        for oid in ('N01', 'N02', 'U01'):
            ix = torch.tensor([d.task_id.startswith(oid+'/') for d in ds])
            value['orders'][oid] = {'normalized_advantage': vector_summary(advantages[ix]),
                                    'sampled_remaining_return': vector_summary(mc[ix]),
                                    'critic_minus_sampled_return': vector_summary((batch['old_value']-mc)[ix])}
        g = gradients(model, opt, batch, advantages, targets, first_indices)
        # Actual committed displacement vs first-minibatch descent is descriptive:
        # the displacement includes all four epochs and Adam's carried moments.
        with torch.enable_grad():
            from .task_work_cache import task_work_distributions
            td, cd = task_work_distributions(model, batch, first_indices)
            joint = td.log_prob(batch['task_index'][first_indices])+cd.log_prob(batch['crew_index'][first_indices])
            ratio = (joint-batch['old_joint'][first_indices]).exp()
            pl = -torch.minimum(ratio*advantages[first_indices], ratio.clamp(.8,1.2)*advantages[first_indices]).mean()
            named = list(model.named_parameters())
            pgs = torch.autograd.grad(pl, [p for _, p in named], allow_unused=True)
        for role, prefix in [('task_base','task_actor.base.'),('work_column','task_actor.work_weight'),('worker','worker_actor.'),('critic','critic.')]:
            indices = [i for i, (n,p) in enumerate(named) if n.startswith(prefix)]
            displacement = [after_payload['state_dict'][named[i][0]]-p.detach() for i in indices for p in [named[i][1]]]
            neg_gradient = [-pgs[i] if pgs[i] is not None else torch.zeros_like(named[i][1]) for i in indices]
            g['roles'][role].update(actual_parameter_delta_norm=norm(displacement),
                                    actual_delta_cosine_first_policy_descent=cosine(displacement, neg_gradient))
        # Isolate work-column changes on the exact cached states, before base drift.
        hybrid, _ = load_model(before_payload, 'task_work')
        hybrid.load_state_dict(compose(before_payload['state_dict'],after_payload['state_dict'],'010'))
        work_only = cached_outputs(hybrid, batch, present)
        row = {'seed': seed, 'episode': ep, 'data_seed': r['data_seed'], 'scenario': r['scenario'], 'delivery': r['delivery'],
               'return': r['return'], 'original_record_reproduced': True, 'cache': cache_summary(ds), 'probability_replay': replay,
               'value_advantages': value, 'first_minibatch': g, 'actual_committed_change': update,
               'work_column_only_change': change_summary(old_outputs, work_only, batch, advantages),
               'work_column_norm_before': float(model.task_actor.work_weight.detach().norm()),
               'work_column_norm_after': float(newer.task_actor.work_weight.detach().norm()),
               'new_training_episodes': 0, 'optimizer_steps': 0,
               'limitations': 'Same cached stochastic trajectory; neither sampled MC nor GAE is causal action value. Full committed change is not solely first-minibatch direction.'}
        if fingerprint((model.state_dict(),opt.state_dict())) != initial: raise RuntimeError('Read-only credit audit changed weights or Adam')
        row['model_and_optimizer_unchanged'] = True
        dump_gz(root/'credit'/f's{seed}_e{ep:03d}_cache.jsonl.gz', ({'decision':asdict(d),'reward':r} for d,r in zip(ds,rewards)))
        dump_gz(root/'credit'/f's{seed}_e{ep:03d}_signals.jsonl.gz', ({'index':i,'task':d.task_id,'time_features':d.global_state,
                    'reward':rewards[i],'value':d.old_value,'sampled_MC':float(mc[i]),'raw_GAE':float(raw_gae[i]),'advantage':float(advantages[i]),
                    'task_logp_delta':float(new_outputs['task_logp'][i]-old_outputs['task_logp'][i]),
                    'crew_logp_delta':float(new_outputs['crew_logp'][i]-old_outputs['crew_logp'][i])} for i,d in enumerate(ds)))
        atomic_json(target,row)
        print(json.dumps({'seed':seed,'reproduced_episode':ep,'new_training':0,'optimizer_steps':0}),flush=True)


def run_seed(root, seed):
    root = Path(root); plan = verify(root)
    try:
        window = next(w for w in plan['windows'] if w['seed'] == seed)
        behavior(root, window, plan)
        credit(root, window, plan)
        verify(root)
        atomic_json(root/'worker_status'/f'{seed}.json', {'phase':'complete','behavior_rollouts':64,'existing_replays':5,'new_training_episodes':0})
    except Exception:
        (root/f'failure_{seed}.txt').write_text(traceback.format_exc(),encoding='utf-8')
        raise


def run(root):
    root = Path(root).resolve(); plan = verify(root); jobs=[]
    for w in plan['windows']:
        seed=w['seed']; out=open(root/f'worker_{seed}.log','a',encoding='utf-8');err=open(root/f'worker_{seed}.err','a',encoding='utf-8')
        proc=subprocess.Popen([sys.executable,'-X','utf8',str(root/'source'/'launch.py'),'seed',str(root),'--seed',str(seed)],stdout=out,stderr=err)
        jobs.append((proc,out,err))
    while any(p.poll() is None for p,_,_ in jobs):
        atomic_json(root/'status.json',{'phase':'fixed_model_diagnosis','behavior_completed':len(list((root/'behavior').glob('*.json'))),
                    'behavior_total':192,'replays_completed':len(list((root/'credit').glob('*.json'))),'replay_total':15,
                    'optimizer_steps':0,'new_training_episodes':0})
        sleep(3)
    for p,out,err in jobs:
        out.close();err.close()
        if p.returncode: raise RuntimeError('A fixed-model audit worker failed; inspect worker logs')
    verify(root)
    rows=[read(p) for p in (root/'behavior').glob('*.json')];credits=[read(p) for p in (root/'credit').glob('*.json')]
    if len(rows)!=192 or len(credits)!=15:raise RuntimeError('Incomplete diagnosis')
    atomic_json(root/'complete.json',{'behavior_rollouts':len(rows),'endpoint_reproductions':sum(r.get('original_validation_reproduced',False) for r in rows),
                'existing_trajectory_replays':len(credits),'all_original_records_reproduced':all(c['original_record_reproduced'] for c in credits),
                'all_resources_valid':all(r['resource_valid'] for r in rows),'protected_files_unchanged':True,'optimizer_steps':0,'new_training_episodes':0})
    atomic_json(root/'status.json',{'phase':'complete','behavior_completed':192,'behavior_total':192,'replays_completed':15,'replay_total':15,
                                    'optimizer_steps':0,'new_training_episodes':0})
    print(json.dumps(read(root/'complete.json')),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','run','seed']);p.add_argument('root');p.add_argument('--parent');p.add_argument('--seed',type=int);a=p.parse_args()
    if a.command=='prepare':prepare(a.parent,a.root)
    elif a.command=='seed':run_seed(a.root,a.seed)
    else:run(a.root)


if __name__=='__main__':main()
