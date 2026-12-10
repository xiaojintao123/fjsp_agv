"""Fixed-actor operation-input pilot with input-only sequence-state selection."""
import argparse
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
from time import sleep
import traceback

from .aligned_value_calibration import (read, verify, gzread, gzwrite, generate,
                                       case_path, lock_models)
from .atomic_io import atomic_json
from .paired_common import digest, fingerprint, save_checkpoint
from .runner import torch_runtime


def prepare(previous, root):
    from .aligned_value_features import extra_names
    from .operation_value_features import operation_names
    previous, root = Path(previous).resolve(), Path(root).resolve()
    old = verify(previous)
    if not read(previous/'completion_audit.json')['passed']:
        raise ValueError('Previous calibration audit incomplete')
    if root.exists():
        raise ValueError('Use a new directory')
    bundle = read(old['base_bundle'])
    families = sorted(o['id'] for o in bundle['instance']['operations'])
    old_cases = list(old['old_cases_for_collision_check'])
    for split in ('train', 'validation', 'test'):
        old_cases += [{'path': r['path'], 'physical_sha256': r['physical_sha256']}
                      for r in read(previous/f'dataset_{split}_manifest.json')]
    used = {0}
    for item in old_cases:
        c = read(item['path'])
        used.add(int(next(o['release_minutes'] for o in c['orders'] if o['id'] == 'U01') % c['instance']['day_minutes']))
    jitters = random.Random(25112517).sample([j for j in range(1, 240) if j not in used], 16)
    profiles, cases, index = {}, {}, 0
    for split, seeds, first in [('train', range(64000, 64008), 94000),
                                 ('validation', range(65000, 65004), 95000),
                                 ('test', range(66000, 66004), 96000)]:
        profiles[split], cases[split] = [], []
        for i, seed in enumerate(seeds):
            day = 2 if i % 2 == 0 else 4
            jitter = jitters[index]
            index += 1
            p = {'profile_seed': seed, 'normal_order_quantity': 1,
                 'urgent_arrival_day': day, 'release_jitter_minutes': jitter,
                 'urgent_release_minutes': day*bundle['instance']['day_minutes']+jitter}
            profiles[split].append(p)
            for scenario in ('S2', 'S0'):
                cases[split].append({**p, 'scenario': scenario, 'slack_minutes': float((i//2) % 2)*60.,
                                    'data_seed': first+len(cases[split])})
    protected = dict(old['protected_files'])
    for path in old_cases:
        protected[path['path']] = digest(path['path'])
    for name in ('plan.json', 'source_manifest.json', 'complete.json', 'completion_audit.json',
                 'analysis.json', 'next_step_decision.json', 'report_manifest.json',
                 'supplementary_next_step.json', 'sequence_input_coverage.json', 'value_selection_lock.json'):
        protected[str(previous/name)] = digest(previous/name)
    plan = {'title': '工序可观测价值编码与输入分歧序列验证', 'date': '2026-11-25',
            'previous': str(previous), 'parent_training': old['parent_training'],
            'base_bundle': old['base_bundle'], 'windows': old['windows'], 'teams': old['teams'],
            'families': families, 'profiles': profiles, 'cases': cases,
            'old_cases_for_collision_check': old_cases,
            'variants': ['resource_masked', 'operation_visible'],
            'resource_dimension': 36, 'operation_dimension': len(operation_names(families)),
            'extra_feature_names': extra_names(old['teams'])+operation_names(families),
            'policy': old['policy'], 'heads_frozen': True, 'native_stride': 25,
            'native_rollouts': 96, 'native_counts': {'train': 48, 'validation': 24, 'test': 24},
            'features': '36resource features unchanged; released order/family completed and WIP fractions, family current-day used capacity and active fraction. No future queue, unreleased order, outcome or caseID inputs.',
            'architecture_control': 'Both arms allocate the same extra first-layer columns, all zero initialized. Resource arm masks operation columns to zero; operation arm observes them. Same original AFTER critic, minibatch permutations, epochs and Adam budget.',
            'fit': {'epochs': 100, 'checkpoints': [0, 20, 40, 60, 80, 100], 'learning_rate': .0003,
                    'minibatch': 128, 'gradient_clip': 1., 'fit_seed': 25112517,
                    'selection': 'Lowest validation MC MSE, earliest checkpoint on tie; also report epoch100.',
                    'scaling': 'Resource36 train-only mean/std clamped1e-6; operation fractions physical0..1, no learned scaling, centering or clipping.'},
            'target': 'Remaining gamma1 incremental-reward MC return under sampled AFTER-task BEFORE-worker policy.',
            'test_gate': 'Generate fresh test only after all6shadow selections hash-locked; native test state selection before final return.',
            'sequence_test': {'scan_start': 400, 'scan_end': 800, 'scan_stride': 5,
                'state_selection': 'Among scanned states with>=2eligible tasks and max probability change>1e-10, prefer differing raw masked argmax tasks, then maximum total variation, then earliest index. If no argmax disagreement, choose largest probability-decrease/increase tasks. Never inspect return or TTC. No substitute case if coverage fails.',
                'horizons': [4, 8], 'paired_repeats': 4, 'suffix_rollouts': 384,
                'intervention': 'Force distinct input-selected BEFORE/AFTER task at first step; sample its fixed BEFORE worker conditionally. Remaining L-1 steps sampled respective task head. Tail always sampled AFTER-task BEFORE-worker. This is a controlled action-sequence contrast, not an estimate of natural policy improvement.',
                'probability_semantics': 'Forced first-task behavior probability1; crew sampled. Cache retains original policy action logp for replay only; never use forced samples for PPO.',
                'estimators': ['frozen_after', 'resource_selected', 'operation_selected', 'resource_last', 'operation_last']},
            'gates': {'point_value': 'operation selected native test RMSE no worse each seed, better>=2seeds, pooled reduction>=5% versus resource selected',
                      'sequence': 'operation selected paired contrast RMSE no worse each seed/horizon, pooled reduction>=5%',
                      'information': '>=6state/horizon means with abs(actual mean)>max(1e-6,2paired_SE); otherwise inconclusive, 2SE descriptive only',
                      'sign': 'On informative means, operation sign accuracy>=resource, opposite sign count no larger',
                      'training': 'No automatic actor training, even if shadow gates pass'},
            'limitations': 'Synthetic same-template q1cases;4test profiles and3warm policies;4sequence repeats; controlled forced first actions can produce off-policy states. No TTC improvement proof.',
            'actor_training_episodes': 0, 'actor_optimizer_steps': 0, 'protected_files': protected}
    root.mkdir(parents=True)
    shutil.copytree(previous/'source'/'factory_worker', root/'source'/'factory_worker')
    for name in ('operation_value_features.py', 'operation_value_calibration.py', 'analyze_operation_values.py',
                 'operation_value_preflight.py'):
        shutil.copy2(Path(__file__).parent/name, root/'source'/'factory_worker'/name)
    atomic_json(root/'plan.json', plan)
    (root/'plan.sha256').write_text(digest(root/'plan.json'), encoding='utf-8')
    atomic_json(root/'source_manifest.json', {f.name: digest(f) for f in sorted((root/'source'/'factory_worker').glob('*.py'))})
    project = Path(__file__).resolve().parents[1]
    launch = ('import sys\nfrom pathlib import Path\nsys.path.insert(0,str(Path(__file__).resolve().parent))\n'
              'sys.path.insert(1,'+repr(str(project/'_pylib'))+')\n'
              'from factory_worker.operation_value_calibration import main\nif __name__=="__main__":main()\n')
    (root/'source'/'launch.py').write_text(launch, encoding='utf-8')
    for folder in ('datasets', 'witnesses', 'native', 'snapshots', 'shadow_values', 'sequence', 'worker_status'):
        (root/folder).mkdir()
    atomic_json(root/'status.json', {'phase': 'registered', 'actor_optimizer_steps': 0})
    print(json.dumps({'root': str(root), 'extra_dimensions': 36+plan['operation_dimension'],
                      'native_rollouts': 96, 'sequence_suffixes': 384}))


def distribution_comparison(d, policies):
    import torch
    g, t, e = torch.tensor(d.global_state), torch.tensor(d.task_features), torch.tensor(d.task_extra_features)
    mask = torch.tensor(d.task_mask, dtype=torch.bool)
    with torch.no_grad():
        ds = [m._distributions(g, t, None, task_mask=d.task_mask, task_extra=e) for m in policies]
        raw = [m._distributions(g, t, None, task_extra=e).logits.masked_fill(~mask, -1e9) for m in policies]
        delta = ds[1].probs-ds[0].probs
        if int(mask.sum()) < 2 or float(delta.abs().max()) <= 1e-10:
            return None
        old, new = [int(x.argmax()) for x in raw]
        disagree = old != new
        if not disagree:
            old = int(delta.masked_fill(~mask, float('inf')).argmin())
            new = int(delta.masked_fill(~mask, -float('inf')).argmax())
        if old == new:
            raise RuntimeError('Input selection failed distinct actions')
        return {'old_task': d.task_ids[old], 'new_task': d.task_ids[new],
                'argmax_disagreement': disagree, 'TV': float(delta.abs().sum()/2),
                'before_probabilities': ds[0].probs.tolist(), 'after_probabilities': ds[1].probs.tolist(),
                'task_ids': list(d.task_ids), 'task_mask': list(d.task_mask)}


def native(root, p, seed, split, c, original, policies):
    import torch
    from .operation_value_features import features, blindness_check
    from .order_environment import OrderDeliveryEnv, audit_order_schedule
    from .task_work_cache import sample_task_work
    from .task_first_divergence import execute, potential
    uid = f"s{seed}_d{c['data_seed']}"
    target, snapshot_path = root/'native'/f'{uid}.json', root/'snapshots'/f'{uid}.pt'
    if target.exists():
        return read(target)
    rng = 2511251700+seed*100000+c['data_seed']
    torch.manual_seed(rng)
    random.seed(rng)
    case = read(case_path(root, split, c))
    env = OrderDeliveryEnv(case['instance'], case['orders'])
    rows, scan = [], []
    previous, steps, maxerr, best, snapshot = 0., 0, 0., None, None
    blind = blindness_check(env, p['teams'], p['families'])
    while not env.done:
        env.advance()
        if env.done:
            break
        rng_before, py_before = torch.get_rng_state(), random.getstate()
        d = sample_task_work(policies[1], env, False)
        cfg = p['sequence_test']
        if split == 'test' and cfg['scan_start'] <= steps < cfg['scan_end'] and steps % cfg['scan_stride'] == 0:
            record = distribution_comparison(d, policies)
            if record:
                record.update(index=steps, time=env.t)
                scan.append(record)
                score = (record['argmax_disagreement'], record['TV'], -steps)
                if best is None or score > best:
                    best = score
                    snapshot = {'env': deepcopy(env), 'torch_rng': rng_before, 'python_rng': py_before,
                                'prefix_return': previous, 'index': steps, 'case': case, 'selection': record}
        if steps % p['native_stride'] == 0:
            g, e = features(env, p['teams'], p['families'])
            if g != d.global_state:
                raise RuntimeError('Original global inputs changed')
            with torch.no_grad():
                lp, _, _ = policies[1].evaluate(d)
                maxerr = max(maxerr, abs(float(lp)-d.old_log_probability))
                value = float(original[1].critic(torch.tensor(g)).squeeze())
            rows.append({'index': steps, 'time': env.t, 'g': g, 'e': e, 'prefix_return': previous,
                         'frozen_after': value})
        execute(env, d)
        previous, score = potential(env, case)
        steps += 1
        if steps > 50000:
            raise RuntimeError('Dispatch limit')
    valid = audit_order_schedule(env)
    final, score = potential(env, case)
    if not valid['valid'] or not score['all_registered_orders_complete'] or maxerr > 3e-6:
        raise RuntimeError('Native rollout resource/replay failure')
    if split == 'test':
        if snapshot is None:
            raise RuntimeError('No input-only sequence coverage; retain case, do not redraw')
        save_checkpoint(snapshot_path, snapshot)
        gzwrite(root/'native'/f'{uid}_input_scan.jsonl.gz', scan)
    for row in rows:
        row['target'] = final-row['prefix_return']
    gzwrite(root/'native'/f'{uid}_values.jsonl.gz', rows)
    gzwrite(root/'native'/f'{uid}_schedule.jsonl.gz', env.records)
    result = {**c, 'seed': seed, 'split': split, 'decisions': steps, 'return': final,
              'delivery': score, 'schedule_sha256': fingerprint(env.records),
              'resource_valid': True, 'max_probability_replay_error': maxerr,
              'feature_future_blindness': blind, 'actor_optimizer_steps': 0,
              'selection': snapshot['selection'] if snapshot else None,
              'snapshot_sha256': digest(snapshot_path) if snapshot else None}
    atomic_json(target, result)
    return result


def value_inputs(e, mean, scale, variant):
    x = (e-mean)/scale
    if variant == 'resource_masked':
        x = x.clone()
        x[..., 36:] = 0
    return x


def fit_values(root, p, seed, original):
    import torch
    from .aligned_value_features import make_shadow
    data = {s: [r for c in p['cases'][s] for r in gzread(root/'native'/f"s{seed}_d{c['data_seed']}_values.jsonl.gz")]
            for s in ('train', 'validation')}
    def tensor(rows):
        return (torch.tensor([r['g'] for r in rows]), torch.tensor([r['e'] for r in rows]),
                torch.tensor([r['target'] for r in rows]))
    tg, te, ty = tensor(data['train'])
    vg, ve, vy = tensor(data['validation'])
    mean, scale = torch.zeros(te.shape[1]), torch.ones(te.shape[1])
    mean[:36], scale[:36] = te[:, :36].mean(0), te[:, :36].std(0, unbiased=False).clamp_min(1e-6)
    directory = root/'shadow_values'/f's{seed}'
    directory.mkdir(exist_ok=True)
    atomic_json(directory/'extra_scaling.json', {'mean': mean.tolist(), 'scale': scale.tolist(),
                                               'fit_split': 'train_only_resource36; physical_operation_fractions'})
    cfg = p['fit']
    for variant in p['variants']:
        out = directory/variant
        out.mkdir(exist_ok=True)
        if (out/'selection.json').exists():
            continue
        torch.manual_seed(cfg['fit_seed']+seed)
        model = make_shadow(original[1].critic, te.shape[1])
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'])
        train_x, val_x = value_inputs(te, mean, scale, variant), value_inputs(ve, mean, scale, variant)
        with torch.no_grad():
            error = float((model(vg, val_x)-original[1].critic(vg).squeeze(-1)).abs().max())
        if error > 1e-6:
            raise RuntimeError('Zero initialization mismatch')
        atomic_json(out/'initialization_check.json', {'max_original_prediction_error': error,
                    'parameter_count': sum(x.numel() for x in model.parameters()), 'actor_updates': 0})
        curve, steps = [], 0
        for epoch in range(cfg['epochs']+1):
            if epoch:
                for ix in torch.randperm(len(ty)).split(cfg['minibatch']):
                    loss = (model(tg[ix], train_x[ix])-ty[ix]).square().mean()
                    if not bool(torch.isfinite(loss)):
                        raise RuntimeError('Nonfinite shadow loss')
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['gradient_clip'])
                    optimizer.step()
                    steps += 1
            if epoch in cfg['checkpoints']:
                with torch.no_grad():
                    train = float((model(tg, train_x)-ty).square().mean())
                    val = float((model(vg, val_x)-vy).square().mean())
                path = out/f'epoch_{epoch:03d}.pt'
                payload = {'kind': 'shadow_value_only_not_actor_checkpoint', 'state_dict': deepcopy(model.state_dict()),
                           'variant': variant, 'nextra': te.shape[1], 'epoch': epoch, 'extra_mean': mean,
                           'extra_scale': scale, 'optimizer_steps': steps, 'seed': seed}
                if path.exists():
                    if fingerprint(torch.load(path, map_location='cpu', weights_only=False)['state_dict']) != fingerprint(model.state_dict()):
                        raise RuntimeError('Refusing different shadow checkpoint overwrite')
                else:
                    save_checkpoint(path, payload)
                curve.append({'epoch': epoch, 'train_MSE': train, 'validation_MSE': val,
                              'checkpoint': str(path), 'sha256': digest(path), 'shadow_optimizer_steps': steps})
                atomic_json(out/'curve.json', curve)
        atomic_json(out/'selection.json', min(curve, key=lambda r: (r['validation_MSE'], r['epoch'])))


def load_estimators(root, p, seed, original):
    import torch
    from .aligned_value_features import make_shadow
    estimators = {}
    for selection in lock_models(root)['selections']:
        if selection['seed'] != seed:
            continue
        for label, path in [('selected', selection['checkpoint']), ('last', selection['last']['checkpoint'])]:
            value = torch.load(path, map_location='cpu', weights_only=False)
            model = make_shadow(original[1].critic, value['nextra'])
            model.load_state_dict(value['state_dict'])
            model.eval()
            name = ('resource' if value['variant'] == 'resource_masked' else 'operation')+'_'+label
            estimators[name] = model, value
    return estimators


def predict(g, e, estimators, original):
    import torch
    g, e = torch.tensor(g), torch.tensor(e)
    with torch.no_grad():
        out = {'frozen_after': float(original[1].critic(g).squeeze())}
        for name, (model, value) in estimators.items():
            x = value_inputs(e, value['extra_mean'], value['extra_scale'], value['variant'])
            out[name] = float(model(g, x))
    return out


def forced_sample(model, env, task):
    import torch
    from .task_work_cache import sample_task_work, validate_cache
    # Deterministic helper only builds the original immutable input cache; no draws.
    d = sample_task_work(model, env, True)
    index = d.task_ids.index(task)
    if not d.task_mask[index]:
        raise RuntimeError('Forced action outside support')
    crews = tuple(tuple(c) for c in env.crew_options_for_action(task))
    cf = [list(row) for row in env.crew_features_for_action(task, crews)]
    with torch.no_grad():
        td, cd = model._distributions(torch.tensor(d.global_state), torch.tensor(d.task_features),
                    torch.tensor(cf), index, task_mask=d.task_mask, task_extra=torch.tensor(d.task_extra_features))
        ci = int(cd.sample())
        tlp, clp = float(td.log_prob(torch.tensor(index))), float(cd.log_prob(torch.tensor(ci)))
    result = replace(d, task_index=index, crew_index=ci, task_id=task, worker_ids=crews[ci],
                     crew_ids=crews, crew_features=cf, old_log_probability=tlp+clp,
                     old_task_log_probability=tlp, old_crew_log_probability=clp)
    validate_cache(result)
    return result


def sequence_eval(root, p, seed, c, original, policies, estimators):
    import torch
    from .task_work_cache import sample_task_work
    from .task_first_divergence import execute, potential
    from .operation_value_features import features
    from .order_environment import audit_order_schedule
    uid = f"s{seed}_d{c['data_seed']}"
    meta = read(root/'native'/f'{uid}.json')
    sp = root/'snapshots'/f'{uid}.pt'
    if digest(sp) != meta['snapshot_sha256']:
        raise RuntimeError('Input-selected snapshot changed')
    snapshot = torch.load(sp, map_location='cpu', weights_only=False)
    control = root/'sequence'/f'{uid}_native_check.json'
    if not control.exists():
        env = deepcopy(snapshot['env'])
        torch.set_rng_state(snapshot['torch_rng'])
        random.setstate(snapshot['python_rng'])
        while not env.done:
            env.advance()
            if not env.done:
                execute(env, sample_task_work(policies[1], env, False))
        final, score = potential(env, snapshot['case'])
        if fingerprint(env.records) != meta['schedule_sha256'] or final != meta['return'] or score != meta['delivery']:
            raise RuntimeError('Native selected-state continuation mismatch')
        atomic_json(control, {'native_schedule_hash_reproduced': True, 'seed': seed, 'data_seed': c['data_seed']})
    for horizon in p['sequence_test']['horizons']:
        for repeat in range(p['sequence_test']['paired_repeats']):
            rng = 251125170000+seed*10000000+c['data_seed']*100+horizon*10+repeat
            for choice in (0, 1):
                path = root/'sequence'/f'{uid}_h{horizon}_r{repeat}_c{choice}.json'
                if path.exists():
                    continue
                env = deepcopy(snapshot['env'])
                torch.manual_seed(rng)
                random.seed(rng)
                task = snapshot['selection']['old_task' if choice == 0 else 'new_task']
                maxerr, traces = 0., []
                for i in range(horizon):
                    env.advance()
                    d = forced_sample(policies[choice], env, task) if i == 0 else sample_task_work(policies[choice], env, False)
                    with torch.no_grad():
                        lp, _, _ = policies[choice].evaluate(d)
                    maxerr = max(maxerr, abs(float(lp)-d.old_log_probability))
                    traces.append({'task': d.task_id, 'workers': list(d.worker_ids), 'forced_task': i == 0,
                                   'policy_log_probability': d.old_log_probability,
                                   'behavior_log_probability': d.old_crew_log_probability if i == 0 else d.old_log_probability})
                    execute(env, d)
                env.advance()
                after, _ = potential(env, snapshot['case'])
                block = after-snapshot['prefix_return']
                g, e = features(env, p['teams'], p['families'])
                post_time = env.t
                values = predict(g, e, estimators, original)
                torch.manual_seed(rng+9000000000)
                random.seed(rng+9000000000)
                while not env.done:
                    env.advance()
                    if not env.done:
                        execute(env, sample_task_work(policies[1], env, False))
                valid = audit_order_schedule(env)
                final, score = potential(env, snapshot['case'])
                if not valid['valid'] or not score['all_registered_orders_complete'] or maxerr > 3e-6:
                    raise RuntimeError('Sequence resource or replay failure')
                atomic_json(path, {**c, 'seed': seed, 'horizon': horizon, 'repeat': repeat, 'choice': choice,
                    'entry_index': snapshot['index'], 'selection': snapshot['selection'],
                    'sequence_rng': rng, 'tail_rng': rng+9000000000, 'sequence_trace': traces,
                    'block_reward': block, 'remaining_MC': final-after, 'entry_Q_MC': final-snapshot['prefix_return'],
                    'predicted_Q': {k: block+v for k, v in values.items()}, 'post_g': g, 'post_extra': e,
                    'post_time': post_time, 'final_return': final, 'delivery': score,
                    'schedule_sha256': fingerprint(env.records), 'resource_valid': True,
                    'max_probability_replay_error': maxerr, 'actor_optimizer_steps': 0,
                    'forced_sequence_not_a_PPO_sample': True})


def worker(root, seed, stage):
    from .task_segment_switch import load_models, model_hash
    root = Path(root)
    p = verify(root)
    torch_runtime()
    original, opts, policies, stable = load_models(p, seed)
    try:
        if stage == 'fit':
            for split in ('train', 'validation'):
                for c in p['cases'][split]:
                    atomic_json(root/'worker_status'/f'{seed}.json', {'phase': 'native_MC', 'split': split, 'data_seed': c['data_seed']})
                    native(root, p, seed, split, c, original, policies)
            atomic_json(root/'worker_status'/f'{seed}.json', {'phase': 'shadow_value_fit'})
            fit_values(root, p, seed, original)
        else:
            estimators = load_estimators(root, p, seed, original)
            for c in p['cases']['test']:
                atomic_json(root/'worker_status'/f'{seed}.json', {'phase': 'native_test', 'data_seed': c['data_seed']})
                native(root, p, seed, 'test', c, original, policies)
                rows = gzread(root/'native'/f"s{seed}_d{c['data_seed']}_values.jsonl.gz")
                gzwrite(root/'native'/f"s{seed}_d{c['data_seed']}_test_predictions.jsonl.gz",
                        [{**r, 'predictions': predict(r['g'], r['e'], estimators, original)} for r in rows])
                atomic_json(root/'worker_status'/f'{seed}.json', {'phase': 'paired_sequence_test', 'data_seed': c['data_seed']})
                sequence_eval(root, p, seed, c, original, policies, estimators)
        if model_hash(original, opts, policies) != stable:
            raise RuntimeError('Source actors, critics or Adam changed')
        verify(root)
        atomic_json(root/'worker_status'/f'{seed}.json', {'phase': stage+'_complete',
                    'frozen_models_and_Adam_unchanged': True, 'actor_optimizer_steps': 0})
    except Exception:
        (root/f'failure_{seed}_{stage}.txt').write_text(traceback.format_exc(), encoding='utf-8')
        raise


def stage(root, name):
    p = verify(root)
    jobs = []
    for w in p['windows']:
        seed = w['seed']
        out, err = open(root/f'{name}_{seed}.log', 'a', encoding='utf-8'), open(root/f'{name}_{seed}.err', 'a', encoding='utf-8')
        proc = subprocess.Popen([sys.executable, '-X', 'utf8', str(root/'source'/'launch.py'), 'worker',
                                str(root), '--seed', str(seed), '--stage', name], stdout=out, stderr=err)
        jobs.append((proc, out, err))
    while any(proc.poll() is None for proc, _, _ in jobs):
        atomic_json(root/'status.json', {'phase': name, 'native_rollouts_completed': len(list((root/'native').glob('*.json'))),
                    'native_rollouts_total': 96, 'sequence_suffixes_completed': len(list((root/'sequence').glob('*_h*_r*_c*.json'))),
                    'sequence_suffixes_total': 384, 'actor_optimizer_steps': 0})
        sleep(3)
    for proc, out, err in jobs:
        out.close()
        err.close()
        if proc.returncode:
            raise RuntimeError('Operation value worker failed; retained logs must be inspected')


def run(root):
    root = Path(root).resolve()
    admission = read(root/'technical_preflight.json')
    if (not admission['passed'] or admission['plan_sha256'] != digest(root/'plan.json')
            or admission['source_manifest_sha256'] != digest(root/'source_manifest.json')):
        raise RuntimeError('Technical preflight required')
    for split in ('train', 'validation'):
        generate(root, split)
    stage(root, 'fit')
    lock_models(root)
    generate(root, 'test')
    stage(root, 'test')
    p = verify(root)
    native_rows = [read(f) for f in (root/'native').glob('*.json')]
    seq = [read(f) for f in (root/'sequence').glob('*_h*_r*_c*.json')]
    controls = [read(f) for f in (root/'sequence').glob('*_native_check.json')]
    if len(native_rows) != 96 or len(seq) != 384 or len(controls) != 24:
        raise RuntimeError('Incomplete operation-value coverage')
    if not all(read(root/'worker_status'/f"{w['seed']}.json").get('frozen_models_and_Adam_unchanged') for w in p['windows']):
        raise RuntimeError('Missing actor freeze receipts')
    receipt = {'native_policy_rollouts': 96, 'paired_sequence_suffixes': 384,
               'native_rng_schedule_reproductions': 24, 'shadow_value_models': 6,
               'all_resources_valid': all(r['resource_valid'] for r in native_rows+seq),
               'max_probability_replay_error': max(r['max_probability_replay_error'] for r in native_rows+seq),
               'actors_originalcritics_and_Adam_unchanged': True, 'actor_training_episodes': 0,
               'actor_optimizer_steps': 0}
    atomic_json(root/'complete.json', receipt)
    atomic_json(root/'status.json', {'phase': 'complete', **receipt})
    from .analyze_operation_values import analyze
    analyze(root)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'preflight', 'run', 'worker'])
    parser.add_argument('root')
    parser.add_argument('--previous')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--stage', choices=['fit', 'test'])
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.previous, args.root)
    elif args.command == 'preflight':
        from .operation_value_preflight import preflight
        preflight(args.root)
    elif args.command == 'worker':
        worker(args.root, args.seed, args.stage)
    else:
        run(args.root)


if __name__ == '__main__':
    main()
