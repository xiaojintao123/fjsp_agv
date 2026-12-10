"""Freeze sequence tail states and value models; vary only continuation RNG."""
import argparse
from copy import deepcopy
from pathlib import Path
import random
import shutil
import subprocess
import sys
from time import sleep
import traceback

from .aligned_value_calibration import read, verify, lock_models
from .atomic_io import atomic_json
from .paired_common import digest, fingerprint, save_checkpoint
from .runner import torch_runtime


def state_id(s):
    return f"s{s['seed']}_d{s['data_seed']}_h{s['horizon']}_q0_c{s['choice']}"


def new_rng(s, repeat):
    # Common RNG within each two-branch pair; unique across pairs and repeats.
    return 640000000000+s['seed']*10000000+s['data_seed']*1000+s['horizon']*100+repeat


def prepare(previous, root):
    previous, root = Path(previous).resolve(), Path(root).resolve()
    old = verify(previous)
    lock_models(previous)
    if not read(previous/'completion_audit.json')['passed'] or not read(previous/'forced_behavior_audit.json')['passed']:
        raise ValueError('Previous operation-value experiment not audited')
    if root.exists():
        raise ValueError('Use a new diagnostic directory')
    states, protected = [], dict(old['protected_files'])
    for name in ('plan.json', 'source_manifest.json', 'complete.json', 'completion_audit.json', 'analysis.json',
                 'report_manifest.json', 'value_selection_lock.json', 'value_selection_lock.sha256',
                 'forced_behavior_audit.json', 'supplementary_next_step.json'):
        protected[str(previous/name)] = digest(previous/name)
    for name, wanted in read(previous/'source_manifest.json').items():
        path = previous/'source'/'factory_worker'/name
        if digest(path) != wanted:
            raise ValueError('Previous frozen source changed')
        protected[str(path)] = wanted
    for selection in read(previous/'value_selection_lock.json')['selections']:
        for point in read(Path(selection['checkpoint']).parent/'curve.json'):
            if digest(point['checkpoint']) != point['sha256']:
                raise ValueError('Previous shadow checkpoint changed')
            protected[point['checkpoint']] = point['sha256']
    for window in old['windows']:
        seed = window['seed']
        for case in old['cases']['test']:
            data = case['data_seed']
            entry = previous/'snapshots'/f's{seed}_d{data}.pt'
            protected[str(entry)] = digest(entry)
            for horizon in (4, 8):
                for choice in (0, 1):
                    path = previous/'sequence'/f's{seed}_d{data}_h{horizon}_r0_c{choice}.json'
                    protected[str(path)] = digest(path)
                    states.append({'seed': seed, 'data_seed': data, 'profile_seed': case['profile_seed'],
                                   'scenario': case['scenario'], 'horizon': horizon, 'choice': choice,
                                   'sequence_repeat': 0, 'entry_snapshot': str(entry), 'source_result': str(path)})
    seeds = {new_rng(s, k) for s in states for k in range(8)}
    old_seeds = {read(f)['tail_rng'] for f in (previous/'sequence').glob('*_h*_r*_c*.json')}
    if len(states) != 96 or len(seeds) != 384 or seeds & old_seeds:
        raise ValueError('RNG or state coverage invalid')
    p = {'title': '固定尾状态：条件回报噪声与冻结价值预测偏差分解', 'date': '2026-11-25',
         'previous': str(previous), 'parent_training': old['parent_training'], 'windows': old['windows'],
         'teams': old['teams'], 'families': old['families'], 'states': states,
         'selected_sequence_repeat': 0, 'new_tail_repeats': 8,
         'tail_policy': old['policy'],
         'state_selection': 'All3seeds x8existing test cases x horizons4/8 x2branches; original sequence repeat0, selected by registry order only. No new case or outcome selection.',
         'models': 'All original actors, worker heads, original critics/Adam and six shadow estimators selected/final checkpoints remain frozen. Inherited Adam is restored only for a freeze check; no fitting optimizer or optimizer steps.',
         'controls': 'Reconstruct each L-step sequence and exactly reproduce archived inputs, predictions, block reward, trace and original tail full schedule hash before locking all96tail states.',
         'rng': 'Eight new independent registered tail RNG per state; shared between the two paired branches. Prefix and L-step sequence never resampled during tail evaluation.',
         'predictions': 'V and observed block reward frozen before any new tail result. Remaining MC=final_return minus the fixed post-state potential.',
         'primary_decomposition': 'For each fixed state: sample mean and unbiased variance of remaining MC; observed MSE=(V-mean)^2+(n-1)/n*s2 exactly. Signed corrected squared-bias estimate=(V-mean)^2-s2/n; preserve negative estimates. SEM=sqrt(s2/n).',
         'contrast_decomposition': 'Pair branch returns on the same tail RNG. Use variance of paired return differences, not sum of marginal variances. Repeat same corrected-bias decomposition for block+V differences.',
         'reward_components': 'Keep the existing reward unchanged. Decompose noise into final -2*late_order_count and remaining continuous time term; retain covariance. No reinterpretation as PPO advantage variance.',
         'uncertainty': '8draws per fixed state. 2SEM is descriptive, not a95%CI/significance claim. Report profile-level consistency across4reused test profiles; snapshots and branches correlated.',
         'limits': 'These are reused controlled sequence states from repeat0 only. Fresh RNG is not new factory instances; this diagnoses sequence-tail value accuracy, not all previous native point errors or expected natural-policy improvement.',
         'decision': 'No automatic encoding changes or training. Report conditional noise, signed bias, correction uncertainty and resource vs operation estimates; unresolved bias/noise means no architecture verdict.',
         'expected': {'fixed_states': 96, 'source_tail_controls': 96, 'new_tail_rollouts': 768, 'total_suffix_rollouts': 864},
         'actor_optimizer_steps': 0, 'shadow_optimizer_steps': 0, 'protected_files': protected}
    root.mkdir(parents=True)
    shutil.copytree(previous/'source'/'factory_worker', root/'source'/'factory_worker')
    for name in ('fixed_tail_noise.py', 'analyze_fixed_tail_noise.py'):
        shutil.copy2(Path(__file__).parent/name, root/'source'/'factory_worker'/name)
    atomic_json(root/'plan.json', p)
    (root/'plan.sha256').write_text(digest(root/'plan.json'), encoding='utf-8')
    atomic_json(root/'source_manifest.json', {f.name: digest(f) for f in sorted((root/'source'/'factory_worker').glob('*.py'))})
    project = Path(__file__).resolve().parents[1]
    launch = ('import sys\nfrom pathlib import Path\nsys.path.insert(0,str(Path(__file__).resolve().parent))\n'
              'sys.path.insert(1,'+repr(str(project/'_pylib'))+')\nfrom factory_worker.fixed_tail_noise import main\n'
              'if __name__=="__main__":main()\n')
    (root/'source'/'launch.py').write_text(launch, encoding='utf-8')
    for folder in ('states', 'controls', 'tails', 'worker_status'):
        (root/folder).mkdir()
    from .analyze_fixed_tail_noise import numerical_selfcheck
    atomic_json(root/'technical_preflight.json', {'passed': numerical_selfcheck(),
                'plan_sha256': digest(root/'plan.json'), 'source_manifest_sha256': digest(root/'source_manifest.json'),
                'actor_optimizer_steps': 0, 'shadow_optimizer_steps': 0})
    atomic_json(root/'status.json', {'phase': 'registered', 'states': 96, 'new_tail_rollouts': 768, 'optimizer_steps': 0})
    print({'root': str(root), **p['expected']})


def suffix(env, case, policy, rng):
    import torch
    from .task_work_cache import sample_task_work
    from .task_first_divergence import execute, potential
    from .order_environment import audit_order_schedule
    torch.manual_seed(rng)
    random.seed(rng)
    steps, maxerr = 0, 0.
    while not env.done:
        env.advance()
        if env.done:
            break
        d = sample_task_work(policy, env, False)
        if steps % 100 == 0:
            with torch.no_grad():
                lp, _, _ = policy.evaluate(d)
            maxerr = max(maxerr, abs(float(lp)-d.old_log_probability))
        execute(env, d)
        steps += 1
        if steps > 50000:
            raise RuntimeError('Tail dispatch limit')
    final, score = potential(env, case)
    audit = audit_order_schedule(env)
    if not audit['valid'] or not score['all_registered_orders_complete'] or maxerr > 3e-6:
        raise RuntimeError('Tail resource/completeness/probability audit failed')
    return {'final_return': final, 'delivery': score, 'schedule_sha256': fingerprint(env.records),
            'resource_valid': True, 'steps': steps, 'max_probability_replay_error': maxerr}


def reconstruct(root, p, s, original, policies, estimators):
    import torch
    from .operation_value_calibration import forced_sample, predict
    from .operation_value_features import features
    from .task_work_cache import sample_task_work
    from .task_first_divergence import execute, potential, scheduling_state_hash
    uid = state_id(s)
    target = root/'controls'/f'{uid}.json'
    state_path = root/'states'/f'{uid}.pt'
    if target.exists():
        if digest(state_path) != read(target)['state_snapshot_sha256']:
            raise RuntimeError('A frozen tail state changed')
        return
    source = read(s['source_result'])
    entry = torch.load(s['entry_snapshot'], map_location='cpu', weights_only=False)
    env = deepcopy(entry['env'])
    torch.manual_seed(source['sequence_rng'])
    random.seed(source['sequence_rng'])
    task = entry['selection']['old_task' if s['choice'] == 0 else 'new_task']
    maxerr = 0.
    for i in range(s['horizon']):
        env.advance()
        d = forced_sample(policies[s['choice']], env, task) if i == 0 else sample_task_work(policies[s['choice']], env, False)
        old = source['sequence_trace'][i]
        if d.task_id != old['task'] or list(d.worker_ids) != old['workers']:
            raise RuntimeError('Fixed sequence action reproduction failed')
        maxerr = max(maxerr, abs(d.old_log_probability-old['policy_log_probability']))
        execute(env, d)
    env.advance()
    after, _ = potential(env, entry['case'])
    block = after-entry['prefix_return']
    g, e = features(env, p['teams'], p['families'])
    values = predict(g, e, estimators, original)
    if g != source['post_g'] or e != source['post_extra'] or env.t != source['post_time']:
        raise RuntimeError('Fixed tail inputs failed reproduction')
    error = max(abs(block+v-source['predicted_Q'][k]) for k, v in values.items())
    if abs(block-source['block_reward']) > 1e-10 or error > 1e-6 or maxerr > 3e-6:
        raise RuntimeError('Frozen prediction/block/probability changed')
    snapshot = {'kind': 'diagnostic_tail_state_only_not_training_checkpoint', 'env': deepcopy(env),
                'case': entry['case'], 'post_potential': after, 'block_reward': block,
                'g': g, 'e': e, 'values': values, 'state_hash': scheduling_state_hash(env),
                'spec': s, 'source_old_tail_rng': source['tail_rng']}
    # Serialize before original-tail control; never serialize the completed env as the entry state.
    save_checkpoint(state_path, snapshot)
    control = suffix(env, entry['case'], policies[1], source['tail_rng'])
    if control['schedule_sha256'] != source['schedule_sha256'] or control['final_return'] != source['final_return'] or control['delivery'] != source['delivery']:
        raise RuntimeError('Original full suffix schedule not reproduced')
    atomic_json(target, {**s, 'source_full_schedule_reproduced': True,
                'state_hash': snapshot['state_hash'], 'state_snapshot_sha256': digest(state_path),
                'prediction_max_error': error, 'source_sequence_probability_error': maxerr,
                'source_original_remaining_MC': source['remaining_MC'], 'values': values,
                'block_reward': block, 'post_potential': after, **control,
                'actor_optimizer_steps': 0, 'shadow_optimizer_steps': 0})


def lock_states(root):
    p = verify(root)
    states = []
    for s in p['states']:
        uid = state_id(s)
        row = read(root/'controls'/f'{uid}.json')
        if not row['source_full_schedule_reproduced'] or digest(root/'states'/f'{uid}.pt') != row['state_snapshot_sha256']:
            raise RuntimeError('Incomplete fixed-tail controls')
        states.append({'id': uid, 'sha256': row['state_snapshot_sha256'], 'state_hash': row['state_hash'],
                       'values': row['values'], 'control_sha256': digest(root/'controls'/f'{uid}.json')})
    lock = {'plan_sha256': digest(root/'plan.json'), 'states': states, 'fixed_state_count': len(states)}
    path = root/'state_lock.json'
    if path.exists() and read(path) != lock:
        raise RuntimeError('Frozen tail-state lock differs')
    if not path.exists():
        atomic_json(path, lock)
        (root/'state_lock.sha256').write_text(digest(path), encoding='utf-8')
    if digest(path) != (root/'state_lock.sha256').read_text().strip():
        raise RuntimeError('State lock hash changed')
    return lock


def evaluate_states(root, p, seed, policies):
    import torch
    from .task_first_divergence import scheduling_state_hash
    lock = lock_states(root)
    hashes = {r['id']: r['sha256'] for r in lock['states']}
    specs = [s for s in p['states'] if s['seed'] == seed]
    for s in specs:
        uid = state_id(s)
        snapshot_path = root/'states'/f'{uid}.pt'
        if digest(snapshot_path) != hashes[uid]:
            raise RuntimeError('Tail state hash changed')
        snap = torch.load(snapshot_path, map_location='cpu', weights_only=False)
        if scheduling_state_hash(snap['env']) != snap['state_hash']:
            raise RuntimeError('Tail operational state changed')
        for repeat in range(p['new_tail_repeats']):
            target = root/'tails'/f'{uid}_n{repeat}.json'
            if target.exists():
                continue
            atomic_json(root/'worker_status'/f'{seed}.json', {'phase': 'independent_tail', 'state_id': uid, 'repeat': repeat})
            env = deepcopy(snap['env'])
            result = suffix(env, snap['case'], policies[1], new_rng(s, repeat))
            remaining = result['final_return']-snap['post_potential']
            count = -2.*result['delivery']['deadline_violation_count']
            continuous = result['final_return']-count
            if abs(remaining-(count+continuous-snap['post_potential'])) > 1e-10:
                raise RuntimeError('Reward-component decomposition failed')
            atomic_json(target, {**s, 'new_repeat': repeat, 'tail_rng': new_rng(s, repeat),
                'state_snapshot_sha256': hashes[uid], 'remaining_MC': remaining,
                'entry_Q_MC': remaining+snap['block_reward'], 'block_reward': snap['block_reward'],
                'count_component_final': count, 'continuous_component_final': continuous,
                'post_potential': snap['post_potential'], **result,
                'actor_optimizer_steps': 0, 'shadow_optimizer_steps': 0})


def worker(root, seed, stage):
    from .task_segment_switch import load_models, model_hash
    from .operation_value_calibration import load_estimators
    root = Path(root)
    p = verify(root)
    torch_runtime()
    original, opts, policies, stable = load_models(p, seed)
    try:
        if stage == 'build':
            estimators = load_estimators(Path(p['previous']), read(Path(p['previous'])/'plan.json'), seed, original)
            for s in p['states']:
                if s['seed'] == seed:
                    atomic_json(root/'worker_status'/f'{seed}.json', {'phase': 'reconstruct_and_control', 'state_id': state_id(s)})
                    reconstruct(root, p, s, original, policies, estimators)
        else:
            evaluate_states(root, p, seed, policies)
        if model_hash(original, opts, policies) != stable:
            raise RuntimeError('Fixed-tail audit changed actors/critic/Adam')
        verify(root)
        atomic_json(root/'worker_status'/f'{seed}.json', {'phase': stage+'_complete',
                    'actors_originalcritics_and_Adam_unchanged': True, 'optimizer_steps': 0})
    except Exception:
        (root/f'failure_{seed}_{stage}.txt').write_text(traceback.format_exc(), encoding='utf-8')
        raise


def stage(root, name):
    p = verify(root)
    jobs = []
    for seed in (731, 730, 732):
        out, err = open(root/f'{name}_{seed}.log', 'a', encoding='utf-8'), open(root/f'{name}_{seed}.err', 'a', encoding='utf-8')
        proc = subprocess.Popen([sys.executable, '-X', 'utf8', str(root/'source'/'launch.py'), 'worker',
                                 str(root), '--seed', str(seed), '--stage', name], stdout=out, stderr=err)
        jobs.append((proc, out, err))
    while any(proc.poll() is None for proc, _, _ in jobs):
        atomic_json(root/'status.json', {'phase': name, 'source_tail_controls_completed': len(list((root/'controls').glob('*.json'))),
                    'source_tail_controls_total': 96, 'new_tail_rollouts_completed': len(list((root/'tails').glob('*.json'))),
                    'new_tail_rollouts_total': 768, 'optimizer_steps': 0})
        sleep(3)
    for proc, out, err in jobs:
        out.close()
        err.close()
        if proc.returncode:
            raise RuntimeError('Fixed-tail worker failed; retain raw results and inspect logs')


def run(root):
    root = Path(root).resolve()
    p = verify(root)
    admission = read(root/'technical_preflight.json')
    if not admission['passed'] or admission['plan_sha256'] != digest(root/'plan.json') or admission['source_manifest_sha256'] != digest(root/'source_manifest.json'):
        raise RuntimeError('Fixed-tail numerical preflight missing')
    stage(root, 'build')
    lock_states(root)
    stage(root, 'evaluate')
    verify(root)
    controls = [read(f) for f in (root/'controls').glob('*.json')]
    results = [read(f) for f in (root/'tails').glob('*.json')]
    if len(controls) != 96 or len(results) != 768:
        raise RuntimeError('Incomplete fixed-tail coverage')
    for w in p['windows']:
        if not read(root/'worker_status'/f"{w['seed']}.json")['actors_originalcritics_and_Adam_unchanged']:
            raise RuntimeError('Source freeze receipt missing')
    receipt = {'fixed_states': 96, 'source_tail_controls': 96, 'new_tail_rollouts': 768,
               'all_resources_valid': all(r['resource_valid'] for r in controls+results),
               'original_source_schedules_reproduced': all(r['source_full_schedule_reproduced'] for r in controls),
               'max_probability_replay_error': max(r['max_probability_replay_error'] for r in controls+results),
               'actors_critics_checkpoints_and_Adam_unchanged': True, 'actor_optimizer_steps': 0, 'shadow_optimizer_steps': 0}
    atomic_json(root/'complete.json', receipt)
    atomic_json(root/'status.json', {'phase': 'complete', **receipt})
    from .analyze_fixed_tail_noise import analyze
    analyze(root)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'run', 'worker'])
    parser.add_argument('root')
    parser.add_argument('--previous')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--stage', choices=['build', 'evaluate'])
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.previous, args.root)
    elif args.command == 'worker':
        worker(args.root, args.seed, args.stage)
    else:
        run(args.root)


if __name__ == '__main__':
    main()
