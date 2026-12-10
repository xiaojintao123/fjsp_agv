"""Fixed-model task-information probes and single-action counterfactuals.

The rules are diagnostic interventions, not learned augmented policies. This
entry point has no optimizer and never modifies a checkpoint or training data.
"""
import argparse
from collections import defaultdict
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path
import shutil
import struct
import time
import traceback

from .atomic_io import atomic_json
from .paired_common import digest, fingerprint, verify_registration
from .runner import torch_runtime
from .order_environment import OrderDeliveryEnv, audit_order_schedule, WAIT
from .masked_delivery import eligibility
from .delivery_objective import score_deliveries
from .delivery_learning import delivery_return
from .task_information import TaskInformation, MODES, probe_selection


def dump_gz(path, rows):
    with gzip.open(path, 'wt', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False)+'\n')


def context(env, model):
    import torch
    ids = tuple(env.action_ids())
    mask = eligibility(env, ids, 'guided_gate')
    features = env.task_features(ids)
    g = torch.tensor(env.global_features(), dtype=torch.float32)
    t = torch.tensor(features, dtype=torch.float32)
    logits = model._distributions(g, t, None).logits.tolist()
    return ids, mask, features, g, t, logits


def crew_for(env, model, ctx, index):
    import torch
    ids, mask, features, g, t, logits = ctx
    oid = ids[index]
    choices = env.crew_options_for_action(oid)
    cf = torch.tensor(env.crew_features_for_action(oid, choices), dtype=torch.float32)
    _, cd = model._distributions(g, t, cf, index, task_mask=mask)
    return choices[int(cd.logits.argmax())]


def schedule_result(env, case):
    audit = audit_order_schedule(env)
    if not audit['valid']:
        raise RuntimeError(audit['errors'])
    score = score_deliveries(case['orders'], env.receipts, env.t)
    return {'delivery': score, 'return': delivery_return(score, env.horizon),
            'resource_valid': True, 'makespan_minutes': env.t,
            'schedule_sha256': sha256(json.dumps(env.records, sort_keys=True, separators=(',', ':')).encode()).hexdigest()}


def feature_sample(env, ctx, info, step):
    ids, mask, features, g, t, logits = ctx
    legal = [k for k, ok in zip(ids, mask) if ok]
    rows = info.rows(env, legal)
    choices = {mode: ids[probe_selection(ids, mask, logits, rows, mode)] for mode in MODES}
    aliases = defaultdict(list)
    for oid, f, ok in zip(ids, features, mask):
        if ok:
            aliases[struct.pack('<20f', *f)].append(oid)
    return {'step': step, 'time': env.t, 'choices': choices, 'rows': rows,
            'alias_groups': [v for v in aliases.values() if len(v) > 1]}


def finish(env, model, mode='frozen', force=None, case=None, collect=False, state_times=()):
    """Continue from a legal decision; only the first task may be forced."""
    info = TaskInformation(env)
    samples = []; states = []; used = set(); steps = 0; changes = 0; calendar_changes = 0
    started = time.perf_counter()
    while not env.done:
        env.advance()
        if env.done:
            break
        ctx = context(env, model)
        ids, mask, features, g, t, logits = ctx
        frozen = probe_selection(ids, mask, logits, {}, 'frozen')
        need_info = mode != 'frozen' or (collect and steps % 25 == 0)
        eligible_times = [at for at in state_times if at not in used and env.t >= at and sum(mask) > 1]
        if eligible_times:
            need_info = True
        rows = info.rows(env, [k for k, ok in zip(ids, mask) if ok],
                         calendar=mode not in ('remaining', 'downstream') or bool(eligible_times)) if need_info else {}
        index = probe_selection(ids, mask, logits, rows, mode)
        if steps == 0 and force is not None:
            index = ids.index(force)
            if not mask[index]:
                raise ValueError('Forced task outside original eligibility')
        if eligible_times:
            # At most one registered time bin is fulfilled per state.
            at = min(eligible_times); used.add(at)
            states.append((at, deepcopy(env), feature_sample(env, ctx, info, steps)))
        if collect and steps % 25 == 0:
            samples.append(feature_sample(env, ctx, info, steps))
        if rows and rows[ids[index]]['internal_roster_slack_minutes'] is not None:
            calendar_changes += (probe_selection(ids, mask, logits, rows, 'calendar') !=
                                 probe_selection(ids, mask, logits, rows, 'ignore_absence'))
        changes += index != frozen
        crew = crew_for(env, model, ctx, index)
        if ids[index] == WAIT:
            raise ValueError('Voluntary WAIT is not part of this diagnostic')
        env.start(ids[index], crew)
        steps += 1
        if steps > 50000:
            raise RuntimeError('Decision limit')
    result = schedule_result(env, case)
    result.update(decisions=steps, task_overrides=changes, calendar_vs_ignore_choices=calendar_changes,
                  elapsed_seconds=time.perf_counter()-started)
    return result, samples, states


def prepare(parent, previous, root):
    parent = Path(parent).resolve(); previous = Path(previous).resolve(); root = Path(root).resolve()
    protocol = verify_registration(parent, ready=True)
    if root.exists():
        raise ValueError('Use a new run directory')
    old = json.loads((previous/'plan.json').read_text(encoding='utf-8'))
    models = []
    for seed in (630, 631, 632):
        spec = next(m for m in old['models'] if m['version'] == 'guided_gate' and m['rng_seed'] == seed)
        for step in (0, 30):
            models.append({'seed': seed, 'step': step, 'path': spec['paths'][str(step)],
                           'sha256': spec['sha256'][str(step)]})
    plan = {
        'parent': str(parent), 'previous': str(previous), 'models': models,
        'diagnostic_cases': [c for c in old['cases'] if c['scenario'] == 'S2'],
        'fresh_cases': [{'data_seed': s, 'scenario': 'S2' if s < 28004 else 'S0'} for s in range(28000, 28006)],
        'base_bundle': protocol['base_bundle'], 'base_bundle_sha256': digest(protocol['base_bundle']),
        'modes': list(MODES), 'state_times_minutes': [0., 1920.],
        'budget': {'old_endpoint_rollouts': 12, 'counterfactual_states': 24,
                   'logical_counterfactual_branches': 120, 'fresh_full_rollouts': 180,
                   'new_training_episodes': 0, 'optimizer_steps': 0},
        'fixed': 'Same checkpoints, EDD eligibility and no voluntary WAIT; original conditional worker actor always responds to the chosen task',
        'information_definitions': {
            'remaining': 'Unstarted nominal processing work plus observed residual work of running units',
            'downstream': 'Sum of remaining nominal processing work over unique downstream families of the same unit, excluding self',
            'calendar': 'Least internal-roster slack over teams in task plus downstream cone: (available staff minutes until promised due minus unstarted cone person-minutes)/roster size',
            'ignore_absence': 'Same slack formula ignoring absences in the feature only; original absence constraints remain in the simulator',
            'calendar_scope': 'Planned absences known from time0; busy reservations subtracted; no equipment/daily-cap/external/future-competition guarantee',
        },
        'interventions': 'Remaining/downstream prioritise largest work; calendar prioritises least slack; priorities rounded to8decimal minutes for numerical ties, then frozen actor tie-break. These are diagnostic rule probes, not trained augmented networks',
        'counterfactual': 'First eligible multi-task state at/after each time bin along each original trajectory; force exactly one legal task then resume frozen policy; deduplicate identical forced tasks',
        'required_control': 'Original-action continuation must reproduce complete original schedule hash, delivery score and return',
        'fresh_gate': 'Descriptive only: no increased total late orders; mean TTC no worse in every seed pooled across endpoints, strictly lower in at least2seeds on S2; no mean TTC increase in any seed on S0. Even passing does not automatically authorise training or prove learning',
        'anti_leakage': 'Features use released operations, known routes and planned rosters only; no future order, future urgency, rollout label or constructive witness schedule',
        'limitations': 'Template-derived synthetic data; no test-based checkpoint or rule tuning; all modes/seeds/endpoints retained. No formal method-superiority claim',
    }
    root.mkdir(parents=True)
    shutil.copytree(parent/'source'/'factory_worker', root/'source'/'factory_worker')
    for name in ('task_information.py', 'audit_task_information.py', 'test_task_information.py'):
        shutil.copy2(Path(__file__).parent/name, root/'source'/'factory_worker'/name)
    atomic_json(root/'plan.json', plan)
    (root/'plan.sha256').write_text(digest(root/'plan.json'), encoding='utf-8')
    atomic_json(root/'source_manifest.json', {p.name: digest(p) for p in sorted((root/'source'/'factory_worker').glob('*.py'))})
    launch = 'import sys\nfrom pathlib import Path\nsys.path.insert(0,str(Path(__file__).resolve().parent))\nsys.path.insert(1,'+repr(str(Path(protocol['project_root'])/'_pylib'))+')\nfrom factory_worker.audit_task_information import main\nmain()\n'
    (root/'source'/'launch.py').write_text(launch, encoding='utf-8')
    atomic_json(root/'status.json', {'phase': 'prepared', 'new_training_episodes': 0, 'optimizer_steps': 0})
    from .order_data import make_delivery_case
    bundle = json.loads(Path(plan['base_bundle']).read_text(encoding='utf-8'))
    (root/'datasets').mkdir()
    for c in plan['fresh_cases']:
        target = root/'datasets'/f"case_{c['scenario']}_{c['data_seed']}.json"
        atomic_json(target, make_delivery_case(bundle, c['data_seed'], c['scenario']))
    atomic_json(root/'dataset_manifest.json', {p.name: digest(p) for p in (root/'datasets').glob('*.json')})
    atomic_json(root/'status.json', {'phase': 'ready', 'new_training_episodes': 0, 'optimizer_steps': 0})
    print(json.dumps({'root': str(root), 'budget': plan['budget']}, ensure_ascii=False))


def run(root, model_index=None):
    import torch
    root = Path(root).resolve()
    if (root/'complete.json').exists():
        raise ValueError('Already complete')
    if digest(root/'plan.json') != (root/'plan.sha256').read_text().strip():
        raise ValueError('Plan changed')
    plan = json.loads((root/'plan.json').read_text(encoding='utf-8'))
    for name, wanted in json.loads((root/'source_manifest.json').read_text()).items():
        if digest(root/'source'/'factory_worker'/name) != wanted:
            raise ValueError('Frozen source changed: '+name)
    from .policy import WorkerCooperativePolicy
    for name in ('results', 'traces', 'datasets', 'states', 'parts'):
        (root/name).mkdir(exist_ok=True)
    old_cases = {}
    for c in plan['diagnostic_cases']:
        if digest(c['path']) != c['sha256']:
            raise ValueError('Original case changed')
        old_cases[c['data_seed']] = json.loads(Path(c['path']).read_text(encoding='utf-8'))
    if digest(plan['base_bundle']) != plan['base_bundle_sha256']:
        raise ValueError('Bundle changed')
    fresh = []
    for c in plan['fresh_cases']:
        target = root/'datasets'/f"case_{c['scenario']}_{c['data_seed']}.json"
        manifest = json.loads((root/'dataset_manifest.json').read_text(encoding='utf-8'))
        if digest(target) != manifest[target.name]:
            raise ValueError('New case changed')
        fresh.append(json.loads(target.read_text(encoding='utf-8')))
    status_path = root/('status.json' if model_index is None else f'worker_{model_index}_status.json')
    total_finished = 0; endpoints = 0; controls = 0; states_count = 0
    for ix, spec in enumerate(plan['models']):
        if model_index is not None and ix != model_index:
            continue
        seed, step = spec['seed'], spec['step']
        if digest(spec['path']) != spec['sha256']:
            raise ValueError('Checkpoint changed')
        model = WorkerCooperativePolicy(20, 12, 22)
        model.load_state_dict(torch.load(spec['path'], map_location='cpu', weights_only=False)['state_dict'])
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        before = fingerprint(model.state_dict())
        with torch.inference_mode():
            for ds, case in old_cases.items():
                uid = f'old_s{seed}_e{step}_d{ds}'
                atomic_json(status_path, {'phase': 'single_action_counterfactuals', 'model': spec, 'case': ds, 'completed': total_finished, 'new_training_episodes': 0})
                env = OrderDeliveryEnv(case['instance'], case['orders'])
                baseline, samples, states = finish(env, model, case=case, collect=True, state_times=plan['state_times_minutes'])
                ref = Path(plan['previous'])/'results'/f'guided_gate_s{seed}_d{ds}_T{step}W{step}_abson.json'
                prior = json.loads(ref.read_text(encoding='utf-8'))
                if any(baseline[k] != prior[k] for k in ('delivery', 'return', 'schedule_sha256')):
                    raise RuntimeError('Original endpoint did not reproduce')
                endpoints += 1
                atomic_json(root/'results'/f'{uid}.json', {'kind': 'endpoint', 'seed': seed, 'step': step, 'case': ds, **baseline})
                dump_gz(root/'traces'/f'{uid}_schedule.jsonl.gz', env.records)
                dump_gz(root/'traces'/f'{uid}_features.jsonl.gz', samples)
                total_finished += 1
                if len(states) != len(plan['state_times_minutes']):
                    raise RuntimeError('Registered counterfactual state bin not covered')
                for at, state, sample in states:
                    states_count += 1
                    sid = f'{uid}_at{int(at)}'; atomic_json(root/'states'/f'{sid}.json', sample)
                    cache = {}
                    start_return = delivery_return(score_deliveries(case['orders'], state.receipts, state.t), state.horizon)
                    for mode in MODES:
                        forced = sample['choices'][mode]
                        reused = forced in cache
                        if not reused:
                            branch = deepcopy(state)
                            r, _, _ = finish(branch, model, force=forced, case=case)
                            r['continuation_return'] = r['return']-start_return
                            dump_gz(root/'traces'/f'{sid}_{mode}_schedule.jsonl.gz', branch.records)
                            cache[forced] = (r, mode)
                        r, physical_mode = cache[forced]
                        if mode == 'frozen':
                            if any(r[k] != baseline[k] for k in ('delivery', 'return', 'schedule_sha256')):
                                raise RuntimeError('Original-action continuation failed')
                            controls += 1
                        atomic_json(root/'results'/f'{sid}_{mode}.json', {
                            'kind': 'single_action', 'seed': seed, 'step': step, 'case': ds,
                            'state_id': sid, 'state_time': state.t, 'mode': mode, 'forced_task': forced,
                            'reused_identical_action': reused, 'physical_branch_mode': physical_mode, **r})
                        total_finished += 1
                    print(json.dumps({'phase': 'counterfactual', 'seed': seed, 'step': step, 'case': ds, 'state': at, 'unique_branches': len(cache)}, ensure_ascii=False), flush=True)
            for case in fresh:
                for mode in MODES:
                    ds = case['data_seed']; uid = f'fresh_s{seed}_e{step}_d{ds}_{mode}'
                    atomic_json(status_path, {'phase': 'fresh_full_probes', 'seed': seed, 'step': step, 'case': ds, 'mode': mode, 'completed': total_finished, 'new_training_episodes': 0})
                    env = OrderDeliveryEnv(case['instance'], case['orders'])
                    r, _, _ = finish(env, model, mode=mode, case=case)
                    atomic_json(root/'results'/f'{uid}.json', {
                        'kind': 'fresh_full', 'seed': seed, 'step': step, 'case': ds, 'scenario': case['scenario'], 'mode': mode, **r})
                    dump_gz(root/'traces'/f'{uid}_schedule.jsonl.gz', env.records)
                    total_finished += 1
                    print(json.dumps({'phase': 'fresh', 'completed': total_finished, 'seed': seed, 'step': step, 'case': ds, 'mode': mode, 'ttc': r['delivery']['weighted_tardiness_minutes']}, ensure_ascii=False), flush=True)
        if fingerprint(model.state_dict()) != before:
            raise RuntimeError('In-memory model changed')
    for spec in plan['models']:
        if digest(spec['path']) != spec['sha256']:
            raise RuntimeError('Formal checkpoint changed')
    complete = {'logical_results': total_finished, 'endpoint_replays': endpoints,
                'counterfactual_states': states_count, 'original_action_continuations_reproduced': controls,
                'fresh_full_rollouts': 180 if model_index is None else 30,
                'all_resources_valid': True, 'formal_model_hashes_unchanged': True,
                'new_training_episodes': 0, 'optimizer_steps': 0}
    atomic_json(root/'complete.json' if model_index is None else root/'parts'/f'model_{model_index}.json', complete)
    atomic_json(status_path, {'phase': 'complete', 'completed': total_finished, 'new_training_episodes': 0})


def finalize(root):
    root = Path(root)
    parts = [json.loads((root/'parts'/f'model_{i}.json').read_text(encoding='utf-8')) for i in range(6)]
    keys = ('logical_results', 'endpoint_replays', 'counterfactual_states',
            'original_action_continuations_reproduced', 'fresh_full_rollouts', 'new_training_episodes', 'optimizer_steps')
    combined = {k: sum(p[k] for p in parts) for k in keys}
    expected = {'logical_results': 312, 'endpoint_replays': 12, 'counterfactual_states': 24,
                'original_action_continuations_reproduced': 24, 'fresh_full_rollouts': 180,
                'new_training_episodes': 0, 'optimizer_steps': 0}
    if combined != expected or len(list((root/'results').glob('*.json'))) != 312:
        raise ValueError('Coverage incomplete')
    plan = json.loads((root/'plan.json').read_text(encoding='utf-8'))
    for m in plan['models']:
        if digest(m['path']) != m['sha256']:
            raise ValueError('Formal checkpoint changed')
    combined.update(all_resources_valid=all(p['all_resources_valid'] for p in parts),
                    formal_model_hashes_unchanged=True)
    atomic_json(root/'complete.json', combined)
    atomic_json(root/'status.json', {'phase': 'complete', 'completed': 312, 'new_training_episodes': 0})
    print(json.dumps(combined))


def main():
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest='command', required=True)
    q = sub.add_parser('prepare'); q.add_argument('parent'); q.add_argument('previous'); q.add_argument('root')
    q = sub.add_parser('run'); q.add_argument('root'); q.add_argument('--model-index', type=int, choices=range(6))
    q = sub.add_parser('finalize'); q.add_argument('root')
    a = p.parse_args()
    if a.command == 'prepare':
        prepare(a.parent, a.previous, a.root)
    elif a.command == 'finalize':
        finalize(a.root)
    else:
        torch_runtime()
        try:
            run(a.root, a.model_index)
        except Exception:
            (Path(a.root)/f'failure_{a.model_index}.txt').write_text(traceback.format_exc(), encoding='utf-8')
            raise


if __name__ == '__main__':
    main()
