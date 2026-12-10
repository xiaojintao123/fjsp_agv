"""Technical-only admission for observable operation-value fitting."""
from copy import deepcopy
from pathlib import Path

from .aligned_value_calibration import read, verify
from .atomic_io import atomic_json
from .paired_common import digest
from .runner import torch_runtime


def preflight(root):
    root = Path(root).resolve()
    p = verify(root)
    torch = torch_runtime()
    from .operation_value_features import features, blindness_check
    from .operation_value_calibration import forced_sample, value_inputs
    from .aligned_value_features import make_shadow
    from .task_segment_switch import load_models, model_hash
    from .task_first_divergence import execute
    from .task_work_cache import sample_task_work
    from .order_environment import OrderDeliveryEnv
    from .analyze_operation_values import metrics, gates
    previous = Path(p['previous'])
    aliases = read(previous/'sequence_input_coverage.json')['alias_replays']
    alias_checks = []
    for item in aliases:
        seed, data, horizon, repeat = (item[k] for k in ('seed', 'data_seed', 'horizon', 'repeat'))
        original, opts, policies, stable = load_models(p, seed)
        snapshot = torch.load(previous/'snapshots'/f's{seed}_d{data}.pt', map_location='cpu', weights_only=False)
        encoded = []
        for choice in (0, 1):
            row = read(previous/'sequence'/f's{seed}_d{data}_h{horizon}_r{repeat}_c{choice}.json')
            env = deepcopy(snapshot['env'])
            torch.manual_seed(row['sequence_rng'])
            for _ in range(horizon):
                env.advance()
                execute(env, sample_task_work(policies[choice], env, False))
            env.advance()
            g, e = features(env, p['teams'], p['families'])
            assert g == row['post_g'] and e[:36] == row['post_extra']
            encoded.append(e)
        difference = max(abs(a-b) for a, b in zip(*encoded))
        assert difference > 0 and model_hash(original, opts, policies) == stable
        alias_checks.append({'seed': seed, 'data_seed': data, 'repeat': repeat,
                             'old_inputs_identical': True, 'new_inputs_distinct': True,
                             'maximum_physical_feature_difference': difference})
    c = read(previous/'dataset_train_manifest.json')[0]
    case = read(c['path'])
    env = OrderDeliveryEnv(case['instance'], case['orders'])
    original, opts, policies, stable = load_models(p, 730)
    g, e = features(env, p['teams'], p['families'])
    blind = blindness_check(env, p['teams'], p['families'])
    torch.manual_seed(251125171)
    rng = torch.get_rng_state()
    first = sample_task_work(policies[1], env, False)
    end = torch.get_rng_state()
    torch.set_rng_state(rng)
    features(env, p['teams'], p['families'])
    second = sample_task_work(policies[1], env, False)
    assert first == second and torch.equal(end, torch.get_rng_state())
    max_replay = 0.
    support = [t for t, ok in zip(first.task_ids, first.task_mask) if ok]
    assert len(support) >= 2
    for model, task in zip(policies, support[:2]):
        d = forced_sample(model, env, task)
        with torch.no_grad():
            lp, _, _ = model.evaluate(d)
        max_replay = max(max_replay, abs(float(lp)-d.old_log_probability))
        assert d.task_id == task and max_replay <= 3e-6
    gt, et = torch.tensor(g).unsqueeze(0), torch.tensor(e).unsqueeze(0)
    mean, scale = torch.zeros(len(e)), torch.ones(len(e))
    models = [make_shadow(original[1].critic, len(e)) for _ in p['variants']]
    with torch.no_grad():
        neutral = max(float((m(gt, value_inputs(et, mean, scale, variant))-
                            original[1].critic(gt).squeeze(-1)).abs().max())
                      for m, variant in zip(models, p['variants']))
    assert neutral <= 1e-6
    assert len({sum(x.numel() for x in m.parameters()) for m in models}) == 1
    assert not bool(value_inputs(et, mean, scale, 'resource_masked')[..., 36:].any())
    optimizer = torch.optim.Adam(models[1].parameters(), lr=p['fit']['learning_rate'])
    optimizer.zero_grad()
    (models[1](gt, et)-1.).square().mean().backward()
    optimizer.step()
    assert model_hash(original, opts, policies) == stable
    assert metrics([-1., 1.])['residual_variance'] == 1.
    point = [{'seed': s, 'region': 'all', 'estimator': e, 'RMSE': v} for s in (730, 731, 732, 'pooled')
             for e, v in [('resource_selected', 1.), ('operation_selected', .8)]]
    sequence = [{'seed': s, 'horizon': h, 'estimator': e, 'RMSE': v} for s in (730, 731, 732, 'pooled')
                for h in (4, 8, 'pooled') for e, v in [('resource_selected', 1.), ('operation_selected', .8)]]
    assert gates(p, point, sequence, [])['overall_status'] == 'inconclusive'
    info = [{'informative': True, 'actual_delta': 1., **{e: 1. for e in p['sequence_test']['estimators']}} for _ in range(6)]
    assert gates(p, point, sequence, info)['overall_status'] == 'pass'
    sequence[1]['RMSE'] = 2.
    assert gates(p, point, sequence, info)['overall_status'] == 'fail'
    receipt = {'passed': True, 'plan_sha256': digest(root/'plan.json'),
               'source_manifest_sha256': digest(root/'source_manifest.json'),
               'global_dimension': len(g), 'resource_dimension': 36, 'operation_dimension': len(e)-36,
               'alias_checks': alias_checks, 'future_blindness': blind,
               'feature_collection_preserves_actor_and_RNG': True, 'forced_original_policy_replay_error': max_replay,
               'forced_behavior_probability_not_confused_with_policy': True,
               'zero_initialization_error': neutral, 'equal_parameter_count_control': True,
               'disposable_shadow_optimizer_steps': 1, 'original_models_and_Adam_unchanged': True,
               'gate_numeric_selfchecks': True, 'actor_optimizer_steps': 0}
    atomic_json(root/'technical_preflight.json', receipt)
    print(receipt)
