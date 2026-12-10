"""Independent read-only recomputation of offline-baseline feasibility results."""
import copy
import math
import numpy as np
import torch
import observable_baseline_v45 as c


def run():
    plan = c.verify()
    import value_precision_v44 as prior
    prior.verify()
    import stage_credit_worker_v43 as old
    import baseline_fit_v45 as fit
    summary = c.read(c.STAGE / 'summary.json')
    lock = c.read(c.STAGE / 'prediction_lock.json')
    selections = c.read(c.STAGE / 'head_selection_lock.json')
    manifest = c.read(c.STAGE / 'result_manifest.json')
    for name, digest in manifest['files'].items(): assert c.sha(c.STAGE / name) == digest, name
    datasets = {}
    for j in plan['jobs']:
        g = torch.load(j['path'], map_location='cpu', weights_only=False)
        receipt = c.read(c.Path(j['path']).with_suffix('.json'))
        assert g['job'] == j and c.sha(j['path']) == receipt['data_sha256']
        assert np.isfinite(g['x']).all() and np.isfinite(g['y']).all()
        np.testing.assert_array_equal(g['raw_gae'] / g['affine']['popart_scale'], g['y'])
        assert receipt['PPO_optimizer_steps'] == 0
        datasets[j['path']] = g
    train_ids = {j['instance_seed'] for j in plan['jobs'] if j['split'] == 'train'}
    val_ids = {j['instance_seed'] for j in plan['jobs'] if j['split'] == 'validation'}
    test_ids = {j['instance_seed'] for j in plan['jobs'] if j['split'] == 'test'}
    assert not train_ids & val_ids and not train_ids & test_ids and not val_ids & test_ids
    predictive = c.read(c.STAGE / 'predictive_results.json')
    errors = dict(norm=0., predictive_ratio=0., root_prediction=0., variance=0., gradient=0.)
    head_maps = {}
    for name, selection in selections.items():
        training = [datasets[j['path']] for j in selection['training_instances']]
        validation = [datasets[j['path']] for j in selection['validation_instances']]
        x = np.concatenate([g['x'] for g in training]).astype(np.float32)
        y = np.concatenate([g['y'] for g in training]).astype(np.float32)
        if selection['family'] == 'leave_seed_out':
            assert all(g['job']['seed'] != selection['heldout_seed'] for g in training + validation)
        folder = c.STAGE / 'heads' / name
        recomputed_curve = []
        for epoch in range(0, 31, 5):
            saved = torch.load(folder / f'epoch_{epoch}.pth', map_location='cpu', weights_only=False)
            norm = saved['norm']
            np.testing.assert_array_equal(norm['x_mean'], x.mean(0))
            np.testing.assert_array_equal(norm['x_std'], np.maximum(x.std(0), 1e-5))
            assert norm['y_mean'] == float(y.mean()) and norm['y_std'] == max(float(y.std()), 1e-5)
            head = fit.Head(x.shape[1]); head.load_state_dict(saved['state']); head.eval()
            for p in head.parameters(): p.requires_grad_(False)
            score = float(np.mean([np.mean((fit.predict(head, g['x'], norm) - g['y'])**2) for g in validation]))
            assert abs(score - saved['record']['validation_equal_instance_MSE']) < 1e-10
            recomputed_curve.append((score, epoch))
            if epoch in (selection['selected_epoch'], 30): head_maps[(name, epoch)] = head, norm
        assert min(recomputed_curve)[1] == selection['selected_epoch']
        for endpoint, file, digest in [('selected', selection['selected_path'], selection['selected_sha256']),
                                       ('final', selection['final_path'], selection['final_sha256'])]:
            assert c.sha(file) == digest
            epoch = selection['selected_epoch'] if endpoint == 'selected' else 30
            head, norm = head_maps[(name, epoch)]
            for g in [g for g in datasets.values() if g['job']['split'] == 'test' and g['job']['seed'] == selection['heldout_seed']]:
                pred = fit.predict(head, g['x'], norm) * g['affine']['popart_scale']
                actual = g['raw_gae']; native = np.mean((actual - g['affine']['mu_raw'])**2)
                ratio = float(np.mean((actual - pred)**2) / native)
                row = next(r for r in predictive if r['seed'] == selection['heldout_seed'] and r['case_index'] == g['job']['case_index']
                           and r['family'] == selection['family'] and r['endpoint'] == endpoint)
                errors['predictive_ratio'] = max(errors['predictive_ratio'], abs(ratio - row['learned_to_native_ratio']))
    root_rows = c.read(c.STAGE / 'root_variance_results.json')
    counted = 0
    for seed in c.SEEDS:
        for ci in range(6):
            name = c.key(seed, ci); root = c.STAGE / 'roots' / name
            spec = c.read(root / 'descriptor.json'); snapshot = old.load(root / 'snapshot.pkl')
            predictions = c.read(root / 'predictions.json')
            for file, digest in lock['roots'][name].items(): assert c.sha(root / file) == digest
            assert c.read(c.STAGE / 'continuations' / name / 'bridge.json')['exact_suffix_and_RNG_norm']
            from baseline_worker_v45 import observable
            a = spec['affine']
            x = observable(snapshot['machine_state'], snapshot['machine_features'], snapshot['machine_mask'],
                snapshot['critic_state'], snapshot['original_machine_value'], a['popart_scale'])
            np.testing.assert_allclose(x, snapshot['x'], rtol=1e-6, atol=2e-5)
            data = np.load(root / 'scores.npz'); scores, pi = data['scores'], data['pi']
            gram = scores @ scores.T; norm2 = np.diag(gram)
            assert np.linalg.norm(pi @ scores) / max(math.sqrt(float(pi @ norm2)), 1e-20) < 1e-5
            z = []
            anchor = c.read(root / 'anchor.json')
            for mid in spec['machine_ids']:
                streams = []
                for r in range(8):
                    row = old.read_compressed(c.STAGE / 'continuations' / name / f'm{mid}_r{r}.json.gz'); counted += 1
                    # Exogenous event equality is independently checked on the
                    # common physical horizon, across all counterfactual actions.
                    old.physical.fault_gate(anchor, row)
                    assert row['actions'][0]['machine_id'] == mid
                    streams.append((row['outcome']['suffix_machine_gae'] - a['mu_raw']) / a['sd_raw'])
                z.append(streams)
            z = np.asarray(z)
            for family in plan['families']:
                for endpoint in ('selected', 'final'):
                    sel = selections[f'{family}_{seed}']; ep = sel['selected_epoch'] if endpoint == 'selected' else 30
                    head, norm = head_maps[(f'{family}_{seed}', ep)]
                    raw = float(fit.predict(head, snapshot['x'][None], norm)[0] * a['popart_scale'])
                    offset = (raw - a['mu_raw']) / a['sd_raw']
                    errors['root_prediction'] = max(errors['root_prediction'], abs(offset - predictions[family][endpoint]['offset']))
                    def independent_variance(y):
                        weighted_mean = pi * y.mean(1)
                        return float(pi @ (norm2 * (y * y).mean(1)) - weighted_mean @ gram @ weighted_mean)
                    n, v = independent_variance(z), independent_variance(z - offset)
                    g0 = (pi * z.mean(1)) @ scores
                    g1 = (pi * (z - offset).mean(1)) @ scores
                    denominator = max(1., np.linalg.norm(g0), abs(offset) * math.sqrt(float(pi @ norm2)))
                    numerical_shift = float(np.linalg.norm(g1 - g0) / denominator)
                    forward_error = float(np.linalg.norm(g1 - g0 + offset * (pi @ scores)) / denominator)
                    assert numerical_shift < 1e-5 and forward_error < 1e-12
                    errors['gradient'] = max(errors['gradient'], numerical_shift)
                    row = next(r for r in root_rows if r['seed'] == seed and r['case_index'] == ci and r['family'] == family and r['endpoint'] == endpoint)
                    errors['variance'] = max(errors['variance'], abs(n - row['native_variance']) / max(abs(n), 1.), abs(v - row['learned_variance']) / max(abs(v), 1.))
    assert counted == summary['fresh_continuations']
    assert errors['predictive_ratio'] < 1e-10 and errors['root_prediction'] < 1e-10 and errors['variance'] < 1e-8
    independent_gates = []
    for report in summary['comparisons']:
        pp = [r for r in predictive if r['family'] == report['family'] and r['endpoint'] == report['endpoint']]
        vv = [r for r in root_rows if r['family'] == report['family'] and r['endpoint'] == report['endpoint']]
        mse = np.mean([r['learned_to_native_ratio'] for r in pp])
        ps = [np.mean([r['learned_to_native_ratio'] for r in pp if r['seed'] == s]) for s in c.SEEDS]
        def ratio(rows): return sum(r['learned_variance'] for r in rows) / sum(r['native_variance'] for r in rows)
        var = ratio(vv); vs = [ratio([r for r in vv if r['seed'] == s]) for s in c.SEEDS]
        vc = [ratio([r for r in vv if r['case_index'] == ci]) for ci in range(6)]
        pg = mse <= .9 and sum(r < 1 for r in ps) >= 2 and max(ps) <= 1.05
        vg = var <= .8 and sum(r < 1 for r in vs) >= 2 and max(vs) <= 1.05 and sum(r < 1 for r in vc) >= 4
        assert bool(pg) == report['predictive_gate'] and bool(vg) == report['variance_gate']
        rng = np.random.default_rng(450046)
        shared_case_bootstrap = []
        for _ in range(2000):
            # The same physical test workload is shared across source policies;
            # resample its case cluster jointly as a dependence sensitivity.
            cases = rng.integers(0, 6, size=6)
            sampled = [next(r for r in vv if r['seed'] == s and r['case_index'] == ci)
                       for s in c.SEEDS for ci in cases]
            shared_case_bootstrap.append(ratio(sampled))
        independent_gates.append(dict(family=report['family'], endpoint=report['endpoint'], passed=bool(pg and vg),
            mean_MSE_ratio_to_train_constant=float(np.mean([r['learned_to_constant_ratio'] for r in pp])),
            shared_workload_case_cluster_bootstrap95=np.quantile(shared_case_bootstrap, [.025, .975]).tolist(),
            native_variance_seed_shares={str(s):sum(r['native_variance'] for r in vv if r['seed'] == s)/sum(r['native_variance'] for r in vv) for s in c.SEEDS}))
    assert summary['paired_short_training_admissible'] == all(r['passed'] for r in independent_gates if r['endpoint'] == 'selected')
    recovery = c.STAGE / 'recovery/float32_score_guard/case_3_test_3.pth'
    recovered = torch.load(recovery, map_location='cpu', weights_only=False)
    current = datasets[str(c.dataset_path(412, 3, 'test', 3))]
    for field in ('x', 'y', 'raw_gae', 'decision_indices'):
        np.testing.assert_array_equal(recovered[field], current[field])
    result = dict(status='verified_complete', read_only_result_review=True,
        protected_prior_models_and_sources_unchanged=True, dataset_rows=sum(len(g['y']) for g in datasets.values()),
        unique_training_instances=len(train_ids), unique_validation_instances=len(val_ids), unique_test_instances=len(test_ids),
        heldout_policy_instance_pairs=18, test_workloads_shared_across3_frozen_source_policies=True,
        numerical_recovery_inputs_labels_and_trajectory_indices_bitwise_identical=True,
        exact_train_validation_test_instance_split=True, leave_seed_out_fit_excludes_heldout_seed=True,
        all6_train_only_normalizers_and_validation_selections_recomputed=True,
        all_test_predictions_and18_root_scores_recomputed=True, common_horizon_fault_stream_checks=counted,
        independent_Gram_variance_and_gates_agree=True, max_relative_errors=errors, gates=independent_gates,
        original_PPO_optimizer_steps=0, short_training_started=False,
        review_source_sha256=c.sha(c.ROOT / 'review_baseline_v45.py'),
        plan_sha256=c.sha(c.STAGE / 'plan.json'), summary_sha256=c.sha(c.STAGE / 'summary.json'))
    c.atomic(c.STAGE / 'independent_review.json', result)
    print(c.json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__': run()
