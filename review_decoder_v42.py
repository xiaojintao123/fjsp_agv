"""Read-only raw-record review; does not train or rerun scheduling simulations."""
import copy
import json
import math
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

import decoder_audit_v42 as c
import machine_decoder_v42 as d
import joint_machine_policy_v41 as policy


def close(a, b, tol=1e-7):
    assert math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol, (a, b)


def distribution(ns):
    x = d.np.asarray(ns, dtype=float) / 1e6
    return dict(calls=len(x), mean_ms=float(x.mean()), p50_ms=float(d.np.percentile(x, 50)), p95_ms=float(d.np.percentile(x, 95)))


def run():
    plan = c.verify()
    summary = c.read(c.STAGE / 'summary.json')
    assert c.read(c.STAGE / 'queue.json')['status'] == 'complete'
    assert c.read(c.STAGE / 'preflight/physical_gate.json')['status'] == 'passed'
    assert c.read(c.STAGE / 'preflight/policy_checks.json')['status'] == 'passed'
    manifest = c.read(c.STAGE / 'result_manifest.json')['files']
    for name, digest in manifest.items():
        assert c.sha(c.STAGE / name) == digest, name
    all_rows = {}
    workload = defaultdict(set)
    timing = defaultdict(list)
    matched = defaultdict(list)
    strata = defaultdict(Counter)
    changes = defaultdict(Counter)
    prefix = Counter()
    selected_probes = 0
    max_probability_error = 0.
    task_agv_records = 0
    machine_records = 0
    noise = d.bank()
    for job in plan['jobs']:
        model, agents, _, _, prepare = policy.setup(job['arm'], job['training_seed'])
        saved = d.torch.load(Path(job['checkpoint']) / 'model.pth', map_location='cpu', weights_only=False)
        d.driver.restore(model, agents, saved)
        prepare()
        original_validation = next(json.loads(line) for line in (c.old.folder(job['arm'], job['training_seed']) / 'validation.jsonl').read_text(encoding='utf8').splitlines()
            if json.loads(line)['episode'] == job['episode'])
        found = c.rows(job)
        assert len(found) == 24 and len({(r['case_index'], r['instance'], r['decoder']) for r in found}) == 24
        for ci in range(6):
            for instance in plan['validation_instances']:
                pair = {}
                for mode in c.DECODERS:
                    r = next(x for x in found if (x['case_index'], x['instance'], x['decoder']) == (ci, instance, mode))
                    assert r['job'] == job and r['plan_sha256'] == c.sha(c.STAGE / 'plan.json')
                    assert r['status'] == 'complete' and r['done'] and r['models_optimizers_norms_noise_PopArt_frozen']
                    close(r['ttc'], r['independent_ttc'])
                    workload[(ci, instance)].add(r['workload_fingerprint'])
                    records = d.load_trace(c.STAGE / r['trace_path'])
                    assert c.sha(c.STAGE / r['trace_path']) == r['trace_sha256']
                    machine = [x for x in records if x['role'] == 'machine']
                    counts = Counter(x['role'] for x in records)
                    assert counts['task'] == counts['agv'] == r['decisions']
                    machine_records += len(machine)
                    task_agv_records += counts['task'] + counts['agv']
                    values = [x['inference_ns'] for x in machine]
                    assert len(values) == r['inference_timing']['calls'] and sum(values) == r['inference_timing']['total_ns']
                    for key, value in distribution(values).items():
                        if key != 'calls':
                            close(value, r['inference_timing'][key], 1e-9)
                    stratum_counts = Counter()
                    changed_counts = Counter()
                    nonforced = 0
                    for x in machine:
                        mask = d.np.asarray(x['mask'])
                        valid = mask > 0
                        stratum = f'{int(valid.sum())}/{int((mask != 0).sum())}'
                        assert x['stratum'] == stratum
                        assert len(x['features']) == len(mask) and bool(valid[x['index']])
                        assert x['mean_weights'] == x['raw'][:3]
                        for decoder in c.DECODERS:
                            probs = d.np.asarray(x[decoder + '_probabilities'])
                            assert d.np.isfinite(probs).all() and bool((probs[~valid] == 0).all())
                            close(float(probs.sum()), 1., 2e-6)
                            assert bool((probs[valid] >= .05 / valid.sum() - 1e-6).all())
                            assert int(probs.argmax()) == x[decoder + '_choice']
                        assert x['index'] == x[mode + '_choice']
                        stratum_counts[stratum] += 1
                        changed_counts[stratum] += int(x['mean_choice'] != x['mc32_choice'])
                        nonforced += int(valid.sum() > 1)
                    assert dict(stratum_counts) == r['shadow']['strata'] and dict(changed_counts) == r['shadow']['by_stratum_disagreements']
                    assert nonforced == r['shadow']['nonforced'] and sum(changed_counts.values()) == r['shadow']['disagreements']
                    # Independent serial integration using original conditional policy,
                    # at first/middle/last visited machine states, fixed before values.
                    for index in sorted(set((0, len(machine) // 2, len(machine) - 1))):
                        x = machine[index]
                        agent = agents['machine']
                        f, m = agent._feats_tensor(x['features'], x['mask'])
                        raw = d.torch.as_tensor(x['raw'])[None]
                        with d.torch.no_grad():
                            actor = agent.actor(d.torch.as_tensor(x['state'])[None])[0]
                            d.torch.testing.assert_close(actor, raw, rtol=0, atol=0)
                            mean = d.torch.distributions.Categorical(logits=policy.logits(agent, raw, f, m)).probs
                            probabilities = []
                            for point in noise:
                                used = d.torch.cat((raw[:, :3] + point, raw[:, 3:]), -1)
                                probabilities.append(d.torch.distributions.Categorical(logits=policy.logits(agent, used, f, m)).probs)
                            marginal = d.torch.stack(probabilities).mean(0)
                        for decoder, value in (('mean', mean), ('mc32', marginal)):
                            error = float((value[0] - d.torch.as_tensor(x[decoder + '_probabilities'])).abs().max())
                            max_probability_error = max(max_probability_error, error)
                            assert error <= 2e-6
                        selected_probes += 1
                    if mode == 'mean':
                        original = next(v for v in original_validation['rows'] if (v['case_index'], v['seed']) == (ci, instance))
                        close(r['ttc'], original['ttc']); close(r['reward'], original['reward'])
                        assert r['original_validation_exact'] and r['workload_fingerprint'] == original['workload_fingerprint']
                        clean = r['matched_timing']
                        eligible = [x for x in machine if sum(v > 0 for v in x['mask']) > 1]
                        indices = sorted(set(int(i) for i in d.np.linspace(0, len(eligible) - 1, min(8, len(eligible)))))
                        assert [v['eligible_state_index'] for v in clean] == indices
                        for v in clean:
                            for samples in v['duration_ns'].values():
                                assert len(samples) == 5 and all(isinstance(t, int) and t > 0 for t in samples)
                    else:
                        base = pair['mean'][1]
                        first = next((i for i, (a, b) in enumerate(zip(base, records)) if any(a[k] != b[k] for k in ('role', 'clock', 'input_sha256', 'index', 'raw', 'value'))), None)
                        if first is None:
                            assert len(base) == len(records)
                            close(pair['mean'][0]['ttc'], r['ttc']); close(pair['mean'][0]['reward'], r['reward'])
                        else:
                            a, b = base[first], records[first]
                            assert a['role'] == b['role'] == 'machine' and a['index'] != b['index']
                            assert all(a[k] == b[k] for k in ('clock', 'input_sha256', 'raw', 'value'))
                        expected = dict(status='passed', shared_role_actions_before_first_difference=first if first is not None else len(base),
                            first_difference_role='machine' if first is not None else None, complete_actions_equal=first is None)
                        assert expected == r['paired_prefix_check']
                        prefix['pairs'] += 1
                        prefix['complete_actions_equal'] += int(first is None)
                    for label in job['labels']:
                        key = f'{job["arm"]}/{label}/{mode}'
                        timing[key].extend(values)
                        strata[key].update(stratum_counts)
                        changes[key].update(changed_counts)
                        if mode == 'mean':
                            for v in r['matched_timing']:
                                for decoder in c.DECODERS:
                                    matched[f'{job["arm"]}/{label}/{decoder}'].extend(v['duration_ns'][decoder])
                    pair[mode] = r, records
                    all_rows[(job['key'], ci, instance, mode)] = r
    assert len(all_rows) == 216 and all(len(x) == 1 for x in workload.values())
    for arm in plan['arms']:
        for label in plan['labels']:
            pairs = []
            for job in plan['jobs']:
                if job['arm'] == arm and label in job['labels']:
                    for ci in range(6):
                        for instance in plan['validation_instances']:
                            a = all_rows[(job['key'], ci, instance, 'mean')]
                            b = all_rows[(job['key'], ci, instance, 'mc32')]
                            pairs.append((job['training_seed'], ci, instance, a['ttc'], b['ttc'], a['reward'], b['reward']))
            assert len(pairs) == 36
            result = summary['results'][arm][label]
            expected_groups = [('all', pairs)]
            expected_groups += [(('by_seed', str(s)), [r for r in pairs if r[0] == s]) for s in plan['training_seeds']]
            expected_groups += [(('by_case', str(ci)), [r for r in pairs if r[1] == ci]) for ci in range(6)]
            for group, values in expected_groups:
                target = result[group] if isinstance(group, str) else result[group[0]][group[1]]
                a = sum(v[3] for v in values) / len(values)
                b = sum(v[4] for v in values) / len(values)
                close(target['mean_TTC'], a); close(target['mc32_TTC'], b)
                close(target['TTC_change_pct'], 100 * (b - a) / a)
                assert target['pairs'] == len(values)
                assert target['wins'] == sum(v[4] < v[3] - 1e-7 for v in values)
                assert target['losses'] == sum(v[4] > v[3] + 1e-7 for v in values)
                close(target['mean_reward_delta'], st.mean(v[6] - v[5] for v in values))
            seed_changes = [result['by_seed'][str(s)]['TTC_change_pct'] for s in plan['training_seeds']]
            expected_gate = dict(mean_improvement=result['all']['TTC_change_pct'] <= -3., seed_consistency=sum(v < 0 for v in seed_changes) >= 2, worst_seed=max(seed_changes) <= 2.)
            assert result['gate'] == expected_gate and result['gate_passed'] == all(expected_gate.values())
    extended = dict(executed_inference={k: distribution(v) for k, v in timing.items()},
        matched_same_input={k: distribution(v) for k, v in matched.items()},
        shadow_by_stratum={k: {s: dict(states=n, disagreements=changes[k][s], disagreement_pct=100 * changes[k][s] / n) for s, n in counter.items()} for k, counter in strata.items()})
    for key, values in extended['executed_inference'].items():
        close(values['mean_ms'], summary['timing'][key]['call_weighted_mean_ms'], 1e-9)
    receipt = dict(status='verified_complete', physical_schedules=216, logical_results=288, training_models=6, unique_checkpoints=9,
        new_training_episodes=0, optimizer_steps=0, mean_validation_regression_rows=108,
        machine_records_reviewed=machine_records, task_AGV_records_reviewed=task_agv_records,
        all_probability_mask_floor_argmax_and_timing_records_verified=True,
        sampled_original_conditional_serial_integrations=selected_probes, max_serial_probability_error=max_probability_error,
        paired_prefix_checks=dict(prefix), models_and_RMS_freeze_checks='asserted per run by frozen worker; checkpoint files rehashed by review',
        raw_aggregation_and_gate_verified=True, all_workload_fingerprints_match=True,
        original_v41_models_sources_and_results_frozen=True, simulation_rerun=False,
        independent_test=False, inference_candidate_eligible=summary['inference_candidate_eligible'], next_direction=summary['next_direction'],
        plan_sha256=c.sha(c.STAGE / 'plan.json'))
    decision = dict(status='locked_result_decision', Gaussian_route=(
        'register_inference_candidate_for_independent_validation' if summary['inference_candidate_eligible']['gaussian_joint'] else 'stop'),
        baseline_mc32_development_gate=summary['inference_candidate_eligible']['baseline'],
        next_direction=summary['next_direction'], automatic_short_training=False, formal_model_replaced=False,
        reasons={arm: {label: r['gate'] for label, r in labels.items()} for arm, labels in summary['results'].items()},
        credit_followup='if required: account for task->machine->AGV factorization; do not directly assume fixed downstream AGV gives an action-independent machine baseline',
        no_new_model_bug_confirmed=True, plan_sha256=c.sha(c.STAGE / 'plan.json'))
    c.atomic(c.STAGE / 'training_decision.json', decision)
    if summary['inference_candidate_eligible']['gaussian_joint']:
        c.atomic(c.STAGE / 'inference_candidate.json', dict(status='development_candidate_only', name='v42_gaussian_mc32',
            source_training='v41 gaussian_joint', checkpoints=[j for j in plan['jobs'] if j['arm'] == 'gaussian_joint'],
            noise_bank_sha256=plan['noise_bank_sha256'], decoder=plan['decoder_mc32'],
            development_validation_only=True, independent_validation_required=True, formal_model_replaced=False,
            plan_sha256=c.sha(c.STAGE / 'plan.json')))
    c.atomic(c.STAGE / 'timing_and_stratum_review.json', extended)
    c.atomic(c.STAGE / 'completion_review.json', receipt)
    source = c.STAGE / 'review_source'
    source.mkdir(exist_ok=True)
    (source / 'review_decoder_v42.py').write_bytes((c.ROOT / 'review_decoder_v42.py').read_bytes())
    c.atomic(c.STAGE / 'review_source_manifest.json', dict(files={'review_decoder_v42.py': c.sha(source / 'review_decoder_v42.py')}))
    c.atomic(c.STAGE / 'completion_review_manifest.json', dict(files={name: c.sha(c.STAGE / name) for name in
        ['plan.json', 'plan_lock.json', 'noise_bank.json', 'summary.json', 'result_manifest.json', 'timing_and_stratum_review.json', 'training_decision.json', 'preflight/policy_checks.json', 'preflight/physical_gate.json']},
        reviewed_result_files=manifest))
    report = c.REPORT.read_text(encoding='utf8')
    report += '\n## 原始记录复核\n\n全部216条实际排程、288条逻辑结果完成并通过只读复核。108条均值排程复现原验证TTC/奖励/实例指纹；所有配对首次分歧均为相同输入下的机器选择，之前任务/AGV动作和输入一致。全部机器概率、掩码、执行argmax、计时记录和分层计数核算通过。\n\n'
    report += f'逐轨迹固定首/中/末状态，共{selected_probes}个状态，以原条件策略逐点积分32次复核；最大概率误差{max_probability_error:.3g}。复核未重跑仿真，没有新增训练或优化器更新。\n\n'
    report += '| 组/口径/解码 | 机器调用p50 ms | p95 ms | 同输入交替计时均值ms |\n|---|---:|---:|---:|\n'
    for key, value in extended['executed_inference'].items():
        report += f'|{key}|{value["p50_ms"]:.4f}|{value["p95_ms"]:.4f}|{extended["matched_same_input"][key]["mean_ms"]:.4f}|\n'
    c.REPORT.write_text(report, encoding='utf8')
    (c.STAGE / 'research/findings.md').write_text(report, encoding='utf8')
    (c.STAGE / 'research/research-state.yaml').write_text('phase: verified_complete\ntraining_started: false\nnext_direction: ' + summary['next_direction'] + '\n', encoding='utf8')
    with (c.STAGE / 'research/research-log.md').open('a', encoding='utf8') as stream:
        stream.write('\nCompleted all216 schedules/288 logical results; independent raw-trace/probability/aggregation/gate review passed. No training or model promotion.\n')
    c.verify()
    print(json.dumps(receipt, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    run()
