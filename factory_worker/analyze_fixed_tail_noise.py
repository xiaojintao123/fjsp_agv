"""Finite-replicate noise/bias decomposition; no fitting or clipping of estimates."""
from collections import defaultdict
import csv
import itertools
import math
from pathlib import Path
import statistics as st

from .aligned_value_calibration import read, verify
from .atomic_io import atomic_json
from .paired_common import digest


ESTIMATORS = ('frozen_after', 'resource_selected', 'operation_selected', 'resource_last', 'operation_last')


def covariance(a, b):
    ma, mb = st.mean(a), st.mean(b)
    return sum((x-ma)*(y-mb) for x, y in zip(a, b))/(len(a)-1)


def decompose(value, draws):
    mean, variance, n = st.mean(draws), st.variance(draws), len(draws)
    squared = (value-mean)**2
    mse = st.mean((value-y)**2 for y in draws)
    noise = (n-1)*variance/n
    corrected = squared-variance/n
    if not math.isclose(mse, squared+noise, rel_tol=1e-10, abs_tol=1e-10):
        raise RuntimeError('Exact finite-sample MSE identity failed')
    if not math.isclose(mse, corrected+variance, rel_tol=1e-10, abs_tol=1e-10):
        raise RuntimeError('Noise-corrected MSE identity failed')
    return {'n': n, 'mean_MC': mean, 'sample_variance': variance, 'mean_MC_SE': math.sqrt(variance/n),
            'prediction': value, 'signed_error_vs_MC_mean': value-mean,
            'squared_error_vs_MC_mean': squared, 'single_draw_MSE': mse,
            'finite_sample_noise_term': noise,
            'noise_corrected_squared_bias_estimate': corrected}


def numerical_selfcheck():
    x = decompose(0., [1., 3.])
    assert x['single_draw_MSE'] == 5. and x['noise_corrected_squared_bias_estimate'] == 3.
    assert decompose(2., [1., 3.])['noise_corrected_squared_bias_estimate'] == -1.
    a, b = [-2., 0.], [.1, .2]
    assert math.isclose(st.variance([x+y for x, y in zip(a, b)]), st.variance(a)+st.variance(b)+2*covariance(a, b))
    a, b = [1., 3., 2., 4.], [2., 4., 1., 3.]
    assert math.isclose(st.variance([y-x for x, y in zip(a, b)]), st.variance(a)+st.variance(b)-2*covariance(a, b))
    # Model squared-error difference is linear in the common noisy MC target.
    delta = st.mean((1.-y)**2-(0.-y)**2 for y in a)
    assert math.isclose(delta, (1.-st.mean(a))**2-(0.-st.mean(a))**2)
    return True


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows):
    keys = ('single_draw_MSE', 'squared_error_vs_MC_mean', 'sample_variance',
            'finite_sample_noise_term', 'noise_corrected_squared_bias_estimate')
    result = {k: st.mean(r[k] for r in rows) for k in keys}
    result['state_count'] = len(rows)
    result['empirical_noise_fraction_of_MSE'] = (result['finite_sample_noise_term']/result['single_draw_MSE']
                                               if result['single_draw_MSE'] > 0 else None)
    result['signed_mean_error'] = st.mean(r['signed_error_vs_MC_mean'] for r in rows)
    return result


def analyze(root):
    from .fixed_tail_noise import state_id, new_rng, lock_states
    root = Path(root).resolve()
    if not (root/'complete.json').exists():
        raise RuntimeError('Refusing partial fixed-tail conclusions')
    p = verify(root)
    lock = lock_states(root)
    all_results, controls, state_rows, outcome_rows = [], {}, [], []
    paired = defaultdict(dict)
    errors = []
    def check(ok, name):
        if not ok:
            errors.append(name)
    expected_hashes = {r['id']: r['sha256'] for r in lock['states']}
    for s in p['states']:
        uid = state_id(s)
        control = read(root/'controls'/f'{uid}.json')
        controls[uid] = control
        check(control['source_full_schedule_reproduced'], 'original_schedule_control')
        rows = [read(root/'tails'/f'{uid}_n{k}.json') for k in range(p['new_tail_repeats'])]
        all_results += rows
        for k, row in enumerate(rows):
            check(row['tail_rng'] == new_rng(s, k), 'registered_rng')
            check(row['state_snapshot_sha256'] == expected_hashes[uid], 'frozen_state_identity')
            check(row['resource_valid'] and row['delivery']['all_registered_orders_complete'], 'resources_or_completion')
            check(row['actor_optimizer_steps'] == row['shadow_optimizer_steps'] == 0, 'no_updates')
            check(row['max_probability_replay_error'] <= 3e-6, 'policy_probability_replay')
            check((root/'tails'/f'{uid}_n{k}.json').stat().st_mtime_ns >= (root/'state_lock.json').stat().st_mtime_ns, 'outcome_before_state_lock')
            check(abs(row['remaining_MC']-row['count_component_final']-row['continuous_component_final']+row['post_potential']) < 1e-10, 'reward_decomposition')
        draws = [r['remaining_MC'] for r in rows]
        counts, continuous = [r['count_component_final'] for r in rows], [r['continuous_component_final'] for r in rows]
        variance = st.variance(draws)
        countvar, timevar, cov = st.variance(counts), st.variance(continuous), covariance(counts, continuous)
        check(math.isclose(variance, countvar+timevar+2*cov, abs_tol=1e-10, rel_tol=1e-10), 'component_variance_identity')
        base = {k: s[k] for k in ('seed', 'data_seed', 'profile_seed', 'scenario', 'horizon', 'choice')}
        outcome_rows.append({**base, 'state_id': uid, 'n': len(rows), 'mean_MC': st.mean(draws),
             'sample_variance': variance, 'MC_mean_SE': math.sqrt(variance/len(rows)),
             'count_component_variance': countvar, 'continuous_component_variance': timevar,
             'count_time_covariance': cov, 'old_original_MC': control['source_original_remaining_MC'],
             'mean_TTC': st.mean(r['delivery']['weighted_tardiness_minutes'] for r in rows),
             'min_MC': min(draws), 'max_MC': max(draws)})
        for estimator in ESTIMATORS:
            state_rows.append({**base, 'state_id': uid, 'estimator': estimator,
                               **decompose(control['values'][estimator], draws)})
        paired[s['seed'], s['data_seed'], s['horizon']][s['choice']] = (s, control, rows)
    check(len(all_results) == 768 and len(controls) == 96 and len(paired) == 48, 'coverage')
    contrast_rows, pair_outcomes, delta_samples = [], [], []
    for key, pair in sorted(paired.items()):
        check(set(pair) == {0, 1}, 'branch_pairing')
        a, b = pair[0], pair[1]
        for u, v in zip(a[2], b[2]):
            check(u['tail_rng'] == v['tail_rng'], 'common_rng_pairing')
        base = {k: a[0][k] for k in ('seed', 'data_seed', 'profile_seed', 'scenario', 'horizon')}
        actual = [v['entry_Q_MC']-u['entry_Q_MC'] for u, v in zip(a[2], b[2])]
        sem = math.sqrt(st.variance(actual)/len(actual))
        pair_outcomes.append({**base, 'n': len(actual), 'mean_actual_delta': st.mean(actual),
                              'paired_variance': st.variance(actual), 'paired_mean_SE': sem,
                              'informative_descriptive': abs(st.mean(actual)) > max(1e-6, 2*sem)})
        for estimator in ESTIMATORS:
            prediction = b[1]['block_reward']+b[1]['values'][estimator]-a[1]['block_reward']-a[1]['values'][estimator]
            contrast_rows.append({**base, 'estimator': estimator, **decompose(prediction, actual)})
        # Retain common-RNG covariance for the model-comparison MC uncertainty.
        point_deltas, contrast_deltas = [], []
        pred_resource = b[1]['block_reward']+b[1]['values']['resource_selected']-a[1]['block_reward']-a[1]['values']['resource_selected']
        pred_operation = b[1]['block_reward']+b[1]['values']['operation_selected']-a[1]['block_reward']-a[1]['values']['operation_selected']
        for k, target in enumerate(actual):
            one = []
            for side in (a, b):
                y = side[2][k]['remaining_MC']
                one.append((side[1]['values']['operation_selected']-y)**2-(side[1]['values']['resource_selected']-y)**2)
            point_deltas.append(st.mean(one))
            contrast_deltas.append((pred_operation-target)**2-(pred_resource-target)**2)
        delta_samples.append({**base, 'point_delta_draws': point_deltas, 'contrast_delta_draws': contrast_deltas})
    seeds = [w['seed'] for w in p['windows']]
    summary = []
    for kind, rows in [('point', state_rows), ('contrast', contrast_rows)]:
        for seed in seeds+['pooled']:
            for horizon in (4, 8, 'pooled'):
                for estimator in ESTIMATORS:
                    subset = [r for r in rows if (seed == 'pooled' or r['seed'] == seed)
                              and (horizon == 'pooled' or r['horizon'] == horizon) and r['estimator'] == estimator]
                    summary.append({'kind': kind, 'seed': seed, 'horizon': horizon, 'estimator': estimator, **aggregate(subset)})
    comparisons = []
    for seed in seeds+['pooled']:
        for profile in ['pooled']+sorted({s['profile_seed'] for s in p['states']}):
            group = [r for r in delta_samples if (seed == 'pooled' or r['seed'] == seed)
                     and (profile == 'pooled' or r['profile_seed'] == profile)]
            for kind in ('point', 'contrast'):
                arrays = [r[kind+'_delta_draws'] for r in group]
                mean = st.mean(st.mean(v) for v in arrays)
                # Arrays have independent registered RNG across state pairs; covariance inside each pair retained above.
                mc_se = math.sqrt(sum(st.variance(v)/len(v) for v in arrays))/len(arrays)
                comparisons.append({'seed': seed, 'profile_seed': profile, 'kind': kind,
                         'state_pairs': len(group), 'operation_minus_resource_MSE': mean,
                         'conditional_MC_SE_of_difference': mc_se,
                         'descriptive_lower_2MCSE': mean-2*mc_se,
                         'descriptive_upper_2MCSE': mean+2*mc_se})
    for seed in seeds:
        receipt = read(root/'worker_status'/f'{seed}.json')
        check(receipt['actors_originalcritics_and_Adam_unchanged'] and receipt['optimizer_steps'] == 0, 'actor_freeze_receipt')
    audit = {'passed': not errors, 'errors': sorted(set(errors)), 'fixed_states': 96,
             'source_full_schedule_controls': 96, 'new_tail_rollouts': len(all_results),
             'new_rng_count': len({r['tail_rng'] for r in all_results}), 'paired_state_groups': len(paired),
             'signed_corrected_bias_preserved': True, 'max_probability_replay_error': max(r['max_probability_replay_error'] for r in all_results),
             'actor_optimizer_steps': 0, 'shadow_optimizer_steps': 0}
    atomic_json(root/'completion_audit.json', audit)
    if errors:
        raise RuntimeError('Fixed-tail audit failed: '+repr(audit['errors']))
    primary731 = next(r for r in comparisons if r['seed'] == 731 and r['profile_seed'] == 'pooled' and r['kind'] == 'point')
    if primary731['descriptive_lower_2MCSE'] > 0:
        recommendation = '固定尾状态下seed731的工序候选仍显示更大的均方预测误差；可考虑登记更低维或共享工序编码的离线候选，但先核对profile一致性。不能据此直接训练actor。'
    elif primary731['descriptive_upper_2MCSE'] < 0:
        recommendation = '固定尾状态与上一轮全部原轨迹的结论不同，不能据此推翻原试验。先扩大预登记的状态覆盖，保持模型冻结；不直接改编码或训练actor。'
    else:
        recommendation = 'seed731的两种编码差异在本轮条件MC精度下仍不清楚；先保持编码，核对目标估计精度和状态覆盖，不启动新拟合或actor训练。'
    decision = {'date': '2026-11-25', 'recommendation': recommendation,
                'encoding_changed': False, 'actor_training_started': False, 'value_fitting_started': False,
                'TTC_improvement_demonstrated': False,
                'limits': 'Repeat0 fixed sequence tails only; conditional Monte Carlo uncertainty is not uncertainty across unseen factory instances.'}
    analysis = {'audit': audit, 'summary': summary, 'model_comparisons': comparisons,
                'informative_paired_means_descriptive': sum(r['informative_descriptive'] for r in pair_outcomes),
                'decision': decision}
    atomic_json(root/'analysis.json', analysis)
    atomic_json(root/'next_step_decision.json', decision)
    for filename, rows in [('fixed_state_noise.csv', outcome_rows), ('fixed_state_model_bias.csv', state_rows),
                           ('paired_state_noise.csv', pair_outcomes), ('paired_model_bias.csv', contrast_rows),
                           ('noise_bias_summary.csv', summary), ('model_difference_MC_uncertainty.csv', comparisons)]:
        write_csv(root/filename, rows)
    lines = ['# 固定尾状态的采样噪声与价值偏差诊断', '', '日期：2026-11-25。', '',
             '96个尾状态分别续跑8个新随机数，共768条新尾段；另96条原随机数尾段准确复现完整排程。'
             '任务头、工人头、原critic、影子价值模型和所有Adam均未更新；没有新拟合或TTC改善证据。', '',
             '## 固定与配对方式', '',
             '固定上一轮序列repeat0的全部3seed×8案例×4/8步×2分支，不按收益选择。先重建序列及预测并复现原排程，'
             '将全部96状态和价值预测哈希锁定后，再生成新尾段。尾段统一使用更新后的任务头＋更新前的工人头，'
             '按原分布采样；每对分支使用相同的8个尾段随机数，配对方差保留协方差。', '',
             '## 分解定义', '',
             '每个状态固定V，8个回报的均值记为m、无偏样本方差记为s²。'
             '单次回报MSE = (V−m)² + 7s²/8，这是本批样本的精确分解。'
             '对真实条件期望的平方偏差估计为(V−m)²−s²/8；负值保留，表示有限采样不足以识别非负真值，不能截断后再平均。'
             '均值MC标准误为sqrt(s²/8)。尾段回报噪声不是PPO优势方差。', '',
             '## 固定状态点值', '',
             '| seed | 资源单次MSE | 工序单次MSE | 条件噪声方差估计 | 资源校正平方偏差 | 工序校正平方偏差 |',
             '|---|---:|---:|---:|---:|---:|']
    for seed in seeds+['pooled']:
        m = {r['estimator']: r for r in summary if r['kind'] == 'point' and r['seed'] == seed and r['horizon'] == 'pooled'}
        a, b = m['resource_selected'], m['operation_selected']
        lines.append(f"| {seed} | {a['single_draw_MSE']:.6f} | {b['single_draw_MSE']:.6f} | {a['sample_variance']:.6f} | {a['noise_corrected_squared_bias_estimate']:.6f} | {b['noise_corrected_squared_bias_estimate']:.6f} |")
    lines += ['', '校正的平方偏差是各固定状态估计后再平均，不是把所有状态的平均误差平方。', '',
              '## 编码差异与MC精度', '',
              '差值为工序候选MSE−资源基线MSE，正值代表工序候选更差。两模型共享同一回报，噪声校正项在差值中抵消。'
              '下表标准误只覆盖固定状态上新尾段的MC误差，保留了同一对分支共用随机数的相关性；不覆盖状态抽样或新工厂不确定性。', '',
              '| seed | 比较对象 | MSE差值 | 条件MC标准误 |', '|---|---|---:|---:|']
    for r in comparisons:
        if r['profile_seed'] == 'pooled':
            lines.append(f"| {r['seed']} | {r['kind']} | {r['operation_minus_resource_MSE']:.6f} | {r['conditional_MC_SE_of_difference']:.6f} |")
    lines += ['', '完整4个profile一致性见model_difference_MC_uncertainty.csv。不能把±2MC标准误解释为正式95%置信区间或统计显著性。', '',
              f"48个固定状态对中，{analysis['informative_paired_means_descriptive']}个满足 |平均收益差|>max(1e−6,2配对MC标准误)，仅作描述。",
              '收益差分析使用已观察的序列奖励＋尾段回报；各模型的已观察序列奖励相同，模型差异来自冻结V。', '',
              '## 奖励噪声来源与限制', '',
              'fixed_state_noise.csv进一步拆分原奖励中的延期订单数项与连续时间项，并保留两者协方差；奖励定义未改动。'
              '此处没有把较低的预测噪声解释成调度策略改善。',
              '只重复一个已固定的序列实现，不能估计全部序列采样变化；仅复用4个测试profile，新增随机数不是新增实例。'
              '8次重复仍可能有较大误差。本轮解释固定序列尾状态，不能直接替代上一轮1560个原轨迹快照的点值测试，也不能推翻其失败结论。', '',
              '## 下一步', '', recommendation, '', '全部原始结果与负的校正平方偏差估计均保留；编码和正式模型未变。']
    (root/'固定尾状态噪声与价值偏差报告.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    outputs = [f for f in root.iterdir() if f.is_file() and (f.suffix in ('.csv', '.md') or f.name in
               ('analysis.json', 'completion_audit.json', 'next_step_decision.json', 'technical_preflight.json'))]
    atomic_json(root/'report_manifest.json', {'plan_sha256': digest(root/'plan.json'),
        'state_lock_sha256': digest(root/'state_lock.json'), 'source_manifest_sha256': digest(root/'source_manifest.json'),
        'outputs': {f.name: digest(f) for f in outputs},
        'raw_result_sha256': {str(f.relative_to(root)): digest(f) for folder in ('controls', 'tails')
                              for f in sorted((root/folder).glob('*.json'))}})
    print({'audit': audit, 'seed731_point_comparison': primary731, 'decision': decision}, flush=True)
