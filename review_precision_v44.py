"""Independent scalar/Gram-matrix second pass for the fixed v44 diagnostic."""
import math
import statistics as st

import numpy as np
import value_precision_v44 as c
import precision_worker_v44 as worker


def close(a, b, rel=2e-8, absolute=1e-8):
    assert math.isfinite(a) and math.isfinite(b) and abs(a - b) <= absolute + rel * max(abs(a), abs(b)), (a, b)


def run():
    plan = c.verify()
    summary = c.read(c.STAGE / 'summary.json')
    assert c.read(c.STAGE / 'completion_review.json')['status'] == 'verified_complete'
    manifest = c.read(c.STAGE / 'result_manifest.json')['files']
    for name, digest in manifest.items(): assert c.sha(c.STAGE / name) == digest, name
    for seed in c.old.SEEDS:
        receipt = c.read(c.STAGE / 'preflight' / f'seed_{seed}.json')
        assert receipt['status'] == 'passed' and receipt['optimizer_steps'] == 0
        for ref in receipt['descriptors']:
            path = c.STAGE / 'descriptors' / ref['job'] / 'descriptor.json'
            assert c.sha(path) == ref['descriptor_sha256']
        bridge = c.STAGE / 'preflight' / f'bridge_{seed}.json.gz'
        assert c.sha(bridge) == receipt['bridge_sha256']
    targets, by_seed = {}, {seed: {} for seed in c.old.SEEDS}
    max_variance_error = 0.
    max_scalar_advantage_variance_change = 0.
    convergence = {8: [], 16: [], 32: []}
    decomposition = []
    corrected = []
    for spec in plan['jobs']:
        root = c.STAGE / 'descriptors' / c.key(spec)
        descriptor = c.read(root / 'descriptor.json')
        data = np.load(root / 'scores.npz')
        pi, post_pi, scores = data['pi'], data['post_pi'], data['scores']
        gram = scores @ scores.T
        norm2 = np.diag(gram)
        nact = len(pi)
        z = np.zeros((nact, 32)); q = np.zeros_like(z); ttc = np.zeros_like(z)
        for j, mid in enumerate(spec['machine_ids']):
            for index in range(32):
                row = worker.old.read_compressed(c.path(spec, mid, index))
                assert row['policy_stream_seed'] == c.stream_seed(spec, index)
                assert row['helper_replicate_offset'] + 43000000 + spec['seed'] * 1000 + spec['state_index'] * 10 == row['policy_stream_seed']
                o = row['outcome']
                z[j, index] = (o['suffix_machine_gae'] / descriptor['scale'] - descriptor['normalization_mean_scaled']) / descriptor['normalization_std_scaled']
                q[j, index], ttc[j, index] = o['suffix_discounted_return'], o['ttc']
        result = next(s for s in summary['states'] if (s['seed'], s['state_index']) == (spec['seed'], spec['state_index']))
        conditional = [q[0, r] - sum(float(pi[j]) * q[j, r] for j in range(nact)) for r in range(32)]
        normalized = [v / descriptor['raw_advantage_scale'] for v in conditional]
        se = st.stdev(normalized) / math.sqrt(32)
        close(st.mean(normalized), result['conditional_actual_A_normalized']['mean'])
        close(se, result['conditional_actual_A_normalized']['se'])
        half = se * summary['Bonferroni60_t31']
        close(half, result['conditional_actual_A_normalized']['simultaneous_half_width'])
        assert result['conditional_actual_A_normalized']['precision_target_met'] == (half <= .1)
        for n in (8, 16, 32):
            value = st.stdev(conditional[:n]) / math.sqrt(n)
            close(value, result['convergence'][str(n)]['conditional_actual_A']['se'])
            convergence[n].append(value)
        for comparison in result['comparisons']:
            j = spec['machine_ids'].index(comparison['machine_id'])
            diffs = [float(ttc[j, r] - ttc[0, r]) for r in range(32)]
            close(st.mean(diffs), comparison['TTC_delta']['mean'])
            close(st.stdev(diffs) / math.sqrt(32), comparison['TTC_delta']['se'])
        for fold, (train, test) in enumerate(((range(16), range(16, 32)), (range(16, 32), range(16)))):
            train = list(train); test = list(test)
            assert not set(train) & set(test) and len(set(train) | set(test)) == 32
            means_train = [st.mean(float(z[j, r]) for r in train) for j in range(nact)]
            weights = [float(pi[j] * norm2[j]) for j in range(nact)]
            offsets = dict(native=0., conditional_mean=sum(float(pi[j]) * means_train[j] for j in range(nact)),
                score_weighted=sum(weights[j] * means_train[j] for j in range(nact)) / sum(weights))
            scalar_native_mean = sum(float(pi[j]) * st.mean(float(z[j, r]) for r in test) for j in range(nact))
            scalar_native_variance = sum(float(pi[j]) * st.mean(float(z[j, r] ** 2) for r in test) for j in range(nact)) - scalar_native_mean ** 2
            # Finite MC mean-gradient squared is biased upward. Paired-stream
            # coefficient covariance gives a secondary trace-variance correction.
            coefficients = pi[:, None] * z[:, test]
            centered_coefficients = coefficients - coefficients.mean(1, keepdims=True)
            covariance = centered_coefficients @ centered_coefficients.T / (len(test) - 1)
            mean_square_bias = max(0., float((gram * covariance).sum()) / len(test))
            corrected_row = dict(seed=spec['seed'], state_index=spec['state_index'], fold=fold, correction=mean_square_bias)
            for baseline, offset in offsets.items():
                a = [st.mean(float(z[j, r] - offset) for r in test) for j in range(nact)]
                coeff = np.array([pi[j] * a[j] for j in range(nact)])
                mean2 = float(coeff @ gram @ coeff)
                second = sum(float(pi[j] * norm2[j]) * st.mean(float((z[j, r] - offset) ** 2) for r in test) for j in range(nact))
                variance = max(0., second - mean2)
                target = result['variance_folds'][fold][baseline]
                close(offset, target['offset']); close(variance, target['variance'])
                scalar_mean = sum(float(pi[j]) * a[j] for j in range(nact))
                scalar_variance = sum(float(pi[j]) * st.mean(float((z[j, r] - offset) ** 2) for r in test) for j in range(nact)) - scalar_mean ** 2
                close(scalar_native_variance, scalar_variance)
                max_scalar_advantage_variance_change = max(max_scalar_advantage_variance_change, abs(scalar_variance - scalar_native_variance))
                max_variance_error = max(max_variance_error, abs(variance - target['variance']))
                targets.setdefault((baseline, fold), []).append(variance)
                by_seed[spec['seed']].setdefault(baseline, []).append(variance)
                corrected_row[baseline] = variance + mean_square_bias
            corrected.append(corrected_row)
            native = result['variance_folds'][fold]['native']
            decomposition.append(dict(seed=spec['seed'], state_index=spec['state_index'], fold=fold,
                native_variance=native['variance'], within_action_future_variance=native['within_action_future_variance'],
                between_action_component=native['between_action_component'],
                conditional_mean_ratio=result['variance_folds'][fold]['conditional_mean']['variance'] / native['variance'] if native['variance'] > 0 else None,
                score_weighted_ratio=result['variance_folds'][fold]['score_weighted']['variance'] / native['variance'] if native['variance'] > 0 else None))
    for baseline in ('conditional_mean', 'score_weighted'):
        total_native = sum(sum(targets[('native', f)]) for f in range(2))
        total = sum(sum(targets[(baseline, f)]) for f in range(2))
        close(total / total_native, summary['variance'][baseline]['pooled']['ratio'])
        folds = [sum(targets[(baseline, f)]) / sum(targets[('native', f)]) for f in range(2)]
        seeds = {seed: sum(by_seed[seed][baseline]) / sum(by_seed[seed]['native']) for seed in c.old.SEEDS}
        for f in range(2): close(folds[f], summary['variance'][baseline]['folds'][f]['ratio'])
        for seed in c.old.SEEDS: close(seeds[seed], summary['variance'][baseline]['by_seed'][str(seed)]['ratio'])
        passed = all(v <= .8 for v in folds) and sum(v < 1 for v in seeds.values()) >= 2 and max(seeds.values()) <= 1.05
        assert summary['variance'][baseline]['headroom_gate_passed'] == passed
    total_var = sum(d['native_variance'] for d in decomposition)
    within = sum(d['within_action_future_variance'] for d in decomposition)
    strata = {}
    for label in ('2/2', '2/3', '3/3'):
        selected = [s for s in summary['states'] if s['stratum'] == label]
        native = sum(s['variance_folds'][f]['native']['variance'] for s in selected for f in range(2))
        strata[label] = {name: sum(s['variance_folds'][f][name]['variance'] for s in selected for f in range(2)) / native
            for name in ('conditional_mean', 'score_weighted')}
    resolution = dict(small_within_training_scale_point1=0, positive_beyond_point1=0, negative_beyond_point1=0, unresolved_at_point1=0)
    for state in summary['states']:
        lo, hi = state['conditional_actual_A_normalized']['simultaneous95']
        category = ('small_within_training_scale_point1' if lo >= -.1 and hi <= .1 else
            'positive_beyond_point1' if lo > .1 else 'negative_beyond_point1' if hi < -.1 else 'unresolved_at_point1')
        resolution[category] += 1
    corrected_ratios = {}
    for baseline in ('conditional_mean', 'score_weighted'):
        ratio = sum(r[baseline] for r in corrected) / sum(r['native'] for r in corrected)
        fold_ratios = [sum(r[baseline] for r in corrected if r['fold'] == f) / sum(r['native'] for r in corrected if r['fold'] == f) for f in range(2)]
        seed_ratios = {str(seed): sum(r[baseline] for r in corrected if r['seed'] == seed) / sum(r['native'] for r in corrected if r['seed'] == seed) for seed in c.old.SEEDS}
        corrected_ratios[baseline] = dict(pooled=ratio, folds=fold_ratios, by_seed=seed_ratios,
            original_thresholds_hold=all(v <= .8 for v in fold_ratios) and sum(v < 1 for v in seed_ratios.values()) >= 2 and max(seed_ratios.values()) <= 1.05)
    extra = dict(status='verified_complete', all_raw_hashes_and_prefresh_descriptors_verified=True,
        independent_scalar_precision_and_TTC_SE_verified=True, independent_Gram_variance_and_crossfit_gates_verified=True,
        max_Gram_variance_difference=max_variance_error, total_native_within_action_future_fraction=within / total_var,
        scalar_advantage_variance_invariant_to_fixed_state_offset=True, max_scalar_advantage_variance_change=max_scalar_advantage_variance_change,
        MC_uncertainty_scope='future-policy randomness conditional on frozen environment/fault/RMS roots; not failure-world or training-seed uncertainty',
        variance_ratios_by_root_stratum=strata,
        disjoint_effect_resolution_at_training_scale_point1=resolution,
        finite_MC_variance_bias_correction_sensitivity=corrected_ratios,
        decomposition=decomposition, new_training_episodes=0, optimizer_steps=0,
        source_summary_sha256=c.sha(c.STAGE / 'summary.json'))
    c.atomic(c.STAGE / 'second_pass_review.json', extra)
    folder = c.STAGE / 'review_source'; folder.mkdir(exist_ok=True)
    (folder / 'review_precision_v44.py').write_bytes((c.ROOT / 'review_precision_v44.py').read_bytes())
    c.atomic(c.STAGE / 'review_source_manifest.json', dict(files={'review_precision_v44.py': c.sha(folder / 'review_precision_v44.py')}))
    text = '\n## 第二次只读复核\n\n全部1344条原始结果与新评估前锁定的18个score描述文件hash再次核对；使用标量样本方差与Gram矩阵形式独立核算条件优势SE、TTC配对SE、两折方差和门槛，结果一致。复核没有重跑仿真、训练或执行优化器。\n\n'
    text += f'原生score梯度总方差中，动作内部的未来随机分量占{within / total_var:.2%}；其余为固定根状态下不同动作分量。此分解不是跨状态/跨训练seed的总训练方差，也不是TTC收益归因。\n\n'
    text += '另外逐状态、逐折核对了标量优势方差：减去同状态下的常数基线不会改变Var(z)，而可能改变Var(score×z)。本报告的交叉方差门槛作用于后者，不能将其称作标量优势方差降低；不同状态的条件均值及整个训练访问分布的方差另需验证。\n\n'
    text += '32条新流重采样的是策略动作，根状态及其外生故障随机状态保持固定。因此区间只描述该冻结环境条件下的策略Monte Carlo误差，不包含重采样未来故障世界、实例或训练seed的不确定性。仿真拟合基线可能利用该固定世界的回报规律；可学习基线必须只用当时可观测输入，并在不同实例/故障条件上单独验证。\n\n'
    text += f'按预设±0.1训练优势尺度区分：{resolution["small_within_training_scale_point1"]}个状态的校正区间完全落在小效应带内，{resolution["positive_beyond_point1"]}个完全高于+0.1，{resolution["negative_beyond_point1"]}个完全低于-0.1，其余{resolution["unresolved_at_point1"]}个仍不能在该尺度下分类。小效应是训练尺度的诊断定义，不等于TTC影响为零。\n\n'
    text += '| 根状态候选层 | 条件均值方差比 | score加权方差比 |\n|---|---:|---:|\n'
    for label, values in strata.items():
        text += f'|{label}|{values["conditional_mean"]:.4f}|{values["score_weighted"]:.4f}|\n'
    text += '\n分层比值使用该层两个交叉方向的方差和之比，只作补充描述，不更改预登记门槛。\n\n'
    text += '有限流敏感性：主方差是留出16流经验分布的trace方差。另用配对流的均值梯度协方差，修正均值梯度范数平方估计的有限样本偏差；相同正修正项加到各基线方差，不改主结果。\n\n| 基线 | 修正后总体比值 | 两方向比值 | 原门槛是否保持 |\n|---|---:|---|---|\n'
    for name, values in corrected_ratios.items():
        pair = '/'.join(f'{v:.4f}' for v in values['folds'])
        text += f'|{name}|{values["pooled"]:.4f}|{pair}|{values["original_thresholds_hold"]}|\n'
    text += '\n'
    text += '## 全部状态的新流收敛记录\n\n下表只用本轮全新随机流。8/16流是同一32流前缀，不能视为独立重复或据此做可选停止；四块独立8流的原始均值与SE另存summary.json。\n\n'
    text += '| seed/状态 | 8流条件优势均值±SE | 16流条件优势均值±SE | 32流条件优势均值±SE | SE32/SE8 |\n|---|---:|---:|---:|---:|\n'
    for state in summary['states']:
        a, b, d = [state['convergence'][str(n)]['conditional_actual_A'] for n in (8, 16, 32)]
        ratio = d['se'] / a['se'] if a['se'] > 0 else None
        values = '|'.join(f'{v["mean"]:+.2f} ± {v["se"]:.2f}' for v in (a, b, d))
        ratio_text = '—' if ratio is None else f'{ratio:.3f}'
        text += f'|{state["seed"]}/{state["state_index"]}|{values}|{ratio_text}|\n'
    text += '\n## 全部状态的留出方差分解\n\n'
    text += '| seed/状态 | 交叉方向 | native方差 | 未来随机分量 | 条件均值方差比 | score加权方差比 |\n|---|---|---:|---:|---:|---:|\n'
    for d in decomposition:
        a = '—' if d['conditional_mean_ratio'] is None else f'{d["conditional_mean_ratio"]:.4f}'
        b = '—' if d['score_weighted_ratio'] is None else f'{d["score_weighted_ratio"]:.4f}'
        text += f'|{d["seed"]}/{d["state_index"]}|{d["fold"] + 1}|{d["native_variance"]:.6g}|{d["within_action_future_variance"]:.6g}|{a}|{b}|\n'
    report = c.REPORT.read_text(encoding='utf8') + text
    c.REPORT.write_text(report, encoding='utf8')
    (c.STAGE / 'research/findings.md').write_text(report, encoding='utf8')
    with (c.STAGE / 'research/research-log.md').open('a', encoding='utf8') as stream:
        stream.write('\nIndependent scalar/Gram-matrix review verified precision and honest variance gates; no training or new simulation.\n')
    print({k:v for k,v in extra.items() if k != 'decomposition'}, flush=True)


if __name__ == '__main__': run()
