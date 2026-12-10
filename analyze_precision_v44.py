"""Fresh conditional-value precision and cross-fitted score variance analysis."""
import math
import statistics as st
from pathlib import Path

import mpmath as mp
import numpy as np
import value_precision_v44 as c
import precision_worker_v44 as worker


def t_cdf(x, df):
    x = mp.mpf(x)
    if x == 0: return mp.mpf('.5')
    tail = mp.betainc(mp.mpf(df) / 2, mp.mpf('.5'), 0, df / (df + x * x), regularized=True) / 2
    return 1 - tail if x > 0 else tail


def t_quantile(p, df):
    assert .5 < p < 1 and df > 0
    with mp.workdps(35):
        lo, hi = mp.mpf(0), mp.mpf(1)
        while t_cdf(hi, df) < p: hi *= 2
        for _ in range(100):
            mid = (lo + hi) / 2
            if t_cdf(mid, df) < p: lo = mid
            else: hi = mid
        return float((lo + hi) / 2)


def moments(x):
    x = np.asarray(x, dtype=np.float64)
    return dict(mean=float(x.mean()), se=float(x.std(ddof=1) / math.sqrt(len(x))), n=len(x))


def interval(x, point_critical, simultaneous_critical):
    result = moments(x)
    mean, se = result['mean'], result['se']
    result.update(pointwise95=[mean - point_critical * se, mean + point_critical * se],
        simultaneous95=[mean - simultaneous_critical * se, mean + simultaneous_critical * se],
        simultaneous_half_width=simultaneous_critical * se)
    return result


def variance_fold(z, pi, scores, train, test):
    """Finite heldout-distribution trace variance, no fitting on heldout rows."""
    norm2 = (scores * scores).sum(1)
    train_mean = z[:, train].mean(1)
    weights = pi * norm2
    offsets = dict(native=0., conditional_mean=float(pi @ train_mean),
        score_weighted=float(weights @ train_mean / weights.sum()))
    evaluation = z[:, test]
    mean = evaluation.mean(1)
    within = float((pi * norm2) @ ((evaluation - mean[:, None]) ** 2).mean(1))
    mean_g0 = (pi * mean) @ scores
    results = {}
    for name, offset in offsets.items():
        a = evaluation - offset
        expected_g = (pi * a.mean(1)) @ scores
        error = float(np.linalg.norm(expected_g - mean_g0))
        tolerance = 1e-5 * max(1., float(np.linalg.norm(mean_g0)), abs(offset) * math.sqrt(float(pi @ norm2)))
        assert error < tolerance
        second = float((pi * norm2) @ (a * a).mean(1))
        signal2 = float(expected_g @ expected_g)
        variance = second - signal2
        assert variance >= -1e-9 * max(1., second)
        variance = max(0., variance)
        results[name] = dict(offset=offset, variance=variance, second_moment=second,
            empirical_mean_gradient_norm_squared=signal2, mean_gradient_change_norm=error,
            within_action_future_variance=within, between_action_component=variance - within,
            train_stream_indices=list(map(int, train)), test_stream_indices=list(map(int, test)))
    return results


def sum_variance(states, baseline, fold=None):
    folds = range(2) if fold is None else (fold,)
    numerator = sum(s['variance_folds'][f][baseline]['variance'] for s in states for f in folds)
    denominator = sum(s['variance_folds'][f]['native']['variance'] for s in states for f in folds)
    return dict(native_variance_sum=denominator, candidate_variance_sum=numerator,
        ratio=numerator / denominator if denominator > 0 else None)


def run():
    plan = c.verify()
    assert c.read(c.STAGE / 'preflight/gate.json')['status'] == 'passed'
    point = t_quantile(.975, 31)
    simultaneous = t_quantile(1 - .05 / (2 * 60), 31)
    # Independent integral of the Student-t density verifies the CDF inversion.
    with mp.workdps(30):
        factor = mp.gamma(16) / (mp.sqrt(31 * mp.pi) * mp.gamma(mp.mpf(31) / 2))
        check = mp.mpf('.5') + mp.quad(lambda x: factor * (1 + x * x / 31) ** -16, [0, simultaneous])
        assert abs(float(check) - (1 - .05 / 120)) < 1e-12
    states, manifest, rollouts = [], {}, 0
    max_gae_error = 0.
    for spec in plan['jobs']:
        descriptor_folder = c.STAGE / 'descriptors' / c.key(spec)
        descriptor = c.read(descriptor_folder / 'descriptor.json')
        assert c.sha(descriptor_folder / 'scores.npz') == descriptor['scores_sha256']
        arrays = np.load(descriptor_folder / 'scores.npz')
        pi, post_pi, scores = arrays['pi'], arrays['post_pi'], arrays['scores']
        snapshot = worker.old.load(spec['path'])
        anchor = c.read(spec['anchor_path'])
        q, gae, ttc, reward = [np.zeros((len(pi), 32)) for _ in range(4)]
        for j, machine in enumerate(spec['machine_ids']):
            for r in range(32):
                path = c.path(spec, machine, r)
                row = worker.old.read_compressed(path); rollouts += 1
                assert row['plan_sha256'] == c.sha(c.STAGE / 'plan.json') and row['state_sha256'] == spec['sha256']
                assert (row['replicate'], row['machine_id'], row['policy_stream_seed']) == (r, machine, c.stream_seed(spec, r))
                assert row['helper_replicate_offset'] == c.helper_offset(spec, r)
                assert row['current_AGV_recomputed_after_machine'] and row['fault_stream_gate']['same_exogenous_events']
                outcome = row['outcome']
                assert outcome['done'] and outcome['ttc'] == outcome['independent_ttc']
                assert abs(sum(snapshot['prefix_rewards'] + row['rewards']) - outcome['full_reward']) < 1e-7
                assert abs(outcome['full_reward'] - (snapshot['initial_ewt'] - outcome['ttc'] - outcome['idle_penalty'])) < 1e-4
                discounted = sum(.99 ** k * value for k, value in enumerate(row['rewards']))
                assert abs(discounted - outcome['suffix_discounted_return']) < 1e-7
                tail = 0.
                for k in range(len(row['rewards']) - 1, -1, -1):
                    keep = float(k + 1 < len(row['rewards']))
                    value_next = row['machine_values'][k + 1] if keep else 0.
                    tail = row['rewards'][k] + .99 * keep * value_next - row['machine_values'][k] + .99 * .95 * keep * tail
                error = abs(tail - outcome['suffix_machine_gae']); max_gae_error = max(max_gae_error, error)
                assert error < 1e-7
                worker.old.physical.fault_gate(anchor, row)
                first = row['actions'][0]
                assert first['machine_id'] == machine
                assert all(first[k] == snapshot['current_task'][k] for k in ('task_index', 'job_id', 'op_idx', 'task_type', 'time'))
                q[j, r], gae[j, r], ttc[j, r], reward[j, r] = discounted, tail, outcome['ttc'], outcome['full_reward']
                manifest[path.relative_to(c.STAGE).as_posix()] = c.sha(path)
        centered = q - (pi[:, None] * q).sum(0)[None]
        assert np.max(np.abs((pi[:, None] * centered).sum(0))) < 1e-7
        local = ((post_pi - pi)[:, None] * q).sum(0)
        actual = interval(centered[0], point, simultaneous)
        normalized = interval(centered[0] / descriptor['raw_advantage_scale'], point, simultaneous)
        normalized['precision_target_met'] = normalized['simultaneous_half_width'] <= .1
        normalized['near_zero_within_point1'] = normalized['simultaneous95'][0] >= -.1 and normalized['simultaneous95'][1] <= .1
        normalized['sign_resolved'] = normalized['simultaneous95'][0] > 0 or normalized['simultaneous95'][1] < 0
        comparisons = []
        for j, machine in enumerate(spec['machine_ids'][1:], 1):
            difference = interval(q[j] - q[0], point, simultaneous)
            td = interval(ttc[j] - ttc[0], point, simultaneous)
            td['relative_half_width_pct'] = td['simultaneous_half_width'] / float(ttc[0].mean()) * 100
            td['precision_target_met'] = td['relative_half_width_pct'] <= 1.
            comparisons.append(dict(machine_id=machine, Q_delta=difference, TTC_delta=td,
                TTC_mean_change_pct=100 * float((ttc[j].mean() - ttc[0].mean()) / ttc[0].mean()),
                full_reward_delta=interval(reward[j] - reward[0], point, simultaneous),
                GAE_delta=interval(gae[j] - gae[0], point, simultaneous),
                paired_TTC_reward_wins=int(((ttc[j] < ttc[0] - 1e-7) & (reward[j] > reward[0] + 1e-7)).sum())))
        z = (gae / descriptor['scale'] - descriptor['normalization_mean_scaled']) / descriptor['normalization_std_scaled']
        fold0 = variance_fold(z, pi, scores, np.arange(16), np.arange(16, 32))
        fold1 = variance_fold(z, pi, scores, np.arange(16, 32), np.arange(16))
        convergence = {str(n): dict(conditional_actual_A=moments(centered[0, :n]), normalized_A=moments(centered[0, :n] / descriptor['raw_advantage_scale']),
            local_Q_change=moments(local[:n]), Q_differences={str(m): moments(q[j, :n] - q[0, :n]) for j, m in enumerate(spec['machine_ids'][1:], 1)}) for n in (8, 16, 32)}
        blocks = [dict(block=k, conditional_actual_A=moments(centered[0, k * 8:(k + 1) * 8]),
            local_Q_change=moments(local[k * 8:(k + 1) * 8])) for k in range(4)]
        old_root = next(s for s in c.read(c.old.STAGE / 'summary.json')['states'] if (s['seed'], s['state_index']) == (spec['seed'], spec['state_index']))
        states.append(dict(seed=spec['seed'], state_index=spec['state_index'], stratum=spec['stratum'], case=spec['case'],
            actual_training_advantage=descriptor['actual_standardized_advantage'], conditional_actual_A=actual,
            conditional_actual_A_normalized=normalized, local_Q_change=interval(local, point, simultaneous),
            comparisons=comparisons, native_z_by_machine={str(m): dict(mean=float(z[j].mean()), sd=float(z[j].std(ddof=1))) for j, m in enumerate(spec['machine_ids'])},
            variance_folds=[fold0, fold1], convergence=convergence, blocks=blocks,
            exposed_v43_reference=old_root['conditional_actual_advantage']))
        for filename in ('scores.npz', 'descriptor.json'):
            path = descriptor_folder / filename; manifest[path.relative_to(c.STAGE).as_posix()] = c.sha(path)
    assert rollouts == 1344 and len(states) == 18
    variance = {}
    for baseline in ('conditional_mean', 'score_weighted'):
        pooled = sum_variance(states, baseline)
        folds = [sum_variance(states, baseline, f) for f in range(2)]
        seeds = {str(seed): sum_variance([s for s in states if s['seed'] == seed], baseline) for seed in c.old.SEEDS}
        gate = dict(both_folds_reduce20pct=all(f['ratio'] <= .8 for f in folds),
            two_seeds_improve=sum(s['ratio'] < 1 for s in seeds.values()) >= 2, worst_seed_regression_le5pct=max(s['ratio'] for s in seeds.values()) <= 1.05)
        variance[baseline] = dict(pooled=pooled, folds=folds, by_seed=seeds, gate=gate, headroom_gate_passed=all(gate.values()))
    precision = dict(actual_conditional_A_precision_target_met=sum(s['conditional_actual_A_normalized']['precision_target_met'] for s in states),
        actual_conditional_A_near_zero_band=sum(s['conditional_actual_A_normalized']['near_zero_within_point1'] for s in states),
        actual_conditional_A_sign_resolved=sum(s['conditional_actual_A_normalized']['sign_resolved'] for s in states),
        TTC_alternative_precision_target_met=sum(p['TTC_delta']['precision_target_met'] for s in states for p in s['comparisons']),
        Q_alternative_sign_resolved=sum(p['Q_delta']['simultaneous95'][0] > 0 or p['Q_delta']['simultaneous95'][1] < 0 for s in states for p in s['comparisons']),
        actual_A_SE32_over_SE8_median=st.median(s['convergence']['32']['conditional_actual_A']['se'] / s['convergence']['8']['conditional_actual_A']['se']
            for s in states if s['convergence']['8']['conditional_actual_A']['se'] > 0))
    result = dict(status='complete', fresh_streams_per_action=32, new_continuations=1344, bridge_replays=3, states=states,
        precision=precision, variance=variance, pointwise_t31=point, Bonferroni60_t31=simultaneous,
        new_training_episodes=0, optimizer_steps=0, formal_models_replaced=False, short_training_started=False,
        inference='fixed-root diagnostic only; approximate intervals; crossfit variance baselines are simulation-fitted and not deployable',
        next_direction='validate_learned_conditional_baseline_offline' if any(v['headroom_gate_passed'] for v in variance.values()) else 'no_variance_headroom_gate_passed_no_training_change')
    c.atomic(c.STAGE / 'summary.json', result)
    c.atomic(c.STAGE / 'result_manifest.json', dict(files=manifest, plan_sha256=c.sha(c.STAGE / 'plan.json')))
    c.atomic(c.STAGE / 'completion_review.json', dict(status='verified_complete', new_continuations=1344, bridge_replays=3, frozen_roots=18,
        exact_native_physical_bridges=True, all_paired_policy_seed_encodings_verified=True, fresh_seeds_unique=True,
        all_common_horizon_fault_events_match=True, independent_reward_and_discounted_return_verified=True,
        independent_GAE_max_error=max_gae_error, conditional_centering_verified=True,
        frozen_advantage_normalization_verified=True, score_identity_verified=True, crossfit_train_test_disjoint=True,
        variance_mean_gradient_invariance_verified=True, Student_t_inverse_independently_integrated=True,
        new_training_episodes=0, optimizer_steps=0, original_models_and_results_frozen=True,
        result_manifest_sha256=c.sha(c.STAGE / 'result_manifest.json')))
    text = ['# 条件价值精度与优势方差核对（v44）', '',
        '复用v43全部18个根状态。每个可选机器32条全新配对随机流，共1344条新续跑；另有3条旧轨迹桥接。0训练、0优化器步，原模型和v43结果未修改。', '',
        '## 条件价值估计精度', '',
        f'32条新流的主区间使用Student-t近似，60个Q相关目标作Bonferroni名义95%校正（临界值{simultaneous:.4f}）；有限样本/非正态条件下不是严格覆盖保证。中间8/16流只用于描述收敛，不据此提前停止。', '',
        f'18个实际动作条件优势中，{precision["actual_conditional_A_precision_target_met"]}个达到归一化区间半宽<=0.1的精度目标；{precision["actual_conditional_A_near_zero_band"]}个区间完全位于±0.1内，{precision["actual_conditional_A_sign_resolved"]}个区间与0分离。',
        f'24个替代的TTC配对差中，{precision["TTC_alternative_precision_target_met"]}个达到半宽<=基准TTC均值1%；Q差区间与0分离{precision["Q_alternative_sign_resolved"]}/24。', '',
        '| seed/状态 | 原训练优势 | 新条件优势/原尺度 均值 | 校正区间 | 精度达标 |', '|---|---:|---:|---|---|']
    for s in states:
        r = s['conditional_actual_A_normalized']; lo, hi = r['simultaneous95']
        text.append(f'|{s["seed"]}/{s["state_index"]}|{s["actual_training_advantage"]:+.4f}|{r["mean"]:+.4f}|[{lo:+.4f}, {hi:+.4f}]|{r["precision_target_met"]}|')
    text += ['', '## 交叉评估的梯度方差', '',
        '基线偏移使用另一半16条流拟合，评价当前16条流；两个方向都报告。方差是冻结行为策略处完整机器actor的score估计器trace方差，未包含多epoch PPO裁剪、熵或Adam，不是实际重训或TTC成绩。', '',
        '| 诊断基线 | 总体方差比 | 方向1 | 方向2 | seed410 | seed411 | seed412 | 方差潜力门槛 |', '|---|---:|---:|---:|---:|---:|---:|---|']
    for name, r in variance.items():
        ratios = [r['pooled']['ratio'], *[f['ratio'] for f in r['folds']], *[r['by_seed'][str(seed)]['ratio'] for seed in c.old.SEEDS]]
        text.append('|' + name + '|' + '|'.join(f'{v:.4f}' for v in ratios) + f'|{r["headroom_gate_passed"]}|')
    text += ['', '方差门槛预先固定为两个方向各至少下降20%、至少两个seed组改善、最差seed组退化不超过5%。均值梯度不变只在行为策略的score项成立；PPO实际训练效果必须另行检验。诊断基线依赖仿真多动作回报，不能直接部署或当作已学会的critic。', '',
        '## 全部替代机器', '', '| seed/状态 | 替代机器 | TTC均值变化 | TTC差校正区间 | 折扣Q差±SE | GAE差±SE |', '|---|---|---:|---|---:|---:|']
    for s in states:
        for r in s['comparisons']:
            lo, hi = r['TTC_delta']['simultaneous95']; qd, gd = r['Q_delta'], r['GAE_delta']
            text.append(f'|{s["seed"]}/{s["state_index"]}|{r["machine_id"]}|{r["TTC_mean_change_pct"]:+.3f}%|[{lo:+.1f}, {hi:+.1f}]|{qd["mean"]:+.2f} ± {qd["se"]:.2f}|{gd["mean"]:+.2f} ± {gd["se"]:.2f}|')
    text += ['', '## 决定与边界', '', '下一方向：' + result['next_direction'], '',
        '任何通过只支持验证可学习条件基线，不能证明TTC改善或自动启动300回合短训。现有18个训练根状态不覆盖六种固定工况；来源seed与故障等级混杂，不是独立训练样本或新的Lei对比。原公开状态/奖励/gamma/lambda/MS/sigma及正式模型保持。', '',
        '理论参考：[Greensmith等，JMLR2004](https://www.jmlr.org/papers/v5/greensmith04a.html)。本文的固定状态向量score与两折交叉评估是本地诊断定义，不声称复现该文GPOMDP实验。完整32流、分块收敛、native优势分布、各根方差分解和原始轨迹见实验目录。']
    c.REPORT.write_text('\n'.join(text) + '\n', encoding='utf8')
    (c.STAGE / 'research/findings.md').write_text('\n'.join(text) + '\n', encoding='utf8')
    (c.STAGE / 'research/research-state.yaml').write_text('phase: verified_complete\ntraining_started: false\nnext_direction: ' + result['next_direction'] + '\n', encoding='utf8')
    with (c.STAGE / 'research/research-log.md').open('a', encoding='utf8') as stream:
        stream.write('\nAll1344 fresh continuations completed; raw returns/GAE/seeds,score invariance and crossfit separation reviewed. No training or deployment.\n')
    c.verify()
    print({'precision': precision, 'variance_ratios': {k: v['pooled']['ratio'] for k, v in variance.items()}, 'next_direction': result['next_direction']}, flush=True)


if __name__ == '__main__': run()
