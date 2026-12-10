"""Read-only second pass and leave-recorded-stream-out sensitivity analysis."""
import json
import math
import statistics as st

import stage_credit_v43 as c
import stage_credit_worker_v43 as worker


def stats(values):
    values = [float(x) for x in values]
    return dict(mean=st.mean(values), se=st.stdev(values) / math.sqrt(len(values)), n=len(values))


def run():
    c.verify()
    original = c.read(c.STAGE / 'completion_review.json')
    assert original['status'] == 'verified_complete'
    summary = c.read(c.STAGE / 'summary.json')
    locked = c.read(c.STAGE / 'state_lock.json')['states']
    manifest = c.read(c.STAGE / 'result_manifest.json')
    for path, digest in manifest['files'].items():
        assert c.sha(c.STAGE / path) == digest, path
    checks = []
    reward_checks = []
    for spec in locked:
        s = worker.load(spec['path'])
        reported = next(x for x in summary['states'] if (x['seed'], x['state_index']) == (spec['seed'], spec['state_index']))
        ids = spec['machine_ids']
        probabilities = [float(s['original_probabilities'][s['mids'].index(mid)]) for mid in ids]
        new = [float(s['probabilities_after_update'][s['mids'].index(mid)]) for mid in ids]
        total, new_total = sum(probabilities), sum(new)
        pi = [v / total for v in probabilities]
        pn = [v / new_total for v in new]
        outcomes = [[worker.read_compressed(worker.branch_path(spec, mid, rep)) for rep in range(8)] for mid in ids]
        for j, mid in enumerate(ids):
            g = [o['outcome']['suffix_discounted_return'] for o in outcomes[j]]
            centered = [g[r] - sum(pi[k] * outcomes[k][r]['outcome']['suffix_discounted_return'] for k in range(len(ids))) for r in range(8)]
            expected = stats(centered)
            target = reported['conditional_machine_advantages'][str(mid)]
            assert abs(expected['mean'] - target['mean']) < 1e-7 and abs(expected['se'] - target['se']) < 1e-7
        for comparison in reported['comparisons']:
            j = ids.index(comparison['machine_id'])
            raw = [outcomes[j][r]['outcome']['ttc'] - outcomes[0][r]['outcome']['ttc'] for r in range(8)]
            target = comparison['TTC_delta']; expected = stats(raw)
            assert abs(target['mean'] - expected['mean']) < 1e-7 and abs(target['se'] - expected['se']) < 1e-7
            rewards = [outcomes[j][r]['outcome']['full_reward'] - outcomes[0][r]['outcome']['full_reward'] for r in range(8)]
            reward_stat = stats(rewards); target = comparison['full_reward_delta']
            assert abs(target['mean'] - reward_stat['mean']) < 1e-7 and abs(target['se'] - reward_stat['se']) < 1e-7
            reward_checks.append(dict(seed=spec['seed'], state_index=spec['state_index'], machine_id=comparison['machine_id'],
                TTC_change_pct=comparison['TTC_change_pct'], full_reward_delta=reward_stat))
            wins = sum(outcomes[j][r]['outcome']['ttc'] < outcomes[0][r]['outcome']['ttc'] - 1e-7 and
                outcomes[j][r]['outcome']['full_reward'] > outcomes[0][r]['outcome']['full_reward'] + 1e-7 for r in range(8))
            assert comparison['paired_TTC_reward_wins'] == wins
        # Replicate0 is the recorded future that generated the actual advantage.
        # Removing it is a labeled secondary sensitivity, not a changed primary.
        actual_cf, local_move = [], []
        for r in range(1, 8):
            g = [outcomes[j][r]['outcome']['suffix_discounted_return'] for j in range(len(ids))]
            actual_cf.append(g[0] - sum(p * q for p, q in zip(pi, g)))
            local_move.append(sum((pnew - pold) * q for pnew, pold, q in zip(pn, pi, g)))
        cf = stats(actual_cf); move = stats(local_move)
        checks.append(dict(seed=spec['seed'], state_index=spec['state_index'], stratum=spec['stratum'],
            raw_recorded_GAE=s['raw_recorded_GAE'], standardized_recorded_GAE=s['standardized_recorded_GAE'],
            conditional_actual_A_excluding_recorded_stream=cf, local_Q_move_excluding_recorded_stream=move,
            standardized_same_sign_excluding_recorded_stream=s['standardized_recorded_GAE'] * cf['mean'] > 0,
            raw_same_sign_excluding_recorded_stream=s['raw_recorded_GAE'] * cf['mean'] > 0,
            conditional_A_exceeds_2SE=abs(cf['mean']) > 2 * cf['se']))
    sensitivity = dict(status='complete', label='secondary sensitivity; original8-stream results unchanged',
        excluded_stream=0, streams_per_action=7, states=checks,
        standardized_same_sign_count=sum(x['standardized_same_sign_excluding_recorded_stream'] for x in checks),
        raw_same_sign_count=sum(x['raw_same_sign_excluding_recorded_stream'] for x in checks),
        conditional_A_exceeds_2SE_count=sum(x['conditional_A_exceeds_2SE'] for x in checks),
        local_Q_move_positive_count=sum(x['local_Q_move_excluding_recorded_stream']['mean'] > 0 for x in checks),
        local_Q_move_negative_count=sum(x['local_Q_move_excluding_recorded_stream']['mean'] < 0 for x in checks))
    c.atomic(c.STAGE / 'recorded_stream_exclusion_sensitivity.json', sensitivity)
    review = dict(status='verified_complete', full_original_manifest_rehashed=True, independent_scalar_conditional_centering_mean_SE_verified=True,
        all_TTC_reward_pair_delta_SE_and_joint_wins_recomputed=True, recorded_stream0_exclusion_labeled_secondary=True,
        states=18, new_training_episodes=0, formal_optimizer_steps=0, simulation_rerun=False,
        original_summary_sha256=c.sha(c.STAGE / 'summary.json'), sensitivity_sha256=c.sha(c.STAGE / 'recorded_stream_exclusion_sensitivity.json'))
    c.atomic(c.STAGE / 'second_pass_review.json', review)
    folder = c.STAGE / 'review_source'; folder.mkdir(exist_ok=True)
    (folder / 'review_stage_credit_v43.py').write_bytes((c.ROOT / 'review_stage_credit_v43.py').read_bytes())
    c.atomic(c.STAGE / 'review_source_manifest.json', dict(files={'review_stage_credit_v43.py': c.sha(folder / 'review_stage_credit_v43.py')}))
    text = '\n## 第二次只读复核与剔除原随机流的敏感性\n\n全部原始结果hash、条件中心化均值/SE、TTC配对差/SE与两指标同胜流数再次独立核算通过。主结果仍使用预登记8条流。由于rep0也是产生记录优势的原后续轨迹，下面另外排除rep0，用7条新策略随机流估计条件优势，避免把二者当完全独立样本。此项为次要敏感性分析，不重定义主指标或筛选规则。\n\n'
    text += f'剔除原流后，实际标准化优势与条件优势均值同号{sensitivity["standardized_same_sign_count"]}/18；条件优势均值绝对值超过2SE为{sensitivity["conditional_A_exceeds_2SE_count"]}/18；原更新局部Q变化均值为正/负分别{sensitivity["local_Q_move_positive_count"]}/{sensitivity["local_Q_move_negative_count"]}。2SE只描述估计分辨率，不是多重比较校正后的显著性结论。\n\n'
    text += '| seed/状态 | 条件实际优势（7流）均值±SE | 实际标准化GAE | 局部Q变化（7流）均值±SE |\n|---|---:|---:|---:|\n'
    for row in checks:
        cf, move = row['conditional_actual_A_excluding_recorded_stream'], row['local_Q_move_excluding_recorded_stream']
        text += f'|{row["seed"]}/{row["state_index"]}|{cf["mean"]:+.2f} ± {cf["se"]:.2f}|{row["standardized_recorded_GAE"]:+.4f}|{move["mean"]:+.3f} ± {move["se"]:.3f}|\n'
    text += '\n## 全部替代的完整论文奖励差\n\n| seed/状态 | 替代机器 | TTC均值变化 | 完整奖励差均值±SE |\n|---|---|---:|---:|\n'
    for row in reward_checks:
        r = row['full_reward_delta']
        text += f'|{row["seed"]}/{row["state_index"]}|{row["machine_id"]}|{row["TTC_change_pct"]:+.3f}%|{r["mean"]:+.2f} ± {r["se"]:.2f}|\n'
    report = c.REPORT.read_text(encoding='utf8') + text
    c.REPORT.write_text(report, encoding='utf8')
    (c.STAGE / 'research/findings.md').write_text(report, encoding='utf8')
    with (c.STAGE / 'research/research-log.md').open('a', encoding='utf8') as stream:
        stream.write('\nRead-only second pass verified all hashes,scalar Q centering and paired metrics; added labeled leave-recorded-stream-out sensitivity.\n')
    print(json.dumps(dict(review=review, sensitivity_counts={k:v for k,v in sensitivity.items() if k.endswith('_count')}), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    run()
