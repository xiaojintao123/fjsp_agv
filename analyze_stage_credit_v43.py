"""Complete-case analysis and raw conditional-return review. No optimizer calls."""
import json
import math
import statistics as st
from collections import Counter
from pathlib import Path

import stage_credit_v43 as c
import stage_credit_worker_v43 as worker


def mean_se(x):
    x = [float(v) for v in x]
    return dict(mean=st.mean(x), se=st.stdev(x) / math.sqrt(len(x)) if len(x) > 1 else 0., n=len(x))


def independent_gae(rewards, values, dones):
    output = [0.] * len(rewards)
    tail = 0.
    for i in range(len(rewards) - 1, -1, -1):
        keep = 0. if dones[i] else 1.
        nv = values[i + 1] if i + 1 < len(values) else 0.
        tail = rewards[i] + .99 * keep * nv - values[i] + .99 * .95 * keep * tail
        output[i] = tail
    return output


def aggregate(states):
    comparisons = [p for s in states for p in s['comparisons']]
    return dict(states=len(states), alternative_pairs=len(comparisons),
        TTC_and_reward_consistent_alternatives=sum(p['descriptive_consistent_improvement'] for p in comparisons),
        states_with_consistent_alternative=sum(any(p['descriptive_consistent_improvement'] for p in s['comparisons']) for s in states),
        consistent_alternatives_probability_decreased=sum(p['descriptive_consistent_improvement'] and p['probability_delta'] < -1e-10 for p in comparisons),
        mean_discounted_return_better_but_mean_GAE_lower=sum(p['discounted_return_delta']['mean'] > 1e-7 and p['GAE_delta']['mean'] < -1e-7 for p in comparisons),
        full_reward_better_but_discounted_return_lower=sum(p['full_reward_delta']['mean'] > 1e-7 and p['discounted_return_delta']['mean'] < -1e-7 for p in comparisons),
        mean_Q_and_mean_GAE_pairwise_same_direction=sum(p['discounted_return_delta']['mean'] * p['GAE_delta']['mean'] > 0 for p in comparisons),
        post_update_local_expected_Q_change_positive=sum(s['post_update_local_Q_change']['mean'] > 0 for s in states),
        post_update_local_expected_Q_change_negative=sum(s['post_update_local_Q_change']['mean'] < 0 for s in states),
        actual_raw_GAE_and_conditional_A_same_sign=sum(s['raw_recorded_GAE'] * s['conditional_actual_advantage']['mean'] > 0 for s in states),
        actual_standardized_GAE_and_conditional_A_same_sign=sum(s['standardized_recorded_GAE'] * s['conditional_actual_advantage']['mean'] > 0 for s in states),
        conditional_actual_A_exceeds_2SE=sum(abs(s['conditional_actual_advantage']['mean']) > 2 * s['conditional_actual_advantage']['se'] for s in states),
        first_AGV_changed_alternative_streams=sum(p['current_AGV_changed_streams'] for p in comparisons))


def run():
    plan = c.verify()
    locked = c.read(c.STAGE / 'state_lock.json')
    assert c.read(c.STAGE / 'original_gate.json')['status'] == 'passed'
    np, torch = worker.policy.np, worker.policy.torch
    states = []
    manifest = {}
    max_gae_error = 0.
    captures = []
    records = 0
    for seed in c.SEEDS:
        root = c.STAGE / 'capture' / f'seed_{seed}'
        capture = c.read(root / 'complete.json'); captures.append(capture)
        assert capture['original_history_and_first_MUC_metrics_exact'] and capture['actual_standardized_advantages_observed']
        assert c.sha(root / 'MUC_input.pth') == capture['MUC_input_sha256']
        assert c.sha(root / 'historical_post_MUC.pth') == capture['post_MUC_sha256']
        source = torch.load(root / 'MUC_input.pth', map_location='cpu', weights_only=False)
        actual = torch.load(root / 'actual_machine_credit.pth', map_location='cpu', weights_only=False)
        b = source['buffers']['machine']
        raw = np.asarray(independent_gae(b['rewards'], b['values'], b['dones']))
        error = float(np.max(np.abs(raw - source['raw_advantages']['machine'])))
        assert error <= 1e-7
        max_gae_error = max(max_gae_error, error)
        w, agents, _, _, prepare = worker.policy.setup('baseline', seed)
        before = torch.load(root / 'frozen_policy.pth', map_location='cpu', weights_only=False)
        post = torch.load(root / 'historical_post_MUC.pth', map_location='cpu', weights_only=False)
        expected = w.tm.standardize_advantages(torch.as_tensor(raw / actual['scale'], dtype=torch.float32),
            torch.as_tensor(b['policy_masks']), active_only=w.config.MACHINE_ACTIVE_ADV_NORM)
        torch.testing.assert_close(expected, actual['standardized'], rtol=0, atol=2e-6)
        for path in root.rglob('*'):
            if path.is_file(): manifest[path.relative_to(c.STAGE).as_posix()] = c.sha(path)
        for spec in [s for s in locked['states'] if s['seed'] == seed]:
            assert c.sha(spec['path']) == spec['sha256']
            s = worker.load(spec['path'])
            i = s['buffer_index']
            assert abs(s['raw_recorded_GAE'] - raw[i]) < 1e-7
            assert s['standardized_recorded_GAE'] == float(actual['standardized'][i])
            assert s['snapshot_before_current_AGV']
            probabilities = []
            for model in (before, post):
                worker.driver.restore(w, agents, model); prepare()
                probabilities.append(worker.native_prob(w, agents['machine'], s['machine_state'], s['machine_features'], s['machine_mask']))
            np.testing.assert_allclose(probabilities[0], s['original_probabilities'], rtol=0, atol=1e-7)
            np.testing.assert_allclose(probabilities[1], s['probabilities_after_update'], rtol=0, atol=1e-7)
            ids = spec['machine_ids']; mids = s['mids']
            pi = np.asarray([probabilities[0][mids.index(mid)] for mid in ids], dtype=np.float64)
            new_pi = np.asarray([probabilities[1][mids.index(mid)] for mid in ids], dtype=np.float64)
            assert abs(float(pi.sum()) - 1.) < 2e-6 and abs(float(new_pi.sum()) - 1.) < 2e-6
            # Re-normalize only the numerical quadrature weights, not the actor.
            pi /= pi.sum(); new_pi /= new_pi.sum()
            all_rows = []
            for machine in ids:
                rows = []
                for replicate in range(c.REPLICATES):
                    path = worker.branch_path(spec, machine, replicate)
                    row = worker.read_compressed(path); records += 1
                    assert row['plan_sha256'] == c.sha(c.STAGE / 'plan.json') and row['state_sha256'] == spec['sha256']
                    assert (row['seed'], row['state_index'], row['machine_id'], row['replicate']) == (seed, spec['state_index'], machine, replicate)
                    assert row['current_AGV_recomputed_after_machine'] and row['fault_stream_gate']['same_exogenous_events']
                    o = row['outcome']
                    assert o['done'] and o['ttc'] == o['independent_ttc']
                    assert abs(sum(s['prefix_rewards'] + row['rewards']) - o['full_reward']) < 1e-7
                    assert abs(o['full_reward'] - (s['initial_ewt'] - o['ttc'] - o['idle_penalty'])) < 1e-4
                    g = sum((.99 ** k) * r for k, r in enumerate(row['rewards']))
                    assert abs(g - o['suffix_discounted_return']) < 1e-7
                    dones = [False] * len(row['rewards']); dones[-1] = True
                    gae = independent_gae(row['rewards'], row['machine_values'], dones)[0]
                    max_gae_error = max(max_gae_error, abs(gae - o['suffix_machine_gae']))
                    assert abs(gae - o['suffix_machine_gae']) <= 1e-7
                    anchor = c.read(spec['anchor_path'])
                    worker.physical.fault_gate(anchor, row)
                    first = row['actions'][0]
                    assert first['machine_id'] == machine
                    assert all(first[k] == s['current_task'][k] for k in ('task_index', 'job_id', 'op_idx', 'task_type', 'time'))
                    if machine == spec['original_machine'] and replicate == 0:
                        assert row['exact_recorded_suffix_and_terminal_RMS_RNG']
                        offset = s['decision_index']
                        assert row['actions'] == anchor['actions'][offset:]
                        assert row['rewards'] == anchor['rewards'][offset:] and row['machine_values'] == anchor['machine_values'][offset:]
                    manifest[path.relative_to(c.STAGE).as_posix()] = c.sha(path)
                    rows.append(row)
                all_rows.append(rows)
            discounted = np.asarray([[r['outcome']['suffix_discounted_return'] for r in rows] for rows in all_rows])
            centered = discounted - (pi[:, None] * discounted).sum(0)[None]
            assert float(np.max(np.abs((pi[:, None] * centered).sum(0)))) < 1e-7
            comparisons = []
            for j, machine in enumerate(ids[1:], 1):
                deltas = dict(TTC_delta=[], full_reward_delta=[], discounted_return_delta=[], GAE_delta=[])
                wins = changed_AGV = 0
                for row, base in zip(all_rows[j], all_rows[0]):
                    a, b0 = row['outcome'], base['outcome']
                    deltas['TTC_delta'].append(a['ttc'] - b0['ttc'])
                    deltas['full_reward_delta'].append(a['full_reward'] - b0['full_reward'])
                    deltas['discounted_return_delta'].append(a['suffix_discounted_return'] - b0['suffix_discounted_return'])
                    deltas['GAE_delta'].append(a['suffix_machine_gae'] - b0['suffix_machine_gae'])
                    wins += int(a['ttc'] < b0['ttc'] - 1e-7 and a['full_reward'] > b0['full_reward'] + 1e-7)
                    changed_AGV += int(row['actions'][0]['agv_id'] != base['actions'][0]['agv_id'])
                base_TTC = st.mean(r['outcome']['ttc'] for r in all_rows[0])
                alt_TTC = st.mean(r['outcome']['ttc'] for r in all_rows[j])
                percent = 100 * (alt_TTC / base_TTC - 1)
                comparison = dict(machine_id=machine, TTC_change_pct=percent, paired_TTC_reward_wins=wins,
                    probability_before=float(pi[j]), probability_after=float(new_pi[j]), probability_delta=float(new_pi[j] - pi[j]),
                    current_AGV_changed_streams=changed_AGV, **{k: mean_se(v) for k, v in deltas.items()},
                    descriptive_consistent_improvement=percent <= -1. and st.mean(deltas['full_reward_delta']) > 0 and wins >= 6)
                comparisons.append(comparison)
            states.append(dict(seed=seed, state_index=spec['state_index'], stratum=spec['stratum'], episode=s['episode'], case=s['case'],
                original_machine=spec['original_machine'], original_probability=float(pi[0]), probability_after=float(new_pi[0]),
                raw_recorded_GAE=s['raw_recorded_GAE'], standardized_recorded_GAE=s['standardized_recorded_GAE'],
                conditional_actual_advantage=mean_se(centered[0]), conditional_machine_values={str(mid): mean_se(discounted[j]) for j, mid in enumerate(ids)},
                conditional_machine_advantages={str(mid): mean_se(centered[j]) for j, mid in enumerate(ids)},
                post_update_local_Q_change=mean_se(((new_pi - pi)[:, None] * discounted).sum(0)), comparisons=comparisons))
    assert records == locked['continuations'] == 336 and len(states) == 18
    copies = {role: {part: sum(r['copied_optimizer_steps'][role][part] for r in captures) for part in ('actor', 'critic')} for role in ('task', 'machine', 'agv')}
    summary = dict(status='complete', states=states, all=aggregate(states),
        by_seed={str(seed): aggregate([s for s in states if s['seed'] == seed]) for seed in c.SEEDS},
        by_stratum={stratum: aggregate([s for s in states if s['stratum'] == stratum]) for stratum in c.STRATA},
        continuations=336, exact_recorded_suffixes=18, historical_rollouts_replayed=7, copied_historical_MUC_updates=3,
        copied_optimizer_steps=copies, new_training_episodes=0, formal_optimizer_steps=0, short_training_started=False,
        formal_models_replaced=False, independent_test=False, no_new_implementation_bug_confirmed=True)
    c.atomic(c.STAGE / 'summary.json', summary)
    c.atomic(c.STAGE / 'result_manifest.json', dict(files=manifest, plan_sha256=c.sha(c.STAGE / 'plan.json')))
    c.atomic(c.STAGE / 'completion_review.json', dict(status='verified_complete', states=18, continuations=336, historical_prefixes_exact=3,
        original_suffixes_exact=18, sampled_actions_raw_and_actual_standardized_credit_verified=True,
        all_branch_task_prefix_and_natural_AGV_gate=True, all_shared_horizon_fault_streams_match=True,
        independent_GAE_max_error=max_gae_error, independent_full_reward_discounted_return_and_centering_verified=True,
        conditional_probabilities_pre_post_native_update_verified=True, source_models_and_results_unchanged=True,
        copied_historical_optimizer_steps_explicit=copies, new_training_episodes=0, formal_optimizer_steps=0,
        simulation_rerun_in_review=False, branch_terminal_RMS_RNG='checked during control continuations; raw suffix actions/rewards/values rechecked here',
        result_manifest_sha256=c.sha(c.STAGE / 'result_manifest.json')))
    a = summary['all']
    text = ['# 顺序条件机器信用诊断（v43）', '',
        'v41原候选baseline三个seed，真实训练前缀共7回合；18个预先锁定状态、所有可选机器各8条策略随机流，共336条续跑。当前任务固定，当前AGV在机器干预之后重新构造观测并采样；后续策略自然响应。全部18条原机器/原随机流准确复现历史后缀。', '',
        '仅在隔离副本重放原有3轮MUC以核对实际训练优势与原更新方向；副本actor/critic步数见下表。续跑冻结网络、噪声和PopArt，RMS沿原训练流程更新。0新增训练回合、0正式模型优化器更新、未启动短训。', '',
        '| 指标 | 数量 |', '|---|---:|',
        f'|达到描述性TTC/完整奖励改善模式的替代|{a["TTC_and_reward_consistent_alternatives"]}/{a["alternative_pairs"]}|',
        f'|存在上述替代的状态|{a["states_with_consistent_alternative"]}/18|',
        f'|上述替代在原更新后概率下降|{a["consistent_alternatives_probability_decreased"]}|',
        f'|均值折扣回报改善但根GAE降低的替代|{a["mean_discounted_return_better_but_mean_GAE_lower"]}|',
        f'|完整奖励改善但折扣回报降低的替代|{a["full_reward_better_but_discounted_return_lower"]}|',
        f'|Q与GAE替代差同方向|{a["mean_Q_and_mean_GAE_pairwise_same_direction"]}/{a["alternative_pairs"]}|',
        f'|原更新后局部估计Q上升/下降的状态|{a["post_update_local_expected_Q_change_positive"]}/{a["post_update_local_expected_Q_change_negative"]}|',
        f'|实际标准化优势与条件优势均值同号|{a["actual_standardized_GAE_and_conditional_A_same_sign"]}/18|', '',
        '描述性改善模式固定为TTC均值至少下降1%、完整奖励均值提高、至少6/8条流两者同时改善。有限流估计不是真实Q，以上不是显著性或训练准入判定。', '',
        '## 全部状态', '', '| seed/状态 | 候选层 | 实际标准化GAE | 条件实际动作优势均值±SE | 原更新局部Q变化均值±SE | 改善模式替代数 |', '|---|---|---:|---:|---:|---:|']
    for s in states:
        q, change = s['conditional_actual_advantage'], s['post_update_local_Q_change']
        text.append(f'|{s["seed"]}/{s["state_index"]}|{s["stratum"]}|{s["standardized_recorded_GAE"]:+.4f}|{q["mean"]:+.2f} ± {q["se"]:.2f}|{change["mean"]:+.3f} ± {change["se"]:.3f}|{sum(p["descriptive_consistent_improvement"] for p in s["comparisons"])}|')
    text += ['', '## 全部替代机器', '', '| seed/状态 | 替代机器 | TTC均值变化 | 两指标同胜流数 | 折扣回报差±SE | 根GAE差±SE | 概率前→后 | 当前AGV变化流数 |', '|---|---|---:|---:|---:|---:|---:|---:|']
    for s in states:
        for p in s['comparisons']:
            g, gae = p['discounted_return_delta'], p['GAE_delta']
            text.append(f'|{s["seed"]}/{s["state_index"]}|{p["machine_id"]}|{p["TTC_change_pct"]:+.3f}%|{p["paired_TTC_reward_wins"]}/8|{g["mean"]:+.2f} ± {g["se"]:.2f}|{gae["mean"]:+.2f} ± {gae["se"]:.2f}|{p["probability_before"]:.3%}→{p["probability_after"]:.3%}|{p["current_AGV_changed_streams"]}/8|')
    text += ['', '## 历史副本计算', '', '| 角色 | actor步 | critic步 |', '|---|---:|---:|']
    for role, values in copies.items(): text.append(f'|{role}|{values["actor"]}|{values["critic"]}|')
    text += ['', '## 解释范围与后续', '',
        '机器条件Q对当前AGV与未来策略取期望，基线按机器原策略概率对所有可行机器求和。真实MUC优势与该条件优势采用不同的baseline且包含单条轨迹噪声，同号或反号都不能单独判定代码对错。替代机器的平均GAE差用于对照折扣长期收益，而不是把验证状态标签移植到训练缓存。', '',
        '原更新的局部sum(Q×delta_pi)只是在相同缓存状态上的有限流探针，不是部署后的TTC效果。概率下降也不能单凭一个状态判定更新错误，需结合共同参数更新、其他状态与估计不确定性。', '',
        '三个来源的训练工况并未覆盖六种固定网格：410/411为Ag=.025、412为Ag=.05，分别Jnew162/167/186，DDTH2/2/1.5，U.9/.95/.95。故障等级与seed混杂；18个分层根状态和8条流不能当独立训练重复。', '',
        '本轮没有确认新的实现冲突或验证可训练修复，不自动改变gamma/lambda/MS/sigma、奖励或Lei，不启动300回合短训。下一步需结合所有状态、条件价值差和原更新方向确定单因素候选；原模型及全部负结果保留。']
    c.REPORT.write_text('\n'.join(text) + '\n', encoding='utf8')
    (c.STAGE / 'research/findings.md').write_text('\n'.join(text) + '\n', encoding='utf8')
    (c.STAGE / 'research/research-state.yaml').write_text('phase: verified_complete\nnew_training_started: false\nshort_training_started: false\n', encoding='utf8')
    with (c.STAGE / 'research/research-log.md').open('a', encoding='utf8') as stream:
        stream.write('\nAll18 original suffix gates and336 conditional continuations completed. Raw discounted return/GAE/reward/conditional centering/probability checks passed. No new training.\n')
    c.verify()
    print(json.dumps(dict(status='verified_complete', all=a, copied_optimizer_steps=copies), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    run()
