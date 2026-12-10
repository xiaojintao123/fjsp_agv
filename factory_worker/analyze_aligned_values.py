"""Analyze the registered shadow-value pilot without updating any actor."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import shutil
import statistics

from .aligned_value_calibration import gzread, lock_models, read, verify
from .atomic_io import atomic_json
from .paired_common import digest


ESTIMATORS = ('frozen_after', 'global_selected', 'resource_selected',
              'global_last', 'resource_last')


def residual_metrics(errors):
    errors = list(errors)
    if not errors:
        return {'n': 0, 'MSE': None, 'RMSE': None, 'bias': None,
                'residual_variance_population': None}
    bias = statistics.mean(errors)
    mse = statistics.mean(x*x for x in errors)
    variance = statistics.pvariance(errors)
    if not math.isclose(mse, variance+bias*bias, abs_tol=1e-10, rel_tol=1e-10):
        raise ValueError('Residual moment identity failed')
    return {'n': len(errors), 'MSE': mse, 'RMSE': math.sqrt(mse), 'bias': bias,
            'residual_variance_population': variance}


def improvement(base, candidate):
    return 1-candidate/base if base > 0 else (0. if candidate == 0 else None)


def sign(x):
    return 1 if x > 1e-8 else (-1 if x < -1e-8 else 0)


def write_csv(path, rows):
    if not rows:
        raise ValueError('Refusing an empty result table')
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)


def point_metrics(root, plan):
    rows = []
    for window in plan['windows']:
        seed = window['seed']
        for case in plan['cases']['test']:
            path = root/'native'/f"s{seed}_d{case['data_seed']}_test_predictions.jsonl.gz"
            for row in gzread(path):
                rows.append({'seed': seed, 'data_seed': case['data_seed'],
                             'index': row['index'], 'target': row['target'],
                             **row['predictions']})
    out = []
    for seed in [w['seed'] for w in plan['windows']]+['pooled']:
        for region in ('all', 'segment2'):
            subset = [r for r in rows if (seed == 'pooled' or r['seed'] == seed)
                      and (region == 'all' or 400 <= r['index'] < 800)]
            for estimator in ESTIMATORS:
                out.append({'seed': seed, 'region': region, 'estimator': estimator,
                            **residual_metrics(r[estimator]-r['target'] for r in subset)})
    return rows, out


def paired_metrics(root, plan):
    groups = defaultdict(dict)
    for path in sorted((root/'sequence').glob('*_h*_r*_c*.json')):
        r = read(path)
        key = (r['seed'], r['data_seed'], r['horizon'], r['repeat'])
        if r['choice'] in groups[key]:
            raise ValueError('Duplicated sequence branch')
        groups[key][r['choice']] = r
    paired = []
    for key, branches in sorted(groups.items()):
        if set(branches) != {0, 1}:
            raise ValueError('Missing paired branch')
        a, b = branches[0], branches[1]
        for field in ('sequence_rng', 'tail_rng', 'profile_seed', 'scenario'):
            if a[field] != b[field]:
                raise ValueError('Paired branch protocol differs')
        row = dict(zip(('seed', 'data_seed', 'horizon', 'repeat'), key))
        row.update(profile_seed=a['profile_seed'], scenario=a['scenario'],
                   actual_delta=b['entry_Q_MC']-a['entry_Q_MC'],
                   weighted_TTC_delta=b['delivery']['weighted_tardiness_minutes']-
                                      a['delivery']['weighted_tardiness_minutes'])
        for oid in ('N01', 'N02', 'U01'):
            orders = [{o['id']: o for o in branch['delivery']['orders']} for branch in (a, b)]
            row[f'{oid}_tardiness_delta'] = orders[1][oid]['tardiness_minutes']-orders[0][oid]['tardiness_minutes']
        for estimator in ESTIMATORS:
            row[estimator] = b['predicted_Q'][estimator]-a['predicted_Q'][estimator]
        paired.append(row)
    state_groups = defaultdict(list)
    for row in paired:
        state_groups[(row['seed'], row['data_seed'], row['horizon'])].append(row)
    means = []
    for key, rows in sorted(state_groups.items()):
        if len(rows) != plan['sequence_test']['paired_repeats']:
            raise ValueError('Paired repeats incomplete')
        values = [r['actual_delta'] for r in rows]
        avg = statistics.mean(values)
        sem = statistics.stdev(values)/math.sqrt(len(values))
        row = dict(zip(('seed', 'data_seed', 'horizon'), key))
        row.update(profile_seed=rows[0]['profile_seed'], scenario=rows[0]['scenario'],
                   repeats=len(values), actual_mean_delta=avg, paired_SE=sem,
                   informative=abs(avg) > max(1e-6, 2*sem))
        for estimator in ESTIMATORS:
            row[estimator] = statistics.mean(r[estimator] for r in rows)
            row[estimator+'_sign'] = sign(row[estimator])
        means.append(row)
    contrasts, scalar = [], []
    all_branches = [r for pair in groups.values() for r in pair.values()]
    for seed in [w['seed'] for w in plan['windows']]+['pooled']:
        for horizon in plan['sequence_test']['horizons']+['pooled']:
            subset = [r for r in paired if (seed == 'pooled' or r['seed'] == seed)
                      and (horizon == 'pooled' or r['horizon'] == horizon)]
            state_subset = [r for r in means if (seed == 'pooled' or r['seed'] == seed)
                            and (horizon == 'pooled' or r['horizon'] == horizon)]
            branch_subset = [r for r in all_branches if (seed == 'pooled' or r['seed'] == seed)
                             and (horizon == 'pooled' or r['horizon'] == horizon)]
            for estimator in ESTIMATORS:
                contrasts.append({'seed': seed, 'horizon': horizon, 'estimator': estimator,
                                  'aggregation': 'per_repeat',
                                  **residual_metrics(r[estimator]-r['actual_delta'] for r in subset)})
                contrasts.append({'seed': seed, 'horizon': horizon, 'estimator': estimator,
                                  'aggregation': 'state_mean',
                                  **residual_metrics(r[estimator]-r['actual_mean_delta'] for r in state_subset)})
                # (predicted_Q-block_reward)-remaining_MC is the tail V residual.
                scalar.append({'seed': seed, 'horizon': horizon, 'estimator': estimator,
                               **residual_metrics(r['predicted_Q'][estimator]-r['block_reward']-
                                                  r['remaining_MC'] for r in branch_subset)})
    return paired, means, contrasts, scalar


def decide(plan, points, contrasts, means):
    seeds = [w['seed'] for w in plan['windows']]
    def p(seed, est):
        return next(r['RMSE'] for r in points if r['seed'] == seed and
                    r['estimator'] == est and r['region'] == 'all')
    def q(seed, horizon, est):
        return next(r['RMSE'] for r in contrasts if r['seed'] == seed and
                    r['horizon'] == horizon and r['estimator'] == est and
                    r['aggregation'] == 'per_repeat')
    point_seed = {str(s): improvement(p(s, 'global_selected'), p(s, 'resource_selected')) for s in seeds}
    point_reduction = improvement(p('pooled', 'global_selected'), p('pooled', 'resource_selected'))
    point_pass = (all(p(s, 'resource_selected') <= p(s, 'global_selected')+1e-12 for s in seeds)
                  and sum(p(s, 'resource_selected') < p(s, 'global_selected')-1e-12 for s in seeds) >= 2
                  and point_reduction is not None and point_reduction >= .05)
    sequence_seed = {f'{s}/h{h}': improvement(q(s, h, 'global_selected'), q(s, h, 'resource_selected'))
                     for s in seeds for h in plan['sequence_test']['horizons']}
    sequence_reduction = improvement(q('pooled', 'pooled', 'global_selected'), q('pooled', 'pooled', 'resource_selected'))
    seq_pass = (all(q(s, h, 'resource_selected') <= q(s, h, 'global_selected')+1e-12
                    for s in seeds for h in plan['sequence_test']['horizons'])
                and sequence_reduction is not None and sequence_reduction >= .05)
    info = [r for r in means if r['informative']]
    signs = {}
    for estimator in ESTIMATORS:
        correct = sum(sign(r[estimator]) == sign(r['actual_mean_delta']) for r in info)
        opposite = sum(sign(r[estimator]) == -sign(r['actual_mean_delta']) for r in info)
        signs[estimator] = {'n': len(info), 'correct': correct, 'opposite': opposite,
                            'ties': len(info)-correct-opposite,
                            'accuracy': correct/len(info) if info else None}
    info_pass = len(info) >= 6
    sign_pass = (signs['resource_selected']['correct'] >= signs['global_selected']['correct']
                 and signs['resource_selected']['opposite'] <= signs['global_selected']['opposite']) if info else None
    gates = {'point_value_pass': point_pass, 'point_RMSE_reduction': point_reduction,
             'point_RMSE_reduction_by_seed': point_seed,
             'sequence_numeric_pass': seq_pass, 'sequence_RMSE_reduction': sequence_reduction,
             'sequence_RMSE_reduction_by_seed_horizon': sequence_seed,
             'informative_state_horizons': len(info), 'information_pass': info_pass,
             'sign_pass': sign_pass, 'sign_counts': signs,
             'sequence_gate_status': ('inconclusive' if not info_pass else
                                      ('pass' if seq_pass and sign_pass else 'fail')),
             'overall_status': ('fail' if not point_pass else
                                ('inconclusive' if not info_pass else
                                 ('pass' if seq_pass and sign_pass else 'fail'))),
             'actor_training_authorized_by_this_gate': False}
    return gates


def completion_audit(root, plan):
    from .prepare_task_work_paired import physical_fingerprint
    from .runner import torch_runtime
    torch_runtime()
    verify(root)
    lock = lock_models(root)
    native = [read(f) for f in (root/'native').glob('*.json')]
    sequence = [read(f) for f in (root/'sequence').glob('*_h*_r*_c*.json')]
    controls = [read(f) for f in (root/'sequence').glob('*_native_check.json')]
    errors = []
    def check(condition, name):
        if not condition:
            errors.append(name)
    check(len(native) == 72, 'native_coverage')
    check(len(sequence) == 288, 'sequence_coverage')
    check(len(controls) == 24 and all(r['native_schedule_hash_reproduced'] for r in controls), 'native_rng_controls')
    for r in native+sequence:
        check(r['resource_valid'] and r['delivery']['all_registered_orders_complete'], 'resources_or_completeness')
        check(r['actor_optimizer_steps'] == 0, 'actor_freeze')
        check(r['max_probability_replay_error'] <= 3e-6, 'probability_replay')
    check(all(r['feature_future_blindness']['features_identical'] for r in native), 'future_blindness')
    check(all(abs(r['entry_Q_MC']-r['block_reward']-r['remaining_MC']) < 1e-10 for r in sequence), 'reward_partition')
    seen = set()
    old = {r['physical_sha256'] for r in plan['old_cases_for_collision_check']}
    lock_time = (root/'value_selection_lock.json').stat().st_mtime_ns
    for split in ('train', 'validation', 'test'):
        manifest = read(root/f'dataset_{split}_manifest.json')
        check(len(manifest) == len(plan['cases'][split]), 'dataset_coverage_'+split)
        for row in manifest:
            case = read(row['path'])
            h = physical_fingerprint(case)
            check(h == row['physical_sha256'] and digest(row['path']) == row['sha256'], 'dataset_hash')
            check(h not in old and h not in seen, 'case_overlap')
            seen.add(h)
            if split == 'test':
                check(Path(row['path']).stat().st_mtime_ns >= lock_time, 'test_case_before_selection_lock')
                for w in plan['windows']:
                    target = root/'native'/f"s{w['seed']}_d{row['data_seed']}_values.jsonl.gz"
                    check(target.stat().st_mtime_ns >= lock_time, 'test_target_before_selection_lock')
    for w in plan['windows']:
        status = read(root/'worker_status'/f"{w['seed']}.json")
        check(status.get('phase') == 'test_complete' and status.get('frozen_models_and_Adam_unchanged'), 'worker_freeze_receipt')
        for variant in plan['variants']:
            d = root/'shadow_values'/f"s{w['seed']}"/variant
            check(read(d/'initialization_check.json')['max_original_prediction_error'] <= 1e-6, 'zero_init')
            for row in read(d/'curve.json'):
                check(digest(row['checkpoint']) == row['sha256'], 'shadow_checkpoint_hash')
    preflight = read(root/'technical_preflight.json')
    check(preflight['actor_sample_and_rng_unchanged_by_feature_collection'], 'feature_observer_effect')
    check(preflight['known_calendar_positive_control'], 'calendar_positive_control')
    check(preflight['disposable_shadow_step_did_not_mutate_original'], 'shadow_isolation')
    result = {'passed': not errors, 'errors': sorted(set(errors)),
              'native_rollouts': len(native), 'sequence_suffixes': len(sequence),
              'paired_repetitions': len(sequence)//2, 'native_rng_controls': len(controls),
              'new_physical_cases': len(seen), 'protected_old_cases': len(old),
              'probability_replay_max_error': max(r['max_probability_replay_error'] for r in native+sequence),
              'source_and_protected_hashes_verified': True,
              'all_shadow_checkpoint_hashes_verified': True,
              'actors_originalcritics_and_Adam_unchanged': True,
              'actor_optimizer_steps': 0,
              'shadow_optimizer_steps_saved': sum(r['last']['shadow_optimizer_steps'] for r in lock['selections']),
              'technical_disposable_shadow_steps': preflight['technical_shadow_optimizer_steps']}
    if errors:
        atomic_json(root/'completion_audit.json', result)
        raise RuntimeError('Calibration audit failed: '+repr(result['errors']))
    return result


def pct(x):
    return '未定义' if x is None else f'{x*100:+.2f}%'


def report(root, plan, analysis, lock):
    gates = analysis['gates']
    lines = [
        '# 策略对齐的4／8步价值校准报告', '', '日期：2026-11-25。', '',
        f"结论：预登记总体门槛 **{gates['overall_status']}**；序列判断 **{gates['sequence_gate_status']}**。",
        '本轮只训练6个独立影子价值模型，任务头、工人头、原critic和原Adam均未更新。没有启动actor重训，也没有产生排程TTC改善证据。', '',
        '## 协议与策略对齐', '',
        '每个seed固定为对应区间更新后的任务头＋更新前的工人头，两者均按原带掩码的Categorical分布采样。'
        '72条完整轨迹分为36训练、12验证、24独立测试；同一profile及其缺勤／无缺勤配对不跨分区。',
        '全局基线使用22维原状态；资源条件模型增加36维当时可见的订单工作量、交期、WIP、班组负荷、空闲和已知缺勤日历。'
        '未释放订单对应行归零，不访问未来事件、测试结局或实例编号。新增列零初始化，额外尺度只用训练数据拟合。',
        '影子目标为当前状态之后的剩余增量奖励MC回报，gamma=1。100轮离线拟合，每20轮保存；按验证MSE最小选模，平局取早，同时保留并报告第100轮。'
        '六个选模结果锁定后，才生成测试案例和测试MC目标。',
        '序列测试从原采样轨迹第500次决策状态出发，分别采样新／旧任务头4或8步，工人头固定且响应实际任务；随后统一回到校准策略。'
        '每对分支共享预登记的序列和尾段随机数，3次重复。先计算“序列已得奖励＋尾状态V”再观察尾段回报。'
        '288条尾段形成144个重复级配对和48个状态／长度均值。', '',
        '原冻结critic仅作参考：它在原联合策略下学得；公平的新增输入比较是同预算重新校准的global与resource。', '',
        '## 选模与完整曲线', '',
        '| seed | 输入 | 选中轮次 | 验证MSE | 第100轮验证MSE |',
        '|---|---|---:|---:|---:|']
    for s in lock['selections']:
        lines.append(f"| {s['seed']} | {s['variant']} | {s['epoch']} | {s['validation_MSE']:.6f} | {s['last']['validation_MSE']:.6f} |")
    lines += ['', '完整训练／验证曲线见各shadow_values子目录curve.json；末轮结果见value_metrics.csv和sequence_metrics.csv。', '',
              '## 独立测试点值误差', '',
              '| seed | 原冻结RMSE | 全局校准RMSE | 资源校准RMSE | 相对全局降幅 | 资源残差方差 |',
              '|---|---:|---:|---:|---:|---:|']
    for seed in [w['seed'] for w in plan['windows']]+['pooled']:
        m = {r['estimator']: r for r in analysis['point_metrics'] if r['seed'] == seed and r['region'] == 'all'}
        a, b = m['global_selected'], m['resource_selected']
        lines.append(f"| {seed} | {m['frozen_after']['RMSE']:.6f} | {a['RMSE']:.6f} | {b['RMSE']:.6f} | {pct(improvement(a['RMSE'],b['RMSE']))} | {b['residual_variance_population']:.6f} |")
    lines += ['', f"点值门槛：**{gates['point_value_pass']}**。要求每seed不退化、至少2seed改善、合并RMSE下降至少5%。", '',
              '## 4／8步序列收益差预测', '',
              '收益差统一为“更新后任务序列－更新前任务序列”，正值代表奖励改善；以下主指标以每次配对重复计算。', '',
              '| seed | 长度 | 全局差值RMSE | 资源差值RMSE | 降幅 |',
              '|---|---:|---:|---:|---:|']
    for seed in [w['seed'] for w in plan['windows']]+['pooled']:
        for h in plan['sequence_test']['horizons']:
            m = {r['estimator']: r for r in analysis['sequence_metrics'] if r['seed'] == seed and r['horizon'] == h and r['aggregation'] == 'per_repeat'}
            a, b = m['global_selected']['RMSE'], m['resource_selected']['RMSE']
            lines.append(f'| {seed} | {h} | {a:.8f} | {b:.8f} | {pct(improvement(a,b))} |')
    lines += ['', f"合并序列差RMSE降幅：**{pct(gates['sequence_RMSE_reduction'])}**；数值门槛：**{gates['sequence_numeric_pass']}**。",
              f"48个状态／长度均值中，**{gates['informative_state_horizons']}** 个满足 |平均实际差|>max(1e−6,2×配对SE)，登记要求至少6个。",
              '此处2×SE只是信息量筛选规则；每组仅3次重复，不能将它解释为95%置信区间或显著性检验。', '',
              '| 估计器 | 有信息组数 | 同号 | 反号 | 近零 |', '|---|---:|---:|---:|---:|']
    for name in ESTIMATORS:
        c = gates['sign_counts'][name]
        lines.append(f"| {name} | {c['n']} | {c['correct']} | {c['opposite']} | {c['ties']} |")
    lines += ['',
              '不能靠接近零的差值或尾值整体偏差下降宣布信用分配有效。tail_value_metrics.csv记录尾段预测残差方差；'
              '这不是实际PPO优势方差，更不能直接推断actor更新方向或TTC改善。', '',
              '## 审计与适用范围', '',
              f"独立审计：**{analysis['audit']['passed']}**。72条原策略轨迹、288条尾段、24条原RNG完整排程哈希复现；全部资源和交付完整性检查通过。"
              f"最大概率回放误差{analysis['audit']['probability_replay_max_error']:.3g}；24个新物理案例与62个旧案例无重合。",
              f"六个影子模型累计{analysis['audit']['shadow_optimizer_steps_saved']}次更新，另有1次可丢弃的隔离技术检查；actor更新0次。",
              '这是模板派生q1仿真：4个独立测试profile及其S0/S2配对，3个热启动策略，序列每组3次随机重复。'
              '同一profile和同轨迹快照相关，不能把所有快照当作独立工厂样本；MC是有限采样标签，不是精确期望价值。'
              '当前采样续跑策略也不同于上一轮混合分段的确定性诊断，不可直接拼接两轮收益。', '',
              '## 下一阶段决定', '', analysis['decision']['recommendation'],
              '无论本轮是否通过，均不自动启动actor训练；后续若形成训练候选，需要另行冻结单因素方案、预算、选模规则和独立测试。', '',
              '所有原始结果、各轮checkpoint和失败方向均保留。']
    (root/'策略对齐价值校准报告.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def analyze(root):
    root = Path(root).resolve()
    if not (root/'complete.json').exists():
        raise RuntimeError('Run incomplete; refusing partial gate decisions')
    plan = verify(root)
    audit = completion_audit(root, plan)
    lock = lock_models(root)
    points_raw, points = point_metrics(root, plan)
    paired, means, contrasts, scalar = paired_metrics(root, plan)
    expected_points = sum(math.ceil(read(root/'native'/f"s{w['seed']}_d{c['data_seed']}.json")['decisions']/plan['native_stride'])
                          for w in plan['windows'] for c in plan['cases']['test'])
    if len(points_raw) != expected_points or len(paired) != 144 or len(means) != 48:
        raise RuntimeError('Registered analysis coverage differs')
    gates = decide(plan, points, contrasts, means)
    if gates['overall_status'] == 'pass':
        recommendation = ('资源条件价值校准通过本轮估计门槛，可将其登记为下一轮单因素候选；'
                          '先在冻结轨迹上检查4／8步优势的方差、符号及PPO概率变化是否一致，再决定配对短训。'
                          '尚无排程改进证据，不能据此宣称模型优于原版。')
    elif not gates['point_value_pass']:
        recommendation = ('暂不进入序列信用分配的actor短训。先固定本轮全部模型，按订单进度、缺勤日历、'
                          '剩余工作量及序列尾状态分层，核对条件价值的偏差与输入尺度；'
                          '新的输入／拟合改动必须另设未见数据验证，不能用本次测试集继续调参。')
    elif not gates['information_pass']:
        recommendation = ('点值校准与序列信用分配仍需区分。本轮序列信息不足，暂不登记actor训练候选；'
                          '下一轮可预登记输入差异更明确的状态覆盖和更多配对重复，固定本轮估计器验证，'
                          '不能从本轮收益挑选状态，也不追加actor回合。')
    else:
        recommendation = ('点值误差改善尚未转化为可靠的序列收益差预测，暂不进入actor短训。'
                          '先审计两分支尾状态的价值偏差与共享偏差抵消，区分随机回报噪声和真实选择信息；'
                          '后续任何改动另行冻结并使用新验证数据。')
    decision = {'date': '2026-11-25', 'status': gates['overall_status'],
                'recommendation': recommendation, 'actor_training_started': False,
                'scheduling_improvement_demonstrated': False, 'gates': gates}
    analysis = {'date': '2026-11-25', 'audit': audit, 'gates': gates,
                'point_metrics': points, 'sequence_metrics': contrasts,
                'tail_value_metrics': scalar, 'decision': decision}
    write_csv(root/'value_metrics.csv', points)
    write_csv(root/'sequence_metrics.csv', contrasts)
    write_csv(root/'tail_value_metrics.csv', scalar)
    write_csv(root/'sequence_contrasts.csv', paired)
    write_csv(root/'state_mean_contrasts.csv', means)
    atomic_json(root/'completion_audit.json', audit)
    atomic_json(root/'analysis.json', analysis)
    atomic_json(root/'next_step_decision.json', decision)
    report(root, plan, analysis, lock)
    archived = root/'analysis_source'
    archived.mkdir(exist_ok=True)
    shutil.copy2(__file__, archived/Path(__file__).name)
    outputs = ('analysis.json', 'completion_audit.json', 'next_step_decision.json',
               'value_metrics.csv', 'sequence_metrics.csv', 'tail_value_metrics.csv',
               'sequence_contrasts.csv', 'state_mean_contrasts.csv', '策略对齐价值校准报告.md')
    atomic_json(root/'report_manifest.json', {
        'plan_sha256': digest(root/'plan.json'), 'selection_lock_sha256': digest(root/'value_selection_lock.json'),
        'analyzer_sha256': digest(archived/Path(__file__).name),
        'outputs': {name: digest(root/name) for name in outputs},
        'raw_result_sha256': {str(f.relative_to(root)): digest(f) for folder in ('native', 'sequence')
                              for f in sorted((root/folder).iterdir()) if f.is_file()}})
    print(json.dumps({'audit': audit, 'gates': gates, 'report': str(root/'策略对齐价值校准报告.md')}, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root')
    analyze(p.parse_args().root)


if __name__ == '__main__':
    main()
