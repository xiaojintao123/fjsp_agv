"""Predeclared analysis of fixed-actor observable-operation value calibration."""
from collections import defaultdict
import csv
import math
from pathlib import Path
import statistics

from .aligned_value_calibration import read, verify, gzread, lock_models
from .atomic_io import atomic_json
from .paired_common import digest


ESTIMATORS = ('frozen_after', 'resource_selected', 'operation_selected', 'resource_last', 'operation_last')


def metrics(errors):
    errors = list(errors)
    bias = statistics.mean(errors)
    mse = statistics.mean(x*x for x in errors)
    variance = statistics.pvariance(errors)
    if not math.isclose(mse, variance+bias*bias, rel_tol=1e-10, abs_tol=1e-10):
        raise RuntimeError('Residual moment identity failed')
    return {'n': len(errors), 'RMSE': math.sqrt(mse), 'MSE': mse, 'bias': bias, 'residual_variance': variance}


def reduction(a, b):
    return 1-b/a if a > 0 else (0. if b == 0 else None)


def sign(x):
    return 1 if x > 1e-8 else (-1 if x < -1e-8 else 0)


def table(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)


def gates(plan, point, sequence, means):
    def p(seed, e):
        return next(r['RMSE'] for r in point if r['seed'] == seed and r['region'] == 'all' and r['estimator'] == e)
    def q(seed, horizon, e):
        return next(r['RMSE'] for r in sequence if r['seed'] == seed and r['horizon'] == horizon and r['estimator'] == e)
    seeds = [w['seed'] for w in plan['windows']]
    point_drop = reduction(p('pooled', 'resource_selected'), p('pooled', 'operation_selected'))
    sequence_drop = reduction(q('pooled', 'pooled', 'resource_selected'), q('pooled', 'pooled', 'operation_selected'))
    point_pass = (all(p(s, 'operation_selected') <= p(s, 'resource_selected')+1e-12 for s in seeds)
                  and sum(p(s, 'operation_selected') < p(s, 'resource_selected')-1e-12 for s in seeds) >= 2
                  and point_drop is not None and point_drop >= .05)
    seq_pass = (all(q(s, h, 'operation_selected') <= q(s, h, 'resource_selected')+1e-12
                    for s in seeds for h in plan['sequence_test']['horizons'])
                and sequence_drop is not None and sequence_drop >= .05)
    info = [r for r in means if r['informative']]
    signs = {}
    for estimator in ESTIMATORS:
        correct = sum(sign(r[estimator]) == sign(r['actual_delta']) for r in info)
        opposite = sum(sign(r[estimator]) == -sign(r['actual_delta']) for r in info)
        signs[estimator] = {'n': len(info), 'correct': correct, 'opposite': opposite,
                            'ties': len(info)-correct-opposite}
    sign_pass = (signs['operation_selected']['correct'] >= signs['resource_selected']['correct']
                 and signs['operation_selected']['opposite'] <= signs['resource_selected']['opposite']) if info else None
    status = ('fail' if not point_pass else ('inconclusive' if len(info) < 6 else
                                            ('pass' if seq_pass and sign_pass else 'fail')))
    return {'point_value_pass': point_pass, 'point_RMSE_reduction': point_drop,
            'sequence_numeric_pass': seq_pass, 'sequence_RMSE_reduction': sequence_drop,
            'informative_state_horizons': len(info), 'information_pass': len(info) >= 6,
            'sequence_status': 'inconclusive' if len(info) < 6 else ('pass' if seq_pass and sign_pass else 'fail'),
            'sign_pass': sign_pass, 'sign_counts': signs, 'overall_status': status,
            'actor_training_started': False}


def analyze(root):
    from .prepare_task_work_paired import physical_fingerprint
    from .runner import torch_runtime
    torch_runtime()
    root = Path(root).resolve()
    if not (root/'complete.json').exists():
        raise RuntimeError('Refusing partial results')
    plan = verify(root)
    lock = lock_models(root)
    seeds = [w['seed'] for w in plan['windows']]
    native = [read(f) for f in (root/'native').glob('*.json')]
    branches = [read(f) for f in sorted((root/'sequence').glob('*_h*_r*_c*.json'))]
    checks = [read(f) for f in (root/'sequence').glob('*_native_check.json')]
    errors = []
    def check(ok, name):
        if not ok:
            errors.append(name)
    check(len(native) == 96 and len(branches) == 384 and len(checks) == 24, 'coverage')
    check(all(r['native_schedule_hash_reproduced'] for r in checks), 'native_hash_controls')
    check(all(r['resource_valid'] and r['delivery']['all_registered_orders_complete'] for r in native+branches), 'resources')
    check(all(r['actor_optimizer_steps'] == 0 and r['max_probability_replay_error'] <= 3e-6 for r in native+branches), 'freeze_or_replay')
    check(all(r['feature_future_blindness']['features_identical'] for r in native), 'future_blindness')
    seen, old = set(), {r['physical_sha256'] for r in plan['old_cases_for_collision_check']}
    for split in ('train', 'validation', 'test'):
        for c in read(root/f'dataset_{split}_manifest.json'):
            h = physical_fingerprint(read(c['path']))
            check(h == c['physical_sha256'] and digest(c['path']) == c['sha256'], 'case_hash')
            check(h not in seen and h not in old, 'case_overlap')
            seen.add(h)
            if split == 'test':
                check(Path(c['path']).stat().st_mtime_ns >= (root/'value_selection_lock.json').stat().st_mtime_ns, 'test_before_model_lock')
    for seed in seeds:
        check(read(root/'worker_status'/f'{seed}.json').get('frozen_models_and_Adam_unchanged'), 'actor_freeze_receipt')
        sizes = []
        for variant in plan['variants']:
            d = root/'shadow_values'/f's{seed}'/variant
            sizes.append(read(d/'initialization_check.json')['parameter_count'])
            check(read(d/'initialization_check.json')['max_original_prediction_error'] <= 1e-6, 'zero_initialization')
            for row in read(d/'curve.json'):
                check(digest(row['checkpoint']) == row['sha256'], 'shadow_checkpoint_hash')
        check(len(set(sizes)) == 1, 'architecture_parameter_count_control')
    point_rows = []
    for seed in seeds:
        for c in plan['cases']['test']:
            uid = f"s{seed}_d{c['data_seed']}"
            scan = gzread(root/'native'/f'{uid}_input_scan.jsonl.gz')
            best = max(scan, key=lambda r: (r['argmax_disagreement'], r['TV'], -r['index']))
            check(best == read(root/'native'/f'{uid}.json')['selection'], 'input_only_state_selection')
            for row in gzread(root/'native'/f'{uid}_test_predictions.jsonl.gz'):
                point_rows.append({'seed': seed, 'data_seed': c['data_seed'], **row})
    point = []
    for seed in seeds+['pooled']:
        for region in ('all', 'segment2'):
            subset = [r for r in point_rows if (seed == 'pooled' or r['seed'] == seed)
                      and (region == 'all' or 400 <= r['index'] < 800)]
            for estimator in ESTIMATORS:
                point.append({'seed': seed, 'region': region, 'estimator': estimator,
                              **metrics(r['predictions'][estimator]-r['target'] for r in subset)})
    groups = defaultdict(dict)
    for row in branches:
        check(abs(row['entry_Q_MC']-row['block_reward']-row['remaining_MC']) < 1e-10, 'reward_partition')
        check(row['sequence_trace'][0]['forced_task'] and row['forced_sequence_not_a_PPO_sample'], 'forcing_semantics')
        groups[row['seed'], row['data_seed'], row['horizon'], row['repeat']][row['choice']] = row
    paired, coverage = [], []
    for key, pair in sorted(groups.items()):
        check(set(pair) == {0, 1}, 'paired_branch_coverage')
        a, b = pair[0], pair[1]
        check(a['sequence_rng'] == b['sequence_rng'] and a['tail_rng'] == b['tail_rng'], 'paired_RNG')
        check(a['sequence_trace'][0]['task'] != b['sequence_trace'][0]['task'], 'distinct_first_action')
        check(a['sequence_trace'][0]['task'] == a['selection']['old_task'] and
              b['sequence_trace'][0]['task'] == b['selection']['new_task'], 'registered_forcing')
        row = dict(zip(('seed', 'data_seed', 'horizon', 'repeat'), key))
        row.update(actual_delta=b['entry_Q_MC']-a['entry_Q_MC'],
                   TTC_delta=b['delivery']['weighted_tardiness_minutes']-a['delivery']['weighted_tardiness_minutes'])
        row.update({e: b['predicted_Q'][e]-a['predicted_Q'][e] for e in ESTIMATORS})
        paired.append(row)
        coverage.append({**dict(zip(('seed', 'data_seed', 'horizon', 'repeat'), key)),
                         'same_post_resource': a['post_g'] == b['post_g'] and a['post_extra'][:36] == b['post_extra'][:36],
                         'same_post_operation': a['post_g'] == b['post_g'] and a['post_extra'] == b['post_extra'],
                         'same_final_schedule': a['schedule_sha256'] == b['schedule_sha256']})
    state = defaultdict(list)
    for row in paired:
        state[row['seed'], row['data_seed'], row['horizon']].append(row)
    means = []
    for key, rows in sorted(state.items()):
        check(len(rows) == 4, 'paired_repeats')
        values = [r['actual_delta'] for r in rows]
        avg, sem = statistics.mean(values), statistics.stdev(values)/math.sqrt(len(values))
        row = dict(zip(('seed', 'data_seed', 'horizon'), key))
        row.update(actual_delta=avg, paired_SE=sem, informative=abs(avg) > max(1e-6, 2*sem))
        row.update({e: statistics.mean(r[e] for r in rows) for e in ESTIMATORS})
        means.append(row)
    sequence, tails = [], []
    for seed in seeds+['pooled']:
        for horizon in [4, 8, 'pooled']:
            selected = [r for r in paired if (seed == 'pooled' or r['seed'] == seed)
                        and (horizon == 'pooled' or r['horizon'] == horizon)]
            tail = [r for r in branches if (seed == 'pooled' or r['seed'] == seed)
                    and (horizon == 'pooled' or r['horizon'] == horizon)]
            for estimator in ESTIMATORS:
                sequence.append({'seed': seed, 'horizon': horizon, 'estimator': estimator,
                                 **metrics(r[estimator]-r['actual_delta'] for r in selected)})
                tails.append({'seed': seed, 'horizon': horizon, 'estimator': estimator,
                              **metrics(r['predicted_Q'][estimator]-r['block_reward']-r['remaining_MC'] for r in tail)})
    audit = {'passed': not errors, 'errors': sorted(set(errors)), 'native_rollouts': len(native),
             'sequence_suffixes': len(branches), 'native_hash_controls': len(checks), 'new_cases': len(seen),
             'protected_old_cases': len(old), 'actor_optimizer_steps': 0,
             'shadow_optimizer_steps': sum(r['last']['shadow_optimizer_steps'] for r in lock['selections'])}
    atomic_json(root/'completion_audit.json', audit)
    if errors:
        raise RuntimeError('Operation-value audit failed: '+repr(audit['errors']))
    result = gates(plan, point, sequence, means)
    summary = {'pairs': len(coverage), 'same_post_resource': sum(r['same_post_resource'] for r in coverage),
               'same_post_operation': sum(r['same_post_operation'] for r in coverage),
               'same_final_schedule': sum(r['same_final_schedule'] for r in coverage)}
    decision = {'date': '2026-11-25', 'status': result['overall_status'], 'actor_training_started': False,
                'TTC_improvement_demonstrated': False,
                'next': ('Can preregister a fixed-trajectory advantage audit before any actor pilot.' if result['overall_status'] == 'pass'
                         else 'No actor pilot. Diagnose held-out value bias and sequence coverage using frozen models; any new fit must use new profiles.')}
    atomic_json(root/'analysis.json', {'audit': audit, 'gates': result, 'point_metrics': point,
                'sequence_metrics': sequence, 'tail_metrics': tails, 'input_coverage': summary, 'decision': decision})
    atomic_json(root/'next_step_decision.json', decision)
    table(root/'value_metrics.csv', point)
    table(root/'sequence_metrics.csv', sequence)
    table(root/'tail_value_metrics.csv', tails)
    table(root/'sequence_contrasts.csv', paired)
    table(root/'state_mean_contrasts.csv', means)
    table(root/'input_coverage.csv', coverage)
    lines = ['# 工序级可观测价值校准报告', '', '日期：2026-11-25。', '',
             f"总体门槛：**{result['overall_status']}**；序列判断：**{result['sequence_status']}**。",
             '任务头、工人头、原critic及其Adam保持冻结。只拟合6个影子价值模型，没有actor训练，也没有TTC改善证据。', '',
             '32个新案例来自8训练、4验证、4测试profile，均含S0/S2配对，跨分区无重合，并与86个旧案例无物理重合。',
             '对照和候选的网络参数数量、初始函数、批次顺序及预算相同；对照屏蔽1320维工序信息，候选读取它们。'
             '原36维资源信息不变；工序完成、在制、日产能占用和活跃比例使用已知物理尺度0..1。'
             '两臂各自按验证MSE选模，同时报告第100轮；全部选模锁定后生成测试。', '',
             '## 独立点值预测', '', '| seed | 资源RMSE | 工序RMSE | 降幅 |', '|---|---:|---:|---:|']
    for seed in seeds+['pooled']:
        m = {r['estimator']: r['RMSE'] for r in point if r['seed'] == seed and r['region'] == 'all'}
        a, b = m['resource_selected'], m['operation_selected']
        drop = reduction(a, b)
        lines.append(f"| {seed} | {a:.6f} | {b:.6f} | {drop*100:+.2f}% |")
    lines += ['', f"点值门槛：{result['point_value_pass']}。", '', '## 4／8步控制序列差预测', '',
              '状态在原策略轨迹400–799决策中每5步扫描，优先选新旧argmax不同的状态，再取动作分布TV最大者；不使用收益或TTC。'
              '若无argmax分歧，使用概率降低／增加最大的两个任务。首步强制选择不同任务并按实际任务采样工人，'
              '其后分别采样新旧任务头至4或8步，再统一返回校准的更新后任务＋更新前工人策略。'
              '这是受控动作序列比较，不能解释为两个自然策略的性能比较。强制动作缓存不用于PPO。', '',
              '| seed | 长度 | 资源差值RMSE | 工序差值RMSE |', '|---|---:|---:|---:|']
    for seed in seeds+['pooled']:
        for horizon in (4, 8):
            m = {r['estimator']: r['RMSE'] for r in sequence if r['seed'] == seed and r['horizon'] == horizon}
            lines.append(f"| {seed} | {horizon} | {m['resource_selected']:.8f} | {m['operation_selected']:.8f} |")
    seq_drop = result['sequence_RMSE_reduction']
    lines += ['', f"合并序列差RMSE降幅：{seq_drop*100:+.2f}%；数值门槛：{result['sequence_numeric_pass']}。",
              f"48个状态／长度均值中，{result['informative_state_horizons']}个满足信息门槛（至少6个）；每组4次重复的2×SE仅为描述规则，不是显著性检验。",
              f"192个配对中，原聚合输入相同{summary['same_post_resource']}组，新增工序输入后相同{summary['same_post_operation']}组，最终完整排程相同{summary['same_final_schedule']}组。", '',
              '全部选模与末轮、偏差和残差方差见CSV；残差方差不是实际PPO优势方差。', '',
              '## 审计和限制', '',
              '96条完整原策略轨迹、384条序列尾段、24条原RNG完整排程哈希控制均齐全；资源、交付完整性、原概率回放、输入盲性和冻结检查通过。',
              '本轮仍为模板派生q1仿真，仅4个独立测试profile及3个热启动策略。轨迹快照相关，MC标签有噪声；'
              '强制首步也会产生原策略较少访问的状态。参数总数对齐不等于有效函数容量相同。'
              '即使点值或序列指标通过，也不能证明actor训练后交付改善。', '',
              '## 下一步', '',
              ('可登记冻结轨迹上的优势方向审计，尚不自动启动actor短训。' if result['overall_status'] == 'pass'
               else '本轮未通过进入actor短训的门槛。保留全部模型与结果，先用固定模型分层诊断价值偏差和序列覆盖；后续拟合另用新profile。')]
    (root/'工序级价值校准报告.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    outputs = [p for p in root.iterdir() if p.is_file() and (p.suffix in ('.csv', '.md') or p.name in
               ('analysis.json', 'completion_audit.json', 'next_step_decision.json', 'technical_preflight.json'))]
    atomic_json(root/'report_manifest.json', {'plan_sha256': digest(root/'plan.json'),
                'source_manifest_sha256': digest(root/'source_manifest.json'),
                'selection_lock_sha256': digest(root/'value_selection_lock.json'),
                'outputs': {p.name: digest(p) for p in outputs}})
    print({'audit': audit, 'gates': result, 'coverage': summary}, flush=True)
