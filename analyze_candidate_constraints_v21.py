"""Frozen-state necessary reachability bound implied by the paper's TS=5.

Post-inference diagnostic only; a negative certificate is mathematical, while
passing the bound is not proof of reachability or a better/worse schedule.
"""
from pathlib import Path
import argparse
import json
import statistics as stat

import audit_candidate_learning_v21 as base

STAGE = base.STAGE


def register():
    base.verify()
    plan = dict(script_sha256=base.prior.sha(__file__), primary_plan_sha256=base.prior.sha(STAGE / 'plan.json'),
                formula='normalized weighted score is in [0,1]; TS=5; target impossible if 5*(max_valid_SEAT-target_SEAT)-1>1e-5',
                coefficient=5., numerical_safety_margin=1e-5,
                scope='necessary task action reachability, not a TTC causal effect or a training intervention',
                all_source_snapshots_and_all_frozen_models=True,
                report_source_Lei_seed84_actual_choices_separately=True,
                selected_from_performance=False, new_training_episodes=0, optimizer_steps=0)
    path = STAGE / 'task_bound_plan.json'
    if path.exists():
        assert base.prior.read(path) == plan
    else:
        # Timestamp/file existence records whether the metrics preceded model predictions.
        plan['registration_prediction_files_present'] = sorted(p.name for p in (STAGE / 'predictions').glob('*.json'))
        base.write(path, plan)
        base.write(STAGE / 'task_bound_lock.json', dict(sha256=base.prior.sha(path)))
        (STAGE / 'source' / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    print('task TS=5 necessary-bound metrics registered', flush=True)


def summarize(rows):
    active = [r for r in rows if r['valid_candidates'] > 1]
    return dict(n=len(rows), nonforced_n=len(active),
                necessary_allowed_fraction=stat.mean(r['necessary_allowed_fraction'] for r in active),
                choice_outside_bound_count=sum(r['choice_impossible_under_main_TS5'] for r in active),
                choice_outside_bound_rate=stat.mean(r['choice_impossible_under_main_TS5'] for r in active),
                policy_probability_outside_bound=stat.mean(r['probability_outside_bound'] for r in active))


def analyze():
    plan = base.verify()
    p = base.prior.read(STAGE / 'task_bound_plan.json')
    assert base.prior.sha(STAGE / 'task_bound_plan.json') == base.prior.read(STAGE / 'task_bound_lock.json')['sha256']
    assert base.prior.sha(__file__) == p['script_sha256']
    snaps = {r['snapshot_id']: r for origin in plan['methods']
             for r in base.prior.read(STAGE / f'snapshots_{origin}.json')['rows'] if r['role'] == 'task'}
    rows = []
    for method in plan['methods']:
        for seed in plan['seeds']:
            for pred in base.prior.read(STAGE / 'predictions' / f'{method}_{seed}.json')['rows']:
                if pred['role'] != 'task':
                    continue
                snap = snaps[pred['snapshot_id']]
                valid = [i for i, mask in enumerate(snap['mask']) if mask > 0]
                seat = [r[5] for r in snap['features']]
                best = max(seat[i] for i in valid)
                excluded = [i for i in valid if p['coefficient'] * (best - seat[i]) - 1 > p['numerical_safety_margin']]
                impossible = pred['choice'] in excluded
                mass = sum(pred['candidate_probability'][i] for i in excluded)
                if method == 'A':
                    assert not impossible and mass == 0.
                rows.append(dict(method=method, training_seed=seed, snapshot_id=pred['snapshot_id'],
                    origin=snap['origin'], case_index=snap['case_index'], valid_candidates=len(valid),
                    necessary_allowed_fraction=(len(valid)-len(excluded))/len(valid),
                    choice_impossible_under_main_TS5=impossible, probability_outside_bound=mass,
                    source_actual_Lei_choice=method == 'Lei' and seed == 84 and snap['origin'] == 'Lei'))
    groups = {}
    for method in plan['methods']:
        groups[method] = summarize([r for r in rows if r['method'] == method])
        for origin in plan['methods']:
            groups[f'{method}/origin_{origin}'] = summarize([r for r in rows if r['method'] == method and r['origin'] == origin])
    actual = [r for r in rows if r['source_actual_Lei_choice']]
    groups['Lei84_actual_source_choices'] = summarize(actual)
    for ci in (0, 1):
        groups[f'Lei84_actual_source_choices/case_{ci}'] = summarize([r for r in actual if r['case_index'] == ci])
    result = dict(status='complete', groups=groups, rows=rows, new_training_episodes=0, optimizer_steps=0,
                  necessary_not_sufficient=True, causal_TTC_attribution=False,
                  numerical_safety_margin=p['numerical_safety_margin'])
    base.write(STAGE / 'task_bound_results.json', result)
    target = base.ROOT.parent / 'output/候选信息与学习路径配对核查-v21-2026-11-11.md'
    lines = ['', '## 补充：任务固定调整带来的可选集合约束', '',
             '这项指标在读取模型预测结果前单独登记，使用全部快照与全部冻结模型。设网络加权得分归一化后为 z_i∈[0,1]，SEAT优先级为 s_i，任务最终得分为 z_i+5s_i。若 s_max-s_i>0.2，则该任务最高可能得分1+5s_i仍低于某个最高SEAT任务的最低得分5s_max，因此不可能获选。数值判定另留1e-5得分安全余量。', '',
             '这是公开TS=5公式的必要可达性条件，不是本地新规则。落在允许带内也不保证正权重组合一定能选到。主方法全部预测与256次采样均未违反该边界。', '',
             '|状态/模型范围|非强制样本数|候选中仍在必要允许带内的比例|Lei选择落在带外的次数|带外选择率|',
             '|---|---:|---:|---:|---:|']
    for key in ('Lei', 'Lei/origin_A', 'Lei/origin_Lei', 'Lei84_actual_source_choices',
                'Lei84_actual_source_choices/case_0', 'Lei84_actual_source_choices/case_1'):
        r = groups[key]
        lines.append(f'|{key}|{r["nonforced_n"]}|{r["necessary_allowed_fraction"]:.2%}|{r["choice_outside_bound_count"]}|{r["choice_outside_bound_rate"]:.2%}|')
    lines += ['', '全模型汇总包含同一快照被3个训练模型重复读取，不能当作独立实例数。Lei84实际来源选择行只统计其自身轨迹的实际动作；其他行是同状态离线前向。', '',
              '这说明双方实际动作集合可能存在硬约束差异，不代表Lei带外动作更优，也不能由此删掉论文的TS=5。需要继续结合SEAT/EATP的任务就绪语义以及实际排程后果判断；本轮不执行反事实行动，不归因完整TTC差距。']
    text = target.read_text(encoding='utf8')
    assert '## 补充：任务固定调整带来的可选集合约束' not in text
    target.write_text(text + '\n'.join(lines) + '\n', encoding='utf8')
    audit = base.prior.read(STAGE / 'completion_audit.json')
    audit.update(report_sha256=base.prior.sha(target), task_bound_diagnostic_complete=True,
                 task_bound_plan_sha256=base.prior.sha(STAGE / 'task_bound_plan.json'),
                 task_bound_script_sha256=base.prior.sha(__file__))
    base.write(STAGE / 'completion_audit.json', audit)
    print(json.dumps(groups, ensure_ascii=True), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['register', 'analyze'])
    args = parser.parse_args()
    register() if args.mode == 'register' else analyze()
