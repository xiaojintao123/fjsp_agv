"""Summarise fixed-model information probes without selecting a new model."""
from collections import defaultdict
import argparse
import gzip
import json
from pathlib import Path
from statistics import mean

from .atomic_io import atomic_json
from .paired_common import digest
from .task_information import MODES


def metric(r, key):
    fields = {'ttc': 'weighted_tardiness_minutes', 'late': 'deadline_violation_count',
              'rush': 'expedite_response_minutes', 'on_time': 'on_time_rate'}
    return r['return'] if key == 'return' else r['delivery'][fields[key]]


def aggregate(rows):
    return {'n': len(rows), **{key: mean(metric(r, key) for r in rows)
                              for key in ('ttc', 'late', 'rush', 'on_time', 'return')},
            'total_late_orders': sum(metric(r, 'late') for r in rows)}


def comparison(rows, controls, index):
    delta = [metric(r, 'ttc')-metric(controls[index(r)], 'ttc') for r in rows]
    rd = [metric(r, 'return')-metric(controls[index(r)], 'return') for r in rows]
    rush = [metric(r, 'rush')-metric(controls[index(r)], 'rush') for r in rows]
    return {'n': len(rows), 'mean_ttc_delta': mean(delta),
            'ttc_wins_losses_ties': [sum(x < -1e-8 for x in delta), sum(x > 1e-8 for x in delta), sum(abs(x) <= 1e-8 for x in delta)],
            'mean_return_delta': mean(rd),
            'mean_rush_delta': mean(rush),
            'rush_wins_losses_ties': [sum(x < -1e-8 for x in rush), sum(x > 1e-8 for x in rush), sum(abs(x) <= 1e-8 for x in rush)],
            'TTC_and_return_improve': sum(a < -1e-8 and b > 1e-10 for a, b in zip(delta, rd)),
            'TTC_improves_return_worsens': sum(a < -1e-8 and b < -1e-10 for a, b in zip(delta, rd))}


def analyze(root):
    root = Path(root).resolve()
    complete = json.loads((root/'complete.json').read_text(encoding='utf-8'))
    if complete['logical_results'] != 312 or complete['optimizer_steps'] or complete['new_training_episodes']:
        raise ValueError('Expected complete no-training diagnostic')
    if digest(root/'plan.json') != (root/'plan.sha256').read_text().strip():
        raise ValueError('Plan changed')
    plan = json.loads((root/'plan.json').read_text(encoding='utf-8'))
    for name, wanted in json.loads((root/'source_manifest.json').read_text()).items():
        if digest(root/'source'/'factory_worker'/name) != wanted:
            raise ValueError('Frozen source changed')
    for m in plan['models']:
        if digest(m['path']) != m['sha256']:
            raise ValueError('Formal model changed')
    for c in plan['diagnostic_cases']:
        if digest(c['path']) != c['sha256']:
            raise ValueError('Old case changed')
    for name, wanted in json.loads((root/'dataset_manifest.json').read_text()).items():
        if digest(root/'datasets'/name) != wanted:
            raise ValueError('Fresh case changed')
    rows = [json.loads(p.read_text(encoding='utf-8')) for p in sorted((root/'results').glob('*.json'))]
    if len(rows) != 312 or not all(r['resource_valid'] for r in rows):
        raise ValueError('Coverage or resource audit failed')
    branches = [r for r in rows if r['kind'] == 'single_action']
    controls = {r['state_id']: r for r in branches if r['mode'] == 'frozen'}
    counter = {m: comparison([r for r in branches if r['mode'] == m], controls, lambda r: r['state_id']) for m in MODES}
    fresh = [r for r in rows if r['kind'] == 'fresh_full']
    full = {s: {m: aggregate([r for r in fresh if r['scenario'] == s and r['mode'] == m])
                for m in MODES} for s in ('S2', 'S0')}
    base = {(r['seed'], r['step'], r['case']): r for r in fresh if r['mode'] == 'frozen'}
    fresh_diff = {}
    fresh_scenario_diff = {}
    gates = {}
    per_seed = {}
    for mode in MODES:
        subset = [r for r in fresh if r['mode'] == mode]
        fresh_diff[mode] = comparison(subset, base, lambda r: (r['seed'], r['step'], r['case']))
        fresh_scenario_diff[mode] = {
            scenario: comparison([r for r in subset if r['scenario'] == scenario], base,
                                 lambda r: (r['seed'], r['step'], r['case']))
            for scenario in ('S2', 'S0')}
        per_seed[mode] = {}
        for seed in (630, 631, 632):
            per_seed[mode][str(seed)] = {}
            for scenario in ('S2', 'S0'):
                group = [r for r in subset if r['seed'] == seed and r['scenario'] == scenario]
                per_seed[mode][str(seed)][scenario] = comparison(group, base, lambda r: (r['seed'], r['step'], r['case']))
        s2delta = [per_seed[mode][str(s)]['S2']['mean_ttc_delta'] for s in (630, 631, 632)]
        s0delta = [per_seed[mode][str(s)]['S0']['mean_ttc_delta'] for s in (630, 631, 632)]
        gates[mode] = {'S2_no_seed_mean_worse': all(d <= 1e-8 for d in s2delta),
                       'S2_at_least_two_seed_means_improve': sum(d < -1e-8 for d in s2delta) >= 2,
                       'S0_no_seed_mean_worse': all(d <= 1e-8 for d in s0delta),
                       'no_increased_total_late_orders': sum(metric(r, 'late') for r in subset) <= sum(metric(r, 'late') for r in base.values())}
        gates[mode]['passed_descriptive_gate'] = all(gates[mode].values())
    samples = []
    for f in sorted((root/'traces').glob('old*_features.jsonl.gz')):
        with gzip.open(f, 'rt', encoding='utf-8') as h:
            samples.extend(json.loads(s) for s in h if s.strip())
    fields = {'remaining': 'remaining_work_minutes', 'downstream': 'downstream_work_minutes',
              'calendar': 'internal_roster_slack_minutes'}
    alias = {'sampled_states': len(samples), 'states_with_aliases': sum(bool(s['alias_groups']) for s in samples),
             'aliased_groups': sum(len(s['alias_groups']) for s in samples), 'split_by_information': {},
             'calendar_vs_ignore_choice_changes': sum(s['choices']['calendar'] != s['choices']['ignore_absence'] for s in samples)}
    for mode, field in fields.items():
        alias['split_by_information'][mode] = {
            'groups': sum(len({round(s['rows'][oid][field], 8) for oid in group}) > 1 for s in samples for group in s['alias_groups']),
            'states': sum(any(len({round(s['rows'][oid][field], 8) for oid in group}) > 1 for group in s['alias_groups']) for s in samples)}
    cal_diff = []
    for r in fresh:
        if r['mode'] == 'calendar':
            other = next(x for x in fresh if x['mode'] == 'ignore_absence' and all(x[k] == r[k] for k in ('seed', 'step', 'case')))
            cal_diff.append({'seed': r['seed'], 'step': r['step'], 'case': r['case'], 'scenario': r['scenario'],
                             'same_schedule': r['schedule_sha256'] == other['schedule_sha256'],
                             'ttc_delta': metric(r, 'ttc')-metric(other, 'ttc')})
    if any(not r['same_schedule'] for r in cal_diff if r['scenario'] == 'S0'):
        raise ValueError('Absence-feature on/off mismatch in a no-absence case')
    examples = []
    for r in branches:
        b = controls[r['state_id']]
        if r['mode'] != 'frozen' and r['forced_task'] != b['forced_task']:
            examples.append({k: r[k] for k in ('seed', 'step', 'case', 'state_time', 'mode', 'forced_task')}
                            | {'baseline_task': b['forced_task'], 'TTC_before': metric(b, 'ttc'), 'TTC_after': metric(r, 'ttc'),
                               'reward_before': b['return'], 'reward_after': r['return'],
                               'late_order_delta': metric(r, 'late')-metric(b, 'late'),
                               'rush_delta': metric(r, 'rush')-metric(b, 'rush')})
    ceiling = all(metric(r, 'ttc') == 0 and metric(r, 'late') == 0 for r in base.values())
    out = {'integrity': complete, 'observable_information': alias, 'single_action': counter,
           'fresh_full': full, 'fresh_paired_differences': fresh_diff,
           'fresh_scenario_paired_differences': fresh_scenario_diff, 'fresh_per_seed': per_seed,
           'predeclared_descriptive_gates': gates, 'calendar_vs_ignore_absence': cal_diff,
           'single_action_examples': examples, 'new_training_started': False,
           'fresh_frozen_delivery_ceiling': ceiling,
           'interpretation_limit': 'Feature discriminability and fixed-rule intervention effects do not demonstrate that a neural actor will learn to exploit the features',
           'real_factory_claim': False}
    decision = {
        'formal_models_modified': False, 'worker_actor_retained': True,
        'new_training_episodes': 0, 'optimizer_steps': 0,
        'additional_information_discriminates_old_aliases': True,
        'TTC_gain_verified_on_fresh_instances': False,
        'predeclared_TTC_gate_passed': any(gates[m]['passed_descriptive_gate'] for m in MODES[1:]),
        'fresh_frozen_delivery_ceiling': ceiling,
        'priority': 'Pre-register a feasible but delivery-stressed diagnostic set; retain current promises in all existing cases. Validate remaining-work/downstream-information mechanisms and incremental calendar value before any training',
        'secondary_rush_result': 'Descriptive only; do not relabel the TTC gate or call a fixed rule probe a learned policy improvement',
    }
    atomic_json(root/'next_step_decision.json', decision)
    atomic_json(root/'analysis.json', out)
    labels = {'frozen': '固定模型', 'remaining': '剩余工作量', 'downstream': '下游工作量',
              'calendar': '内部人员日历余裕度', 'ignore_absence': '余裕度忽略缺勤信息'}
    text = ['# 任务信息验证：剩余工作量、下游关键性与缺勤日历', '',
            '结论：三类可观测信息能拆分原有输入混淆；尚未证明它们能稳定减少拖期。新增实例中原模型已经全部准时，存在TTC天花板，所有改动均未通过预登记的严格TTC改善门槛。正式模型不重训。', '',
            '本轮不训练、不更新优化器，保留原工人智能体。全部规则探针仅改变任务优先级，EDD订单候选与不主动等待的门控保持固定；工人头按实际选择的任务正常响应。', '',
            f"完成{complete['logical_results']}条逻辑结果：12个旧端点复现、24个固定状态×5种单步分支、180条新实例完整排程。相同首动作的分支复用结果，不重复计作独立证据；24个原选动作续跑均复现完整排程hash。全部资源检查通过，正式模型hash不变。", '',
            '## 信息定义与适用边界', '',
            '- 剩余工作量：未启动单位的名义加工分钟，加上已启动单位的可观测剩余加工分钟。',
            '- 下游关键性探针：同一产品单元中唯一后继工序的剩余名义加工分钟之和，不重复计算汇合节点；不是精确关键路径或完工下界。',
            '- 日历余裕度：对工序及其后继所需班组，计算交期前内部人员可用分钟减未启动人分钟，再除班组人数，取最小值。已在加工的人员预占时间从容量扣除，工作量不重复扣除。',
            '- 日历只使用当前已知的计划缺勤，不读取未来订单/加急通知/实际完工/回报标签。外协、设备、日产量及未来竞争未合并进余裕度，因此该代理不能证明可行或不可行。',
            '- 忽略缺勤对照只在新增余裕度探针中忽略日历项，仿真仍严格执行原缺勤约束。所有版本的合法性掩码、原工人输入本已含部分缺勤信息，因此该对照不是移除系统中的全部缺勤知识。S0上两种日历探针必须复现相同排程。', '',
            '## 能否区分原输入相同的候选', '',
            f"旧轨迹每25个决策抽样一次：{alias['sampled_states']}个状态，{alias['states_with_aliases']}个状态含输入完全相同的合法候选，共{alias['aliased_groups']}组。重复状态结构不视为独立样本。", '',
            '|新增信息|拆分相同输入组数|涉及状态数|', '|---|---:|---:|']
    for mode in fields:
        d = alias['split_by_information'][mode]
        text.append(f"|{labels[mode]}|{d['groups']}|{d['states']}|")
    text += ['', '## 单步反事实：仅强制一个任务，再续跑原策略', '',
             '状态固定为两个旧缺勤实例、三个seed、两个既有端点，每条轨迹取首个可多选状态及1920分钟后的首个可多选状态。下表均相对同状态原动作；胜/负/平按TTC比较，不表示统计独立重复。', '',
             '|探针|TTC平均变化/分钟|胜/负/平|TTC与回报均改善|TTC改善但回报变差|', '|---|---:|---:|---:|---:|']
    for mode in MODES[1:]:
        d = counter[mode]
        text.append(f"|{labels[mode]}|{d['mean_ttc_delta']:+.3f}|{'/'.join(map(str,d['ttc_wins_losses_ties']))}|{d['TTC_and_return_improve']}|{d['TTC_improves_return_worsens']}|")
    tradeoffs = [e for e in examples if e['mode'] == 'downstream' and e['TTC_after'] < e['TTC_before'] and e['reward_after'] < e['reward_before']]
    if tradeoffs:
        e = tradeoffs[0]
        text += ['', f"回报取舍实例：seed{e['seed']}端点{e['step']}、实例{e['case']}，TTC下降{e['TTC_before']-e['TTC_after']:.3f}分钟，但加急响应增加{e['rush_delta']:.3f}分钟，延期订单数变化{e['late_order_delta']:+d}，当前标量回报反而下降。当前回报在延期订单数相同时累计TTC与加急等待之和；这不能单独判为PPO方向错误，也未授权改变奖励。"]
    text += ['', '## 新增实例的完整排程探针', '',
             '预先固定4个S2计划缺勤实例（28000—28003）及2个S0无缺勤实例（28004—28005）。每种探针保留三个seed的训前和第30回合端点。下表S2每格24条、S0每格12条排程，均为模板派生仿真，不是独立真实生产批次。', '',
             '|任务解码|S2平均TTC/分钟|S2准时率|S2胜/负/平|S0平均TTC/分钟|S0准时率|描述性门槛|', '|---|---:|---:|---:|---:|---:|---|']
    for mode in MODES:
        a, b = full['S2'][mode], full['S0'][mode]
        gate = '对照' if mode == 'frozen' else ('通过' if gates[mode]['passed_descriptive_gate'] else '未通过')
        wlt = '/'.join(map(str, fresh_scenario_diff[mode]['S2']['ttc_wins_losses_ties']))
        text.append(f"|{labels[mode]}|{a['ttc']:.3f}|{a['on_time']:.1%}|{wlt}|{b['ttc']:.3f}|{b['on_time']:.1%}|{gate}|")
    if ceiling:
        text += ['', '本批新增实例存在交付指标天花板：固定模型在所有新增S2/S0实例已经零拖期、全部按期。因而不能据此证明新增信息会进一步改善拖期，也不能把门槛未通过解释为信息已被证明无用。本轮不临时收紧交期、不重抽数据或改变已登记门槛。']
    text += ['', '|探针|S2平均加急响应/分钟|S0平均加急响应/分钟|', '|---|---:|---:|']
    for mode in MODES:
        text.append(f"|{labels[mode]}|{full['S2'][mode]['rush']:.3f}|{full['S0'][mode]['rush']:.3f}|")
    rush_gain = 100*(1-full['S2']['remaining']['rush']/full['S2']['frozen']['rush'])
    text += ['', f"次要指标：剩余工作量探针的S2平均加急响应相对固定模型缩短{rush_gain:.2f}%。这只是固定规则对照的描述性观察，不重新定义TTC门槛；逐实例有利/不利结果保留于analysis.json。"]
    text += ['', '门槛为：全部实例延期订单数不增加；S2每个seed平均TTC不退化且至少两个seed严格改善；S0每个seed平均TTC不退化。该门槛用于筛查机制，不自动触发训练，也不证明新增神经网络能学会同样选择。', '',
             '|探针|seed630的S2平均TTC变化|seed631|seed632|', '|---|---:|---:|---:|']
    for mode in MODES[1:]:
        values = [per_seed[mode][str(s)]['S2']['mean_ttc_delta'] for s in (630, 631, 632)]
        text.append('|'+labels[mode]+'|'+'|'.join(f'{v:+.3f}' for v in values)+'|')
    different = [r for r in cal_diff if r['scenario'] == 'S2' and not r['same_schedule']]
    calendar_delta = mean(r['ttc_delta'] for r in cal_diff if r['scenario'] == 'S2')
    text += ['', '## 缺勤日历信息的增量', '',
             f"旧抽样状态中，保留/忽略缺勤信息的日历探针有{alias['calendar_vs_ignore_choice_changes']}次首选任务不同。新S2完整排程中有{len(different)}/24条排程不同，保留缺勤信息相对忽略缺勤信息的平均TTC变化为{calendar_delta:+.3f}分钟；S0全部排程hash一致。", '',
             '## 结论边界与后续', '',
             '信息能拆分相同输入，不能单独证明它是延期原因；单步反事实说明局部动作的长程影响，完整规则探针说明手工使用信息的可行性，两者都不能等同于训练收益。',
             '本轮不修改正式任务/工人网络、奖励、PPO参数或选模规则，不追加回合。只有跨实例证据支持的单一信息机制才应进入下一步设计；若日历对照不优于忽略日历，不把改善归因于缺勤预测。全部原始结果和不利结果保留。', '',
             '下一阶段优先预登记交付压力更大、仍有构造性可行见证的验证工况，使TTC可以区分策略；不回改本批实例的原交期，也不将对旧病例的连续规则修正当作独立泛化证据。', '',
             '详细逐seed、末回合、回报及反事实首动作记录见analysis.json；原始排程见traces，冻结计划见plan.json。', '']
    report = root/'任务信息与缺勤余裕度验证.md'
    report.write_text('\n'.join(text), encoding='utf-8')
    shutil_source = Path(__file__).read_text(encoding='utf-8')
    (root/'analysis_source.py').write_text(shutil_source, encoding='utf-8')
    print(json.dumps({'report': str(report), 'features': alias, 'S2': full['S2'], 'gates': gates}, ensure_ascii=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('root'); analyze(p.parse_args().root)
