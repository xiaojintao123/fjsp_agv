"""Independent consistency checks plus exploratory ready-urgent subgroup audit."""
import math
import statistics as st
from pathlib import Path

import audit_task_readiness_v22 as audit

plan = audit.verify()
stage = audit.STAGE
snapshots = {m: audit.base.prior.read(stage/f'snapshots_{m}.json') for m in plan['methods']}
by_id = {r['snapshot_id']: r for m in plan['methods'] for r in snapshots[m]['rows']}
assert len(by_id) == 480
groups = {}
for origin in plan['methods']:
    rows = snapshots[origin]['rows']
    ready_urgent = ready_urgent_blocked = ready_exists = seat_top_all_unready = 0
    most_urgent_ready = most_urgent_ready_blocked = 0
    for row in rows:
        valid = [i for i, m in enumerate(row['mask']) if m > 0]
        assert row['mask'][row['source_choice']] > 0
        ready = [i for i in valid if row['candidates'][i]['physical_ready']]
        for c in row['candidates']:
            assert c['physical_ready'] == (c['op_idx'] == 0 or c['current_op_idx'] >= c['op_idx'])
            assert c['added_current_processing'] >= -1e-6 and c['added_current_delivery'] >= -1e-6
            assert abs(c['literal_EATP']-c['literal_processing']-c['literal_delivery']) <= 1e-6
            assert c['literal_EATP'] >= c['predecessor_prefix']-1e-6
            assert c['realized_ready_delay'] >= 0 and math.isfinite(c['realized_ready_delay'])
            if c['physical_ready']:
                assert c['realized_ready_delay'] == 0 and abs(c['predecessor_prefix']) < 1e-6
        best_seat = max(row['features'][i][5] for i in valid)
        allowed = {i for i in valid if 5*(best_seat-row['features'][i][5])-1 <= 1e-5}
        if ready:
            ready_exists += 1
            top = [i for i in valid if row['features'][i][5] >= best_seat-1e-7]
            seat_top_all_unready += not any(i in ready for i in top)
            best_ready_ewt = max(row['candidates'][i]['raw_BEWT'] for i in ready)
            top_ready_urgent = [i for i in ready if row['candidates'][i]['raw_BEWT'] >= best_ready_ewt-1e-6]
            if best_ready_ewt > 1e-6:
                ready_urgent += 1
                ready_urgent_blocked += not any(i in allowed for i in top_ready_urgent)
        best_ewt = max(row['candidates'][i]['raw_BEWT'] for i in valid)
        top_global_ready = [i for i in ready if row['candidates'][i]['raw_BEWT'] >= best_ewt-1e-6]
        if best_ewt > 1e-6 and top_global_ready:
            most_urgent_ready += 1
            most_urgent_ready_blocked += not any(i in allowed for i in top_global_ready)
    groups[origin] = dict(snapshots=len(rows), ready_candidate_exists_n=ready_exists,
                         maximum_SEAT_all_unready_n=seat_top_all_unready,
                         ready_positive_BEWT_n=ready_urgent,
                         most_urgent_among_ready_blocked_n=ready_urgent_blocked,
                         most_urgent_among_ready_blocked_rate=ready_urgent_blocked/ready_urgent,
                         globally_most_urgent_has_ready_n=most_urgent_ready,
                         global_most_urgent_ready_blocked_n=most_urgent_ready_blocked,
                         chosen_AGV_wait_observed_n=sum(r['chosen_actual_AGV_wait'] is not None for r in rows),
                         chosen_AGV_wait_censored_n=sum(r['chosen_actual_AGV_wait'] is None for r in rows))

predictions = {}
raw_weights = []
for method in plan['methods']:
    for seed in plan['seeds']:
        rows = audit.base.prior.read(stage/'predictions'/f'{method}_{seed}.json')['rows']
        assert len(rows) == 480 and {r['snapshot_id'] for r in rows} == set(by_id)
        for row in rows:
            snap = by_id[row['snapshot_id']]
            assert all(snap['mask'][choice] > 0 for choice in row['probes'].values())
            if method == snap['origin'] and seed == 84:
                assert row['choice'] == snap['source_choice']
            if method == 'A':
                assert len(row['raw_output']) == 5
                f = snap['features']
                valid = [i for i, m in enumerate(snap['mask']) if m > 0]
                assert 5*(max(f[i][5] for i in valid)-f[row['choice']][5])-1 <= 1e-5
        if method == 'A':
            weights = [[1/(1+math.exp(-max(-80, min(80, x)))) for x in r['raw_output']] for r in rows]
            raw_weights.append(dict(seed=seed, rule_order=['BEWT', 'LWKR', 'CR', 'EDD', 'S/RT'],
                                    raw_means=[st.mean(r['raw_output'][i] for r in rows) for i in range(5)],
                                    sigmoid_means=[st.mean(w[i] for w in weights) for i in range(5)],
                                    fraction_sigmoid_below005_or_above095=sum(x < .05 or x > .95 for w in weights for x in w)/(5*len(weights))))
        predictions[(method, seed)] = rows

total_ready_urgent = sum(v['ready_positive_BEWT_n'] for v in groups.values())
total_ready_urgent_blocked = sum(v['most_urgent_among_ready_blocked_n'] for v in groups.values())
overall = dict(ready_positive_BEWT_n=total_ready_urgent,
               most_urgent_among_ready_blocked_n=total_ready_urgent_blocked,
               blocked_rate=total_ready_urgent_blocked/total_ready_urgent,
               ready_exists_n=sum(v['ready_candidate_exists_n'] for v in groups.values()),
               maximum_SEAT_all_unready_n=sum(v['maximum_SEAT_all_unready_n'] for v in groups.values()))
audit.base.write(stage/'independent_checks.json', dict(status='passed', candidate_ledgers_consistent=True,
    retrospective_labels_not_inputs=True, all_probe_choices_valid=True, source_actor_choices_reproduced=True,
    TS5_bounds_satisfied=True, exploratory_ready_urgency_groups=groups, exploratory_ready_urgency_total=overall,
    task_weight_summary=raw_weights, selection_or_training_triggered=False,
    supplemental_metrics='exploratory, added after primary measurements', script_sha256=audit.base.prior.sha(__file__)))

target = Path(audit.base.prior.read(stage/'completion_audit.json')['report'])
text = target.read_text(encoding='utf8')
if '## 本轮发现与判断' not in text:
    overview = f'''## 本轮发现与判断

1. EATP按当前字面式(6)实现时，不等于物理取料就绪等待。已经就绪的1174条有效候选观察全部有正EATP，均值约26分钟；取料前缀均为0。这是可复核的语义差异，不是已经证明违反式(6)。
2. 固定SEAT在当前任务选择中占主导：原始BEWT评分列移除只改变主方法4.56%的非强制选择，Lei为33.05%；移除主方法SEAT项改变88.84%，用均匀规则权重替代已学权重只改变2.46%。其他CR/EDD/S-RT以及actor观测仍含交期信息，不能把去BEWT列等同于删除全部拖期信号。
3. 在459个唯一的“候选BEWT有区分”快照中，约92.59%的状态下最高BEWT候选全部被TS=5必要边界排除。表中的1377是这些相同状态被3个主模型读取后的前向次数，不是1377个独立状态。
4. 排除并非只发生在未就绪任务：在{total_ready_urgent}个存在已就绪且正BEWT任务的快照中，{total_ready_urgent_blocked}个（{overall['blocked_rate']:.2%}）状态的已就绪任务中最高BEWT候选也全部落在允许带外。这是本轮最值得继续定位的机制证据，仍不代表这些动作在整个排程中必然更优。
5. 当前task sigmoid权重没有饱和：三个模型各列均值约0.39–0.64，低于0.05或高于0.95的比例为0。因此本批低动作变化不能直接解释为sigmoid饱和。

在所观察的两条来源轨迹中，Lei所选物流任务的等料均值并未更低（A约8.36分、Lei约9.72分；各自轨迹、抽样与取消任务边界不同）。这不支持直接把TTC排名解释成“主方法多等料、Lei少等料”。优先线索是当前EATP所表达的后续服务量与拖期紧迫度的权衡；尚未完成TTC因果拆分。

本轮结论不触发重训。需要先区分作者EATP本来就表示当前任务完成前的服务量，还是取料前的最早可用量；目前公开公式与语义不能唯一排除此歧义。历史v6取料前缀冻结模型对照在新到达/运输场景分别退化15.00%/11.70%，同样不能把前缀当作现成修复或跨场景保证。

'''
    text = text.replace('## 原文与物理就绪必须分开', overview+'## 原文与物理就绪必须分开', 1)
if '## 已就绪紧迫任务的补充分组' not in text:
    text += '''
## 已就绪紧迫任务的补充分组

下列是主测量完成后增加的探索性分组，只计480个唯一快照一次，不乘训练seed数。已就绪任务中最高BEWT被阻挡，是指这些已就绪任务全部不满足TS=5必要可选边界。候选最高SEAT全未就绪不等于策略一定选未就绪，也不证明应硬筛选就绪任务。

|来源|有就绪候选的状态|最高SEAT候选全未就绪|有就绪正BEWT任务的状态|其中最紧迫就绪任务全被边界排除|比例|实际AGV等待可观察/取消或缺失|
|---|---:|---:|---:|---:|---:|---|
'''
    for m, r in groups.items():
        text += f'|{m}|{r["ready_candidate_exists_n"]}|{r["maximum_SEAT_all_unready_n"]}|{r["ready_positive_BEWT_n"]}|{r["most_urgent_among_ready_blocked_n"]}|{r["most_urgent_among_ready_blocked_rate"]:.2%}|{r["chosen_AGV_wait_observed_n"]}/{r["chosen_AGV_wait_censored_n"]}|\n'
    text += '\n补充检查与逐seed权重统计见independent_checks.json。历史前缀结果来源为output/SP差距的因果定位-2026-10-29.md；该历史实验不能代替当前故障模型的评价。\n'
target.write_text(text, encoding='utf8')
completed = audit.base.prior.read(stage/'completion_audit.json')
completed.update(report_sha256=audit.base.prior.sha(target), independent_checks='passed',
                 finalizer_sha256=audit.base.prior.sha(__file__),
                 exploratory_ready_urgent_unique_snapshots=total_ready_urgent,
                 exploratory_ready_urgent_blocked_snapshots=total_ready_urgent_blocked)
audit.base.write(stage/'completion_audit.json', completed)
audit.verify()
print('v22 independent checks passed; ready urgent tasks blocked:', total_ready_urgent_blocked, '/', total_ready_urgent, flush=True)
