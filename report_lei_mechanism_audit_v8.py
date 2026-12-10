"""Aggregate common paired grid, collapsing transport repetitions BEFORE means."""
from pathlib import Path
from collections import defaultdict
import hashlib, json, statistics

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'experiments/lei_mechanism_audit_20261103'
MAIN = ROOT/'experiments/paper_state_fix_20261030/results'
FOLLOWUP = ROOT/'experiments/v8_followup_20261102'
REPORT = ROOT.parent/'output/Lei优势来源与实现核查-2026-11-03.md'
FAMILIES = ('nominal', 'breakdown', 'rework', 'transport')
LABELS = dict(nominal='新工件到达', breakdown='机器故障', rework='工件返工', transport='模糊运输')

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def avg(values):
    return statistics.mean(values)

def collapse(rows, value='ttc'):
    data = defaultdict(list)
    for row in rows:
        data[(row['case_index'], row['seed'])].append(row[value])
    return {key: avg(values) for key, values in data.items()}

def compare(left, right):
    assert left.keys() == right.keys()
    x, y = avg(left.values()), avg(right.values())
    return dict(mean_ttc=x, reference_mean_ttc=y, ratio_of_means_change_pct=(x/y-1)*100,
        mean_paired_change_pct=avg((left[k]/right[k]-1)*100 for k in left),
        wins=sum(left[k] < right[k]-1e-7 for k in left),
        ties=sum(abs(left[k]-right[k]) <= 1e-7 for k in left), n=len(left))

def main():
    # Validate formal method/source hashes without importing torch or altering state.
    for rel, expected in read(FOLLOWUP/'comparison_manifest.json')['files'].items():
        assert sha(ROOT/rel) == expected, rel
    frozen = MAIN.parent/'source_v8'
    for rel, expected in read(MAIN.parent/'source_v8_hashes.json').items():
        assert sha(frozen/rel) == expected, rel
    result = dict(status='complete', training_episodes_added=0, common_schedules_per_arm=78,
        common_grid_instance_pairs=54, total_fresh_schedules=0, families={},
        scope='fixed-checkpoint interventions; not retrained ablations or proof of author-equivalent implementation')
    allowed_worker_hashes = {sha(ROOT/'diagnose_lei_contributions_v8.py'),
        sha(OUT/'source/diagnose_lei_contributions_v8_before_control_flag.py')}
    for family in FAMILIES:
        original = read(MAIN/family/'results.json')
        expected_keys = {(ci, seed, rep) for ci in range(len(original['cases']))
            for seed in original['test_seeds'][:2] for rep in range(original['repetitions'])}
        arms = {}
        all_rows = {}
        for arm in ('full', 'immediate', 'rule_hold', 'rule_immediate', 'main_scta'):
            label = 'immediate_control' if arm == 'immediate' and family != 'breakdown' else arm
            folder = OUT/family/label
            record = read(folder/'results.json')
            assert record['status'] == 'complete' and record['training_episodes_added'] == 0
            assert record['protocol']['diagnostic_source_hash'] in allowed_worker_hashes
            rows = record['rows']
            result['total_fresh_schedules'] += len(rows)
            for row in rows:
                assert row['done'] and row['held_empty'] and row['all_jobs_physically_finished']
                assert row['original_arrivals_due_weights_operations_preserved']
            common = [r for r in rows if (r['case_index'], r['seed'], r['repeat']) in expected_keys]
            assert len(common) == len(expected_keys)
            assert {(r['case_index'], r['seed'], r['repeat']) for r in common} == expected_keys
            all_rows[arm] = common
            arms[arm] = collapse(common)
        baseline = collapse(all_rows['full'], 'main_ttc')
        original_lei = collapse(all_rows['full'], 'full_lei_ttc')
        assert arms['full'] == original_lei
        hold_effect = compare(arms['full'], arms['immediate'])
        hold_rule_effect = compare(arms['rule_hold'], arms['rule_immediate'])
        fullmean, immediatemean = avg(arms['full'].values()), avg(arms['immediate'].values())
        mainmean = avg(baseline.values())
        f = dict(case_count=len(original['cases']), common_grid_instances=len(baseline),
            raw_schedules_per_common_arm=len(expected_keys),
            mean_ttc={k: avg(v.values()) for k,v in dict(main=baseline, **arms).items()},
            learned_versus_main=compare(arms['full'], baseline),
            immediate_versus_main=compare(arms['immediate'], baseline),
            main_scta_versus_main=compare(arms['main_scta'], baseline),
            immediate_versus_main_scta=compare(arms['immediate'], arms['main_scta']),
            holding_with_learned_low=hold_effect,
            holding_with_rule_low=hold_rule_effect,
            learned_low_with_holding=compare(arms['full'], arms['rule_hold']),
            learned_low_immediate=compare(arms['immediate'], arms['rule_immediate']),
            interaction_ttc=fullmean-immediatemean-avg(arms['rule_hold'].values())+avg(arms['rule_immediate'].values()),
            fraction_main_lei_gap_closed_by_immediate_pct=(immediatemean-fullmean)/(mainmean-fullmean)*100)
        fullrows = all_rows['full']
        f['admission'] = dict(
            total_forced_release=sum(r['admission']['forced_release'] for r in fullrows),
            total_release_decisions=sum(r['admission']['release'] for r in fullrows),
            total_store_decisions=sum(r['admission']['store'] for r in fullrows),
            holding_minutes_per_new_job=sum(r['holding_wait'] for r in fullrows)/sum(r['case']['jnew'] for r in fullrows),
            max_holding_minutes=max(r['holding_max'] for r in fullrows),
            max_release_batch=max(max(r['release_batches'], default=0) for r in fullrows))
        f['behavior'] = {arm:dict(
            mean_agv_wait=avg(r['agv_wait'] for r in rows),
            mean_machine_idle=avg(r['machine_idle'] for r in rows),
            mean_makespan=avg(r['makespan'] for r in rows),
            ready_choice_fraction=(sum(r['ready_picks'] for r in rows)/sum(r['assignments'] for r in rows)
                if all(r['assignments'] is not None for r in rows) else None)) for arm,rows in all_rows.items()}
        if family == 'breakdown':
            full_fault = read(OUT/family/'immediate/results.json')['rows']
            whole = collapse(full_fault)
            main_fault, lei_fault = collapse(full_fault,'main_ttc'), collapse(full_fault,'full_lei_ttc')
            f['full_test_immediate'] = dict(schedules=len(full_fault), mean_ttc=avg(whole.values()),
                main_mean_ttc=avg(main_fault.values()), lei_mean_ttc=avg(lei_fault.values()),
                versus_main=compare(whole, main_fault), versus_original_lei=compare(whole, lei_fault))
        result['families'][family] = f
    assert result['total_fresh_schedules'] == 438
    result['source_hashes'] = {p.name:sha(p) for p in (ROOT/'diagnose_lei_contributions_v8.py',
        ROOT/'run_lei_mechanism_audit_v8.py', Path(__file__))}
    result['previous_worker_source_hash'] = sha(OUT/'source/diagnose_lei_contributions_v8_before_control_flag.py')
    result['all_four_immediate_lei_better_than_main_same_scta'] = all(
        f['immediate_versus_main_scta']['ratio_of_means_change_pct'] < 0 for f in result['families'].values())
    result['original_lei_forced_releases_on_common_grid'] = sum(
        f['admission']['total_forced_release'] for f in result['families'].values())
    (OUT/'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
    lines = ['# Lei优势来源与实现核查', '', '日期：2026-11-03。未增加训练回合，未改动正式仿真器、主模型、Lei训练代码或原评测结果。', '',
        '## 当前判断', '',
        '证据更支持差距主要来自当前主方法与本地Lei的任务/机器低层策略及解码组合，未发现可解释优势的明显计分或物理仿真错误；不能据此把原因简化为主方法训练回合不够。',
        '关闭Lei高层暂存后，四类共同测试子集的平均TTC仍分别低于主方法14.49%、13.76%、9.63%、16.65%。再把主方法AGV也固定为相同SCTA，Lei仍在四类均值上更低，剩余差距定位于任务/机器决策组合，尚未拆开两者，也未分离网络、动作分布及训练过程各自影响。',
        '原Lei在共同网格78次重放中，强制释放分支从未触发，因此该保底分支不能解释这一子集上的优势。高层暂存只在新到达子集改善3.49%，在另外三类反而轻微退化，不能作为主要优势来源。',
        'Lei公开结构之外的候选编码、critic及释放细节仍是本地补充；没有证据确认这些就是作者改造版。当前不能宣称论文Lei应当如此强，也不能据此否定原论文结论。',
        '下一步先做任务/机器低层的配对机制诊断，并核对主方法高斯权重探索、MS并列和后期策略退化；保留原论文方法结果，不为让主方法领先而改测试定义或直接增加训练回合。', '',
        '## 实验范围与解释边界', '',
        '全部27组工况，每组取预先固定的前两个既有测试实例；运输保留全部5次重复，先按实例对重复取均值。共同网格为54个工况-实例对、每条件78个完整排程。5个条件共同网格共390次；故障立即释放额外48次，总计438次诊断排程。',
        '5条件：原Lei；同一Lei低层立即释放；原Lei高层+固定R1(BEWT/SCTM/SCTA)；立即释放+同一R1；主方法task/machine保持不变、仅将AGV替换为SCTA。',
        '这是同一检查点的干预，不是关闭组件后重新训练的消融。分布变化与组件交互仍然存在，不能把差值解释为可相加的独立训练贡献，也不能据此评判端到端方法普遍优于PDR方法。', '',
        '## 共同网格TTC（越低越好）', '',
        '|场景|主方法|原Lei|Lei立即释放|主方法固定SCTA|立即释放相对主方法|',
        '|---|---:|---:|---:|---:|---:|']
    for family,f in result['families'].items():
        m=f['mean_ttc'];pct=f['immediate_versus_main']['ratio_of_means_change_pct']
        lines.append(f'|{LABELS[family]}|{m["main"]:.2f}|{m["full"]:.2f}|{m["immediate"]:.2f}|{m["main_scta"]:.2f}|{pct:+.2f}%|')
    lines += ['', '这里的主方法/原Lei也是同一个共同子集，不能与之前全量均值混用；百分比是均值之比，区别于逐实例SP平均。', '',
        '## 高层释放和低层选择的条件效应', '',
        '|场景|固定Lei低层时加入高层暂存的TTC变化|固定R1时加入同一高层的TTC变化|无暂存时Lei相对R1|强制释放次数|平均暂存/新工件（min）|',
        '|---|---:|---:|---:|---:|---:|']
    for family,f in result['families'].items():
        lines.append(f'|{LABELS[family]}|{f["holding_with_learned_low"]["ratio_of_means_change_pct"]:+.2f}%|'
            f'{f["holding_with_rule_low"]["ratio_of_means_change_pct"]:+.2f}%|'
            f'{f["learned_low_immediate"]["ratio_of_means_change_pct"]:+.2f}%|'
            f'{f["admission"]["total_forced_release"]}|{f["admission"]["holding_minutes_per_new_job"]:.3f}|')
    b=result['families']['breakdown']['full_test_immediate']
    lines += ['', f'故障全量60个测试：原Lei={b["lei_mean_ttc"]:.2f}，立即释放Lei={b["mean_ttc"]:.2f}，主方法={b["main_mean_ttc"]:.2f}；'
        f'立即释放相对主方法{b["versus_main"]["ratio_of_means_change_pct"]:+.2f}%。', '',
        '## 实现与计分核查', '',
        '- 438次均实际完成全部工件，送达成品区，暂存集合清空；逐工件按原交期独立核算TTC。',
        '- 每次核对原始到达时间、交期、权重、工序类型及各候选加工时间；与原始实例指纹一致。machine_id属于调度输出，不应当作固定输入比较。',
        '- 原Lei共同网格78次重放与已保存正式TTC逐项一致；立即释放条件的暂存工件计数和暂存等待均为0。',
        '- 评测期间归一化统计逐项不变；原训练/仿真源代码哈希和各评测检查点不变；没有测试集选模型或再训练。',
        '- 原Lei奖励函数遍历所有已到达工件（包含暂存工件），故暂存不会从目标函数中抹掉等待拖期；奖励望远镜和完工TTC断言在每次Lei干预重放中通过。', '',
        '## 与公开论文定义的对应及未确认项', '',
        '补充材料E-6确认MAPPO、1高层+3低层、高层存储/释放、任务与机器端到端选择、AGV高质量规则。当前实现满足这些公开结构；没有已确认的作者源代码，不能据此宣称作者实现一致。',
        '每个联合派工前进行高层决策、一次释放全部暂存工件、仅暂存新到达工件、无其他工作时强制释放、候选属性编码和32维查询、AGV选SCTA、31维critic观察与共享奖励，均是已记录的本地定义。它们可能影响结果，不能把当前Lei数值直接归于论文作者的改造版。',
        '主方法与Lei的动作分布不同：主方法在PDR权重空间作单位高斯探索，Lei在候选空间作categorical探索；候选打分架构和critic输入也不同。因此，关闭高层后的剩余差距属于低层策略及相关实现组合，不能仅归因于“训练回合不够”。', '',
        '## 已有主方法限制证据', '',
        '此前故障配对诊断中，v8 ep100/ep1000/ep2000的TTC为48269.98/53046.77/51366.50，后期没有持续改善；机器策略同状态解码熵由0.566降至0.157。此结果支持策略退化/探索变窄的可能性，但不是某个PPO参数的唯一因果证明。',
        'MS调整在此前名义场景诊断中会产生并列和负收益，但关闭MS在故障诊断中并未改善TTC；不能简单对所有场景删掉MS后宣称更忠实论文。', '',
        '## 文件', '',
        '诊断汇总：fjsp_agv/experiments/lei_mechanism_audit_20261103/summary.json。各场景/条件目录保留每次排程、协议、进度和结果；原故障全量worker的源代码快照另存source目录。',
        '预检曾将已选机器machine_id误列为固定工序输入，断言失败后改为核对原始工序属性；早期预检协议保留在preflight目录，未改动训练代码或正式结果。',
        '当前每方法每场景只有一个训练seed，诊断统计中的54对不是54个独立训练seed。']
    REPORT.write_text('\n'.join(lines)+'\n', encoding='utf8')
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
