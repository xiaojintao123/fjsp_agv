"""Summarize the registered delivery pilot without changing raw results."""
import argparse
from collections import defaultdict
import json
from math import isfinite
from pathlib import Path
from statistics import mean


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def aggregate(data):
    return {'logical_schedules':len(data),
            'on_time_rate':mean(r['delivery']['on_time_rate'] for r in data),
            'all_orders_on_time_schedules':sum(r['delivery']['deadline_violation_count']==0 for r in data),
            'late_orders':sum(r['delivery']['deadline_violation_count'] for r in data),
            'mean_total_tardiness_minutes':mean(r['delivery']['weighted_tardiness_minutes'] for r in data),
            'mean_expedite_response_minutes':mean(r['delivery']['expedite_response_minutes'] for r in data),
            'mean_makespan_workdays':mean(r['makespan_minutes'] for r in data)/480,
            'resource_valid':all(r['resource_valid'] for r in data)}


def analyze(root):
    root=Path(root)
    protocol=json.loads((root/'protocol.json').read_text(encoding='utf-8'))
    complete=json.loads((root/'complete.json').read_text(encoding='utf-8'))
    train=rows(root/'training.jsonl');validation=rows(root/'validation.jsonl');test=rows(root/'test.jsonl')
    seeds=protocol['training_seeds'];eps=protocol['episodes_per_seed']
    expected_train={(s,e) for s in seeds for e in range(1,eps+1)}
    actual_train=[(r['training_seed'],r['episode']) for r in train]
    if set(actual_train)!=expected_train or len(actual_train)!=len(expected_train):raise ValueError('Training coverage mismatch')
    checkpoints=[e for e in range(1,eps+1) if e%protocol['validation_interval']==0 or e==eps]
    expected_validation={(s,e,d) for s in seeds for e in checkpoints for d in protocol['validation_data_seeds']}
    actual_validation=[(r['training_seed'],r['episode'],r['data_seed']) for r in validation]
    if set(actual_validation)!=expected_validation or len(validation)!=len(expected_validation):raise ValueError('Validation coverage mismatch')
    expected_test={(d,m,None,None) for d in protocol['test_data_seeds'] for m in protocol['baselines']}
    expected_test.update((d,'joint_ppo',s,k) for d in protocol['test_data_seeds'] for s in seeds for k in ('selected','last'))
    actual_test=[(r['data_seed'],r['method'],r.get('training_seed'),r.get('checkpoint_kind')) for r in test]
    if set(actual_test)!=expected_test or len(test)!=len(expected_test):raise ValueError('Independent test coverage mismatch')
    unique={}
    for r in test:
        payload={k:v for k,v in r.items() if k not in ('method','training_seed','checkpoint_kind')}
        uid=r['evaluation_id']
        if uid in unique and unique[uid]!=payload:raise ValueError('Conflicting duplicate schedule')
        unique[uid]=payload
    if (len(train),len(test),len(unique))!=(complete['training_episodes'],complete['labelled_test_results'],complete['unique_test_schedules']):
        raise ValueError('Completion manifest mismatch')
    if not all(r['resource_valid'] for r in train+validation+test):raise ValueError('Resource audit failure')
    if not all(all(r['role_parameters_changed'].values()) and isfinite(r['loss']) and r['probability_replay_error']<=3e-6 for r in train):
        raise ValueError('Learning integrity check failure')
    groups=defaultdict(list)
    for r in test:groups[(r['method'],r.get('training_seed'),r.get('checkpoint_kind'))].append(r)
    summaries=[{'method':k[0],'training_seed':k[1],'checkpoint_kind':k[2],**aggregate(data)} for k,data in groups.items()]
    selected=[r for r in test if r['method']=='joint_ppo' and r['checkpoint_kind']=='selected']
    pooled=aggregate(selected)
    edd=aggregate(groups[('edd',None,None)])
    trends=[]
    for seed in seeds:
        data=sorted((r for r in train if r['training_seed']==seed),key=lambda r:r['episode'])
        selection=json.loads((root/f'seed_{seed}'/'selection.json').read_text(encoding='utf-8'))
        trends.append({'seed':seed,'selected_episode':selection['episode'],
                       'first5_mean_return':mean(r['return'] for r in data[:5]),
                       'last5_mean_return':mean(r['return'] for r in data[-5:]),
                       'first5_on_time_rate':mean(r['delivery']['on_time_rate'] for r in data[:5]),
                       'last5_on_time_rate':mean(r['delivery']['on_time_rate'] for r in data[-5:])})
    report={'title':protocol['title'],'training_episodes':len(train),'validation_schedules':len(validation),
            'logical_test_results':len(test),'unique_test_schedules':len(unique),'independent_test_instances':len(protocol['test_data_seeds']),
            'orders_per_test_instance':3,'all_resource_audits_valid':True,'all_learning_integrity_checks_valid':True,
            'groups':summaries,'selected_equal_seed_mean':pooled,
            'rush_response_change_vs_edd_percent':100*(pooled['mean_expedite_response_minutes']/edd['mean_expedite_response_minutes']-1),
            'training_trends':trends,
            'conclusion':'Training and resource validation completed; no delivery or expedite advantage over EDD demonstrated.',
            'limitations':['Four independent synthetic instances, not 36 independent tests',
                           'Selected and last can share a schedule; logical labels are retained and not treated as independent',
                           'One unit/order and common route; no full 21-unit order study, empirical BOM, AGV or energy study',
                           'No single implementation fault or effective repair is established by this summary']}
    (root/'analysis_summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# 首轮订单级联合训练结果', '', protocol['title'], '',
           '结论：训练完成，资源约束检查通过，但当前策略未达到交期保护目标，也未优于EDD。', '',
           f'3个训练seed × 30回合 = {len(train)}回合；固定验证{len(validation)}条；独立测试{len(test)}条逻辑结果，对应{len(unique)}个不同排程。',
           '独立数据实例只有4个，每例3个订单。跨模型重复实例和选模/末回合标签不作为额外独立样本。', '',
           '|方法/模型|准时订单率|平均每实例总拖期（有效分钟）|平均加急响应总时间（有效分钟）|',
           '|---|---:|---:|---:|']
    names={'normal_first':'普通订单优先','edd':'EDD','rush_first':'加急优先'}
    for r in summaries:
        if r['method']=='joint_ppo' and r['checkpoint_kind']!='selected':continue
        name=names.get(r['method'],f"联合PPO seed{r['training_seed']}（验证集选模）")
        lines.append(f"|{name}|{100*r['on_time_rate']:.1f}%|{r['mean_total_tardiness_minutes']:.1f}|{r['mean_expedite_response_minutes']:.1f}|")
    lines+= [f"|联合PPO三个seed均值|{100*pooled['on_time_rate']:.1f}%|{pooled['mean_total_tardiness_minutes']:.1f}|{pooled['mean_expedite_response_minutes']:.1f}|", '',
            '## 完整性与选模', '',
            '90回合的任务actor、工人actor和critic均有参数更新；联合概率回放误差均在预定阈值内；训练、验证和测试资源审计全部通过。资源可行不等于交期达标。', '',
            '验证集选中的回合分别为620→30、621→30、622→25。末回合结果也完整保留：622第30回合测试准时率50.0%，不能只报告其第25回合66.7%的结果而隐去末回合。', '',
            f"选模结果的跨seed平均加急响应比EDD慢{report['rush_response_change_vs_edd_percent']:.1f}%。加急优先规则响应更快，但四个测试实例各有一个订单延期，不符合所有订单交期优先的目标。", '',
            '## 证据支持的判断与下一步', '',
            '同一环境和同一测试实例下，EDD与普通订单优先均能全单准时，说明当前已测场景存在可行排程；不能把学习模型延期直接归因于产能不足。', '',
            '当前只确认策略表现不足，尚未确认单一代码错误。建议固定现有模型，配对记录普通订单决策、WAIT使用及工人组合与EDD的差异，区分任务排序与工人效率选择的贡献，再决定单因素改动；不直接追加训练回合。', '',
            '## 范围', '',
            '这是模板派生的合成场景：每单1件、共路线、165道工序。个人效率、缺勤、到达时点和交期均明确标记为仿真，非真实工业交付验证。未覆盖原21件完整规模、实测BOM、AGV或能耗。', '',
            '原始训练、验证、测试及失败恢复证据保留，分析不改写原结果。']
    (root/'结果分析.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('groups','training_trends','limitations')},ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('run_dir');args=parser.parse_args();analyze(args.run_dir)
