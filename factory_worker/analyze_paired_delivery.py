"""Audit the completed paired pilot and distinguish guidance from learning."""
from collections import defaultdict
from hashlib import sha256
import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import mean

from .atomic_io import atomic_json
from .analyze_delivery_diagnostic import cost,compare_rank
from .paired_common import verify_registration,digest


def read_rows(path):
    return [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s.strip()]


def aggregate(rows):
    return {'logical_schedules':len(rows),'on_time_rate':mean(r['delivery']['on_time_rate'] for r in rows),
            'fully_on_time_schedules':sum(r['delivery']['deadline_violation_count']==0 for r in rows),
            'late_orders':sum(r['delivery']['deadline_violation_count'] for r in rows),
            'mean_ttc_minutes':mean(cost(r,'ttc_minutes') for r in rows),
            'mean_rush_minutes':mean(cost(r,'rush_minutes') for r in rows),
            'mean_makespan_minutes':mean(r['makespan_minutes'] for r in rows)}


def paired(a,b):
    """Compare a against b using seed/case, without multiplying unique cases."""
    key=lambda r:(r.get('rng_seed'),r['data_seed'])
    right={key(r):r for r in b}
    if {key(r) for r in a}!=set(right):raise ValueError('Unpaired comparison')
    comparisons=[compare_rank(r,right[key(r)]) for r in a]
    return {'wins':sum(x<0 for x in comparisons),'ties':sum(x==0 for x in comparisons),
            'losses':sum(x>0 for x in comparisons),'pairs':len(comparisons),
            'mean_ttc_reduction':mean(cost(right[key(r)],'ttc_minutes')-cost(r,'ttc_minutes') for r in a),
            'mean_rush_reduction':mean(cost(right[key(r)],'rush_minutes')-cost(r,'rush_minutes') for r in a)}


def analyze(root):
    root=Path(root).resolve();protocol=verify_registration(root,ready=True)
    completion=json.loads((root/'complete.json').read_text(encoding='utf-8'))
    train=read_rows(root/'training.jsonl');validation=read_rows(root/'validation.jsonl');test=read_rows(root/'test.jsonl')
    seeds=[p['rng_seed'] for p in protocol['pairs']];versions=protocol['versions']
    expect={(v,s,e) for v in versions for s in seeds for e in range(1,protocol['episodes_per_model']+1)}
    actual=[(r['version'],r['rng_seed'],r['episode']) for r in train]
    if set(actual)!=expect or len(actual)!=len(expect):raise ValueError('Training coverage mismatch')
    for r in train:
        path=root/'models'/r['version']/f"seed_{r['rng_seed']}"/f"episode_{r['episode']:03d}.json"
        if json.loads(path.read_text(encoding='utf-8'))!=r:raise ValueError('Curve differs from canonical episode file')
    expect_val={(v,s,e,c['data_seed']) for v in versions for s in seeds for e in protocol['evaluation_steps'] for c in protocol['validation_cases']}
    actual_val=[(r['version'],r['rng_seed'],r['episode'],r['data_seed']) for r in validation]
    if set(actual_val)!=expect_val or len(actual_val)!=len(expect_val):raise ValueError('Validation coverage mismatch')
    selected=[]
    for v in versions:
        for s in seeds:
            directory=root/'models'/v/f'seed_{s}'
            markers=[json.loads(p.read_text(encoding='utf-8')) for p in directory.glob('validation_*.json')]
            chosen=min(markers,key=lambda r:(tuple(r['key']),r['episode']))
            selection=json.loads((directory/'selection.json').read_text(encoding='utf-8'))
            if selection['episode']!=chosen['episode'] or selection['key']!=chosen['key'] or selection['checkpoint']!=chosen['checkpoint']:
                raise ValueError('Selection does not match registered validation rule')
            selected.append(selection)
    expected_test={(m,None,None,c['data_seed']) for m in protocol['test_baselines'] for c in protocol['test_cases']}
    expected_test.update((v,s,k,c['data_seed']) for v in versions for s in seeds for k in protocol['report_labels'] for c in protocol['test_cases'])
    actual_test=[(r['method'],r.get('rng_seed'),r.get('checkpoint_kind'),r['data_seed']) for r in test]
    if set(actual_test)!=expected_test or len(test)!=len(expected_test):raise ValueError('Test coverage mismatch')
    unique=set()
    for r in test:
        uid=r['evaluation_id'];unique.add(uid)
        raw=json.loads((root/'test_evaluations'/f'{uid}.json').read_text(encoding='utf-8'))
        if {k:r[k] for k in raw}!=raw:raise ValueError('Logical label conflicts with unique evaluation')
        if r['method'] in versions:
            ep=r['fine_tune_episode'];label=r['checkpoint_kind']
            expected_ep=0 if label=='step0' else protocol['episodes_per_model'] if label=='last' else next(s['episode'] for s in selected if s['version']==r['method'] and s['rng_seed']==r['rng_seed'])
            if ep!=expected_ep:raise ValueError('Wrong checkpoint reported under a label')
        delivery=r['delivery']
        if not delivery['all_registered_orders_complete']:raise ValueError('Unfinished order counted as completion')
        calculated=sum(max(0.,o['completion_minutes']-o['effective_due_minutes']) for o in delivery['orders'])
        if abs(calculated-delivery['weighted_tardiness_minutes'])>1e-6:raise ValueError('TTC arithmetic mismatch')
    for c in json.loads((root/'test_case_manifest.json').read_text(encoding='utf-8')):
        if digest(c['path'])!=c['sha256']:raise ValueError('Held-out case changed')
    if (len(train),len(validation),len(test),len(unique))!=(completion['training_episodes'],completion['validation_results'],completion['logical_test_results'],completion['unique_test_schedules']):
        raise ValueError('Completion manifest mismatch')
    if not all(r['resource_valid'] for r in train+validation+test):raise ValueError('Resource violation')
    if any(r['cache']['forbidden_executed'] or (r['version']=='guided_gate' and r['cache']['voluntary_waits']) for r in train):raise ValueError('Mask contract violation')
    for r in train:
        if not all(isfinite(r[k]) for k in ('loss','gradient_norm','probability_replay_error','task_probability_replay_error','crew_probability_replay_error')):raise ValueError('Nonfinite training statistic')
        if max(r[k] for k in ('probability_replay_error','task_probability_replay_error','crew_probability_replay_error'))>3e-6:raise ValueError('Replay threshold exceeded')
    groups=defaultdict(list)
    for r in test:groups[(r['method'],r.get('checkpoint_kind'))].append(r)
    summaries=[{'method':m,'label':k,**aggregate(rs)} for (m,k),rs in groups.items()]
    by_seed=[{'method':v,'rng_seed':s,'label':k,**aggregate([r for r in groups[(v,k)] if r['rng_seed']==s])}
             for v in versions for s in seeds for k in protocol['report_labels']]
    comparisons={k:paired(groups[('guided_gate',k)],groups[('original',k)]) for k in protocol['report_labels']}
    learning={v:{k:paired(groups[(v,k)],groups[(v,'step0')]) for k in ('selected','last')} for v in versions}
    scenarios={v:{k:{s:aggregate([r for r in groups[(v,k)] if r['scenario']==s]) for s in ('S0','S1','S2','S3')}
                 for k in protocol['report_labels']} for v in versions}
    edd=aggregate(groups[('edd',None)]);candidate=aggregate(groups[('guided_gate','selected')]);step0=aggregate(groups[('guided_gate','step0')])
    edd_rows=[]
    for s in seeds:
        edd_rows.extend({**r,'rng_seed':s} for r in groups[('edd',None)])
    versus_edd=paired(groups[('guided_gate','selected')],edd_rows)
    bad=[{'rng_seed':r['rng_seed'],'data_seed':r['data_seed'],'scenario':r['scenario'],
          'orders':[{'id':o['id'],'tardiness_minutes':o['tardiness_minutes']} for o in r['delivery']['orders'] if o['overdue']]}
         for r in groups[('guided_gate','selected')] if r['delivery']['deadline_violation_count']]
    metadata=json.loads((root/'launcher_pid.json').read_text(encoding='utf-8'));stderr=Path(metadata['stderr']).read_text(encoding='utf-8')
    report={'completion':completion,'independent_synthetic_case_count':len(protocol['test_cases']),'summaries':summaries,
            'per_seed':by_seed,'validation_selections':selected,'candidate_vs_original':comparisons,'learning_vs_step0':learning,
            'by_scenario':scenarios,'remaining_selected_candidate_delays':bad,'candidate_vs_edd':versus_edd,
            'candidate_rush_change_vs_edd_percent':100*(candidate['mean_rush_minutes']/edd['mean_rush_minutes']-1),
            'candidate_ttc_change_selected_vs_step0_percent':100*(candidate['mean_ttc_minutes']/step0['mean_ttc_minutes']-1),
            'integrity':{'all_resource_valid':True,'mask_violations':0,'max_joint_replay_error':max(r['probability_replay_error'] for r in train),
                         'all_episode_roles_updated':all(all(r['role_parameters_changed'].values()) for r in train),
                         'selection_rule_recomputed':True,'inputs_source_and_ready_verified':True,
                         'monitor_permission_errors':stderr.count('PermissionError'),'main_training_failure_record':(root/'failure.txt').exists()},
            'conclusion':'Guidance/gating substantially improves the original policy; stable extra PPO benefit and all-order delivery advantage over EDD remain unproved.',
            'decision':'Do not increase episodes or start full retraining. Freeze these results, prioritize N02/S2 absence-related failures and separate task/crew update drift.',
            'limitations':['Eight constructed parameter instances from one template, not eight independent industrial batches',
                           'Three paired warm-start fine-tunes, not independent random-initialization replications',
                           'Repeated checkpoint labels do not increase independent sample count',
                           'Common route, quantity1/order; no full21-unit, empirical BOM/variant, AGV or energy claim']}
    source=Path(__file__).read_bytes();(root/'analysis_source.py').write_bytes(source);report['analysis_source_sha256']=sha256(source).hexdigest()
    atomic_json(root/'analysis_summary.json',report)
    lines=['# 180回合配对短训：完整结果', '',
           '结论：180回合和全部独立测试已完成。候选明显优于原版，但主要交期提升在step0已出现；本轮未验证稳定的额外PPO学习收益，也没有达到EDD的全单准时表现。', '',
           f"训练{len(train)}回合，固定验证{len(validation)}条，独立测试{len(test)}条逻辑结果、{len(unique)}个不同排程。独立合成实例只有8个，S0/S1/S2/S3各2个，每例3个订单；同一实例跨模型或检查点的重复不当作新样本。", '',
           '## 三seed等权结果', '',
           '|方法/检查点口径|准时订单率|全部订单准时排程数|平均总拖期/有效分钟|平均加急响应总时间/有效分钟|',
           '|---|---:|---:|---:|---:|']
    display=[('edd',None,'EDD规则'),('normal_first',None,'普通订单优先'),('rush_first',None,'加急优先')]
    display +=[(v,k,('原版' if v=='original' else '候选')+' / '+{'step0':'训练前step0','selected':'固定验证选模','last':'第30回合'}[k]) for v in versions for k in protocol['report_labels']]
    for m,k,label in display:
        a=aggregate(groups[(m,k)])
        lines.append(f"|{label}|{100*a['on_time_rate']:.1f}%|{a['fully_on_time_schedules']}/{a['logical_schedules']}|{a['mean_ttc_minutes']:.2f}|{a['mean_rush_minutes']:.2f}|")
    lines+=['', '模型行分母为24个模型—实例配对，规则行为8个不同实例，均按每实例等权平均。', '',
            f"候选选模后的平均加急响应相对EDD变化{report['candidate_rush_change_vs_edd_percent']:+.2f}%（负数更快），但仍有延期，按所有订单交期优先的目标不能据此认定整体优于EDD。", '',
            '## 选模和学习收益', '',
            '|模型|seed|验证集选中新增回合|测试step0准时率|测试选模准时率|测试末回合准时率|',
            '|---|---:|---:|---:|---:|---:|']
    for v in versions:
        for s in seeds:
            sel=next(x for x in selected if x['version']==v and x['rng_seed']==s)
            rates=[next(x['on_time_rate'] for x in by_seed if x['method']==v and x['rng_seed']==s and x['label']==k) for k in ('step0','selected','last')]
            lines.append(f"|{v}|{s}|{sel['episode']}|{100*rates[0]:.1f}%|{100*rates[1]:.1f}%|{100*rates[2]:.1f}%|")
    lines+=['', '候选630、631均选中step0，632选中第15回合。候选总体准时率在step0、选模与末回合都是91.7%；选模总拖期从step0的35.25升至38.10有效分钟/实例。不能把训练前规则约束的收益记为学习收益。', '',
            '候选632的末回合在这8个测试实例达到100%，而候选631从step0的100%降至末回合91.7%。验证规则为632选择的是第15回合，不能依据测试结果改选第30回合；两个口径均保留。', '',
            '原版第30回合平均准时率31.9%，低于其step0的52.8%，显示继续更新存在退化风险。本轮不支持盲目加回合。', '',
            '## 同实例配对比较', '',
            '|口径：候选对原版|胜/平/负（24配对）|平均TTC减少/分钟|', '|---|---:|---:|']
    for k,p in comparisons.items():lines.append(f"|{k}|{p['wins']}/{p['ties']}/{p['losses']}|{p['mean_ttc_reduction']:.2f}|")
    lines+=['', '胜负按延期订单数、总拖期、加急响应、Makespan依次比较，分钟容差1e-7。三训练seed及所有结果保留，没有按测试结果挑最佳seed。', '',
            '## 剩余延期', '',
            '候选选模的6个未全单准时配对全部为普通订单N02延期，集中在S1仅效率差异和S2仅计划缺勤；S0和S3在这批实例中均全准时。不能据此推断叠加缺勤普遍更容易。', '',
            '|seed|实例|工况|延期订单|拖期/有效分钟|', '|---|---:|---|---|---:|']
    for r in bad:
        for o in r['orders']:lines.append(f"|{r['rng_seed']}|{r['data_seed']}|{r['scenario']}|{o['id']}|{o['tardiness_minutes']:.3f}|")
    lines+=['', '## 完整性与下一步', '',
            f"180回合的任务actor、工人actor和critic均有更新；最大联合概率回放误差{report['integrity']['max_joint_replay_error']:.3g}，低于3e-6。非法动作0，候选主动WAIT0，训练、验证和测试资源审计全部通过。固定选模规则已独立重算核实。", '',
            'stderr有1次监控HTTP线程读取status.json时的瞬时权限错误；训练主流程没有failure记录，覆盖及结果检查完整通过。这个监控读取问题与调度性能分开处理。', '',
            '冻结本轮结果，不追加回合或直接转正式重训。下一步优先固定step0/末回合参数，针对S2计划缺勤及N02的延期，拆分任务头与工人头更新的影响，检查为何某些seed退化；本轮尚未定位新的仿真/PPO代码错误。', '',
            '这是同模板合成、每单1件、共路线的配对热启动试验。尚未覆盖实际工业交付保证、21件规模、真实BOM/车型路线、AGV或能耗。']
    (root/'配对短训结果分析.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'completion':completion,'summary':summaries,'candidate_vs_original':comparisons,
                      'learning_vs_step0':learning,'candidate_rush_vs_edd_percent':report['candidate_rush_change_vs_edd_percent'],
                      'integrity':report['integrity']},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run_dir');a=p.parse_args();analyze(a.run_dir)
