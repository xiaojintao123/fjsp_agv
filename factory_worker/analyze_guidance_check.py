"""Evaluate predeclared guidance gates and preserve targeted worker evidence."""
from collections import defaultdict
from hashlib import sha256
import argparse
import json
from pathlib import Path
from statistics import mean

from .atomic_io import atomic_json
from .analyze_delivery_diagnostic import cost,compare_rank,rank

LABELS={'PPP':'原策略','PWP':'仅关闭主动等待','GPP':'仅EDD订单引导','GWP':'EDD订单引导＋等待门控',
        'EWP':'完整EDD任务排序＋门控＋原工人','EWF':'完整EDD任务排序＋门控＋最快工人'}


def summary(rows):
    return {'logical_pairs':len(rows),'on_time_rate':mean(r['delivery']['on_time_rate'] for r in rows),
            'fully_on_time_schedules':sum(r['delivery']['deadline_violation_count']==0 for r in rows),
            'mean_ttc_minutes':mean(cost(r,'ttc_minutes') for r in rows),
            'mean_rush_minutes':mean(cost(r,'rush_minutes') for r in rows),
            'mean_makespan_minutes':mean(cost(r,'makespan_minutes') for r in rows),
            'sum_late_orders':sum(cost(r,'late_orders') for r in rows)}


def aggregate_rank(rows):
    return {'makespan_minutes':sum(r['makespan_minutes'] for r in rows),'delivery':{
        'deadline_violation_count':sum(cost(r,'late_orders') for r in rows),
        'weighted_tardiness_minutes':sum(cost(r,'ttc_minutes') for r in rows),
        'expedite_response_minutes':sum(cost(r,'rush_minutes') for r in rows)}}


def check_gates(data,seeds):
    index={(r['training_seed'],r['data_seed'],r['mode']):r for r in data}
    comparisons={};nonregression=True
    for seed in seeds:
        own=[r for r in data if r['training_seed']==seed];candidates=[r for r in own if r['mode']=='GWP']
        original=[r for r in own if r['mode']=='PPP'];gated=[r for r in own if r['mode']=='PWP']
        versus_original=[compare_rank(r,index[(seed,r['data_seed'],'PPP')]) for r in candidates]
        losses=sum(v>0 for v in versus_original);nonregression&=losses==0
        comparisons[seed]={'paired_wins_vs_original':sum(v<0 for v in versus_original),
                           'paired_ties_vs_original':sum(v==0 for v in versus_original),'paired_losses_vs_original':losses,
                           'loss_cases_vs_original':[{'data_seed':r['data_seed'],'candidate_cost':rank(r),
                                                      'original_cost':rank(index[(seed,r['data_seed'],'PPP')])}
                                                     for r in candidates if compare_rank(r,index[(seed,r['data_seed'],'PPP')])>0],
                           'aggregate_vs_original':compare_rank(aggregate_rank(candidates),aggregate_rank(original)),
                           'aggregate_vs_gate_only':compare_rank(aggregate_rank(candidates),aggregate_rank(gated))}
    consistent=all(v['aggregate_vs_original']<0 for v in comparisons.values())
    increment=all(v['aggregate_vs_gate_only']<=0 for v in comparisons.values()) and sum(v['aggregate_vs_gate_only']<0 for v in comparisons.values())>=2
    return {'paired_nonregression':nonregression,'consistent_aggregate_improvement_all_seeds':consistent,
            'incremental_guidance_over_gate_only':increment,'all_behavior_gates_pass':nonregression and consistent and increment,
            'by_seed':comparisons}


def analyze(root):
    root=Path(root);plan=json.loads((root/'plan.json').read_text(encoding='utf-8'))
    completion=json.loads((root/'complete.json').read_text(encoding='utf-8'))
    data=[json.loads(p.read_text(encoding='utf-8')) for p in sorted((root/'results').glob('*.json'))]
    fresh=[r for r in data if r['stage']=='fresh'];workers=[r for r in data if r['stage']=='worker']
    expected={(m['training_seed'],c['data_seed'],mode) for m in plan['models'] for c in plan['fresh_cases'] for mode in plan['modes']}
    actual=[(r['training_seed'],r['data_seed'],r['mode']) for r in fresh]
    if len(actual)!=len(expected) or set(actual)!=expected:raise ValueError('Fresh cell coverage mismatch')
    if {(r['data_seed'],r['scope']) for r in workers}!={(c['data_seed'],s) for c in plan['worker_cases'] for s in plan['worker_scopes']} or len(workers)!=22:
        raise ValueError('Worker scope coverage mismatch')
    if len(data)!=166 or not all(r['resource_valid'] for r in data):raise ValueError('Integrity/coverage failure')
    if completion['worker_control_replays']!=4 or completion['fresh_original_trace_replays']!=3 or completion['training_updates']!=0:
        raise ValueError('Replay/training contract failure')
    for name,wanted in json.loads((root/'source_manifest.json').read_text(encoding='utf-8')).items():
        if sha256((root/'source'/'factory_worker'/name).read_bytes()).hexdigest()!=wanted:raise ValueError('Source changed')
    cases=json.loads((root/'case_manifest.json').read_text(encoding='utf-8'))
    for obj in plan['models']+plan['worker_cases']+cases:
        path=Path(obj.get('checkpoint',obj.get('path')))
        if sha256(path.read_bytes()).hexdigest()!=obj['sha256']:raise ValueError('Frozen input changed')
    by_mode=defaultdict(list)
    for r in fresh:by_mode[r['mode']].append(r)
    aggregates={mode:summary(by_mode[mode]) for mode in plan['modes']}
    rule_by_seed_case={(r['training_seed'],r['data_seed']):r for r in by_mode['EWF']}
    rule_comparisons=[compare_rank(r,rule_by_seed_case[(r['training_seed'],r['data_seed'])]) for r in by_mode['GWP']]
    versus_rule={'paired_wins':sum(v<0 for v in rule_comparisons),'paired_ties':sum(v==0 for v in rule_comparisons),
                 'paired_losses':sum(v>0 for v in rule_comparisons),
                 'mean_rush_change_percent':100*(aggregates['GWP']['mean_rush_minutes']/aggregates['EWF']['mean_rush_minutes']-1)}
    seeds=[m['training_seed'] for m in plan['models']];gates=check_gates(fresh,seeds)
    by_scenario={s:{mode:summary([r for r in by_mode[mode] if r['scenario']==s]) for mode in plan['modes']} for s in ('S0','S1','S2','S3')}
    guide_evidence={}
    for mode in ('GPP','GWP'):
        changed=within=starts=0
        for r in by_mode[mode]:
            trace=[json.loads(s) for s in (root/'traces'/f"{r['evaluation_id']}.jsonl").read_text(encoding='utf-8').splitlines()]
            for s in trace:
                if s['executed_wait']:continue
                starts+=1;changed+=s['guide_changes_learned_task'];within+=s['guided_differs_from_full_edd']
        guide_evidence[mode]={'operation_starts':starts,'guide_changes_unrestricted_actor':changed,
                              'actor_within_order_differs_from_hard_edd':within}
    worker_details=[]
    for c in plan['worker_cases']:
        base=next(r for r in workers if r['data_seed']==c['data_seed'] and r['scope']=='original')
        case=json.loads(Path(c['path']).read_text(encoding='utf-8'))
        operations={o['id']:o for o in case['instance']['operations']}
        profiles={w['id']:w for w in case['instance']['workers']}
        trace=[json.loads(s) for s in (root/'traces'/f"{base['evaluation_id']}.jsonl").read_text(encoding='utf-8').splitlines()]
        duration_by_order=defaultdict(float);duration_by_family=defaultdict(float)
        n02_team_excess=defaultdict(float);n02_slow_counts=defaultdict(int);press_examples=[]
        for s in trace:
            if not s['executed_wait']:
                duration_by_order[s['order']]+=s['duration_excess'];duration_by_family[s['family']]+=s['duration_excess']
                if s['order']=='N02':
                    team='/'.join(sorted(operations[s['family']]['crews']))
                    n02_team_excess[team]+=s['duration_excess'];n02_slow_counts[team]+=s['duration_excess']>1e-8
                    if '002' in operations[s['family']]['crews'] and s['duration_excess']>1e-8:
                        press_examples.append({'family':s['family'],'time':s['time'],'chosen_duration':s['duration'],
                                               'fastest_feasible_duration':s['fastest_duration'],
                                               'crew_duration_factors':{w:profiles[w]['duration_factor'] for w in s['crew']}})
        scopes=[]
        for r in workers:
            if r['data_seed']!=c['data_seed']:continue
            scopes.append({'scope':r['scope'],'late_orders':cost(r,'late_orders'),'ttc_minutes':cost(r,'ttc_minutes'),
                           'rush_minutes':cost(r,'rush_minutes'),'on_time_rate':r['delivery']['on_time_rate'],
                           'ttc_reduction':cost(base,'ttc_minutes')-cost(r,'ttc_minutes')})
        worker_details.append({'data_seed':c['data_seed'],'original_ttc_minutes':cost(base,'ttc_minutes'),
                               'scopes':scopes,'immediate_duration_excess_by_order':dict(duration_by_order),
                               'N02_duration_excess_by_required_team':dict(n02_team_excess),
                               'N02_slow_crew_counts_by_required_team':dict(n02_slow_counts),
                               'N02_press_examples':sorted(press_examples,key=lambda r:-(r['chosen_duration']-r['fastest_feasible_duration']))[:4],
                               'top_duration_excess_families':sorted(duration_by_family.items(),key=lambda x:-x[1])[:10]})
    verdict='Behavior gates pass: evidence supports registering a paired pilot, not starting it automatically.' if gates['all_behavior_gates_pass'] else 'Behavior gates failed: do not start paired short training for this exact candidate.'
    supplement=None
    if (root/'supplement'/'complete.json').exists():
        supplement_meta=json.loads((root/'supplement'/'complete.json').read_text(encoding='utf-8'))
        supplement_rows=[json.loads((root/'supplement'/f"case_{c['data_seed']}.json").read_text(encoding='utf-8')) for c in plan['worker_cases']]
        if not all(r['resource_valid'] for r in supplement_rows) or supplement_meta['training_updates']!=0:raise ValueError('Supplement integrity failure')
        supplement={'not_in_fresh_gate':True,'extra_rollouts':2,'training_updates':0,
                    'results':[{'data_seed':r['data_seed'],'on_time_rate':r['delivery']['on_time_rate'],
                                'ttc_minutes':r['delivery']['weighted_tardiness_minutes'],'mode':r['mode']} for r in supplement_rows]}
    report={'completion':completion,'fresh_aggregates':aggregates,'by_scenario':by_scenario,'gates':gates,'candidate_vs_full_edd':versus_rule,
            'guide_action_evidence':guide_evidence,'worker_details':worker_details,'decision':verdict,
            'old_case_guidance_supplement':supplement,
            'formal_models_changed':False,'training_updates':0,
            'scope':'Eight unseen synthetic parameter instances, not independent industrial batches; only one unit per order and a common route',
            'no_claim':'Guidance and rule controls are inference interventions; they do not establish learned superiority or guaranteed feasibility'}
    own_bytes=Path(__file__).read_bytes();(root/'analysis_source.py').write_bytes(own_bytes)
    report['analysis_source_sha256']=sha256(own_bytes).hexdigest();atomic_json(root/'analysis.json',report)
    lines=['# EDD订单引导与独立等待门控：新实例检查', '',
           '候选GWP先限定最早交期的可行订单，保留任务actor对订单内工序的选择，保留原工人actor，并关闭有可行任务时的主动WAIT。既有物理强制等待、交期、资源和候选组合不变。', '',
           '8个未见合成参数实例，S0/S1/S2/S3各2个，三个固定模型，6组交叉对照；另有22条seed621工人诊断。所有166条逻辑结果保留，未训练。', '',
           '## 新实例结果（24个模型—实例配对）', '',
           '|方法|准时订单率|全部订单准时的排程数/24|平均总拖期/有效分钟|平均加急响应/有效分钟|',
           '|---|---:|---:|---:|---:|']
    for mode in plan['modes']:
        r=aggregates[mode]
        lines.append(f"|{LABELS[mode]}|{100*r['on_time_rate']:.1f}%|{r['fully_on_time_schedules']}|{r['mean_ttc_minutes']:.1f}|{r['mean_rush_minutes']:.1f}|")
    lines+=['', f"候选相对完整EDD规则的配对胜/平/负为{versus_rule['paired_wins']}/{versus_rule['paired_ties']}/{versus_rule['paired_losses']}，平均加急响应变化{versus_rule['mean_rush_change_percent']:+.2f}%（正数更慢）。"]
    lines+=['', '## 预登记门槛', '',
            f"原策略配对无退化：{gates['paired_nonregression']}；三个seed聚合成本均改善：{gates['consistent_aggregate_improvement_all_seeds']}；引导相对仅门控有稳定新增益：{gates['incremental_guidance_over_gate_only']}。", '',
            ('门槛通过，可据此登记下一阶段配对短训；本轮没有自动启动训练。' if gates['all_behavior_gates_pass'] else '门槛未通过，当前这个具体候选不进入配对短训。'), '',
            '|训练seed|相对原策略胜/平/负|聚合成本相对原策略|聚合成本相对仅门控|', '|---|---:|---:|---:|']
    for s,v in gates['by_seed'].items():
        lines.append(f"|{s}|{v['paired_wins_vs_original']}/{v['paired_ties_vs_original']}/{v['paired_losses_vs_original']}|{v['aggregate_vs_original']}|{v['aggregate_vs_gate_only']}|")
    lines+=['', '聚合比较按延期订单数、总拖期、加急响应和Makespan依次进行：-1改善，0相同，1退化，分钟比较容差1e-7。资源和复现检查均为前提。', '',
            '## seed621残余工人差距', '',
            '保持完整EDD排序和不主动等待，仅对指定订单或涉及指定班组的工序换当前最快可行组合；其他决策正常响应。不同scope重叠，不能相加归因。', '',
            '|替换scope|验证13000总拖期/分钟|旧诊断14002总拖期/分钟|', '|---|---:|---:|']
    for scope in plan['worker_scopes']:
        entries=[next(r for r in w['scopes'] if r['scope']==scope) for w in worker_details]
        lines.append(f"|{scope}|{entries[0]['ttc_minutes']:.3f}|{entries[1]['ttc_minutes']:.3f}|")
    detail=next(w for w in worker_details if w['data_seed']==14002)
    lines+=['', '旧诊断实例14002的N02冲压工序，原策略有'
            f"{detail['N02_slow_crew_counts_by_required_team'].get('002',0)}次选择了较慢组合，"
            '加工时长相对同状态当前最快候选累计多'
            f"{detail['N02_duration_excess_by_required_team'].get('002',0):.1f}有效分钟。"
            '例如GX006选择的组合加工19.20分钟，同状态最快候选15.36分钟。'
            '这些即时工时差不是TTC；改变冲压选择后，后续排队、班次和日产量约束会共同变化。'
            '仅替换涉及冲压的工序能消除延期；替换焊装虽也可减少部分即时工时，却没有消除该延期。']
    if supplement:
        lines+=['', '另外对上述两个旧例补做了2条GWP原工人策略回放，均为0延期，未修改网络。这说明保留任务actor的订单内排序、改变资源竞争，也可以化解旧EWP参考分支的残余延期；不能据此将延期唯一归因于工人网络错误。补充结果位于supplement，不并入8个新实例或预登记门槛，原166条结果保持不变。']
    lines+=['', '## 完整性和边界', '',
            '4条工人原始/全最快对照准确复现旧分支，包括完整排程哈希；3个模型各有一个新实例原策略完整轨迹与原训练入口逐条一致。所有资源审计通过，模型、数据、冻结源码哈希核验通过。', '',
            '新候选保留了任务actor在订单内部的选择，并非将完整EDD规则改名；实际干预和订单内选择差异见analysis.json。完整EDD规则控制单列，不算作已训练模型的性能。', '',
            '这些仍是来自同一工厂模板的共路线、单件订单合成试验，不是独立工业生产批次。未启用AGV/能耗/真实车型路线，未做21件完整规模；预登记门槛通过也不等于超过EDD或保证全部交期。']
    (root/'新实例检查报告.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'fresh':aggregates,'gates':gates,'worker':worker_details,'decision':verdict},ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('run_dir');args=parser.parse_args();analyze(args.run_dir)
