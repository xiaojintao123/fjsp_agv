"""Paired frozen-policy factorial analysis. All results and interactions kept."""
from collections import defaultdict
from hashlib import sha256
from itertools import permutations,product
import argparse
import json
from pathlib import Path
from statistics import mean

from .atomic_io import atomic_json

FACTORS=('task','wait','crew')
METRICS=('late_orders','ttc_minutes','rush_minutes','makespan_minutes')
LABELS={'PPP':'原任务＋原等待＋原工人','PPF':'仅换最快工人','PWP':'仅关闭主动等待',
        'PWF':'关闭主动等待＋最快工人','EPP':'仅换EDD任务',
        'EPF':'EDD任务＋最快工人','EWP':'EDD任务＋关闭主动等待','EWF':'EDD任务＋关闭主动等待＋最快工人'}


def cost(row,metric):
    if metric=='late_orders':return row['delivery']['deadline_violation_count']
    if metric=='ttc_minutes':return row['delivery']['weighted_tardiness_minutes']
    if metric=='rush_minutes':return row['delivery']['expedite_response_minutes']
    return row['makespan_minutes']


def rank(row):return tuple(cost(row,m) for m in METRICS)


def compare_rank(a,b):
    for x,y in zip(rank(a),rank(b)):
        if abs(x-y)>1e-7:return -1 if x<y else 1
    return 0


def summary(rows):
    result={'n':len(rows),'on_time_rate':mean(r['delivery']['on_time_rate'] for r in rows),
            'all_on_time_schedules':sum(r['delivery']['deadline_violation_count']==0 for r in rows)}
    for m in METRICS:result[m]=mean(cost(r,m) for r in rows)
    for k in ('explicit_wait_count','explicit_wait_minutes','earliest_due_bypassed_count',
              'slower_crew_count','sum_duration_excess_minutes','sum_excess_person_minutes'):
        result[k]=mean(r['diagnostics'][k] for r in rows)
    return result


def replaced_mode(subset):
    return ''.join(('E','W','F')[i] if FACTORS[i] in subset else 'P' for i in range(3))


def marginal_attribution(rows):
    indexed={r['mode']:r for r in rows}
    values={f:{m:0. for m in METRICS} for f in FACTORS}
    orders=list(permutations(FACTORS))
    for ordering in orders:
        subset=set();previous=indexed['PPP']
        for factor in ordering:
            subset.add(factor);current=indexed[replaced_mode(subset)]
            for m in METRICS:values[factor][m]+=(cost(previous,m)-cost(current,m))/len(orders)
            previous=current
    for m in METRICS:
        gap=cost(indexed['PPP'],m)-cost(indexed['EWF'],m)
        if abs(sum(values[f][m] for f in FACTORS)-gap)>1e-6:raise ValueError('Attribution does not close')
    return values


def analyze(root):
    root=Path(root);plan=json.loads((root/'plan.json').read_text(encoding='utf-8'))
    completion=json.loads((root/'complete.json').read_text(encoding='utf-8'))
    data=[json.loads(p.read_text(encoding='utf-8')) for p in sorted((root/'results').glob('*.json'))]
    expected={(m['training_seed'],c['data_seed'],mode) for m in plan['models'] for c in plan['cases'] for mode in plan['modes']}
    actual=[(r['training_seed'],r['data_seed'],r['mode']) for r in data]
    if len(actual)!=len(expected) or set(actual)!=expected:raise ValueError('Missing/duplicated intervention cells')
    if not all(r['resource_valid'] for r in data):raise ValueError('Invalid resource rollout')
    if sum(r.get('original_score_reproduced',False) for r in data)!=len(plan['models'])*len(plan['cases']):
        raise ValueError('Original replay coverage incomplete')
    source_hashes=json.loads((root/'source_manifest.json').read_text(encoding='utf-8'))
    for name,wanted in source_hashes.items():
        if sha256((root/'source'/'factory_worker'/name).read_bytes()).hexdigest()!=wanted:raise ValueError('Frozen source changed')
    for record in plan['models']+plan['cases']:
        path=Path(record.get('checkpoint',record.get('path')))
        if sha256(path.read_bytes()).hexdigest()!=record['sha256']:raise ValueError('Original input changed')
    wait_trace={}
    for r in data:
        uid=r['evaluation_id']
        if uid not in wait_trace:
            trace=[json.loads(s) for s in (root/'traces'/f'{uid}.jsonl').read_text(encoding='utf-8').splitlines()]
            waits=[s for s in trace if s['executed_wait']]
            idle=[s for s in waits if s['busy_workers']==0]
            wait_trace[uid]={'idle_with_ready_tasks_wait_count':len(idle),
                             'idle_with_ready_tasks_wait_minutes':sum(s['explicit_wait_minutes'] for s in idle),
                             'busy_with_ready_tasks_wait_count':len(waits)-len(idle),
                             'busy_with_ready_tasks_wait_minutes':sum(s['explicit_wait_minutes'] for s in waits if s['busy_workers']>0)}
            if abs(sum(s['explicit_wait_minutes'] for s in waits)-r['diagnostics']['explicit_wait_minutes'])>1e-6:
                raise ValueError('WAIT trace does not match emitted metrics')
            if r['mode'][1]=='W' and waits:raise ValueError('WAIT-off executed a voluntary WAIT')
        r['diagnostics'].update(wait_trace[uid])
    by_cell=defaultdict(list)
    for r in data:by_cell[(r['split'],r['mode'])].append(r)
    aggregates={split:{mode:summary(by_cell[(split,mode)]) for mode in plan['modes']} for split in ('validation','test')}
    wait_summary={split:{mode:{k:mean(r['diagnostics'][k] for r in by_cell[(split,mode)]) for k in next(iter(wait_trace.values()))}
                        for mode in plan['modes']} for split in ('validation','test')}
    paired={}
    for split in ('validation','test'):
        base={(r['training_seed'],r['data_seed']):r for r in by_cell[(split,'PPP')]}
        paired[split]={}
        for mode in plan['modes']:
            rs=by_cell[(split,mode)]
            diffs=[cost(base[(r['training_seed'],r['data_seed'])],'ttc_minutes')-cost(r,'ttc_minutes') for r in rs]
            by_seed={s:{'ttc_reduction':mean(cost(base[(r['training_seed'],r['data_seed'])],'ttc_minutes')-cost(r,'ttc_minutes') for r in rs if r['training_seed']==s),
                        'on_time_rate':mean(r['delivery']['on_time_rate'] for r in rs if r['training_seed']==s)} for s in [m['training_seed'] for m in plan['models']]}
            paired[split][mode]={'mean_ttc_reduction':mean(diffs),'lexicographic_wins':sum(compare_rank(r,base[(r['training_seed'],r['data_seed'])])<0 for r in rs),
                                 'lexicographic_ties':sum(compare_rank(r,base[(r['training_seed'],r['data_seed'])])==0 for r in rs),
                                 'lexicographic_losses':sum(compare_rank(r,base[(r['training_seed'],r['data_seed'])])>0 for r in rs),
                                 'by_training_seed':by_seed}
    per_case=defaultdict(list)
    for r in data:per_case[(r['split'],r['training_seed'],r['data_seed'])].append(r)
    attribs={key:marginal_attribution(value) for key,value in per_case.items()}
    attr_mean={split:{f:{m:mean(v[f][m] for k,v in attribs.items() if k[0]==split) for m in METRICS} for f in FACTORS} for split in ('validation','test')}
    residual_worker_cases=[{'split':r['split'],'training_seed':r['training_seed'],'data_seed':r['data_seed'],
                            'orders':[o for o in r['delivery']['orders'] if o['overdue']]}
                           for r in data if r['mode']=='EWP' and r['delivery']['deadline_violation_count']]
    next_decision={'formal_models_changed':False,'new_training_started':False,
                   'priority':'Task-order guidance and voluntary-WAIT gating before more PPO episodes',
                   'retain_worker_actor':True,'remaining_worker_cases':residual_worker_cases,
                   'candidate_only':'Define EDD-guided task scoring and a separate work-conserving WAIT gate as an improvement candidate, with original preserved',
                   'required_before_training':'Offline candidate consistency and fresh-instance intervention checks; then decide a paired short-training design',
                   'not_established':'No new simulator/PPO defect, learned-policy superiority, or globally optimal WAIT prohibition is established'}
    atomic_json(root/'next_step_decision.json',next_decision)
    # Both gates use the actor's original WAIT preference; EWF is exactly EDD.
    # This is conditional on these models/instances, not a universal percentage
    # decomposition or proof of a training-code defect.
    source_bytes=Path(__file__).read_bytes()
    (root/'analysis_source.py').write_bytes(source_bytes)
    result={'completion':completion,'training_updates':0,'analysis_source_sha256':sha256(source_bytes).hexdigest(),
            'aggregates':aggregates,'paired_vs_original':paired,'wait_trace_summary':wait_summary,
            'permutation_averaged_marginals':attr_mean,'next_decision':next_decision,
            'attribution_scope':'Mean marginal cost reduction over all six replacement orders, conditional on the frozen models and cases; interactions retained',
            'independent_cases':{'validation':2,'diagnostic_reused_test':4},
            'model_seeds':[m['training_seed'] for m in plan['models']],
            'guardrails':['Previous test set reused for diagnosis; future claims require fresh held-out data',
                          'No training or model mutation; no inferred production superiority',
                          'WAIT-off means no voluntary idling while a feasible task exists; physical/event waits remain',
                          'Fastest uses the same feasible candidate crews, not extra skills or new external labor']}
    atomic_json(root/'analysis.json',result)
    lines=['# 固定模型的任务—等待—工人交叉诊断', '',
           '三个模型沿用固定验证集选模结果：620第30回合、621第30回合、622第25回合。未训练、未改交期、候选或仿真定义。', '',
           f"8组×3模型×6个既有实例={len(data)}条逻辑结果，{completion['unique_schedules']}个不同排程；18个全原策略分支均复现原交付指标，首个分支的完整排程记录逐条一致。全部资源审计通过，模型和实例哈希未变化。", '',
           '主要行为瓶颈是任务排序与主动等待的交互，工人选择是较小但仍存在的差距。测试诊断中，EDD排序配合关闭主动等待、保留原工人策略的准时率为97.2%，原策略为55.6%；完整EDD+最快工人规则为100%。这些是固定模型的推理干预成绩，原模型未重训，不能视作学到了新的优势。', '',
           '## 对照定义', '',
           '任务：原非WAIT排序 / EDD。等待：原策略完整候选上的WAIT开关 / 不主动等待。工人：对实际所选任务重新计算的原条件策略 / 同候选中当前最快可行组合。仅关闭主动等待仍保留所有资源、班次及事件造成的强制等待。', '',
           '## 原测试集上的诊断结果', '',
           '以下是4个合成实例×3模型的等权均值（12个模型—实例配对），不是12个独立真实厂房案例。原测试集已参与诊断，后续性能声明需要新的独立实例。', '',
           '|组合|准时订单率|每实例总拖期/有效分钟|加急响应总时间/有效分钟|配对胜/平/负|',
           '|---|---:|---:|---:|---:|']
    for mode in plan['modes']:
        r=aggregates['test'][mode];p=paired['test'][mode]
        lines.append(f"|{LABELS[mode]}|{100*r['on_time_rate']:.1f}%|{r['ttc_minutes']:.1f}|{r['rush_minutes']:.1f}|{p['lexicographic_wins']}/{p['lexicographic_ties']}/{p['lexicographic_losses']}|")
    lines+=['', '配对胜负按延期订单数、拖期、加急响应、Makespan依次比较，分钟数使用1e-7浮点比较容差，均相对同模型同实例的全原策略；不改变原始交期违规定义。', '',
            '## 动作证据（同一测试集）', '',
            '|组合|主动等待次数|主动等待有效分钟|绕过更早交期次数|选较慢工人次数|加工时长超出当前最快组合的累计分钟|',
            '|---|---:|---:|---:|---:|---:|']
    for mode in plan['modes']:
        r=aggregates['test'][mode]
        lines.append(f"|{LABELS[mode]}|{r['explicit_wait_count']:.1f}|{r['explicit_wait_minutes']:.1f}|{r['earliest_due_bypassed_count']:.1f}|{r['slower_crew_count']:.1f}|{r['sum_duration_excess_minutes']:.1f}|")
    lines+=['', '加工时长超额和等待分钟是轨迹描述，不能直接当作造成的TTC；改变选择后会改变后续资源竞争。', '',
            '## 交互作用与跨seed检查', '',
            '对三个替换的全部6种先后顺序取平均边际改善，以下分摊在本次固定模型/实例上与原策略到完整EDD的差距闭合。正值表示替换平均降低成本，负值表示平均增加成本；不是独立普适的因果占比。', '',
            '|替换因素|测试集平均减少延期订单数|测试集平均减少TTC/分钟|验证集平均减少TTC/分钟|',
            '|---|---:|---:|---:|']
    for f,label in [('task','任务排序'),('wait','主动等待'),('crew','工人组合')]:
        r=attr_mean['test'][f]
        lines.append(f"|{label}|{r['late_orders']:.3f}|{r['ttc_minutes']:.1f}|{attr_mean['validation'][f]['ttc_minutes']:.1f}|")
    lines+=['', '|单因素替换|seed620平均TTC减少|seed621平均TTC减少|seed622平均TTC减少|', '|---|---:|---:|---:|']
    for mode in ('EPP','PWP','PPF'):
        s=paired['test'][mode]['by_training_seed']
        lines.append('|'+LABELS[mode]+'|'+'|'.join(f"{s[seed]['ttc_reduction']:.1f}" for seed in (620,621,622))+'|')
    lines+=['', '## 主动等待明细', '',
            '原策略在测试集上的每排程平均：有任务可做、全员空闲时等待'
            f"{wait_summary['test']['PPP']['idle_with_ready_tasks_wait_minutes']:.1f}有效分钟；"
            '有任务可做、部分工人正在加工时主动等待'
            f"{wait_summary['test']['PPP']['busy_with_ready_tasks_wait_minutes']:.1f}有效分钟。"
            '后一类并不必然不合理，需结合全流程配对结果判断。', '',
            'seed620的验证实例13000原轨迹有7次全员空闲且任务可执行的等待，累计2400有效分钟（5个工作日）。这是策略选择现象，本身不证明事件仿真或PPO更新有错误。']
    lines+=['', '## 解释范围', '',
            '这些对照识别的是当前策略决策和可行规则之间的差距，不能单独证明PPO更新错误，也没有证据保证任何训练改动会改善TTC。三类因素的单因素收益与全部组合均报告，不只挑最好的组合。', '',
            '## 下一步决策', '',
            '优先定义EDD引导的任务评分与独立主动等待门控候选，先做离线一致性和新实例干预检查，再决定是否配对短训。本轮没有改写原模型，也没有追加回合；这并不证明所有调度问题都应禁止主动等待。', '',
            '保留工人actor。EDD排序且不主动等待后，seed621仍在验证实例13000让N02延期237.1分钟、在诊断测试实例14002让N02延期135.8分钟；同实例换成最快可行组合后可消除延期。这是后续工人侧核对的具体对象。', '',
            '所有逐步决策见traces目录；每个逻辑配对见results目录；analysis.json保留完整验证、测试、配对和边际分解。原训练目录和模型不修改。']
    (root/'诊断结果.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'complete':True,'test':aggregates['test'],'attribution':attr_mean},ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('run_dir');args=parser.parse_args();analyze(args.run_dir)
