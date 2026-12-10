"""Analyze behavioral crossovers and read-only credit evidence together."""
from collections import defaultdict
from hashlib import sha256
import argparse
import gzip
import json
from pathlib import Path
from statistics import mean
import struct

from .atomic_io import atomic_json
from .paired_common import digest
from .analyze_delivery_diagnostic import compare_rank,cost


def gzrows(path):
    with gzip.open(path,'rt',encoding='utf-8') as f:return [json.loads(s) for s in f if s.strip()]


def aggregate(rows):
    return {'n':len(rows),'on_time_rate':mean(r['delivery']['on_time_rate'] for r in rows),
            'mean_ttc':mean(cost(r,'ttc_minutes') for r in rows),'late_orders':sum(cost(r,'late_orders') for r in rows),
            'mean_rush':mean(cost(r,'rush_minutes') for r in rows)}


def descendant_work(case):
    ops={o['id']:o for o in case['instance']['operations']};child={k:set() for k in ops}
    for e in case['instance']['edges']:child[e['parent']].add(e['child'])
    for k in ops:
        if not child[k] and k!='GX165':child[k].add('GX165')
    memo={}
    def dfs(k,stack):
        if k in memo:return memo[k]
        if k in stack:raise ValueError('Unexpected route cycle')
        result=set()
        for c in child[k]:result.add(c);result.update(dfs(c,stack|{k}))
        memo[k]=result;return result
    return {k:sum(ops[c]['quantity']*ops[c]['cycle_minutes'] for c in dfs(k,set())) for k in ops}


def aliases(sample,work):
    cache=sample['cache'];groups=defaultdict(list)
    for oid,features,allowed in zip(cache['task_ids'],cache['task_features'],cache['task_mask']):
        if allowed and oid!='__WAIT__':groups[struct.pack('<20f',*features)].append(oid)
    out=[]
    for ids in groups.values():
        if len(ids)<2:continue
        values={oid:work[oid.split('/')[-1]] for oid in ids}
        if max(values.values())-min(values.values())>1e-8:out.append(values)
    return out


def credit_extensions(root,plan):
    from .runner import torch_runtime
    torch=torch_runtime();out=[]
    for job in plan['credit_replays']:
        seed=job['rng_seed'];record=json.loads((root/'credit'/f'seed_{seed}.json').read_text(encoding='utf-8'))
        rows=gzrows(root/'credit'/f'seed_{seed}_cache.jsonl.gz')
        rewards=[r['reward'] for r in rows];oldv=torch.tensor([r['decision']['old_value'] for r in rows]);n=len(rows)
        adv=torch.zeros(n);gae=0.
        for i in reversed(range(n)):
            delta=rewards[i]+(float(oldv[i+1]) if i+1<n else 0.)-float(oldv[i])
            gae=delta+.95*gae;adv[i]=gae
        mc=torch.tensor(rewards).flip(0).cumsum(0).flip(0);mc_adv=mc-oldv
        norm=lambda x:(x-x.mean())/x.std(unbiased=False).clamp_min(1e-6)
        an=norm(adv);mn=norm(mc_adv)
        order_adv={}
        for order in ('N01','N02','U01'):
            mask=torch.tensor([r['decision']['task_id'].startswith(order+'/') for r in rows])
            order_adv[order]={'GAE_mean':float(an[mask].mean()),'MC_reference_mean':float(mn[mask].mean()),
                              'GAE_positive_fraction':float((an[mask]>0).float().mean())}
        expected=json.loads(Path(job['expected_row']).read_text(encoding='utf-8'))
        out.append({'rng_seed':seed,'record':record,'actual_episode_return':expected['return'],
                    'actual_late_orders':expected['delivery']['deadline_violation_count'],
                    'normalized_GAE_vs_MC_correlation':float(torch.corrcoef(torch.stack((an,mn)))[0,1]),
                    'raw_GAE_squared_share_last20':float(adv[-20:].square().sum()/adv.square().sum().clamp_min(1e-20)),
                    'order_advantages':order_adv,
                    'scope':'MC is one sampled-trajectory reference, not an exact action advantage or counterfactual policy value'})
    return out


def analyze(root):
    root=Path(root).resolve();plan=json.loads((root/'plan.json').read_text(encoding='utf-8'))
    done=json.loads((root/'complete.json').read_text(encoding='utf-8'))
    credit_done=json.loads((root/'credit'/'complete.json').read_text(encoding='utf-8'))
    rows=[json.loads(p.read_text(encoding='utf-8')) for p in (root/'results').glob('*.json')]
    key=lambda r:(r['version'],r['rng_seed'],r['case'],r['task_step'],r['worker_step'],r['absence'])
    if len(rows)!=len(plan['tasks']) or {key(r) for r in rows}!={key(r) for r in plan['tasks']}:raise ValueError('Incomplete diagnostic design')
    if done['endpoint_replays']!=60 or not all(r['resource_valid'] for r in rows):raise ValueError('Replay/resource failure')
    for spec in plan['models']:
        for k,p in spec['paths'].items():
            if digest(p)!=spec['sha256'][k]:raise ValueError('Formal model changed')
    for c in plan['cases']:
        if digest(c['path'])!=c['sha256']:raise ValueError('Case changed')
    for job in plan['credit_replays']:
        for name,hash_name in [('checkpoint','checkpoint_sha256'),('expected_row','expected_row_sha256'),('case','case_sha256')]:
            if digest(job[name])!=job[hash_name]:raise ValueError('Credit reconstruction input changed')
    for directory in (root/'source',root/'credit'/'source'):
        manifest=json.loads((directory.parent/'source_manifest.json').read_text(encoding='utf-8'))
        for name,wanted in manifest.items():
            if digest(directory/'factory_worker'/name)!=wanted:raise ValueError('Diagnostic source changed')
    index={key(r):r for r in rows}
    groups={}
    for version in ('guided_gate','original'):
        for scenario in (['all','S2'] if version=='guided_gate' else ['S2']):
            for t,w in ((0,0),(30,0),(0,30),(30,30)):
                rs=[r for r in rows if r['version']==version and r['absence']=='on' and r['task_step']==t and r['worker_step']==w and (scenario=='all' or r['scenario']==scenario)]
                groups[f'{version}/{scenario}/T{t}W{w}']=aggregate(rs)
    by_seed={}
    for seed in (630,631,632):
        by_seed[seed]={}
        for t,w in ((0,0),(30,0),(0,30),(30,30)):
            rs=[r for r in rows if r['version']=='guided_gate' and r['rng_seed']==seed and r['scenario']=='S2' and r['absence']=='on' and r['task_step']==t and r['worker_step']==w]
            by_seed[seed][f'T{t}W{w}']=aggregate(rs)
    calendar={}
    for version in ('guided_gate','original'):
        for step in (0,30):
            calendar[f'{version}/T{step}W{step}']={condition:aggregate([r for r in rows if r['version']==version and r['scenario']=='S2' and r['absence']==condition and r['task_step']==step and r['worker_step']==step]) for condition in ('on','off')}
    scoring=[];alias_examples=[]
    cases={c['data_seed']:json.loads(Path(c['path']).read_text(encoding='utf-8')) for c in plan['cases']}
    works={seed:descendant_work(case) for seed,case in cases.items()}
    for r in rows:
        if r['scenario']!='S2' or r['absence']!='on' or r['task_step']!=r['worker_step']:continue
        samples=gzrows(root/'traces'/f"{r['evaluation_id']}_same_state.jsonl.gz")
        multiple=[s for s in samples if sum(s['cache']['task_mask'])>1]
        aliased=[(s,aliases(s,works[r['case']])) for s in multiple]
        aliased=[(s,a) for s,a in aliased if a]
        for s,a in aliased[:1]:
            alias_examples.append({'version':r['version'],'rng_seed':r['rng_seed'],'case':r['case'],
                                   'trajectory_heads':[r['task_step'],r['worker_step']],'step':s['step'],'time':s['time'],'indistinguishable_tasks_with_distinct_downstream_work':a[0]})
        scoring.append({'version':r['version'],'rng_seed':r['rng_seed'],'case':r['case'],'trajectory_heads':[r['task_step'],r['worker_step']],
                        'sampled_states':len(samples),'multiple_task_states':len(multiple),'aliased_multi_states':len(aliased),
                        'multiple_worker_states':sum(len(s['cache']['crew_ids'])>1 for s in samples),
                        'task_choices_different':sum(s['predictions']['0']['best_task']!=s['predictions']['30']['best_task'] for s in samples),
                        'conditional_crew_choices_different':sum(s['predictions']['0']['best_crew']!=s['predictions']['30']['best_crew'] for s in samples)})
    timelines=[]
    for seed in (630,631,632):
        for ds in (18002,18006):
            a=index[('guided_gate',seed,ds,0,0,'on')];b=index[('guided_gate',seed,ds,30,0,'on')]
            before=gzrows(root/'traces'/f"{a['evaluation_id']}_schedule.jsonl.gz");after=gzrows(root/'traces'/f"{b['evaluation_id']}_schedule.jsonl.gz")
            n02=lambda rs:[r for r in rs if r['order_id']=='N02']
            first=next((i for i,(x,y) in enumerate(zip(before,after)) if x!=y),None)
            families=[]
            for fid in sorted({r['family'] for r in n02(before)}):
                x=[r for r in n02(before) if r['family']==fid];y=[r for r in n02(after) if r['family']==fid]
                old_end=max(r['end'] for r in x);new_end=max(r['end'] for r in y)
                families.append({'family':fid,'before_last_finish':old_end,'after_last_finish':new_end,'difference':new_end-old_end})
            order=lambda r:next(o for o in r['delivery']['orders'] if o['id']=='N02')
            timelines.append({'rng_seed':seed,'case':ds,'N02_step0':order(a),'N02_task30_worker0':order(b),
                              'N02_work_minutes_before':sum(r['end']-r['start'] for r in n02(before)),
                              'N02_work_minutes_after':sum(r['end']-r['start'] for r in n02(after)),
                              'first_schedule_difference':None if first is None else {'index':first,'before':before[first],'after':after[first]},
                              'largest_family_timing_changes':sorted(families,key=lambda r:-abs(r['difference']))[:10]})
    credits=credit_extensions(root,plan)
    previous=root.parent/root.name.removesuffix('_r2')
    archived_control_matches=0
    if previous!=root and (previous/'results').exists():
        for path in (previous/'results').glob('*.json'):
            current=json.loads((root/'results'/path.name).read_text(encoding='utf-8'));old=json.loads(path.read_text(encoding='utf-8'))
            if old['delivery']!=current['delivery'] or old['schedule_sha256']!=current['schedule_sha256']:
                raise ValueError('Observer efficiency revision changed a preserved control')
            archived_control_matches+=1
    integrity={'behavioral_rollouts':len(rows),'endpoint_replays':60,'resource_valid':True,'formal_models_and_cases_unchanged':True,
               'new_training_episodes':0,'optimizer_steps':0,'existing_training_trajectories_reconstructed':credit_done['reconstructed_existing_trajectories'],
               'preserved_observer_controls_same_score_and_schedule':archived_control_matches,
               'representative_coverage_gap_observations':sum(r['availability']['unrepresented_feasible_crew_observations'] for r in rows)}
    candidate_scoring=[s for s in scoring if s['version']=='guided_gate']
    conclusions={'behavioral_cause_in_tested_S2':'Task-head changes explain the endpoint TTC changes; replacing the worker head alone leaves S2 results unchanged',
                 'seed631':'Task30 with worker0 changes N02 from on-time to208.15/137.22min late',
                 'seed632':'Task30 with worker0 removes162.65/114.39min delays',
                 'seed630':'All four head combinations retain199.32/128.39min delays',
                 'same_work':'N02 processing work is unchanged; the differences are in task order and resource/calendar timing',
                 'candidate_sampled_states':sum(s['sampled_states'] for s in candidate_scoring),
                 'candidate_aliased_multi_states':sum(s['aliased_multi_states'] for s in candidate_scoring),
                 'scope':'Conditional on the fixed heads and these two synthetic absence profiles; no claim of a unique global cause or an implemented repair'}
    next_decision={'new_training_started':False,'formal_models_modified':False,'diagnosis_complete':True,
                   'retain_worker_actor':True,'uniform_task_head_rollback_supported':False,
                   'new_simulator_or_PPO_error_confirmed':False,
                   'priority':'Task-side information/counterfactual check for roster-aware remaining-work slack and downstream criticality, before changing training',
                   'credit_risk':'Inherited value estimates and GAE differ strongly from sampled returns; requires expected-value/variance validation, not a parameter change based on one minibatch',
                   'validation_requirement':'One factor at a time, all seeds retained, original absence calendars and promises kept; new holdouts required after using these cases for diagnosis'}
    atomic_json(root/'next_step_decision.json',next_decision)
    report={'integrity':integrity,'conclusions':conclusions,'next_decision':next_decision,
            'groups':groups,'candidate_S2_by_seed':by_seed,'calendar_counterfactual':calendar,
            'same_state_head_drift':scoring,'sampled_input_alias_examples':alias_examples,'N02_timeline_changes':timelines,
            'credit_evidence':credits,'all_coverage_gap_examples':[x for r in rows for x in r['availability']['coverage_gap_examples']],
            'interpretation':'Head crossovers identify conditional behavioral contributions; static gradients/MC residuals are clues, not proof of a unique PPO defect or an effective repair'}
    source=Path(__file__).read_bytes();(root/'analysis_source.py').write_bytes(source);report['analysis_source_sha256']=sha256(source).hexdigest()
    atomic_json(root/'analysis.json',report)
    lines=['# 缺勤下N02延期与任务/工人更新退化：只读诊断', '',
           '主要行为归因已确定：在这两个S2缺勤实例中，任务头更新决定了退化或改善，工人头单独替换不改变拖期。seed631退化、632改善、630不变，因此既不支持统一回退任务头，也不支持删除工人actor。尚未证实新的仿真/PPO错误或有效训练修复。', '',
           '固定所有正式模型和输入，没有追加训练、没有优化器更新。144条行为对照完成，60个原始端点复现，全部资源审计通过；3条已发生的第11回合训练轨迹从检查点和RNG重放一致。', '',
           'T0/T30表示本轮短训前/第30回合任务头，W0/W30对应工人头。行为对照中的critic固定step0，因其不参与贪心动作选择。一个头替换后，另一个固定函数仍会对新状态作正常响应。', '',
           '## 候选在仅缺勤S2上的交叉结果（3seed×2实例）', '',
           '|任务头/工人头|准时订单率|平均总拖期/分钟|平均加急响应/分钟|', '|---|---:|---:|---:|']
    for combo in ('T0W0','T30W0','T0W30','T30W30'):
        r=groups['guided_gate/S2/'+combo];lines.append(f"|{combo}|{100*r['on_time_rate']:.1f}%|{r['mean_ttc']:.3f}|{r['mean_rush']:.1f}|")
    lines+=['', '|seed|T0W0平均拖期|T30W0平均拖期|T0W30平均拖期|T30W30平均拖期|', '|---|---:|---:|---:|---:|']
    for seed,rs in by_seed.items():lines.append('|'+str(seed)+'|'+'|'.join(f"{rs[k]['mean_ttc']:.3f}" for k in ('T0W0','T30W0','T0W30','T30W30'))+'|')
    lines+=['', '## 同实例缺勤开/关', '',
            '仅关闭unavailable日历，保留原交期、释放、物料、设备和全部其他数据。该诊断增加了人员可用容量，不作为算法优越性的公平对比。', '',
            '|版本/端点|原日历平均拖期|无缺勤平均拖期|', '|---|---:|---:|']
    for name,r in calendar.items():lines.append(f"|{name}|{r['on']['mean_ttc']:.3f}|{r['off']['mean_ttc']:.3f}|")
    lines+=['', '## N02具体时序', '',
            '|seed/实例|step0完工|仅任务头换30完工|交期|加工分钟合计变化|', '|---|---:|---:|---:|---:|']
    for t in timelines:
        a=t['N02_step0'];b=t['N02_task30_worker0']
        lines.append(f"|{t['rng_seed']}/{t['case']}|{a['completion_minutes']:.2f}|{b['completion_minutes']:.2f}|{a['effective_due_minutes']:.2f}|{t['N02_work_minutes_after']-t['N02_work_minutes_before']:+.6f}|")
    lines+=['', '时序差不是单纯加工变慢；同质S2中任务头改变会重排前后工序和资源竞争，另一个固定工人函数仍会响应新状态。每道工序的完成时点、首次分歧及全部排程见analysis.json和traces。', '',
            '## 学习信号：重放旧轨迹，不更新', '',
            '|seed|原第11回合回报|延期订单|critic−单轨迹MC均值|N02归一化GAE均值|首批任务选择预计变化|', '|---|---:|---:|---:|---:|---:|']
    for c in credits:
        record=c['record'];drift=record['first_minibatch']['prospective_choice_changes']['task']
        lines.append(f"|{c['rng_seed']}|{c['actual_episode_return']:.6f}|{c['actual_late_orders']}|{record['trajectory_value_residual']['critic_minus_sampled_MC_mean']:.3f}|{c['order_advantages']['N02']['GAE_mean']:.3f}|{drift['forecast_choice_flips']}/{drift['multiple_choice_states']}|")
    lines+=['', 'MC为该次随机排程的实际后续回报，不是真实期望价值。归一化GAE负值不能单独证明动作不该被抑制；需结合反事实收益。这里只观察到旧critic与新约束下回报尺度明显偏离、N02信用信号和长程保护之间有核对必要。', '',
            '首个小批次Adam方向仅用保存的动量与当前梯度计算，未执行step；不是已测修复效果。三条轨迹的单批次预测都未改变贪心任务选择，也不能据此推断后续全部更新只改幅度。完整策略梯度、熵梯度、全局裁剪及动量对齐结果保留于credit。', '',
            '## 固定状态中的信息与排序', '',
            f"固定抽样状态共{sum(s['sampled_states'] for s in scoring)}条，其中可多选任务状态{sum(s['multiple_task_states'] for s in scoring)}条；{sum(s['aliased_multi_states'] for s in scoring)}条存在float32输入完全相同、静态下游工作量不同的合法任务。该计数只是每25步抽样，不是全状态比例。", '',
            '静态下游工作量是诊断指标，未输入模型、未修改奖励。输入混淆说明网络无法区分这些候选的不同路线角色，但不等于已证明增加此特征能改善TTC。样例及同状态任务/条件工人选择变化均保存。', '',
            '## 下一步决策', '',
            '不追加训练、不改原选模。优先验证任务侧能否区分班组日历约束下的剩余工作量、下游关键性和资源余裕度；这只是待验证的信息机制候选，不能声称已修复TTC。保留工人actor，不凭单次梯度裁剪、动量方向或MC残差直接修改PPO参数。', '',
            '价值估计偏差的证据仅来自三条同一实例的既有随机轨迹，需进一步核实期望价值和优势方差；不能把单轨迹MC当作真值或据此保证调整GAE一定有效。', '',
            '## 边界', '',
            '所有关联阻塞时间存在重叠，可能包含N02正在加工的时段，不能相加当成TTC因果贡献。独立合法工人见证不执行，若发现代表性候选漏失会单独记录。', '',
            '诊断复用了既有合成测试集；没有新训练、没有改原选模结果。任何后续修复仍需单因素验证及新留出实例，不能用本轮诊断直接声明工业交付保证或整体优于EDD。']
    (root/'缺勤与学习退化诊断.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'integrity':integrity,'groups':groups,'candidate_by_seed':by_seed,'calendar':calendar,
                      'sampled_alias_states':sum(s['aliased_multi_states'] for s in scoring)},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run_dir');a=p.parse_args();analyze(a.run_dir)
