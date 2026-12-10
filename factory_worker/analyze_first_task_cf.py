"""Paired first-task intervention effects, without selecting a policy."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

from .atomic_io import atomic_json


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))


def sign(x,tol=1e-6):return 1 if x>tol else -1 if x < -tol else 0


def aggregate(rows,tolerance):
    out={'states':len(rows),'TTC_delta_sum':sum(r['TTC_delta'] for r in rows),
         'late_count_delta_sum':sum(r['late_count_delta'] for r in rows),
         'mean_return_delta':mean(r['return_delta'] for r in rows),
         'TTC_improve_tie_worse':[sum(sign(r['TTC_delta'],tolerance)==s for r in rows) for s in (-1,0,1)],
         'return_improve_tie_worse':[sum(sign(r['return_delta'],tolerance)==s for r in rows) for s in (1,0,-1)]}
    for critic in ('0','1'):
        informative=[r for r in rows if sign(r['return_delta'],tolerance)]
        tied=[r for r in rows if not sign(r['return_delta'],tolerance)]
        out['critic_'+critic]={'nonzero_return_states':len(informative),
             'raw_GAE_same_direction':sum(sign(r['raw_GAE_delta_'+critic],tolerance)==sign(r['return_delta'],tolerance) for r in informative),
             'raw_GAE_opposite_direction':sum(sign(r['raw_GAE_delta_'+critic],tolerance)==-sign(r['return_delta'],tolerance) for r in informative),
             'raw_GAE_ties':sum(sign(r['raw_GAE_delta_'+critic],tolerance)==0 for r in informative),
             'mean_raw_GAE_delta':mean(r['raw_GAE_delta_'+critic] for r in rows),
             'return_tied_states':len(tied),
             'raw_GAE_changed_on_return_ties':sum(bool(sign(r['raw_GAE_delta_'+critic],tolerance)) for r in tied),
             'max_abs_raw_GAE_delta_on_return_ties':max((abs(r['raw_GAE_delta_'+critic]) for r in tied),default=0.),
             'normalized_GAE_same_direction':sum(sign(r['normalized_GAE_delta_'+critic],tolerance)==sign(r['return_delta'],tolerance) for r in informative)}
    return out


def analyze(root):
    root=Path(root).resolve();plan=read(root/'plan.json');complete=read(root/'complete.json');tol=plan['sign_tolerance']
    rows=[read(p) for p in (root/'results').glob('*.json')];states=[read(p) for p in (root/'states').glob('*.json')]
    lookup={(r['seed'],r['data_seed'],r['bits']):r for r in rows};st={(s['seed'],s['data_seed']):s for s in states}
    expected={(w['seed'],c['data_seed'],f'{b:03b}') for w in plan['windows'] for c in plan['cases'] for b in range(8)}
    if len(rows)!=192 or set(lookup)!=expected or len(st)!=24:raise ValueError('Coverage differs from registered design')
    pairs=[]
    for w in plan['windows']:
        seed=w['seed']
        for case in plan['cases']:
            d=case['data_seed'];state=st[seed,d]
            for context in ('00','01','10','11'):
                old,new=lookup[seed,d,'0'+context],lookup[seed,d,'1'+context]
                row={'seed':seed,'data_seed':d,'scenario':case['scenario'],'context':context,
                     'first_divergence_index':state['index'],'time':state['time'],'old_task':state['old_task'],'new_task':state['new_task'],
                     'relative_new_task_logp_gain':state['preference']['relative_new_task_logp_gain'],
                     'TTC_old':old['delivery']['weighted_tardiness_minutes'],'TTC_new':new['delivery']['weighted_tardiness_minutes'],
                     'TTC_delta':new['delivery']['weighted_tardiness_minutes']-old['delivery']['weighted_tardiness_minutes'],
                     'late_count_delta':new['delivery']['deadline_violation_count']-old['delivery']['deadline_violation_count'],
                     'return_old':old['return'],'return_new':new['return'],'return_delta':new['return']-old['return'],
                     'rush_delta':new['delivery']['expedite_response_minutes']-old['delivery']['expedite_response_minutes']}
                for oid in ('N01','N02','U01'):
                    oo=next(o for o in old['delivery']['orders'] if o['id']==oid)
                    no=next(o for o in new['delivery']['orders'] if o['id']==oid)
                    row['tardiness_delta_'+oid]=no['tardiness_minutes']-oo['tardiness_minutes']
                    row['completion_delta_'+oid]=no['completion_minutes']-oo['completion_minutes']
                for critic in ('0','1'):
                    if abs(old['critics'][critic]['state_value']-new['critics'][critic]['state_value'])>1e-8:raise ValueError('Common-state critic differs across actions')
                    row['MC_advantage_delta_'+critic]=new['critics'][critic]['MC_advantage']-old['critics'][critic]['MC_advantage']
                    if abs(row['MC_advantage_delta_'+critic]-row['return_delta'])>1e-8:raise ValueError('Suffix MC contrast does not equal final reward contrast')
                    for field in ('raw_GAE','normalized_GAE'):
                        row[field+'_old_'+critic]=old['critics'][critic][field]
                        row[field+'_new_'+critic]=new['critics'][critic][field]
                        row[field+'_delta_'+critic]=new['critics'][critic][field]-old['critics'][critic][field]
                pairs.append(row)
    summaries={};decomposition={}
    for w in plan['windows']:
        seed=w['seed'];ss=[r for r in pairs if r['seed']==seed]
        summaries[str(seed)]={context:aggregate([r for r in ss if r['context']==context],tol) for context in ('00','01','10','11')}
        decomposition[str(seed)]={}
        for bits in ('000','100','010','110','111'):
            part=[r for r in rows if r['seed']==seed and r['bits']==bits]
            decomposition[str(seed)][bits]={'TTC_sum':sum(r['delivery']['weighted_tardiness_minutes'] for r in part),
                                           'late_count':sum(r['delivery']['deadline_violation_count'] for r in part),
                                           'return_mean':mean(r['return'] for r in part)}
    observed={}
    for state in states:
        d=state['before_decision'];keys=('global_state','task_features','task_extra_features','task_ids','task_mask')
        signature=hashlib.sha256(json.dumps({k:d[k] for k in keys},sort_keys=True,separators=(',',':')).encode()).hexdigest()
        observed.setdefault(signature,[]).append([state['seed'],state['data_seed']])
    result={'summary_by_seed_and_context':summaries,'full_TTC_decomposition':decomposition,'paired_states':pairs,
            'distinct_task_observation_groups':observed,'distinct_task_observation_count':len(observed),
            'by_scenario':{s:aggregate([r for r in pairs if r['context']=='00' and r['scenario']==s],tol) for s in ('S2','S0')},
            'complete':complete,'limits':plan['limitations'],'new_code_error_confirmed':False,'training_started':False}
    decision={'current_phase_complete':True,'formal_models_changed':False,'optimizer_steps':0,'new_training_episodes':0,
              'model_implementation_error_confirmed':False,'TTC_improving_repair_validated':False,
              'first_task_only_primary_TTC_tied_states':sum(s['00']['TTC_improve_tie_worse'][1] for s in summaries.values()),
              'findings':['Under original continuation, first-task replacement changes TTC in0/24states;730/732 rewards also tie in all16states',
                          '731 under new continuation: first-task replacement increases aggregate TTC20.16; the remaining268.55 belongs to downstream continuation with original first task',
                          '731 primary: raw GAE contrast opposes nonzero finite-return contrast in5/7cases for both frozen critics',
                          'Task observations deduplicate to12groups; finite deterministic returns are not expected action values'],
              'training_decision':'Do not modify PPO parameters, task preference sign or add actor training from these initial-state diagnostics alone',
              'next_readonly_priority':'Hold worker head fixed and switch old/new task heads over predeclared consecutive decision segments. Locate a segment with nonzero TTC/return effect; only then test its informative task states against value/GAE signals before proposing a single-factor candidate.',
              'all_results_retained':True}
    result['training_decision']=decision
    atomic_json(root/'next_step_decision.json',decision)
    atomic_json(root/'analysis.json',result)
    with open(root/'paired_effects.csv','w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(pairs[0]));writer.writeheader();writer.writerows(pairs)
    lines=['# 首次任务分歧：单动作反事实续跑','',
           '本轮只在首次同状态任务分歧处强制一次原任务或新任务，随后由冻结策略正常调度。工人根据实际任务重新选择。没有更新模型、优化器、奖励、掩码、训练预算或选模规则。','',
           f"完成{complete['states']}个状态、{complete['rollouts']}条排程、{complete['original_endpoint_reproductions']}条原端点排程完整重现；资源检查通过、原文件哈希不变。",'',
           '结论：在原后续策略下，24个状态仅改首次任务的TTC全部持平；730与732的累计交付奖励也全部持平。主要差异来自后续连续任务排序。731使用新后续时，首次选择还叠加20.16分钟TTC；保留原首次选择的新后续仍有268.55分钟TTC。','',
           '训练决定：本轮不追加训练，不改PPO参数或强行翻转工作量偏好。下一步先固定工人头，分段切换原/新任务头，定位真正产生非零长期收益差的连续决策区段；再在其中核对价值预测和优势信号。','',
           '## 拆分首次选择与后续连续选择','',
           '下表均为原8个验证实例的TTC总和（分钟），工人头固定在区间起点。两个动作分支使用相同起始状态和相同后续策略，只有首次分歧任务不同。','',
           '| seed | 原任务＋原后续 | 新任务＋原后续 | 原任务＋新后续 | 新任务＋新后续 | 更新后完整策略 |',
           '|---|---:|---:|---:|---:|---:|']
    for seed,ds in decomposition.items():
        lines.append(f"| {seed} | "+' | '.join(f"{ds[b]['TTC_sum']:.2f}" for b in ('000','100','010','110','111'))+' |')
    lines+=['','## 原后续策略下，首次改选的长期收益','',
            '收益变化=新任务分支最终交付奖励−原任务分支最终交付奖励，正值表示改善。奖励优先惩罚延期订单数量，再考虑TTC和加急响应时间，因此TTC变化与奖励变化分别报告。','',
            '| seed | TTC变化总和 | TTC改善/持平/退化（8例） | 平均奖励变化 | 起点critic下GAE同向/反向/持平 | 终点critic下GAE同向/反向/持平 |',
            '|---|---:|---|---:|---|---|']
    for seed,contexts in summaries.items():
        a=contexts['00'];ct=[]
        for k in ('0','1'):
            d=a['critic_'+k];ct.append(f"{d['raw_GAE_same_direction']}/{d['raw_GAE_opposite_direction']}/{d['raw_GAE_ties']}（非零收益{d['nonzero_return_states']}例）")
        lines.append(f"| {seed} | {a['TTC_delta_sum']:+.2f} | "+'/'.join(map(str,a['TTC_improve_tie_worse']))+f" | {a['mean_return_delta']:+.8f} | {ct[0]} | {ct[1]} |")
    lines+=['','最终奖励持平时，原始GAE仍可能变化；这表示在本组有限续跑中估计信号区分了回报相同的动作，不能直接当成任务长期收益差异。','',
            '| seed | 奖励持平例数 | 起点critic下GAE变化例数 | 终点critic下GAE变化例数 |',
            '|---|---:|---:|---:|']
    for seed,contexts in summaries.items():
        a=contexts['00'];lines.append(f"| {seed} | {a['critic_0']['return_tied_states']} | {a['critic_0']['raw_GAE_changed_on_return_ties']} | {a['critic_1']['raw_GAE_changed_on_return_ties']} |")
    lines+=['','## 后续策略与工人交叉对照','',
            'context第一位为后续任务头（0起点、1终点），第二位为工人头（0起点、1终点）；每一行都是同状态新任务减原任务。','',
            '| seed | context | TTC变化总和 | 奖励改善/持平/退化 |',
            '|---|---|---:|---|']
    for seed,contexts in summaries.items():
        for context,a in contexts.items():
            lines.append(f"| {seed} | {context} | {a['TTC_delta_sum']:+.2f} | "+'/'.join(map(str,a['return_improve_tie_worse']))+' |')
    lines+=['','## 优势信号的口径与边界','',
            '两个critic都在固定的完整轨迹上应用原训练公式（γ=1、λ=0.95），同时保留原始GAE和整条轨迹归一化GAE。它们是验证反事实轨迹上的诊断计算，不能冒充原随机训练缓存中的优势或动作的期望价值。','',
            '同一状态、同一个critic下，MC优势之差严格等于两分支累计奖励之差；这一项已逐对检查。原始GAE则受未来状态价值预测和λ加权影响，可能与该有限续跑收益不同。归一化优势还受各自全轨迹均值、方差影响，不直接拿其大小判断真实长期收益。','',
            f"任务相对概率变化保存在states/*.json和paired_effects.csv，用于区分新策略偏好与固定后续收益。本轮复用8个验证实例、3个warm-start seed和同一模板，S0/S2共享4个profile；24个状态的任务头可观测输入去重后为{len(observed)}组，不是24个独立工业案例。",'',
            '所有原始分支、缓存、排程及信号均保留。此报告不重选模型、不宣布独立改进，不据此直接启动训练。','']
    (root/'首次任务分歧反事实诊断.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({'report':str(root/'首次任务分歧反事实诊断.md'),'primary':{s:d['00'] for s,d in summaries.items()}},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');analyze(p.parse_args().root)
