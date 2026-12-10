"""Analyze all locked2/4/8step comparisons and reused1step/U01controls."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from .atomic_io import atomic_json


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))


def sign(x,t=1e-6):return 1 if x>t else -1 if x < -t else 0


def aggregate(rows,tol):
    nonzero=[r for r in rows if sign(r['return_delta'],tol)]
    result={'n':len(rows),'TTC_delta_sum':sum(r['TTC_delta'] for r in rows),'TTC_improve_tie_worse':[sum(sign(r['TTC_delta'],tol)==v for r in rows) for v in (-1,0,1)],
            'N02_tardiness_delta_sum':sum(r['tardiness_delta_N02'] for r in rows),
            'N02_tardiness_improve_tie_worse':[sum(sign(r['tardiness_delta_N02'],tol)==v for r in rows) for v in (-1,0,1)],
            'N02_completion_mean_delta':mean(r['completion_delta_N02'] for r in rows),
            'N02_completion_earlier_tie_later':[sum(sign(r['completion_delta_N02'],tol)==v for r in rows) for v in (-1,0,1)],
            'N02_completion_delta_range':[min(r['completion_delta_N02'] for r in rows),max(r['completion_delta_N02'] for r in rows)],
            'U01_tardiness_delta_sum':sum(r['tardiness_delta_U01'] for r in rows),
            'U01_tardiness_improve_tie_worse':[sum(sign(r['tardiness_delta_U01'],tol)==v for r in rows) for v in (-1,0,1)],
            'N01_tardiness_delta_sum':sum(r['tardiness_delta_N01'] for r in rows),
            'late_count_delta_sum':sum(r['late_count_delta'] for r in rows),
            'return_mean_delta':mean(r['return_delta'] for r in rows),
            'return_improve_tie_worse':[sum(sign(r['return_delta'],tol)==v for r in rows) for v in (1,0,-1)],
            'nonzero_return_pairs':len(nonzero),'critics':{}}
    strong=[r for r in nonzero if sign(r['sequence_preference_gain'],tol)]
    result['preference_favors_better_finite_sequence']=sum(sign(r['sequence_preference_gain'],tol)*sign(r['return_delta'],tol)>0 for r in strong)
    result['preference_favors_worse_finite_sequence']=sum(sign(r['sequence_preference_gain'],tol)*sign(r['return_delta'],tol)<0 for r in strong)
    result['nonzero_return_preference_near_tie']=len(nonzero)-len(strong)
    for k in ('0','1'):
        result['critics'][k]={'GAE_same_direction':sum(sign(r['raw_GAE_delta_'+k],tol)==sign(r['return_delta'],tol) for r in nonzero),
                             'GAE_opposite_direction':sum(sign(r['raw_GAE_delta_'+k],tol)==-sign(r['return_delta'],tol) for r in nonzero),
                             'GAE_ties':sum(not sign(r['raw_GAE_delta_'+k],tol) for r in nonzero)}
    return result


def paired_row(state,h,old,new,gain,reference=False):
    row={'cell':state['id'],'seed':state['seed'],'data_seed':state['data_seed'],'scenario':state['scenario'],'anchor':state['anchor'],
         'index':state['index'],'horizon':h,'previous_L1_reference_only':reference,'preferred_order_selected':state['preferred_order_selected'],
         'TTC_old':old['delivery']['weighted_tardiness_minutes'],'TTC_new':new['delivery']['weighted_tardiness_minutes'],
         'TTC_delta':new['delivery']['weighted_tardiness_minutes']-old['delivery']['weighted_tardiness_minutes'],
         'late_count_delta':new['delivery']['deadline_violation_count']-old['delivery']['deadline_violation_count'],
         'return_delta':new['return']-old['return'],'sequence_preference_gain':gain,
         'rush_delta':new['delivery']['expedite_response_minutes']-old['delivery']['expedite_response_minutes']}
    for k in ('0','1'):
        a,b=old['entry_signals'][k],new['entry_signals'][k]
        if abs(a['state_value']-b['state_value'])>1e-8:raise ValueError('Common entry value differs')
        if abs(b['MC_advantage']-a['MC_advantage']-row['return_delta'])>1e-8:raise ValueError('MCcontrast differs from reward contrast')
        row['raw_GAE_delta_'+k]=b['raw_GAE']-a['raw_GAE'];row['normalized_GAE_delta_'+k]=b['normalized_GAE']-a['normalized_GAE']
    for oid in ('N01','N02','U01'):
        a=next(o for o in old['delivery']['orders'] if o['id']==oid);b=next(o for o in new['delivery']['orders'] if o['id']==oid)
        row['tardiness_delta_'+oid]=b['tardiness_minutes']-a['tardiness_minutes']
        row['completion_delta_'+oid]=b['completion_minutes']-a['completion_minutes']
    return row


def analyze(root):
    root=Path(root).resolve();p=read(root/'plan.json');complete=read(root/'complete.json');previous=Path(p['previous']);rows=[];logical=[]
    for s in p['states']:
        native=read(root/'results'/f"{s['id']}_native.json")
        if not native['source_schedule_hash_reproduced']:raise ValueError('Native control unverified')
        for h in p['horizons']:
            alt=read(root/'results'/f"{s['id']}_alt_h{h}.json")
            if alt['choice']!=1-s['source_choice'] or len(alt['controlled_actions'])!=h:raise ValueError('Wrong alternate controller or length')
            if any(a['head']!=s['source_choice'] for a in native['controlled_actions'][:h]):raise ValueError('Native reuse crosses a source switch')
            old,new=(native,alt) if s['source_choice']==0 else (alt,native)
            gain=sum(new['task_logp_changes'][:h])-sum(old['task_logp_changes'][:h])
            row=paired_row(s,h,old,new,gain);rows.append(row)
            for choice,r in ((0,old),(1,new)):
                logical.append({'cell':s['id'],'seed':s['seed'],'horizon':h,'choice':choice,
                                'physical_result':str(root/'results'/(s['id']+('_native.json' if choice==s['source_choice'] else f'_alt_h{h}.json'))),
                                'native_reused':choice==s['source_choice'],'schedule_sha256':r['schedule_sha256'],
                                'TTC':r['delivery']['weighted_tardiness_minutes'],'return':r['return']})
        old=read(previous/'results'/f"{s['id']}_c0.json");new=read(previous/'results'/f"{s['id']}_c1.json")
        gain=read(previous/'states'/f"{s['id']}_direction.json")['relative_new_task_logp_gain']
        rows.append(paired_row(s,1,old,new,gain,True))
    if len(logical)!=288 or len(rows)!=192:raise ValueError('Logical or paired coverage mismatch')
    tol=p['tolerance'];overall={str(h):aggregate([r for r in rows if r['horizon']==h],tol) for h in (1,2,4,8)}
    by_seed={str(w['seed']):{str(h):aggregate([r for r in rows if r['seed']==w['seed'] and r['horizon']==h],tol) for h in (1,2,4,8)} for w in p['windows']}
    previous_analysis=read(previous/'analysis.json');protection=previous_analysis['overall']['4']
    result={'overall':overall,'by_seed':by_seed,'by_scenario':{s:{str(h):aggregate([r for r in rows if r['scenario']==s and r['horizon']==h],tol) for h in (1,2,4,8)} for s in ('S2','S0')},
            'preferred_N02_only':{str(h):aggregate([r for r in rows if r['horizon']==h and r['preferred_order_selected']],tol) for h in (1,2,4,8)},
            'paired_effects':rows,'logical_arms':logical,'reused_U01_single_step_protection':protection,'complete':complete,
            'formal_models_changed':False,'training_started':False,'model_implementation_error_confirmed':False,'TTC_improving_repair_validated':False,'limitations':p['limitations']}
    decision={'phase_complete':True,'formal_models_changed':False,'worker_head_changed':False,'new_training_episodes':0,'optimizer_steps':0,
              'N02_tardiness_counts_by_horizon':{h:v['N02_tardiness_improve_tie_worse'] for h,v in overall.items()},
              'observed_sequence_effect':'In these locked states,4steps first produce N02 tardiness effects;2steps do not. Longer new-head sequences are not uniformly better and effects depend on source context.',
              'training_direction':'Prioritize sequence-level credit diagnostics and policy-aligned conditional-value calibration, preserving the learned U01 choices and worker actor',
              'next_priority':'Before actor retraining, align the value audit with the actual task/worker continuation policy and its action distribution. Use4/8step sequence-return contrasts to evaluate any value/credit candidate on unseen instances, keeping current actors, terminal objective and PPO settings fixed.',
              'not_started':['No new actor training','No change to reward or GAE/PPO parameters','No checkpoint rollback or outcome-picked hybrid deployment'],
              'reason_for_no_immediate_retraining':'Frozen critics were learned under original sampled policies, whereas these counterfactual tails use deterministic mixed controllers and fixed worker heads; a reversed diagnostic GAE is not sufficient evidence of a training-code defect or a validated replacement.',
              'model_implementation_error_confirmed':False,'TTC_improving_repair_validated':False,'all_results_retained':True,'limitations':p['limitations']}
    result['decision']=decision;atomic_json(root/'next_step_decision.json',decision)
    atomic_json(root/'analysis.json',result);atomic_json(root/'logical_arms.json',logical)
    with (root/'sequence_effects.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(sorted(rows,key=lambda r:(r['seed'],r['data_seed'],r['anchor'],r['horizon'])))
    lines=['# 第2段2／4／8步连续选择反事实','',
           '在上一轮已锁定的全部48个第2段状态上，分别连续使用更新前或更新后任务头2、4、8次派工，然后恢复同一源分段控制器。工人头固定为各seed区间起点版本，针对实际任务正常响应。模型、奖励、动作掩码、PPO参数和实例不变。','',
           '模型区间仍为730第0→5回合、731第20→25回合、732第10→15回合。这里的步数是仿真派工决策，非训练回合。所有起点加8都在第2段内，没有截断或移动样本。','',
           f"本轮144组长度配对、288条逻辑分支：48个相同原控制器分支各重跑一次并在3种长度间复用，另跑144条替代序列，共192条主要物理续跑。额外3条替代1步轨迹只用于执行器技术核验；合计195条物理续跑。48条原控制器排程完整重现，新训练回合与优化器更新均为0。",'',
           '结论：在这批锁定状态中，2步尚未改变N02延期；4步出现1例改善、4例退化，8步出现1例改善、5例退化。4步是本次观察到延期效应的最短受测长度，不是整个调度问题的通用临界长度。新任务头并非在所有短序列上更好，不能按局部结果统一回退或统一强化。','',
           '训练方向：优先验证序列级信用分配及策略对齐的条件价值估计。先让价值审计的续跑控制器、工人头和动作分布与目标策略一致，再用4／8步回报差检查候选在未见实例上的估计精度与方差。当前不追加actor训练，不改终端奖励或PPO参数，保留U01已学到的有益选择。尚未确认代码错误或有效训练修复。','',
           '## N02交付：新序列减旧序列','',
           '负值表示新任务头更早或延期更少。每行48个相同起点；1步一行复用上一轮结果，没有重跑。各长度重复同一批状态，差值总和不是一个可执行新策略的成绩。','',
           '| 连续步数 | N02完成提前/持平/推迟 | 平均完成时间变化/分钟 | N02延期改善/持平/退化 | N02延期变化总和/分钟 |',
           '|---|---|---:|---|---:|']
    for h,a in overall.items():
        name='1（旧结果）' if h=='1' else h
        lines.append(f"| {name} | "+'/'.join(map(str,a['N02_completion_earlier_tie_later']))+f" | {a['N02_completion_mean_delta']:+.4f} | "+'/'.join(map(str,a['N02_tardiness_improve_tie_worse']))+f" | {a['N02_tardiness_delta_sum']:+.2f} |")
    lines+=['','## 总体交付与U01后果','',
            '| 步数 | 总TTC变化/分钟 | 总TTC改善/持平/退化 | 奖励改善/持平/退化 | U01延期变化/分钟 |',
            '|---|---:|---|---|---:|']
    for h,a in overall.items():
        lines.append(f"| {h} | {a['TTC_delta_sum']:+.2f} | "+'/'.join(map(str,a['TTC_improve_tie_worse']))+' | '+'/'.join(map(str,a['return_improve_tie_worse']))+f" | {a['U01_tardiness_delta_sum']:+.2f} |")
    lines+=['','## 分训练seed核对N02延期','',
            '| seed | 步数 | N02完成提前/持平/推迟 | N02延期改善/持平/退化 | N02延期变化/分钟 |',
            '|---|---|---|---|---:|']
    for seed,hs in by_seed.items():
        for h,a in hs.items():
            lines.append(f"| {seed} | {h} | "+'/'.join(map(str,a['N02_completion_earlier_tie_later']))+' | '+'/'.join(map(str,a['N02_tardiness_improve_tie_worse']))+f" | {a['N02_tardiness_delta_sum']:+.2f} |")
    lines+=['','## 序列概率方向与优势估计','',
            '每条实际访问的动作序列上，累加更新后减更新前的任务log概率；再比较新旧序列的差异。它是有限序列上的局部概率偏好变化，不是原训练器对这些状态执行了PPO，也不是中间模型的真实收益。两分支入口共用相同值函数，MC优势差与累计奖励差已逐对核对。','',
            '| 步数 | 非零奖励差 | 偏好更优/更差/近并列 | 起点critic GAE同向/反向/持平 | 终点critic GAE同向/反向/持平 |',
            '|---|---:|---|---|---|']
    for h,a in overall.items():
        cells=[]
        for k in ('0','1'):
            c=a['critics'][k];cells.append(f"{c['GAE_same_direction']}/{c['GAE_opposite_direction']}/{c['GAE_ties']}")
        pref=f"{a['preference_favors_better_finite_sequence']}/{a['preference_favors_worse_finite_sequence']}/{a['nonzero_return_preference_near_tie']}"
        lines.append(f"| {h} | {a['nonzero_return_pairs']} | {pref} | {cells[0]} | {cells[1]} |")
    lines+=['','## U01保护与解释边界','',
            '上一轮第4段48组U01单步保护结果按哈希冻结复用：3个状态有明确收益且更新方向同向，其余持平。本轮没有重跑新的第4段多步实验；上表另报告本轮第2段连续选择对U01的影响，二者不能混为一个独立测试结论。','',
            'N02是普通订单，按现有约定奖励，若只是更早完成但未改变延期，且没有改变加急订单响应，累计奖励可以保持不变。这属于冻结目标的口径，不能自动视为奖励代码错误，也不能擅自加入新的早完工奖励。','',
            '两种冻结critic来自原随机采样训练策略，本次后续是确定性分段混合控制器，且工人头固定在更新前版本，二者不完全对齐。GAE与这些有限续跑回报反向不能直接等同于真实训练优势出错。任何价值候选都应先对齐续跑策略及动作分布，避免把策略差异当作值函数精度问题。','',
            '样本仍来自8个既有验证实例、4个共享profile、3个warm-start区间和两个源路径，其中47个状态的原新任务都属于N02，1个为预先标记的同区段其他订单分歧。未重选状态、未改训练、未改变仿真，也未进行独立优势测试。不能由短序列样本推断所有第2段动作或整个调度问题。全部结果保留。','']
    (root/'第2段短序列反事实诊断.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({'report':str(root/'第2段短序列反事实诊断.md'),'overall':overall},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');analyze(p.parse_args().root)
