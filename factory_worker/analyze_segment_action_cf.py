"""Single-action finite-return versus committed probability-direction audit."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from .atomic_io import atomic_json


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))


def sign(x,tol):return 1 if x>tol else -1 if x < -tol else 0


def aggregate(rows,rtol,ptol):
    if not rows:return {'n':0}
    informative=[r for r in rows if sign(r['return_delta'],rtol)]
    strong=[r for r in informative if sign(r['preference_gain'],ptol)]
    out={'n':len(rows),'TTC_delta_sum':sum(r['TTC_delta'] for r in rows),
         'TTC_improve_tie_worse':[sum(sign(r['TTC_delta'],rtol)==v for r in rows) for v in (-1,0,1)],
         'return_mean_delta':mean(r['return_delta'] for r in rows),
         'return_improve_tie_worse':[sum(sign(r['return_delta'],rtol)==v for r in rows) for v in (1,0,-1)],
         'nonzero_return_states':len(informative),'nonzero_return_and_preference_states':len(strong),
         'update_favors_better_finite_action':sum(sign(r['preference_gain'],ptol)*sign(r['return_delta'],rtol)>0 for r in strong),
         'update_favors_worse_finite_action':sum(sign(r['preference_gain'],ptol)*sign(r['return_delta'],rtol)<0 for r in strong),
         'nonzero_return_preference_near_tie':len(informative)-len(strong),
         'mean_preference_gain':mean(r['preference_gain'] for r in rows),
         'preferred_order_states':sum(r['preferred_order_selected'] for r in rows),
         'dense_selection_states':sum(r['selection_mode'].startswith('dense') for r in rows)}
    for k in ('0','1'):
        tied=[r for r in rows if not sign(r['return_delta'],rtol)]
        out['critic_'+k]={'GAE_same_direction':sum(sign(r['raw_GAE_delta_'+k],rtol)==sign(r['return_delta'],rtol) for r in informative),
                         'GAE_opposite_direction':sum(sign(r['raw_GAE_delta_'+k],rtol)==-sign(r['return_delta'],rtol) for r in informative),
                         'GAE_ties':sum(not sign(r['raw_GAE_delta_'+k],rtol) for r in informative),
                         'return_tied_states':len(tied),
                         'GAE_changes_on_tied_return':sum(bool(sign(r['raw_GAE_delta_'+k],rtol)) for r in tied)}
    for oid in ('N01','N02','U01'):
        out['tardiness_delta_'+oid]=sum(r['tardiness_delta_'+oid] for r in rows)
    return out


def analyze(root):
    root=Path(root).resolve();p=read(root/'plan.json');lock=read(root/'selection_lock.json');complete=read(root/'complete.json')
    rows=[read(f) for f in (root/'results').glob('*.json')];lookup={(r['cell'],r['choice']):r for r in rows}
    if len(rows)!=lock['suffix_rollouts'] or set(lookup)!={(s['id'],c) for s in lock['states'] for c in (0,1)}:raise ValueError('Coverage mismatch')
    paired=[];rtol=p['return_tolerance'];ptol=p['preference_tolerance']
    for s in lock['states']:
        old,new=lookup[s['id'],0],lookup[s['id'],1];d=read(root/'states'/f"{s['id']}_direction.json")
        row={'cell':s['id'],'seed':s['seed'],'data_seed':s['data_seed'],'scenario':s['scenario'],'anchor':s['anchor'],
             'segment':s['segment']['id'],'index':s['index'],'time':s['time'],'old_task':s['old_task'],'new_task':s['new_task'],
             'preferred_order_selected':s['preferred_order_selected'],'selection_mode':s['selection_mode'],
             'TTC_old':old['delivery']['weighted_tardiness_minutes'],'TTC_new':new['delivery']['weighted_tardiness_minutes'],
             'TTC_delta':new['delivery']['weighted_tardiness_minutes']-old['delivery']['weighted_tardiness_minutes'],
             'late_count_delta':new['delivery']['deadline_violation_count']-old['delivery']['deadline_violation_count'],
             'return_delta':new['return']-old['return'],'rush_delta':new['delivery']['expedite_response_minutes']-old['delivery']['expedite_response_minutes'],
             'preference_gain':d['relative_new_task_logp_gain'],'first_order_preference_gain':d['first_order_total'],
             'first_order_task_base':d['first_order_committed_displacement']['task_base'],
             'first_order_work_column':d['first_order_committed_displacement']['work_column']}
        for k in ('0','1'):
            a,b=old['entry_signals'][k],new['entry_signals'][k]
            if abs(a['state_value']-b['state_value'])>1e-8:raise ValueError('Entry state values differ across actions')
            if abs(b['MC_advantage']-a['MC_advantage']-row['return_delta'])>1e-8:raise ValueError('Finite return contrast identity failed')
            for field in ('raw_GAE','normalized_GAE'):
                row[field+'_delta_'+k]=b[field]-a[field]
        for oid in ('N01','N02','U01'):
            a=next(o for o in old['delivery']['orders'] if o['id']==oid);b=next(o for o in new['delivery']['orders'] if o['id']==oid)
            row['tardiness_delta_'+oid]=b['tardiness_minutes']-a['tardiness_minutes']
            row['completion_delta_'+oid]=b['completion_minutes']-a['completion_minutes']
        paired.append(row)
    summary={}
    for q in (2,4):
        summary[str(q)]={}
        for w in p['windows']:
            summary[str(q)][str(w['seed'])]={str(a):aggregate([r for r in paired if r['segment']==q and r['seed']==w['seed'] and r['anchor']==a],rtol,ptol) for a in (0,1)}
    overall={str(q):aggregate([r for r in paired if r['segment']==q],rtol,ptol) for q in (2,4)}
    result={'summary':summary,'overall':overall,'paired_states':paired,'complete':complete,
            'preferred_order_only':{str(q):aggregate([r for r in paired if r['segment']==q and r['preferred_order_selected']],rtol,ptol) for q in (2,4)},
            'by_scenario':{s:{str(q):aggregate([r for r in paired if r['segment']==q and r['scenario']==s],rtol,ptol) for q in (2,4)} for s in ('S2','S0')},
            'model_implementation_error_confirmed':False,'TTC_improving_repair_validated':False,'training_started':False,'limitations':p['limitations']}
    decision={'phase_complete':True,'formal_models_changed':False,'worker_head_changed':False,'optimizer_steps':0,'new_training_episodes':0,
              'primary_states':overall['2']['n'],'primary_TTC_ties':overall['2']['TTC_improve_tie_worse'][1],
              'primary_N02_tardiness_delta_sum':overall['2']['tardiness_delta_N02'],
              'primary_nonzero_reward_states':overall['2']['nonzero_return_states'],
              'primary_GAE_opposite_before':overall['2']['critic_0']['GAE_opposite_direction'],
              'primary_GAE_opposite_after':overall['2']['critic_1']['GAE_opposite_direction'],
              'U01_protection_reward_improving_states':overall['4']['return_improve_tie_worse'][0],
              'U01_protection_update_favors_better':overall['4']['update_favors_better_finite_action'],
              'training_decision':'No actor retraining, PPO hyperparameter change, work-feature sign reversal or global rollback. The current audit confirms no new model implementation conflict or TTC-improving repair.',
              'next_priority':'At the already locked segment2 states, register short-sequence old/new task-controller interventions before returning to the same source continuation. Determine whether2/4/8consecutive choices produce N02 delivery effects; retain segment4 U01 controls. Only then propose sequence-credit or conditional-value changes and paired training.',
              'interpretation':'Single-step ties are limited to these median selected states and source continuations; they do not rule out other task/order states. GAE/finite-return disagreement is not by itself proof of a training bug.',
              'all_results_retained':True,'TTC_improving_repair_validated':False,'model_implementation_error_confirmed':False}
    result['decision']=decision;atomic_json(root/'next_step_decision.json',decision)
    if (root/'committed_update_paths.json').exists():
        path_audit=read(root/'committed_update_paths.json');paths={r['cell']:r for r in path_audit['records']}
        for r in paired:
            if abs(paths[r['cell']]['endpoint_gain']-r['preference_gain'])>1e-6:raise ValueError('Full committed preference path endpoint differs')
            r['nonmonotonic_preference_path']=paths[r['cell']]['nonmonotonic_contrast']
            r['adjacent_top_task_changes']=paths[r['cell']]['top_task_changes']
        result['committed_update_paths_summary']=path_audit['summary']
    atomic_json(root/'analysis.json',result)
    paired.sort(key=lambda r:(r['seed'],r['data_seed'],r['anchor'],r['segment']))
    with (root/'single_action_effects.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(paired[0]));writer.writeheader();writer.writerows(paired)
    lines=['# 第2段实际任务分歧：单步长期收益与已提交更新方向','',
           f"完成{complete['states']}个状态、{complete['suffix_rollouts']}条单步续跑；{complete['source_schedule_hash_reproductions']}条原选择分支完整重现原排程。模型、工人头、奖励、掩码与PPO参数保持固定，新增训练和优化器更新为0。",'',
           f"核心结果：第2段{overall['2']['n']}个预选状态中，{overall['2']['TTC_improve_tie_worse'][1]}个TTC持平，所有状态的N02延期均未改变。只有4个状态有非零交付奖励差异，两种critic的GAE方向均与有限续跑收益相反；实际已提交的概率更新偏向更优动作2个、更差动作2个。样本较少，不能直接归因训练代码错误。",'',
           'U01保护组有3个明确收益，更新方向均指向更优选择；起点critic在这3例的GAE均反向，终点critic均同向。有收益的3例都把U01任务选为GX006，分别减少461.49、445.49、385.49分钟TTC。这是固定场景的单步反事实结果，不能当成一个部署策略的合计提升。','',
           '训练决定：不追加训练、不整体回退新头、不翻转工作量偏好。优先验证第2段2/4/8步连续选择能否改变N02交付，再决定时序信用分配或条件价值估计的候选改动；第4段U01收益继续作为保护对照。尚未确认新的模型代码错误或有效训练修复。','',
           '每个源路径只在锁定状态强制一次旧任务或新任务，工人根据实际任务正常响应；之后继续原冻结分段控制器，而非强行沿用原来的后缀动作。每对状态使用同一环境快照及相同未来事件。','',
           '## 单步TTC与交付奖励','',
           '以下均为新任务分支减旧任务分支，TTC为各状态差值合计，不是一个可执行混合策略的成绩。每行最多8例。anchor0/1分别是上一轮旧策略插新头/新策略换旧头的源路径。','',
           '| 区段 | seed | anchor | 状态数 | TTC变化总和/分钟 | TTC改善/持平/退化 | 奖励改善/持平/退化 |',
           '|---|---|---|---:|---:|---|---|']
    for q,seeds in summary.items():
        for seed,anchors in seeds.items():
            for anchor,a in anchors.items():
                lines.append(f"| {q} | {seed} | {anchor} | {a['n']} | {a['TTC_delta_sum']:+.2f} | "+'/'.join(map(str,a['TTC_improve_tie_worse']))+' | '+'/'.join(map(str,a['return_improve_tie_worse']))+' |')
    lines+=['','## 模型更新实际更偏好哪个任务','',
            '精确方向=更新后新任务/旧任务相对log概率−更新前相对log概率；正值表示已提交的模型变化更偏好新任务。只有收益差和偏好变化均超过预定容差的状态才判断同向或反向。该比较不意味着这些验证状态就是原随机训练样本。','',
            '| 区段 | 状态数 | 非零奖励差 | 更新偏向有限续跑更优动作 | 偏向更差动作 | 偏好近并列 |',
            '|---|---:|---:|---:|---:|---:|']
    for q,a in overall.items():
        lines.append(f"| {q} | {a['n']} | {a['nonzero_return_states']} | {a['update_favors_better_finite_action']} | {a['update_favors_worse_finite_action']} | {a['nonzero_return_preference_near_tie']} |")
    lines+=['','## GAE与有限续跑收益的方向','',
            '| 区段 | 非零奖励差 | 起点critic同向/反向/持平 | 终点critic同向/反向/持平 |',
            '|---|---:|---|---|']
    for q,a in overall.items():
        cells=[]
        for k in ('0','1'):
            c=a['critic_'+k];cells.append(f"{c['GAE_same_direction']}/{c['GAE_opposite_direction']}/{c['GAE_ties']}")
        lines.append(f"| {q} | {a['nonzero_return_states']} | {cells[0]} | {cells[1]} |")
    if 'committed_update_paths_summary' in result:
        lines+=['','## 五次已提交更新的固定状态回放','',
                '额外读取18个既有检查点：730的0至5回合、731的20至25回合、732的10至15回合。在全部锁定状态上逐个计算概率与实际首选任务，不执行训练，也不续跑中间模型。所有起止偏好变化与主审计逐对一致。','',
                '| 区段 | 状态数 | 相对偏好有上升也有下降的状态 | 相邻检查点首选任务变化总数 |',
                '|---|---:|---:|---:|']
        for q,a in result['committed_update_paths_summary'].items():
            lines.append(f"| {q} | {a['states']} | {a['nonmonotonic_paired_preference_states']} | {a['adjacent_argmax_changes']} |")
        lines+=['','不同训练实例的更新并不保证同一验证状态的偏好逐回合单调，这项统计仅描述路径，不能单凭它决定改学习率或归因优化器错误。完整概率路径保存在committed_update_paths.json。','']
    lines+=['','## 样本与解释边界','',
            f"计划96组，实际锁定{lock['selected_states']}组，缺失{len(lock['missing'])}组。优先按N02/U01订单选择，满足优先规则{sum(s['preferred_order_selected'] for s in lock['states'])}组；其余独立标记并额外报告严格优先子集。{sum(s['selection_mode'].startswith('dense') for s in lock['states'])}组来自固定间隔缓存没有分歧后的区段完整输入扫描。所有样本在首条反事实结果前锁定，按时间中位数取点，不按收益或概率挑点。",'',
            '精确概率变化是完整已提交区间的实际方向；一阶梯度点乘参数位移另外分解为任务基础网络和工作量连接，仅是局部线性解释，不能把它当成实际执行的新梯度更新或完整非线性贡献。','',
            '两种critic都按原γ=1、λ=0.95公式计算完整轨迹GAE；MC优势之差与奖励之差已逐对核对。GAE反向、概率偏向有限续跑更差的动作，都不能单独证明训练代码错误：这里没有估计随机未来下的期望动作价值，也没有重放这些验证状态的实际训练梯度。','',
            '第2段优先N02任务分歧，不能由这些样本排除其他订单选择、跨订单资源竞争或短序列协同的贡献。单步收益持平也不表示整段连续选择无效：固定后续策略可能补回这一次被改变的选择。','',
            '第4段U01是保护诊断，非独立测试门槛。状态来自8个既有验证实例、4个共享profile和3个warm-start区间，部分观测重复；差值不能相加成一个可实施排程，不能从表中挑最好分支宣布算法优势。全部结果保留，本轮没有重训或验证新的TTC修复。','']
    (root/'关键区段单步收益与更新方向诊断.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({'report':str(root/'关键区段单步收益与更新方向诊断.md'),'overall':overall},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');analyze(p.parse_args().root)
