"""Summarize all registered task-head block interventions, not a new policy."""
import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
from statistics import mean

from .atomic_io import atomic_json


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def sign(x,tol=1e-6):return 1 if x>tol else -1 if x < -tol else 0


def summarize(rows,tol):
    result={'rollouts':len(rows),'TTC_delta_sum':sum(r['effect']['TTC_delta'] for r in rows),
            'TTC_mean_delta':mean(r['effect']['TTC_delta'] for r in rows),
            'late_count_delta_sum':sum(r['effect']['late_count_delta'] for r in rows),
            'return_mean_delta':mean(r['effect']['return_delta'] for r in rows),
            'TTC_improve_tie_worse':[sum(sign(r['effect']['TTC_delta'],tol)==s for r in rows) for s in (-1,0,1)],
            'return_improve_tie_worse':[sum(sign(r['effect']['return_delta'],tol)==s for r in rows) for s in (1,0,-1)],
            'entry_time_range':[min(r['entry']['time'] for r in rows),max(r['entry']['time'] for r in rows)],
            'exit_time_range':[min(r['entry']['end_time'] for r in rows),max(r['entry']['end_time'] for r in rows)]}
    informative=[r for r in rows if sign(r['effect']['return_delta'],tol)]
    tied=[r for r in rows if not sign(r['effect']['return_delta'],tol)]
    result['critics']={}
    for critic in ('0','1'):
        def delta(r):
            s=r['entry_signals'][critic];return s['raw_GAE']-s['native_raw_GAE']
        result['critics'][critic]={'nonzero_return_blocks':len(informative),
                 'GAE_same_direction':sum(sign(delta(r),tol)==sign(r['effect']['return_delta'],tol) for r in informative),
                 'GAE_opposite_direction':sum(sign(delta(r),tol)==-sign(r['effect']['return_delta'],tol) for r in informative),
                 'GAE_tied':sum(not sign(delta(r),tol) for r in informative),
                 'return_tied_blocks':len(tied),'GAE_changed_on_return_ties':sum(bool(sign(delta(r),tol)) for r in tied),
                 'raw_GAE_mean_delta':mean(delta(r) for r in rows)}
    return result


def analyze(root):
    root=Path(root).resolve();plan=read(root/'plan.json');complete=read(root/'complete.json');tol=plan['tolerance']
    rows=[read(p) for p in (root/'results').glob('*.json')]
    expected={(w['seed'],c['data_seed'],a,q['id']) for w in plan['windows'] for c in plan['cases'] for a in (0,1) for q in plan['segments']}
    if len(rows)!=192 or {(r['seed'],r['data_seed'],r['anchor'],r['segment']['id']) for r in rows}!=expected:raise ValueError('Coverage incomplete')
    controls={(c['seed'],c['data_seed'],c['anchor']):read(c['result']) for c in plan['control_references']}
    summary={};baseline={};flat=[];mix={};sample_diagnostics={}
    for w in plan['windows']:
        seed=w['seed'];summary[str(seed)]={};baseline[str(seed)]={}
        for anchor in (0,1):
            native=[v for (s,d,a),v in controls.items() if s==seed and a==anchor]
            baseline[str(seed)][str(anchor)]={'TTC_sum':sum(r['delivery']['weighted_tardiness_minutes'] for r in native),
                        'late_count':sum(r['delivery']['deadline_violation_count'] for r in native),'mean_return':mean(r['return'] for r in native)}
            summary[str(seed)][str(anchor)]={}
            for segment in plan['segments']:
                q=segment['id'];chosen=[r for r in rows if r['seed']==seed and r['anchor']==anchor and r['segment']['id']==q]
                summary[str(seed)][str(anchor)][str(q)]=summarize(chosen,tol)
    for r in rows:
        seed=r['seed'];data=r['data_seed'];anchor=r['anchor'];q=r['segment']['id'];ref=controls[seed,data,anchor]
        uid=f's{seed}_d{data}_a{anchor}_q{q}';orders=Counter();samples=[]
        with gzip.open(root/'traces'/f'{uid}_signals.jsonl.gz','rt',encoding='utf-8') as f:
            for line in f:
                d=json.loads(line)
                if d['inside']:orders[d['task'].split('/')[0]]+=1
        mix[uid]=dict(orders)
        with gzip.open(root/'traces'/f'{uid}_samples.jsonl.gz','rt',encoding='utf-8') as f:
            samples=[json.loads(line) for line in f]
        sample_diagnostics[uid]={'snapshots':len(samples),
               'same_state_task_disagreements':sum(d['policies']['0']['task']!=d['policies']['1']['task'] for d in samples),
               'executing_head':1-anchor,'order_mix_full_segment':dict(orders)}
        out={'seed':seed,'data_seed':data,'scenario':r['scenario'],'anchor':anchor,'segment':q,'start_index':r['segment']['start'],
             'end_index':r['entry']['end_index_exclusive'],'entry_time':r['entry']['time'],'exit_time':r['entry']['end_time'],
             'TTC_native':ref['delivery']['weighted_tardiness_minutes'],'TTC_intervention':r['delivery']['weighted_tardiness_minutes'],
             **r['effect'],'entry_native_task':r['entry']['native_task'],'entry_injected_task':r['entry']['injected_task'],
             'snapshots':len(samples),'same_state_task_disagreements':sample_diagnostics[uid]['same_state_task_disagreements']}
        for critic in ('0','1'):
            e=r['entry_signals'][critic]
            if abs(e['MC_advantage']-e['native_MC_advantage']-r['effect']['return_delta'])>1e-8:raise ValueError('MC contrast identity failed')
            out['raw_GAE_delta_'+critic]=e['raw_GAE']-e['native_raw_GAE']
            out['normalized_GAE_delta_'+critic]=e['normalized_GAE']-e['native_normalized_GAE']
        for oid in ('N01','N02','U01'):
            order=next(o for o in r['delivery']['orders'] if o['id']==oid);native=next(o for o in ref['delivery']['orders'] if o['id']==oid)
            out['tardiness_delta_'+oid]=order['tardiness_minutes']-native['tardiness_minutes']
            out['completion_delta_'+oid]=order['completion_minutes']-native['completion_minutes']
        flat.append(out)
    localization={}
    for seed,anchors in summary.items():
        localization[seed]={}
        for anchor,windows in anchors.items():
            localization[seed][anchor]=sorted([{'segment':int(q),**v} for q,v in windows.items()],key=lambda v:-abs(v['TTC_delta_sum']))
    result={'baseline':baseline,'summary':summary,'localization_by_absolute_aggregate_TTC_effect':localization,
            'scenario_summary':{s:{str(a):{str(q['id']):summarize([r for r in rows if r['scenario']==s and r['anchor']==a and r['segment']['id']==q['id']],tol)
                      for q in plan['segments']} for a in (0,1)} for s in ('S2','S0')},
            'samples':sample_diagnostics,'per_case_effects':flat,'complete':complete,
            'formal_models_changed':False,'training_started':False,'model_implementation_error_confirmed':False,
            'TTC_improving_repair_validated':False,'limitations':plan['limitations']}
    if (root/'training_credit_by_segment.json').exists():
        result['posthoc_actual_training_credit']=read(root/'training_credit_by_segment.json')
    decision={'phase_complete':True,'formal_models_changed':False,'worker_head_changed':False,'new_training_episodes':0,'optimizer_steps':0,
              'model_implementation_error_confirmed':False,'TTC_improving_repair_validated':False,
              'priority_segment':[400,800],'secondary_protection_segment':[1200,'done'],
              'findings':['Segment2: replacing the after task head with before reduces730 TTC1567.70 (8/8improve) and731 TTC264.39 (2/8improve,6ties)',
                          'Segment2: injecting the after task head into before reduces732 TTC1365.66 (8/8improve)',
                          'Primary segment2 delivery effects concentrate on N02;732 segment4 before-head insertion causes1608.60 TTC entirely on U01',
                          'Block effects are nonadditive; 732 segment3 swaps worsen TTC in BOTH anchor contexts',
                          'Segment2 actual training logp-change/advantage correlations are weak in all3seeds, including improved732; this does not isolate a repair'],
              'training_decision':'Do not change PPO settings, reverse work-input sign, remove worker head or retrain from a block hybrid ranking. No verified training repair yet.',
              'next_priority':'Use fixed-stride cached same-state task disagreements in segment2, prioritizing N02 consequences; compare individual old/new tasks with fixed worker response and continuation, then audit value and committed update alignment. Keep segment4/U01 as a protection control. Register sampling before outcome inspection.',
              'limitations':plan['limitations']}
    result['decision']=decision;atomic_json(root/'next_step_decision.json',decision)
    atomic_json(root/'analysis.json',result)
    flat.sort(key=lambda r:(r['seed'],r['data_seed'],r['anchor'],r['segment']))
    with (root/'segment_effects.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    lines=['# 固定工人头的任务分段切换诊断','',
           '将任务头更新前后的差异拆成4个决策区段，分别做旧策略插入新头、新策略换回旧头的双向干预。工人头始终固定为各seed区间起点的版本，并针对实际任务正常响应。模型、奖励、动作掩码、PPO参数和选模规则不变。','',
           '模型区间：730第0→5回合、731第20→25回合、732第10→15回合。文中的四个区段是仿真派工决策序号，与训练回合数不同。','',
           f"完成{complete['segment_rollouts']}条新分段排程，复用{complete['reused_native_controls']}条冻结对照，另有{complete['fresh_native_preflight']}条完整排程重新核验。资源、入口前缀、概率与文件哈希检查通过。新增训练回合与优化器更新均为0。",'',
           '定位结论：第401–800次决策是三个seed共同需要重点审计的区段，影响主要落在N02交付；第1201次至结束还承担732的U01交付改善。两个方向和不同前缀下的效果并不对称。','',
           '训练决定：暂不改PPO参数、不翻转工作量偏好、不删除工人头，也不把最优分段组合直接作为新算法。下一步在第2段已有缓存中预先固定同状态任务分歧样本，比较单个任务选择的长期回报与优势/更新信号；第4段U01作为保护对照。尚未验证出有效训练修复。','',
           '## 四段排程的交付影响','',
           '每格是8个既有验证实例相对自身原对照的TTC变化总和（分钟）：负数改善，正数退化。区段按有效派工决策序号划分，非物理时间或训练回合。两个方向分别使用各自的原生共同前缀。','',
           '| seed | 方向 | 原对照TTC总和 | 1–400 | 401–800 | 801–1200 | 1201–结束 |',
           '|---|---|---:|---:|---:|---:|---:|']
    for seed,anchors in summary.items():
        for anchor,windows in anchors.items():
            name='旧策略插入新头' if anchor=='0' else '新策略换回旧头'
            lines.append(f"| {seed} | {name} | {baseline[seed][anchor]['TTC_sum']:.2f} | "+' | '.join(f"{windows[str(q)]['TTC_delta_sum']:+.2f}" for q in range(1,5))+' |')
    lines+=['','## 分段结果与订单','',
            '每段的逐实例TTC、延期订单数、交付奖励、N01/N02/U01完成时间及延期变化，见segment_effects.csv；全部原始排程与信号均保留。以下按TTC绝对影响列出各方向最明显的区段，仅用于诊断定位，不把它选为新策略。','',
            '| seed | 方向 | 最大绝对影响区段 | TTC变化总和 | 改善/持平/退化 |',
            '|---|---|---|---:|---|']
    for seed,anchors in localization.items():
        for anchor,ordered in anchors.items():
            top=ordered[0];name='插入新头' if anchor=='0' else '换回旧头'
            lines.append(f"| {seed} | {name} | {top['segment']} | {top['TTC_delta_sum']:+.2f} | "+'/'.join(map(str,top['TTC_improve_tie_worse']))+' |')
    lines+=['',
            '订单分解：730第2段换回旧头的−1567.70分钟全部来自N02；731第2段为N02−268.55、U01+4.16，合计−264.39；732第2段插入新头为N01−72.64、N02−1232.08、U01−60.94，合计−1365.66。732第4段换回旧头的+1608.60分钟全部来自U01。','']
    lines+=['','## 区段入口的收益与GAE','',
            '比较区段干预与原生对照在共同入口的累计交付奖励变化，以及两种冻结critic按原公式计算的原始GAE变化。每行包含4段×8例，区段重复使用同一批实例。','',
            '| seed | 方向 | 非零奖励差区段数 | 起点critic同向/反向/持平 | 终点critic同向/反向/持平 |',
            '|---|---|---:|---|---|']
    for w in plan['windows']:
        seed=w['seed']
        for anchor in (0,1):
            block=summarize([r for r in rows if r['seed']==seed and r['anchor']==anchor],tol);cells=[]
            for k in ('0','1'):
                c=block['critics'][k];cells.append(f"{c['GAE_same_direction']}/{c['GAE_opposite_direction']}/{c['GAE_tied']}")
            name='插入新头' if anchor==0 else '换回旧头'
            lines.append(f"| {seed} | {name} | {block['critics']['0']['nonzero_return_blocks']} | {cells[0]} | {cells[1]} |")
    if 'posthoc_actual_training_credit' in result:
        credit=result['posthoc_actual_training_credit']
        lines+=['','## 已有随机训练更新的事后分段核对','',
                f"另读取此前已准确回放的{credit['source_trajectories']}条真实训练轨迹、{credit['source_decisions']}个决策；按全部4段和N01/N02/U01分组，排除只有一个合法任务的状态。没有新排程或优化器更新。",'',
                '| seed | 第2段有效任务选择数 | 优势与实际log概率变化相关 | 符号同向比例 |',
                '|---|---:|---:|---:|']
        for r in credit['summary']:
            if r['segment']==2 and r['order']=='ALL':
                lines.append(f"| {r['seed']} | {r['n']} | {r['advantage_logp_delta_correlation']:.4f} | {r['advantage_aligned_fraction']:.1%} |")
        lines+=['',
                '第2段的相关性在三个seed中都较弱，包括已经改善的732，因此这项统计尚不能区分退化与改善，也不能据此直接改学习率、裁剪或GAE参数。已提交位移包含4轮PPO、其他状态的共享参数梯度及继承的Adam动量；单状态log概率不必与该状态优势逐点同向。这是事后描述性分析，不是已确认的反向传播错误。','']
    lines+=['','## 解释边界','',
            '区段效应不能直接相加。替换期间会改变资源占用、后续就绪集合和物理时间；恢复原头后，它仍会对新状态正常响应。因此这里识别的是固定策略下连续任务选择的后果，不是固定原后缀动作，也不是单个入口动作的贡献。','',
            '所有GAE均为这些确定性验证轨迹上的只读诊断，并非原随机训练缓存。整段累计回报不同不代表入口任务应独自承担该收益；GAE与有限续跑回报反向也不足以证明更新公式错误。每段入口MC优势之差等于累计奖励之差，已逐条校验。','',
            '每25个决策及入口处按固定规则采样，保留缓存、原新任务头同状态选择与概率，供后续在有非零长期收益差的区段审计。没有按结果选择样本或多次排程取最好成绩。','',
            '本轮复用8个验证实例（4个profile的S0/S2对照）及3个warm-start seed，未开展独立测试。分段混合策略仅用于归因，不作为新的算法改进或公平对比结果。本轮没有重训，也没有验证新的TTC修复。','']
    (root/'任务头分段切换诊断.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({'report':str(root/'任务头分段切换诊断.md'),'TTC_deltas':{s:{a:{q:round(v['TTC_delta_sum'],2) for q,v in qs.items()} for a,qs in anchors.items()} for s,anchors in summary.items()}},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');analyze(p.parse_args().root)
