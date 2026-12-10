"""Aggregate the frozen factorial diagnosis. No selection or training."""
import argparse
import gzip
from itertools import product
import json
from pathlib import Path
from statistics import mean

from .atomic_io import atomic_json


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def trace(path):
    with gzip.open(path,'rt',encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def first_difference(before, after):
    for i,(a,b) in enumerate(zip(before,after)):
        if (a['time'],a['task'],a['workers'])!=(b['time'],b['task'],b['workers']):
            return {'index':i,'before':a,'after':b}
    return None


def summary(rows):
    return {'cases': len(rows), 'TTC_sum': sum(r['delivery']['weighted_tardiness_minutes'] for r in rows),
            'TTC_mean': mean(r['delivery']['weighted_tardiness_minutes'] for r in rows),
            'late_count': sum(r['delivery']['deadline_violation_count'] for r in rows),
            'rush_mean': mean(r['delivery']['expedite_response_minutes'] for r in rows),
            'return_mean': mean(r['return'] for r in rows),
            'orders': {oid: {'TTC_sum': sum(next(o for o in r['delivery']['orders'] if o['id']==oid)['tardiness_minutes'] for r in rows),
                             'completion_mean': mean(next(o for o in r['delivery']['orders'] if o['id']==oid)['completion_minutes'] for r in rows)} for oid in ('N01','N02','U01')}}


def analyze(root):
    root=Path(root).resolve(); plan=read(root/'plan.json'); complete=read(root/'complete.json')
    rows=[read(p) for p in (root/'behavior').glob('*.json')]
    credits=[read(p) for p in sorted((root/'credit').glob('*.json'))]
    if len(rows)!=192 or len(credits)!=15 or not complete['protected_files_unchanged']:raise ValueError('Incomplete diagnosis')
    seeds={}
    for w in plan['windows']:
        seed=w['seed']; part=[r for r in rows if r['seed']==seed]
        combos={b:summary([r for r in part if r['bits']==b]) for b in plan['combos']}
        marginal={}
        for index,name in enumerate(plan['bits']):
            changes=[]
            for other in product('01',repeat=2):
                bits=list(other);bits.insert(index,'0');a=''.join(bits);bits[index]='1';b=''.join(bits)
                changes.append({'from':a,'to':b,'TTC_sum_delta':combos[b]['TTC_sum']-combos[a]['TTC_sum'],
                                'late_count_delta':combos[b]['late_count']-combos[a]['late_count']})
            marginal[name]={'mean_conditional_TTC_sum_delta':mean(d['TTC_sum_delta'] for d in changes),'conditional_changes':changes}
        endpoints={}
        for bits in ('000','111'):
            endpoint_rows=[r for r in part if r['bits']==bits]
            state={}
            for compared in plan['combos']:
                state[compared]={}
                for role in ('task','crew'):
                    ds=[r['same_state'][compared][role] for r in endpoint_rows]
                    state[compared][role]={k:sum(d[k] for d in ds) for k in ('multiple_choice_states','choice_flips','robust_states','robust_flips')}
                    state[compared][role]['mean_before_entropy']=sum(d['before_entropy'].get('mean',0)*d['before_entropy']['n'] for d in ds)/max(1,sum(d['before_entropy']['n'] for d in ds))
                    state[compared][role]['mean_after_entropy']=sum(d['after_entropy'].get('mean',0)*d['after_entropy']['n'] for d in ds)/max(1,sum(d['after_entropy']['n'] for d in ds))
            endpoints[bits]=state
        update=[c for c in credits if c['seed']==seed]
        credit_summary={'episodes':[c['episode'] for c in update],
                        'mean_MC_residual_RMS':mean(c['value_advantages']['sampled_MC_residual']['rms'] for c in update),
                        'mean_MC_residual_bias':mean(c['value_advantages']['sampled_MC_residual']['mean'] for c in update),
                        'mean_raw_GAE_std':mean(c['value_advantages']['raw_GAE']['std'] for c in update),
                        'mean_clip_multiplier_first_minibatch':mean(c['first_minibatch']['global_clip_multiplier'] for c in update),
                        'roles':{}}
        for role in ('task','crew'):
            ds=[c['actual_committed_change'][role] for c in update]
            credit_summary['roles'][role]={'mean_advantage_aligned_fraction':mean(d['advantage_aligned_fraction'] for d in ds if d['advantage_aligned_fraction'] is not None),
                                           'mean_advantage_logp_correlation':mean(d['advantage_logp_change_correlation'] for d in ds if d['advantage_logp_change_correlation'] is not None),
                                           **{k:sum(d[k] for d in ds) for k in ('multiple_choice_states','choice_flips','robust_states','robust_flips')}}
        credit_summary['gradient_roles']={role:{key:mean(c['first_minibatch']['roles'][role][key] for c in update)
                                               for key in ('policy_gradient_norm','entropy_gradient_norm','value_gradient_norm','actual_parameter_delta_norm')}
                                           for role in ('task_base','work_column','worker','critic')}
        differences=[]
        for case in plan['cases']:
            data_seed=case['data_seed'];before=trace(root/'traces'/f's{seed}_d{data_seed}_B000_decisions.jsonl.gz')
            for bits in ('100','010','001','110','111'):
                after=trace(root/'traces'/f's{seed}_d{data_seed}_B{bits}_decisions.jsonl.gz')
                differences.append({'data_seed':data_seed,'bits':bits,'first_difference':first_difference(before,after)})
        seeds[str(seed)]={'window':[w['before'],w['after']], 'factorial':combos,'marginal':marginal,
                          'same_state':endpoints,'credit':credit_summary,
                          'first_divergences':differences,
                          'per_case':[{'data_seed':r['data_seed'],'scenario':r['scenario'],'bits':r['bits'],
                                       'TTC':r['delivery']['weighted_tardiness_minutes'],'late':r['delivery']['deadline_violation_count']} for r in part]}
    result={'seeds':seeds,'complete':complete,'new_implementation_error_confirmed':False,
            'new_TTC_improving_repair_verified':False,'additional_training_started':False,
            'limitations':plan['limitations']}
    atomic_json(root/'analysis.json',result)
    lines=['# 固定模型更新诊断：730、731与732','',
           '本轮固定原六个模型，不修改参数、奖励、动作掩码或选模规则。只诊断 task_work 的三个五回合变化区间，复用原8个验证实例。',
           '',f"完成{complete['behavior_rollouts']}次分支交叉排程，{complete['endpoint_reproductions']}次原端点重现，回放{complete['existing_trajectory_replays']}条既有随机训练轨迹；新训练回合与优化器更新均为0。原始文件哈希保持一致。",'',
           '## 分支对照','',
           'B=任务基础网络，X=绝对剩余工作量连接，W=工人网络；0取区间起点，1取区间终点。工人始终根据当前实际任务正常响应。行为对照的critic固定在起点。TTC为8实例总和，非原独立测试均值。','',
           '| seed（区间） | B0X0W0 | B1X0W0 | B0X1W0 | B0X0W1 | B1X1W0 | B1X0W1 | B0X1W1 | B1X1W1 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    order=['000','100','010','001','110','101','011','111']
    for seed,d in seeds.items():
        a,b=d['window'];lines.append(f"| {seed}（{a}→{b}） | "+' | '.join(f"{d['factorial'][key]['TTC_sum']:.2f}" for key in order)+' |')
    lines += ['',
              '本轮完整交叉对照显示：730单独替换工作量连接就重现全部端点退化，换任务基础网络或工人网络不改变TTC；731的任务基础网络单独替换导致268.55分钟TTC，再与新工作量连接组合后为288.71分钟；732单独换任务基础网络即可把1456.02分钟降到0，单换工作量连接只减少24分钟。三个区间的工人网络交叉替换均未改变TTC。上述归因仅限本轮模型、区间与8个验证实例。','']
    lines+=['','## 逐seed证据','']
    for seed,d in seeds.items():
        f=d['factorial'];c=d['credit'];lines += [f'### {seed}', '',
            f"原端点：延期订单观测数 {f['000']['late_count']}→{f['111']['late_count']}，TTC {f['000']['TTC_sum']:.2f}→{f['111']['TTC_sum']:.2f}分钟。",'',
            '| 单独替换（其他保持起点） | TTC变化/分钟 | 延期订单变化 |','|---|---:|---:|']
        for key,label in [('100','任务基础网络'),('010','剩余工作量连接'),('001','工人网络'),('110','完整任务头')]:
            lines.append(f"| {label} | {f[key]['TTC_sum']-f['000']['TTC_sum']:+.2f} | {f[key]['late_count']-f['000']['late_count']:+d} |")
        lines+=['',f"逐工序更新信号：5条真实训练轨迹的 critic−采样累计回报偏差均值 {c['mean_MC_residual_bias']:.4f}、RMS均值 {c['mean_MC_residual_RMS']:.4f}；原始GAE标准差均值 {c['mean_raw_GAE_std']:.4f}。这只是采样轨迹残差，不能当作条件价值精度。",'']
        for role,label in [('task','任务'),('crew','工人')]:
            r=c['roles'][role];s=d['same_state']['000']['111'][role]
            lines.append(f"- {label}：实际已提交更新在训练缓存上的优势/所选动作log概率变化相关均值 {r['mean_advantage_logp_correlation']:.3f}，符号一致比例均值 {r['mean_advantage_aligned_fraction']:.1%}；有效多选状态 {r['multiple_choice_states']} 个、排序改变 {r['choice_flips']} 个。原起点验证轨迹同状态对照改变 {s['choice_flips']}/{s['multiple_choice_states']} 个（原间隔>1e-6的改变 {s['robust_flips']}/{s['robust_states']}）。")
        lines+=['', '第一小批次梯度与完整4轮PPO的已提交更新分开记录；两者方向不一致不能直接判定实现错误。','']
    if (root/'sensitivity_summary.json').exists():
        sensitivity=read(root/'sensitivity_summary.json')
        result['post_hoc_sensitivity_summary']=sensitivity
        atomic_json(root/'analysis.json',result)
        lines += ['## 只读工作量敏感性补查','',
                  '从15条已回放训练缓存中，固定每25个决策取1个，再保留有多个可选任务且工作量不同的状态，共598个；不新增排程或更新。以下为保持其他输入不变，任务logit对工作量输入（单位：工作日）的偏导均值；是局部评分变化，不是TTC因果收益。','',
                  '| seed | 状态数 | 起点完整任务头 | 仅换工作量连接 | 仅换任务基础网络 | 终点完整任务头 |',
                  '|---|---:|---:|---:|---:|---:|']
        for s in sensitivity['seeds']:
            ds=s['summary'];lines.append(f"| {s['seed']} | {ds['00']['states']} | "+' | '.join(f"{ds[k]['mean_logit_derivative_per_workday']:+.5f}" for k in ('00','01','10','11'))+' |')
        lines += ['',
                  '730从零工作量影响学成负向工作量偏好；731在基础网络与连接联合变化后由正转负；732则在保持负向工作量偏好的同时改善。因此不能统一用“偏向长工序”或“偏向短工序”解释三个seed，也不能直接把输入符号改成相反值作为修复。','',
                  '实例82000中，730起点首选N01/GX001（剩余128分钟），终点首选N01/GX025（14分钟）；731首选从GX006（256分钟）改为GX025（14分钟）；732第一次分歧发生在第15个决策（t=74），从GX023（110分钟）改为GX024（112分钟）。这是共同前缀后的动作差异，不能把整段TTC变化全部归因于该单次选择。','']
    lines += ['## 判断边界','',
              '交叉分支是定位工具，混合网络没有经过联合训练；不能把某个混合分支成绩当成新算法的独立收益。工人特征未加入新工作量输入，因此任务与工人的耦合变化来自实际任务、资源与状态。', '',
              '三个五回合区间经历了不同训练实例，不能仅按轨迹残差均值横向评定哪个seed的价值网络更准确。优势与动作概率变化相关性、第一小批次梯度及近并列排序，只能支持定位，不能证明单个动作的长期因果收益。','',
              '下一步先在首个任务分歧状态，固定既有模型，分别强制执行原任务与新任务，再让工人正常响应并续跑，比较TTC和累计交付奖励。优先覆盖730的工作量排序、731与732相反的任务网络排序变化；用同状态反事实核对排序改变与优势信号是否一致，再决定是否设计下游关键性/交期余裕度或信用分配的单因素候选。','',
              '当前诊断不重选模型，不放宽N01保护门槛。是否改变训练机制，需要在本轮证据上另行提出单因素方案，并经新实例与配对短训验证。本轮没有验证新的TTC修复，也未追加正式训练。','']
    (root/'固定模型更新诊断.md').write_text('\n'.join(lines),encoding='utf-8')
    atomic_json(root/'next_step_decision.json',{'current_phase_complete':True,'formal_models_changed':False,
                'new_training_episodes':0,'optimizer_steps':0,'new_implementation_error_confirmed':False,
                'new_TTC_improving_repair_verified':False,'longer_training_authorized_by_this_diagnosis':False,
                'findings':['730: work column alone reproduces all endpoint TTC deterioration on8validation cases',
                            '731: base-task update causes268.55 TTC, joint new work column increases this to288.71',
                            '732: base-task update alone removes1456.02 TTC; work-column-only reduces24',
                            'Changing worker heads has zero TTC effect across the full factorial'],
                'next_readonly_priority':'At first divergent task states, force old/new tasks with normal worker response; compare downstream TTC and cumulative delivery reward under frozen continuations. Check GAE/choice alignment before proposing a single-factor training change',
                'scope':'Diagnostic validation reuse; no independent superiority claim or test-based reselection'})
    print(json.dumps({'report':str(root/'固定模型更新诊断.md'),'seeds':{s:{'before':d['factorial']['000']['TTC_sum'],'after':d['factorial']['111']['TTC_sum']} for s,d in seeds.items()}},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');analyze(p.parse_args().root)
