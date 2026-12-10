"""Apply the frozen paired learning/stability/OOD gates without new training."""
from pathlib import Path
from statistics import mean
import json
from .atomic_io import atomic_json


def analyze(root,p,rows):
    root=Path(root)
    if p.get('technical_fixture'):
        atomic_json(root/'analysis.json',{'technical_fixture':True,'no_research_claim':True,'logical_test_results':len(rows)})
        return
    arms=p['arms'];seeds=p['training_seeds'];labels=p['independent_test']['checkpoint_labels']
    models=[r for r in rows if r['method'] in arms]
    expected={(s,a,c['data_seed'],label) for s in seeds for a in arms for c in p['cases']['test'] for label in labels}
    actual={(r['rng_seed'],r['method'],r['data_seed'],r['checkpoint_kind']) for r in models}
    if expected!=actual or len(models)!=len(expected):raise ValueError('Paired test coverage incomplete')
    def group(seed,arm,label,q,sc):return [r for r in models if r['rng_seed']==seed and r['method']==arm and r['checkpoint_kind']==label and r['normal_order_quantity']==q and r['scenario']==sc]
    def avg(g,metric):
        if metric=='N01':return mean(next(o['tardiness_minutes'] for o in r['delivery']['orders'] if o['id']=='N01') for r in g)
        return mean(r['delivery'][metric] for r in g)
    def compare(seed,cand_label,base_label,q,sc,baseline_arm='base_guided'):
        a=group(seed,'task_work',cand_label,q,sc);b=group(seed,baseline_arm,base_label,q,sc)
        by_id={r['data_seed']:r for r in b}
        delta=[r['delivery']['weighted_tardiness_minutes']-by_id[r['data_seed']]['delivery']['weighted_tardiness_minutes'] for r in a]
        return {'mean_TTC_delta':mean(delta),'late_order_delta':sum(r['delivery']['deadline_violation_count'] for r in a)-sum(r['delivery']['deadline_violation_count'] for r in b),
                'N01_mean_delta':avg(a,'N01')-avg(b,'N01'),'wins_losses_ties':[sum(v<-1e-8 for v in delta),sum(v>1e-8 for v in delta),sum(abs(v)<=1e-8 for v in delta)]}
    primary={str(s):compare(s,'selected','selected',1,'S2') for s in seeds}
    own={str(s):compare(s,'selected','step0',1,'S2','task_work') for s in seeds}
    s0=[compare(s,'selected','selected',1,'S0') for s in seeds]+[compare(s,'selected','step0',1,'S0','task_work') for s in seeds]
    learn={'paired_TTC_each_seed_no_worse':all(x['mean_TTC_delta']<=1e-8 for x in primary.values()),
           'paired_TTC_two_seeds_better':sum(x['mean_TTC_delta']<-1e-8 for x in primary.values())>=2,
           'own_step0_each_seed_no_worse':all(x['mean_TTC_delta']<=1e-8 for x in own.values()),
           'own_step0_two_seeds_better':sum(x['mean_TTC_delta']<-1e-8 for x in own.values())>=2,
           'late_orders_not_increased':sum(x['late_order_delta'] for x in primary.values())<=0 and sum(x['late_order_delta'] for x in own.values())<=0,
           'S0_guard':all(x['mean_TTC_delta']<=1e-8 for x in s0),
           'N01_guard':all(x['N01_mean_delta']<=1e-8 for x in primary.values())}
    stable=[compare(s,'last','last',1,sc) for s in seeds for sc in ('S2','S0')]+[compare(s,'last','step0',1,sc,'task_work') for s in seeds for sc in ('S2','S0')]
    ood=[compare(s,'selected','selected',2,sc) for s in seeds for sc in ('S2','S0')]
    gates={'learning':all(learn.values()),'stability':all(x['mean_TTC_delta']<=1e-8 for x in stable),
           'generalisation':all(x['mean_TTC_delta']<=1e-8 for x in ood) and sum(x['late_order_delta'] for x in ood)<=0}
    import numpy as np
    profiles=sorted({r['profile_seed'] for r in group(seeds[0],'task_work','selected',1,'S2')})
    matrix=np.zeros((len(seeds),len(profiles)))
    for i,s in enumerate(seeds):
        for j,prof in enumerate(profiles):
            a=[r for r in group(s,'task_work','selected',1,'S2') if r['profile_seed']==prof]
            b=[r for r in group(s,'base_guided','selected',1,'S2') if r['profile_seed']==prof]
            matrix[i,j]=avg(a,'weighted_tardiness_minutes')-avg(b,'weighted_tardiness_minutes')
    rng=np.random.default_rng(13730);pi=rng.integers(0,len(seeds),(10000,len(seeds)));ci=rng.integers(0,len(profiles),(10000,len(profiles)))
    boot=matrix[pi[:,:,None],ci[:,None,:]].mean(axis=(1,2));interval=np.quantile(boot,[.025,.975]).tolist()
    summary={}
    for arm in arms:
        summary[arm]={}
        for label in labels:
            g=[r for r in models if r['method']==arm and r['checkpoint_kind']==label and r['normal_order_quantity']==1 and r['scenario']=='S2']
            summary[arm][label]={'mean_TTC':avg(g,'weighted_tardiness_minutes'),'late_orders':sum(r['delivery']['deadline_violation_count'] for r in g),'on_time_rate':avg(g,'on_time_rate'),'mean_rush':avg(g,'expedite_response_minutes')}
    out={'primary_per_seed':primary,'selected_vs_own_step0':own,'learning_checks':learn,'stability_comparisons':stable,'OOD_comparisons':ood,'gates':gates,
         'primary_summary':summary,'paired_bootstrap_95_interval':interval,'bootstrap_seed':13730,'warm_started_pairs':3,'no_significance_claim':True,'automatic_further_training':False}
    atomic_json(root/'analysis.json',out)
    text=['# 剩余工作量输入：配对短训结果','',f"已完成登记预算。学习门槛：{gates['learning']}；末回合稳定性：{gates['stability']}；负荷外推：{gates['generalisation']}。不自动追加训练。",'',
          '|版本/端点|q1/S2平均TTC|延期订单次数|准时率|加急响应|','|---|---:|---:|---:|---:|']
    for arm in arms:
        for label in labels:
            r=summary[arm][label];text.append(f"|{arm}/{label}|{r['mean_TTC']:.3f}|{r['late_orders']}|{r['on_time_rate']:.1%}|{r['mean_rush']:.3f}|")
    text+=['','|新训练seed|选中模型对基线TTC变化|对自身step0变化|N01对基线变化|','|---|---:|---:|---:|']
    for s in seeds:text.append(f"|{s}|{primary[str(s)]['mean_TTC_delta']:+.3f}|{own[str(s)]['mean_TTC_delta']:+.3f}|{primary[str(s)]['N01_mean_delta']:+.3f}|")
    text+=['',f"按训练对和profile整块配对bootstrap的描述性95%区间：{interval}。只有3个warm-start训练对，不作为显著性结论。",'',
           'step0、验证选中模型、第30回合和全部不利结果保留。独立测试在所有训练和验证选模锁定后才生成，未按测试挑选检查点。模型仍是模板派生仿真；本报告不证明工业交付保证或优于所有调度器。','']
    (root/'配对短训结果分析.md').write_text('\n'.join(text),encoding='utf-8')
