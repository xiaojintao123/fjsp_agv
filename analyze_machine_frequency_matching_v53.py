"""Frequency-quality gates are reported before TTC interpretation."""
import collections
import statistics as st
import machine_frequency_matching_v53 as c

NAMES=dict(mean='原mean',inside='原mu中心受限采样',full='完整Gaussian',zero_inside='零中心受限提案',uniform_top='集合内均匀选择',adjust_top='优先调整项',native='原Lei参考',rate_global='全局固定概率',rate_case='来源工况固定概率')
DET={'mean','native','adjust_top'}
def table(head,rows):return '\n'.join(['|'+'|'.join(head)+'|','|'+'|'.join(['---']*len(head))+'|']+['|'+'|'.join(map(str,row))+'|' for row in rows])
def frequency(new,cal,arm):
    groups={}
    for seed in c.SEEDS:
        for ci in range(6):
            rr=[r for r in new if r['arm']==arm and r['seed']==seed and r['case_index']==ci]
            n=sum(r['frequency_counts']['eligible'] for r in rr);changes=sum(r['frequency_counts']['changes'] for r in rr);p=c.probability(cal,arm,seed,ci)
            ref=cal['source_case_counts'][f'{seed}/{ci}']['rate'];actual=changes/n
            groups[f'{seed}/{ci}']=dict(seed=seed,case_index=ci,eligible=n,changes=changes,actual_rate=actual,assigned_rate=p,reference_rate=ref,
                assignment_error_pp=100*(actual-p),reference_error_pp=100*(actual-ref))
    def aggregate(values,ref):
        n=sum(x['eligible'] for x in values);changes=sum(x['changes'] for x in values);target=sum(x['eligible']*x['assigned_rate'] for x in values)/n;actual=changes/n
        return dict(eligible=n,changes=changes,actual_rate=actual,assigned_rate=target,reference_rate=ref,assignment_error_pp=100*(actual-target),reference_error_pp=100*(actual-ref))
    sources={str(seed):aggregate([x for x in groups.values() if x['seed']==seed],cal['source_counts'][str(seed)]['rate']) for seed in c.SEEDS}
    total=aggregate(list(groups.values()),cal['global_counts']['rate'])
    gates=dict(overall_assignment_le1pp=abs(total['assignment_error_pp'])<=1,source_assignment_le2pp=max(abs(x['assignment_error_pp']) for x in sources.values())<=2,
        source_case_assignment_le3pp=max(abs(x['assignment_error_pp']) for x in groups.values())<=3,overall_reference_le1pp=abs(total['reference_error_pp'])<=1)
    if arm=='rate_case':gates.update(source_reference_le2pp=max(abs(x['reference_error_pp']) for x in sources.values())<=2,source_case_reference_le3pp=max(abs(x['reference_error_pp']) for x in groups.values())<=3)
    geometry=collections.defaultdict(lambda:dict(eligible=0,changes=0))
    for r in new:
        if r['arm']!=arm:continue
        for suffix,x in r['frequency_geometry'].items():
            k=f"{r['seed']}/{r['case_index']}/{suffix}";geometry[k]['eligible']+=x['eligible'];geometry[k]['changes']+=x['changes']
    cells=[]
    for k,x in sorted(geometry.items()):
        ref=cal['geometry_counts'].get(k);cells.append(dict(key=k,**x,actual_rate=x['changes']/x['eligible'],reference_rate=ref['rate'] if ref else None))
    return dict(overall=total,per_source=sources,per_source_case=groups,geometry=cells,gates=gates,passes=all(gates.values()),primary_source_case_matching=arm=='rate_case')

def main():
    c.verify();new=[c.read(p) for p in sorted((c.STAGE/'results').glob('*/seed_*/c*_i*_r*.json'))];assert len(new)==540
    rr=c.cache_rows()+new;assert len(rr)==1890;look={(r['arm'],r['seed'],r['case_index'],r['instance'],r['rep']):r for r in rr};assert len(look)==1890
    keys=[(s,ci,i) for s in c.SEEDS for ci in range(6) for i in c.INSTANCES]
    arms=['mean','inside','rate_global','rate_case','zero_inside','uniform_top','adjust_top','full','native']
    def value(a,k,stream=None):
        s,ci,i=k;reps=[0] if a in DET else ([stream] if stream is not None else [1,2,3])
        return st.mean(look[(a,s,ci,i,r)]['ttc'] for r in reps)
    def avg(a,kk=keys,stream=None):return st.mean(value(a,k,stream) for k in kk)
    means={a:avg(a) for a in arms};cal=c.read(c.STAGE/'calibration.json');freq={a:frequency(new,cal,a) for a in c.ARMS};comp={}
    for a in c.ARMS:
        sources=[]
        for seed in c.SEEDS:
            kk=[k for k in keys if k[0]==seed];sources.append(dict(seed=seed,mean_ttc=avg(a,kk),change_vs_mean_pct=100*(avg(a,kk)/avg('mean',kk)-1),change_vs_inside_pct=100*(avg(a,kk)/avg('inside',kk)-1)))
        worlds=[dict(instance=i,change_vs_mean_pct=100*(avg(a,[k for k in keys if k[2]==i])/avg('mean',[k for k in keys if k[2]==i])-1)) for i in c.INSTANCES]
        streams=[dict(stream=r,change_vs_mean_pct=100*(avg(a,stream=r)/avg('mean')-1),change_vs_inside_pct=100*(avg(a,stream=r)/avg('inside',stream=r)-1)) for r in [1,2,3]]
        pct=100*(means[a]/means['mean']-1);ipct=100*(means[a]/means['inside']-1)
        gate=dict(improves3pct=pct<=-3,two_sources_improve=sum(x['change_vs_mean_pct']<0 for x in sources)>=2,worst_source_le2pct=max(x['change_vs_mean_pct'] for x in sources)<=2,
            four_of_five_worlds_improve=sum(x['change_vs_mean_pct']<0 for x in worlds)>=4,worst_world_le2pct=max(x['change_vs_mean_pct'] for x in worlds)<=2,all_streams_improve=all(x['change_vs_mean_pct']<0 for x in streams))
        ni=dict(overall_le1pct=ipct<=1,worst_source_le2pct=max(x['change_vs_inside_pct'] for x in sources)<=2)
        comp[a]=dict(mean_ttc=means[a],change_vs_mean_pct=pct,change_vs_inside_pct=ipct,change_vs_Lei_pct=100*(means[a]/means['native']-1),per_seed=sources,per_world=worlds,streams=streams,
            mean_gate=gate,passes_mean_gate=all(gate.values()),inside_engineering_reference=ni,passes_inside_reference=all(ni.values()),frequency_quality_passes=freq[a]['passes'],
            fixed_frequency_sufficient_on_exposed_cases=freq[a]['passes'] and all(ni.values()),wins_vs_mean=sum(value(a,k)<value('mean',k) for k in keys),wins_vs_inside=sum(value(a,k)<value('inside',k) for k in keys),pairs=90)
    groups=[]
    for ci in range(6):
        kk=[k for k in keys if k[1]==ci]
        for a in arms:groups.append(dict(case_index=ci,arm=a,mean_ttc=avg(a,kk),change_vs_mean_pct=100*(avg(a,kk)/avg('mean',kk)-1),change_vs_inside_pct=100*(avg(a,kk)/avg('inside',kk)-1)))
    summary=dict(status='complete',new_policy_schedules=540,regression_schedules=6,physical_schedules=546,cached_schedules=1350,new_training_episodes=0,optimizer_steps=0,
        independent_new_instance_validation=False,formal_models_replaced=False,primary_arm='rate_case',means=means,frequency=freq,comparisons=comp,case_groups=groups,
        raw_result_hashes={str(p.relative_to(c.STAGE)):c.sha(p) for p in (c.STAGE/'results').glob('*/seed_*/c*_i*_r*.json')})
    c.atomic(c.STAGE/'summary.json',summary)
    quality=table(['控制','参考改选率','新实测改选率','总体参考误差/百分点','质量门槛'],[[NAMES[a],f"{100*freq[a]['overall']['reference_rate']:.3f}%",f"{100*freq[a]['overall']['actual_rate']:.3f}%",f"{freq[a]['overall']['reference_error_pp']:+.3f}",freq[a]['passes']] for a in c.ARMS])
    headline=table(['策略','TTC','相对mean','相对inside','TTC工程参考'],[[NAMES[a],f'{means[a]:.2f}',f'{100*(means[a]/means["mean"]-1):+.2f}%',f'{100*(means[a]/means["inside"]-1):+.2f}%',comp[a]['passes_inside_reference'] if a in comp else '冻结参考'] for a in arms])
    sf=table(['控制','来源','参考改选率','新实测率','参考误差/百分点'],[[NAMES[a],seed,f"{100*x['reference_rate']:.3f}%",f"{100*x['actual_rate']:.3f}%",f"{x['reference_error_pp']:+.3f}"] for a in c.ARMS for seed,x in freq[a]['per_source'].items()])
    cf=table(['控制','来源/工况','参考率','分配目标','实测率','参考误差/百分点'],[[NAMES[a],k,f"{100*x['reference_rate']:.3f}%",f"{100*x['assigned_rate']:.3f}%",f"{100*x['actual_rate']:.3f}%",f"{x['reference_error_pp']:+.3f}"] for a in c.ARMS for k,x in freq[a]['per_source_case'].items()])
    seeds=table(['控制','来源','相对mean','相对inside'],[[NAMES[a],x['seed'],f"{x['change_vs_mean_pct']:+.2f}%",f"{x['change_vs_inside_pct']:+.2f}%"] for a,v in comp.items() for x in v['per_seed']])
    worlds=table(['控制','实例','相对mean'],[[NAMES[a],x['instance'],f"{x['change_vs_mean_pct']:+.2f}%"] for a,v in comp.items() for x in v['per_world']])
    streams=table(['控制','流','相对mean','相对同流inside'],[[NAMES[a],x['stream'],f"{x['change_vs_mean_pct']:+.2f}%",f"{x['change_vs_inside_pct']:+.2f}%"] for a,v in comp.items() for x in v['streams']])
    cases=table(['工况','策略','TTC','相对mean','相对inside'],[[x['case_index'],NAMES[x['arm']],f"{x['mean_ttc']:.2f}",f"{x['change_vs_mean_pct']:+.2f}%",f"{x['change_vs_inside_pct']:+.2f}%"] for x in groups])
    findings=[]
    for a in c.ARMS:
        x=comp[a]
        verdict='频率未匹配，TTC机制结论不充分' if not freq[a]['passes'] else ('频率及工程非劣参考均通过，本批工况固定概率足够' if x['passes_inside_reference'] else '频率匹配通过，TTC工程参考未通过，不能直接以该固定概率替代')
        findings.append(f"- {NAMES[a]}：{verdict}；相对inside {x['change_vs_inside_pct']:+.2f}%，相对mean {x['change_vs_mean_pct']:+.2f}%。")
    text=f'''# 最高分并列改选频率匹配 v53

主要控制为来源×工况固定概率；全局固定概率为预设较粗对照。使用v51/v52已暴露工况，校准只读原inside动作，不用TTC选概率；这不是新策略的独立新实例泛化验证。

## 先核对匹配质量

{quality}

两个臂的分配目标误差均要求总体<=1个百分点、来源<=2个百分点、来源×工况<=3个百分点。主要rate_case还要求对原inside参考频率的同样三层容差。global臂仅校准总体目标，不能把其来源/工况误差报告误读成精确条件匹配。全部逐项判定见summary.json。

{sf}

{cf}

## TTC结果与预设解释

{chr(10).join(findings)}

{headline}

{seeds}

{worlds}

{streams}

工程非劣参考是总体相对inside退化<=1%、最差来源<=2%；不是统计非劣检验。相对mean门槛保持总体降低>=3%、至少两个来源改善、最差来源<=2%、至少4/5实例改善且最差实例<=2%，三流分别总体改善。频率质量不通过时不据TTC排名判断状态自适应作用。18个来源/工况目标全部保留，未根据结果重新校准或选winner。

## 校准和动作定义

原inside的270条轨迹有360893次机器调用、90010次原mean最高分集合T至少两项、12925次实际索引不同于原mean选择m。因此全局目标14.3595156094%，18组目标12.08%至16.64%。这些是原inside自己轨迹的精确实测频率，不是v52原mean状态子集约18%的解析近似。来源、逐排程、组内几何计数和全部hash见calibration.json，校准函数不读取TTC字段。

每步先由原mu定义T/m。在T至少两项时，以固定rho决定是否离开m，用独立u=Phi(z[0])决定改选、v=Phi(z[1])在T去掉m后均匀选一项。global使用单一rho，case使用当前来源/工况固定rho，均不在线读取未来并列数量或更新rho。保留原mu权重，只更改二级同分选择；实际动作仍在原T中。每次机器调用均抽z，独立动作流公式49000000+ci*10000+100*instance+stream与原inside一致，分歧后不宣称仍处于同一物理状态。

来源×工况边际频率相同仍未控制组内几何、动作时序或轨迹占用分布；匹配后退化不能证明只有学习mu才能达到原性能，匹配后通过也只支持本批暴露工况的工程可替代性。来源/工况标签由实验预先给定，不宣称现场策略一定有同样标签。两个对照仍用原学习模型定义T/m，不能称为完全无学习策略。

## 六工况完整结果

{cases}

## 预算、冻结与审计

新增两个控制各270条，共540条策略推理；6条mean/inside精确回归另计，总546次新物理推理。v51的720条、v52的630条共1350条缓存仅核对hash，不重跑、不计新增推理。全部1890条结果均按原口径使用，0新增训练、0优化器步、0正式模型替换。三个既有2000回合来源、五个共享实例、六工况和三流保持固定，90配对不是90个独立训练seed，三流为有限Monte Carlo。

原pickup_prefix、MS1/TS5/AS5、硬Min–Max、原mask、task/AGV确定性策略与模型/RMS/noise/critic/Adam/PopArt保持冻结，作者同分处理与本地EATP语义仍未确认。不改写正式selected排名，不因本轮门槛通过自动训练或发布。

计划SHA256：`{c.sha(c.STAGE/'plan.json')}`；校准SHA256：`{c.sha(c.STAGE/'calibration.json')}`。隔离审计将对全部540条新轨迹逐机器调用重算z、主评分集合、原mean选择、rho/u/v和实际二级选机，另核对1620个源actor状态及1080组共享前缀。精确校准计数、实际频率、全部质量/TTC门槛、物理完工与独立TTC、模型全状态/RNG和文件hash另行复核。
'''
    c.REPORT.write_text(text,encoding='utf8')
    print({a:dict(frequency_quality=freq[a]['passes'],actual_rate=freq[a]['overall']['actual_rate'],change_vs_mean_pct=comp[a]['change_vs_mean_pct'],change_vs_inside_pct=comp[a]['change_vs_inside_pct'],inside_reference=comp[a]['passes_inside_reference']) for a in c.ARMS},flush=True)
if __name__=='__main__':main()
