"""Complete exposed-world ablation; all three hypotheses retained."""
import statistics as st
import machine_tie_rule_ablation_v52 as c

DETERMINISTIC={'mean','native','adjust_top'}
NAMES=dict(mean='原mean',inside='原mu中心Gaussian受限采样',full='完整Gaussian',native='原Lei末期参考',zero_inside='零中心Gaussian受限提案',uniform_top='原最高分集合内均匀选择',adjust_top='原最高分集合内优先调整项')

def rows():return c.cache_rows()+[c.read(p) for p in sorted((c.STAGE/'results').glob('*/seed_*/c*_i*_r*.json'))]

def table(head,rr):return '\n'.join(['|'+'|'.join(head)+'|','|'+'|'.join(['---']*len(head))+'|']+['|'+'|'.join(map(str,r))+'|' for r in rr])

def main():
    c.verify();rr=rows();assert len(rr)==1350
    look={(r['arm'],r['seed'],r['case_index'],r['instance'],r['rep']):r for r in rr};assert len(look)==1350
    keys=[(s,ci,i) for s in c.SEEDS for ci in range(6) for i in c.INSTANCES]
    arms=['mean','inside','full',*c.ARMS,'native']
    def value(a,k,stream=None):
        s,ci,i=k;reps=[0] if a in DETERMINISTIC else ([stream] if stream is not None else [1,2,3])
        return st.mean(look[(a,s,ci,i,r)]['ttc'] for r in reps)
    def avg(a,kk=keys,stream=None):return st.mean(value(a,k,stream) for k in kk)
    means={a:avg(a) for a in arms};comps={}
    for a in c.ARMS:
        sources=[]
        for s in c.SEEDS:
            kk=[k for k in keys if k[0]==s]
            sources.append(dict(seed=s,mean_ttc=avg(a,kk),change_vs_mean_pct=(avg(a,kk)/avg('mean',kk)-1)*100,
                change_vs_inside_pct=(avg(a,kk)/avg('inside',kk)-1)*100,change_vs_Lei_pct=(avg(a,kk)/avg('native',kk)-1)*100))
        worlds=[dict(instance=i,change_vs_mean_pct=(avg(a,[k for k in keys if k[2]==i])/avg('mean',[k for k in keys if k[2]==i])-1)*100,
            change_vs_inside_pct=(avg(a,[k for k in keys if k[2]==i])/avg('inside',[k for k in keys if k[2]==i])-1)*100) for i in c.INSTANCES]
        streams=[] if a in DETERMINISTIC else [dict(stream=r,mean_ttc=avg(a,stream=r),change_vs_mean_pct=(avg(a,stream=r)/avg('mean')-1)*100,
            change_vs_inside_pct=(avg(a,stream=r)/avg('inside',stream=r)-1)*100) for r in [1,2,3]]
        pct=(means[a]/means['mean']-1)*100
        gate=dict(improves3pct=pct<=-3,two_sources_improve=sum(x['change_vs_mean_pct']<0 for x in sources)>=2,
            worst_source_le2pct=max(x['change_vs_mean_pct'] for x in sources)<=2,
            four_of_five_worlds_improve=sum(x['change_vs_mean_pct']<0 for x in worlds)>=4,worst_world_le2pct=max(x['change_vs_mean_pct'] for x in worlds)<=2)
        if streams:gate['all_streams_improve']=all(x['change_vs_mean_pct']<0 for x in streams)
        inside_pct=(means[a]/means['inside']-1)*100
        reference=dict(overall_le1pct=inside_pct<=1,worst_source_le2pct=max(x['change_vs_inside_pct'] for x in sources)<=2)
        comps[a]=dict(mean_ttc=means[a],change_vs_mean_pct=pct,change_vs_inside_pct=inside_pct,change_vs_full_pct=(means[a]/means['full']-1)*100,
            change_vs_Lei_pct=(means[a]/means['native']-1)*100,per_seed=sources,per_world=worlds,streams=streams,stream_gate_applicable=bool(streams),
            gate=gate,passes_mean_gate=all(gate.values()),inside_engineering_reference=reference,passes_inside_reference=all(reference.values()),
            wins_vs_mean=sum(value(a,k)<value('mean',k) for k in keys),wins_vs_inside=sum(value(a,k)<value('inside',k) for k in keys),pairs=90)
    groups=[]
    for dimension,values,col in [('case',range(6),1),('instance',c.INSTANCES,2)]:
        for v in values:
            kk=[k for k in keys if k[col]==v]
            for a in arms:groups.append(dict(dimension=dimension,value=v,arm=a,mean_ttc=avg(a,kk),change_vs_mean_pct=(avg(a,kk)/avg('mean',kk)-1)*100,
                change_vs_inside_pct=(avg(a,kk)/avg('inside',kk)-1)*100))
    summary=dict(status='complete',new_policy_schedules=630,cached_schedules=720,regression_schedules=6,physical_schedules=636,
        new_training_episodes=0,optimizer_steps=0,formal_models_replaced=False,independent_new_instance_validation=False,
        means=means,comparisons=comps,groups=groups,raw_result_hashes={str(p.relative_to(c.STAGE)):c.sha(p) for p in (c.STAGE/'results').glob('*/seed_*/c*_i*_r*.json')})
    c.atomic(c.STAGE/'summary.json',summary)
    headline=table(['策略','平均TTC','相对mean','相对原inside','工程参考'],[[NAMES[a],f'{means[a]:.2f}',f'{(means[a]/means["mean"]-1)*100:+.2f}%',
        f'{(means[a]/means["inside"]-1)*100:+.2f}%',comps[a]['passes_inside_reference'] if a in comps else '冻结参考'] for a in arms])
    seeds=table(['策略','来源','相对mean','相对inside'],[[NAMES[a],x['seed'],f"{x['change_vs_mean_pct']:+.2f}%",f"{x['change_vs_inside_pct']:+.2f}%"] for a,v in comps.items() for x in v['per_seed']])
    worlds=table(['策略','实例','相对mean','相对inside'],[[NAMES[a],x['instance'],f"{x['change_vs_mean_pct']:+.2f}%",f"{x['change_vs_inside_pct']:+.2f}%"] for a,v in comps.items() for x in v['per_world']])
    streams=table(['策略','动作流','相对mean','相对同流inside'],[[NAMES[a],x['stream'],f"{x['change_vs_mean_pct']:+.2f}%",f"{x['change_vs_inside_pct']:+.2f}%"] for a,v in comps.items() for x in v['streams']])
    allgroups=table(['维度','值','策略','TTC','相对mean','相对inside'],[[r['dimension'],r['value'],NAMES[r['arm']],f"{r['mean_ttc']:.2f}",f"{r['change_vs_mean_pct']:+.2f}%",f"{r['change_vs_inside_pct']:+.2f}%"] for r in groups])
    conclusions=[]
    for a,question in [('zero_inside','移除Gaussian提案中心mu'),('uniform_top','用集合内均匀选择替代Gaussian提案'),('adjust_top','每次并列均优先调整项')]:
        v=comps[a];conclusions.append(f"- {question}：相对inside {v['change_vs_inside_pct']:+.2f}%，工程参考{'通过' if v['passes_inside_reference'] else '未通过'}；相对mean {v['change_vs_mean_pct']:+.2f}%，改善门槛{'通过' if v['passes_mean_gate'] else '未通过'}。")
    text=f'''# 最高分并列二级规则消融 v52

本轮为v51已暴露工况上的机制消融，不是三个新策略的独立新实例验证。全部原mean最高分集合均保持，比较三个二级选择规则，未训练或修改原模型。

{headline}

## 三个预设问题的完整结果

{chr(10).join(conclusions)}

每个策略的工程参考分别判定，不在测试后挑唯一winner。相对inside参考要求总体退化<=1%、最差来源<=2%；它不是统计非劣检验。相对mean改善门槛要求总体至少降低3%、至少两个来源改善、最差来源<=2%、至少4/5实例改善且最差实例<=2%，随机臂另要求三流分别总体改善。adjust_top确定性，未重复伪造三条动作流。

{seeds}

{worlds}

{streams}

## 干预定义与解释边界

共同用原均值mu求最高主评分集合T和原PDR二级选择m。zero_inside以z而非mu+z生成原解码提案g，g在T内才执行，否则回退m；这只移除提案中心，仍用学习模型定义T和m。uniform_top通过u=Phi(z[0])均匀选择有序T中的一项，保留mu，仅替换二级同分规则；adjust_top在T内先选较高机器调整项，再用原mu加权PDR和原索引消除剩余同分。uniform/adjust的实际index不要求等于原learned_pdr选择，这是本轮显式干预对象；它们仍保持原主评分最高。

三种新规则每次机器调用都抽三维z，使用相同隔离Generator公式49000000+ci*10000+100*instance+stream，含唯一候选。adjust_top虽抽z但不使用，其确定性轨迹流0，只和inside流1作前缀对照，不宣称未用z相等。随机两臂使用流1/2/3，与原inside共享相同前缀的z；轨迹分歧后不声称仍在同一物理状态。

使用原来源90/91/92第2000回合冻结模型与同实例原Lei参考；task/AGV原确定性策略、pickup_prefix通道、MS1/TS5/AS5、硬Min–Max、有效mask、RMS/critic/noise/Adam/PopArt保持原设置。作者同分处理和本地pickup_prefix含义尚未确认；本轮不能据此判定作者代码错误。

## 六工况与五实例全部分层

{allgroups}

## 预算与复核

新增zero_inside270、uniform_top270、adjust_top90，共630条新策略推理；先行mean/inside各3条精确回归另计，共636次新增物理推理。复用v51的720条冻结结果只核对hash，不重跑、不计为本轮新推理。全部1350条结果均进入预定口径。0新增训练、0优化器步、0正式模型替换。

90个配对由三个既有训练来源×六工况×五共享物理实例构成，不是90个独立训练seed；三个随机流只是有限Monte Carlo。全部新策略在相同已暴露世界评估，工程门槛通过不等于独立泛化通过，阴性也不证明所有替代策略无效。没有按新结果调整规则、实例、来源、流或门槛。

计划SHA256：`{c.sha(c.STAGE/'plan.json')}`。独立审计将逐项复算全部630条新轨迹的机器z与二级规则，每排程首/中/末检查源actor输出，并检查1260个与mean/inside的共享前缀；源actor抽样检查与全量机器解码检查分别计数。全部完工TTC、原物理指纹、模型全状态签名、RNG恢复、原始结果hash和工程门槛另行核对。
'''
    c.REPORT.write_text(text,encoding='utf8')
    print({a:dict(change_vs_mean_pct=v['change_vs_mean_pct'],change_vs_inside_pct=v['change_vs_inside_pct'],passes_inside_reference=v['passes_inside_reference']) for a,v in comps.items()},flush=True)

if __name__=='__main__':main()
