"""Direct factorial contrasts over frozen complete scheduling policies."""
import json
import statistics as st
import machine_sampling_gate_v50 as c


def rows():
    return c.cache_rows()+[c.read(p) for arm in ['inside','outside'] for s in c.SEEDS for p in c.dest(arm,s).glob('c*_i*_r*.json')]


def table(head,rr):return '\n'.join(['|'+'|'.join(head)+'|','|'+'|'.join(['---']*len(head))+'|']+['|'+'|'.join(map(str,r))+'|' for r in rr])


def main():
    c.verify();rr=rows();assert len(rr)==594
    lookup={(r['arm'],r['seed'],r['case_index'],r['instance'],r['rep']):r for r in rr};assert len(lookup)==594
    keys=[(s,ci,i) for s in c.SEEDS for ci in range(6) for i in c.INSTANCES]
    def value(arm,k,stream=None):
        s,ci,i=k;reps=[0] if arm in ['mean','Lei'] else ([stream] if stream else [1,2,3])
        return st.mean(lookup[(arm,s,ci,i,r)]['ttc'] for r in reps)
    def avg(arm,kk=keys,stream=None):return st.mean(value(arm,k,stream) for k in kk)
    def effects(kk):
        y={a:avg(a,kk) for a in c.ARMS}
        direct=dict(inside_when_outside_off=y['inside']-y['mean'],inside_when_outside_on=y['full']-y['outside'],
            outside_when_inside_off=y['outside']-y['mean'],outside_when_inside_on=y['full']-y['inside'])
        pi=.5*(direct['inside_when_outside_off']+direct['inside_when_outside_on'])
        po=.5*(direct['outside_when_inside_off']+direct['outside_when_inside_on'])
        interaction=y['full']-y['inside']-y['outside']+y['mean']
        assert abs(pi+po-(y['full']-y['mean']))<1e-7
        return dict(means=y,direct=direct,phi_inside=pi,phi_outside=po,interaction=interaction,full_minus_mean=y['full']-y['mean'])
    for k in keys:
        assert len({r['workload_fingerprint'] for r in rr if (r['seed'],r['case_index'],r['instance'])==k})==1
    means={a:avg(a) for a in list(c.ARMS)+['Lei']};comparisons={};groups=[]
    for arm in ['inside','outside','full']:
        by_seed=[dict(seed=s,change_vs_mean_pct=(avg(arm,[k for k in keys if k[0]==s])/avg('mean',[k for k in keys if k[0]==s])-1)*100,
            change_vs_full_pct=(avg(arm,[k for k in keys if k[0]==s])/avg('full',[k for k in keys if k[0]==s])-1)*100) for s in c.SEEDS]
        by_world=[dict(instance=i,change_pct=(avg(arm,[k for k in keys if k[2]==i])/avg('mean',[k for k in keys if k[2]==i])-1)*100) for i in c.INSTANCES]
        streams=[dict(stream=r,change_pct=(avg(arm,stream=r)/avg('mean')-1)*100) for r in [1,2,3]]
        change=(means[arm]/means['mean']-1)*100
        gate=dict(improves3pct=change<=-3,two_sources_improve=sum(x['change_vs_mean_pct']<0 for x in by_seed)>=2,
            worst_source_le2pct=max(x['change_vs_mean_pct'] for x in by_seed)<=2,
            all_streams_improve=all(x['change_pct']<0 for x in streams),two_worlds_improve=sum(x['change_pct']<0 for x in by_world)>=2,
            worst_world_le2pct=max(x['change_pct'] for x in by_world)<=2)
        comparisons[arm]=dict(mean_ttc=means[arm],change_vs_mean_pct=change,change_vs_full_pct=(means[arm]/means['full']-1)*100,
            change_vs_Lei_pct=(means[arm]/means['Lei']-1)*100,wins_vs_mean=sum(value(arm,k)<value('mean',k) for k in keys),pairs=54,
            per_seed=by_seed,per_world=by_world,streams=streams,gate=gate,passes=all(gate.values()))
    noninferiority_reference=dict(overall_le1pct=comparisons['inside']['change_vs_full_pct']<=1,
        worst_source_le2pct=max(x['change_vs_full_pct'] for x in comparisons['inside']['per_seed'])<=2)
    for dimension,vals,col in [('case',range(6),1),('instance',c.INSTANCES,2)]:
        for v in vals:
            kk=[k for k in keys if k[col]==v]
            groups.append(dict(dimension=dimension,value=v,**effects(kk)))
    per_seed_effects=[dict(seed=s,**effects([k for k in keys if k[0]==s])) for s in c.SEEDS]
    result=dict(status='complete',new_physical_schedules=330,new_intervention_schedules=324,regressions=6,cached_endpoints=270,
        endpoint_records=594,new_training_episodes=0,optimizer_steps=0,formal_models_replaced=False,
        independent_new_world_confirmation=False,means=means,comparisons=comparisons,inside_noninferiority_reference=noninferiority_reference,
        factorial=effects(keys),per_seed_factorial=per_seed_effects,groups=groups,
        new_result_hashes={str(p.relative_to(c.STAGE)):c.sha(p) for a in ['inside','outside'] for s in c.SEEDS for p in c.dest(a,s).glob('c*_i*_r*.json')})
    c.atomic(c.STAGE/'summary.json',result)
    label=dict(mean='原均值',inside='仅最高分并列集合内采样',outside='仅跨严格排序采样',full='完整Gaussian采样',Lei='原Lei末期参考')
    tab=table(['策略','平均TTC','相对原均值','相对完整采样','相对Lei','主门槛'],
        [[label[a],f'{means[a]:.2f}',f'{(means[a]/means["mean"]-1)*100:+.2f}%',f'{(means[a]/means["full"]-1)*100:+.2f}%',
          f'{(means[a]/means["Lei"]-1)*100:+.2f}%',comparisons[a]['passes'] if a in comparisons else '参考'] for a in list(c.ARMS)+['Lei']])
    seeds=table(['策略','来源','相对mean','相对full'],[[label[a],r['seed'],f"{r['change_vs_mean_pct']:+.2f}%",f"{r['change_vs_full_pct']:+.2f}%"] for a,cmp in comparisons.items() for r in cmp['per_seed']])
    groups_table=table(['维度','值','原mean','仅并列','仅严格','完整采样','交互TTC'],
        [[r['dimension'],r['value']]+[f"{r['means'][a]:.2f}" for a in c.ARMS]+[f"{r['interaction']:+.2f}"] for r in groups])
    f=result['factorial']
    direct=table(['完整策略干预对照','TTC差值（负为改善）'],[[k,f'{v:+.2f}'] for k,v in f['direct'].items()])
    text=f'''# 机器并列集合内与严格排序外采样：完整排程因果拆分 v50

只允许原mean最高分并列集合内的Gaussian提案，相对原mean的TTC变化为{comparisons['inside']['change_vs_mean_pct']:+.2f}%；只允许集合外提案为{comparisons['outside']['change_vs_mean_pct']:+.2f}%。完整采样沿用v49的-5.94%对照。各策略都在完整排程中执行，不能用45%/55%的动作比例替代这些结果。

## 四个固定策略的实际结果

{tab}

mean两个门都关，inside仅接受Gaussian提案g处于原mean主评分最高集合T内，outside仅接受g处于T外，full两个门都开。其余情况返回原mean经加权PDR解并列后的选择m。每调用只抽一次z，各策略使用相同预定噪声种子；inside始终保持原mean最高主评分。这里测试的是条件接受提案的策略，不能外推成任意随机解并列策略。

{seeds}

主门槛为相对mean降低至少3%、至少两个来源改善且最差来源退化<=2%、三条流各自总体改善、至少两个实例改善且最差实例退化<=2%。完整判定和逐流/逐实例结果在summary.json。inside相对full的非劣参考为`{json.dumps(noninferiority_reference,ensure_ascii=False)}`；只是预定工程参考，不是统计非劣性检验，也不替代主门槛。

## 直接效应、交互与对称分解

{direct}

交互Y11−Y10−Y01+Y00={f['interaction']:+.2f} TTC。对这四个完整策略作对称Shapley分解，phi_inside={f['phi_inside']:+.2f}、phi_outside={f['phi_outside']:+.2f}，两者之和={f['full_minus_mean']:+.2f} TTC，精确对应完整采样减原mean。负值为降低成本。

该分解对两个开关的先后顺序取平均；交互不能唯一归给某类动作。各策略改变后续状态与动作，所以它不等于原full轨迹中每个同分/严格改选的个体贡献，也不预测重新训练效果。直接对照与每来源分解完整保留。

## 六工况与实例分层

{groups_table}

## 数据来源与控制

本轮新增330次物理推理：inside/outside各162条与六条控制回归。缓存锁复用v49 mean54、full162、Lei54共270条完整结果，主表合计594条endpoint记录；缓存没有计为新增仿真。原mean/full每来源各1条回归须复现缓存TTC、reward、实例指纹和全部机器输入/实际权重/选择。三个训练来源、六工况、三个实例与三条动作流全部保留，没有选择最好结果。

这批实例151101/151102/151103已经在v49暴露，本轮是同批工况上的机制干预，不是新的独立泛化确认。原论文应用直接用actor输出的定义和作者并列细节未确认的边界保持；inside不降低原mean主评分并不意味着作者采用了此二级采样规则。

原模型、任务/AGV确定性策略、公开状态/奖励、sigma1、MS1、RMS、Adam、PopArt与critic噪声都冻结。新策略只对当前可观测机器评分和独立z作门控，没有未来信息；全局RNG每排程后恢复。原Lei缓存使用同实例固定第2000回合，未更改其层次策略或固定SCTA，也不改写v25 selected口径排名。0新增训练、0优化器步、0正式模型替换。

计划SHA256为`{c.sha(c.STAGE/'plan.json')}`，cache_lock.json逐项绑定270条旧结果及轨迹。原始新增轨迹记录全部角色输入/动作和机器mu/z/提案/最高集合/执行；独立复核将核对实际门控、源checkpoint和162个新策略配对的首次分歧。所有结论以复核收据为准。
'''
    c.REPORT.write_text(text,encoding='utf8')
    print(json.dumps(dict(means=means,comparisons=comparisons,factorial=f),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
