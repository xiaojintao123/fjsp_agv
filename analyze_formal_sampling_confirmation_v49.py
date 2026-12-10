"""All predeclared fresh-world comparisons, no stream or model selection."""
import json
import statistics as st
import formal_sampling_confirmation_v49 as c


def rows():return [c.read(p) for p in sorted((c.STAGE/'results').glob('*/*/seed_*/c*_i*_r*.json'))]


def table(head,rr):return '\n'.join(['|'+'|'.join(head)+'|','|'+'|'.join(['---']*len(head))+'|']+['|'+'|'.join(map(str,r))+'|' for r in rr])


def main():
    c.verify();rr=rows();assert len(rr)==594
    keys=[(s,ci,i) for s in c.SEEDS for ci in range(6) for i in c.INSTANCES]
    look={(r['method'],r['arm'],r['seed'],r['case_index'],r['instance'],r['rep']):r for r in rr};assert len(look)==594
    arms=list(c.ARMS)+['Lei']
    def value(arm,key,stream=None):
        s,ci,i=key
        if arm=='Lei':return look[('Lei','native',s,ci,i,0)]['ttc']
        reps=[0] if arm=='mean' else ([stream] if stream else [1,2,3])
        return st.mean(look[('main',arm,s,ci,i,r)]['ttc'] for r in reps)
    def mean(arm,kk=keys,stream=None):return st.mean(value(arm,k,stream) for k in kk)
    for k in keys:
        s,ci,i=k
        assert len({r['workload_fingerprint'] for r in rr if (r['seed'],r['case_index'],r['instance'])==k})==1
    def compare(reference,kk=keys):
        a=mean('gaussian',kk);b=mean(reference,kk)
        return dict(reference=reference,gaussian_mean_ttc=a,reference_mean_ttc=b,change_pct=(a/b-1)*100,
            wins=sum(value('gaussian',k)<value(reference,k) for k in kk),pairs=len(kk))
    comparisons={a:compare(a) for a in ['mean','zero_gaussian','uniform','Lei']}
    seed_effects={a:[dict(seed=s,**compare(a,[k for k in keys if k[0]==s])) for s in c.SEEDS] for a in comparisons}
    world_effects=[dict(instance=i,**compare('mean',[k for k in keys if k[2]==i])) for i in c.INSTANCES]
    streams=[dict(stream=r,gaussian_mean_ttc=mean('gaussian',stream=r),change_pct=(mean('gaussian',stream=r)/mean('mean')-1)*100) for r in [1,2,3]]
    gates={}
    for ref in ['mean','zero_gaussian','uniform']:
        g=dict(improves3pct=comparisons[ref]['change_pct']<=-3,
            two_sources_improve=sum(r['change_pct']<0 for r in seed_effects[ref])>=2,
            worst_source_le2pct=max(r['change_pct'] for r in seed_effects[ref])<=2)
        if ref=='mean':g.update(all_streams_improve=all(r['change_pct']<0 for r in streams),
            two_worlds_improve=sum(r['change_pct']<0 for r in world_effects)>=2,
            worst_world_le2pct=max(r['change_pct'] for r in world_effects)<=2)
        gates[ref]=dict(checks=g,passes=all(g.values()))
    groups=[]
    for dimension,vals,column in [('case',range(6),1),('instance',c.INSTANCES,2)]:
        for v in vals:
            kk=[k for k in keys if k[column]==v]
            for arm in arms:groups.append(dict(dimension=dimension,value=v,arm=arm,mean_ttc=mean(arm,kk),change_vs_mean_pct=(mean(arm,kk)/mean('mean',kk)-1)*100))
    means={arm:mean(arm) for arm in arms}
    gap_closed=(means['mean']-means['gaussian'])/(means['mean']-means['Lei']) if means['mean']>means['Lei'] else None
    result=dict(status='complete',new_instance_schedules=594,regression_schedules=6,physical_schedules=600,
        new_training_episodes=0,optimizer_steps=0,formal_models_replaced=False,means=means,comparisons=comparisons,
        per_seed=seed_effects,per_world=world_effects,streams=streams,gates=gates,groups=groups,
        main_mean_vs_Lei_pct=(means['mean']/means['Lei']-1)*100,absolute_gap_fraction_closed=gap_closed,
        raw_result_hashes={str(p.relative_to(c.STAGE)):c.sha(p) for p in (c.STAGE/'results').glob('*/*/seed_*/c*_i*_r*.json')})
    c.atomic(c.STAGE/'summary.json',result)
    tab=table(['策略','平均TTC','相对原mean'],[[a,f'{means[a]:.2f}',f'{(means[a]/means["mean"]-1)*100:+.2f}%'] for a in arms])
    cmp=table(['学得Gaussian对照对象','TTC变化','胜/54','对应门槛'],[[a,f"{v['change_pct']:+.2f}%",f"{v['wins']}/{v['pairs']}",gates[a]['passes'] if a in gates else '固定末期参考'] for a,v in comparisons.items()])
    seeds=table(['对照对象','来源','Gaussian变化'],[[a,r['seed'],f"{r['change_pct']:+.2f}%"] for a,rrr in seed_effects.items() for r in rrr])
    worlds=table(['新实例','Gaussian相对mean'],[[r['instance'],f"{r['change_pct']:+.2f}%"] for r in world_effects])
    strm=table(['动作流','Gaussian相对mean'],[[r['stream'],f"{r['change_pct']:+.2f}%"] for r in streams])
    grouped=table(['分组维度','值','策略','TTC','相对mean'],[[r['dimension'],r['value'],r['arm'],f"{r['mean_ttc']:.2f}",f"{r['change_vs_mean_pct']:+.2f}%"] for r in groups])
    lead=('通过' if gates['mean']['passes'] else '未通过')
    text=f'''# 正式模型机器采样收益：独立确认 v49

学得Gaussian机器采样相对原确定性mean的TTC变化为{comparisons['mean']['change_pct']:+.2f}%，{lead}新实例确认门槛。相对均值置零的Gaussian对照为{comparisons['zero_gaussian']['change_pct']:+.2f}%，相对可行机器均匀随机为{comparisons['uniform']['change_pct']:+.2f}%。完整预定门槛与所有正负结果如下。

论文IV-F末段（印刷页2127，PDF第8页）明确区分训练时高斯采样与应用时直接使用actor输出。已渲染核对原页，因此原mean推理符合公开定义，不能把本轮Gaussian推理收益称为作者实现纠错。[原论文应用策略说明](<{c.PAPER.as_posix()}#page=8>)。本轮是用原正式训练模型做本地推理干预，检验现有机器均值是否包含有用信息。

## 三个新实例、三条动作流的完整结果

{tab}

mean是原机器均值权重的硬解码；gaussian是mu+N(0,I)；zero_gaussian只在推理中使用N(0,I)，取消机器学得均值；uniform在mask>0中均匀选机。三种随机臂均保留三条固定动作流，未挑选最好流。主方法task/AGV仍用原确定性推理，三个来源的原actor/critic/Adam/PopArt/noise/RMS保持不变。

{cmp}

{seeds}

{worlds}

{strm}

主确认预定门槛为总体至少改善3%、至少两个来源改善、最差来源退化<=2%、三条流各自总体改善、至少两个新实例改善、最差实例退化<=2%。另外两种机制控制分别使用总体3%、两个来源改善、最差来源<=2%门槛。实际逐项结果：`{json.dumps(gates,ensure_ascii=False)}`。

## 同实例Lei参考与解释范围

原主方法mean相对Lei末期参考的差距为{result['main_mean_vs_Lei_pct']:+.2f}%，改为机器Gaussian后为{comparisons['Lei']['change_pct']:+.2f}%。这使用原main/Lei的相同第2000回合、相同三个物理实例及六工况，未更换权重、削弱Lei或重新选模。Lei保持原层次策略和固定SCTA；未公开细节采用既有本地实现。该末期参考不改写v25按selected口径的正式排名，也不能据此声称复现整篇论文优势。

mean到gaussian是只改机器推理采样的干预。与zero_gaussian比较检验学得机器均值在此条件下的额外价值；与uniform比较检验是否所有随机路由都同样有效。若确认门槛未通过，应保留v48阳性与本轮阴性，不调流/实例追求改善。即使通过，也只是推理候选的证据，不证明作者代码错误，不保证重新训练的收益。

## 六工况和实例分层

{grouped}

## 实验与复核

三个新实例151101/151102/151103在计划、模型和代码锁定后才打开。主方法540条、Lei54条，共594条新实例排程；6条历史原生回归另计，总600次推理。0新增训练、0优化器步。每个随机结果都参与总体均值，54配对是三个既有训练来源×六工况×三个物理实例，不是54个独立训练seed。动作流与物理实例仍较少，门槛通过不等于总体置信保证。

每条排程有物理完工与独立TTC、原任务/机器/AGV状态及EATP通道检查；所有分支与Lei工作负载指纹配对。全状态签名冻结，动作Generator隔离；每排程后还恢复全局RNG。全部随机机器动作和源checkpoint输出由独立进程只读复算。Gaussian与zero_gaussian的噪声序列种子相同，轨迹分歧后不声称它们仍在相同物理状态逐点配对。

计划SHA256：`{c.sha(c.STAGE/'plan.json')}`。原始数据与机器轨迹位于results/；summary.json含全部汇总、分层、预定门槛与结果hash，独立复核收据和manifest保留模型/源代码锁定证据。原正式模型与所有旧结果没有写回。
'''
    c.REPORT.write_text(text,encoding='utf8')
    print(json.dumps(dict(means=means,comparisons=comparisons,gates=gates,worlds=world_effects,streams=streams),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
