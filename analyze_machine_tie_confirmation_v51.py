"""Prespecified five-instance confirmation; no test-time model/stream selection."""
import json
import statistics as st
import machine_tie_confirmation_v51 as c


def rows():return [c.read(p) for p in sorted((c.STAGE/'results').glob('*/*/seed_*/c*_i*_r*.json'))]


def table(head,rr):return '\n'.join(['|'+'|'.join(head)+'|','|'+'|'.join(['---']*len(head))+'|']+['|'+'|'.join(map(str,r))+'|' for r in rr])


def main():
    c.verify();rr=rows();assert len(rr)==720
    look={(r['arm'],r['seed'],r['case_index'],r['instance'],r['rep']):r for r in rr};assert len(look)==720
    keys=[(s,ci,i) for s in c.SEEDS for ci in range(6) for i in c.INSTANCES]
    def value(arm,key,stream=None):
        s,ci,i=key;reps=[0] if arm in ['mean','native'] else ([stream] if stream else [1,2,3])
        return st.mean(look[(arm,s,ci,i,r)]['ttc'] for r in reps)
    def avg(arm,kk=keys,stream=None):return st.mean(value(arm,k,stream) for k in kk)
    for key in keys:assert len({r['workload_fingerprint'] for r in rr if (r['seed'],r['case_index'],r['instance'])==key})==1
    means={a:avg(a) for a in list(c.ARMS)+['native']};comparisons={}
    for arm in ['inside','full']:
        per_seed=[]
        for s in c.SEEDS:
            kk=[k for k in keys if k[0]==s]
            per_seed.append(dict(seed=s,mean_ttc=avg(arm,kk),change_vs_mean_pct=(avg(arm,kk)/avg('mean',kk)-1)*100,
                change_vs_full_pct=(avg(arm,kk)/avg('full',kk)-1)*100,change_vs_Lei_pct=(avg(arm,kk)/avg('native',kk)-1)*100))
        per_world=[dict(instance=i,change_pct=(avg(arm,[k for k in keys if k[2]==i])/avg('mean',[k for k in keys if k[2]==i])-1)*100) for i in c.INSTANCES]
        streams=[dict(stream=r,mean_ttc=avg(arm,stream=r),change_pct=(avg(arm,stream=r)/avg('mean')-1)*100) for r in [1,2,3]]
        pct=(means[arm]/means['mean']-1)*100
        gate=dict(improves3pct=pct<=-3,two_sources_improve=sum(x['change_vs_mean_pct']<0 for x in per_seed)>=2,
            worst_source_le2pct=max(x['change_vs_mean_pct'] for x in per_seed)<=2,
            all_streams_improve=all(x['change_pct']<0 for x in streams),four_of_five_worlds_improve=sum(x['change_pct']<0 for x in per_world)>=4,
            worst_world_le2pct=max(x['change_pct'] for x in per_world)<=2)
        comparisons[arm]=dict(mean_ttc=means[arm],change_vs_mean_pct=pct,change_vs_full_pct=(means[arm]/means['full']-1)*100,
            change_vs_Lei_pct=(means[arm]/means['native']-1)*100,per_seed=per_seed,per_world=per_world,streams=streams,
            wins_vs_mean=sum(value(arm,k)<value('mean',k) for k in keys),pairs=len(keys),gate=gate,passes=all(gate.values()))
    noninferiority=dict(overall_le1pct=comparisons['inside']['change_vs_full_pct']<=1,
        worst_source_le2pct=max(x['change_vs_full_pct'] for x in comparisons['inside']['per_seed'])<=2)
    groups=[]
    for dim,vals,col in [('case',range(6),1),('instance',c.INSTANCES,2)]:
        for v in vals:
            kk=[k for k in keys if k[col]==v]
            for arm in list(c.ARMS)+['native']:
                groups.append(dict(dimension=dim,value=v,arm=arm,mean_ttc=avg(arm,kk),change_vs_mean_pct=(avg(arm,kk)/avg('mean',kk)-1)*100))
    summary=dict(status='complete',physical_schedules=732,new_instance_schedules=720,regression_schedules=12,
        new_training_episodes=0,optimizer_steps=0,formal_models_replaced=False,independent_new_instance_validation=True,
        means=means,comparisons=comparisons,inside_noninferiority_reference=noninferiority,groups=groups,
        main_mean_vs_Lei_pct=(means['mean']/means['native']-1)*100,
        raw_result_hashes={str(p.relative_to(c.STAGE)):c.sha(p) for p in (c.STAGE/'results').glob('*/*/seed_*/c*_i*_r*.json')})
    c.atomic(c.STAGE/'summary.json',summary)
    name=dict(mean='原均值解码',inside='仅原最高分并列集合内受限采样',full='完整Gaussian采样',native='原Lei末期参考')
    tab=table(['策略','平均TTC','相对原mean','相对Lei','确认门槛'],
        [[name[a],f'{means[a]:.2f}',f'{(means[a]/means["mean"]-1)*100:+.2f}%',f'{(means[a]/means["native"]-1)*100:+.2f}%',comparisons[a]['passes'] if a in comparisons else '参考'] for a in list(c.ARMS)+['native']])
    seeds=table(['策略','来源','相对mean','相对full'],[[name[a],r['seed'],f"{r['change_vs_mean_pct']:+.2f}%",f"{r['change_vs_full_pct']:+.2f}%"] for a,x in comparisons.items() for r in x['per_seed']])
    worlds=table(['策略','新实例','相对mean'],[[name[a],r['instance'],f"{r['change_pct']:+.2f}%"] for a,x in comparisons.items() for r in x['per_world']])
    streams=table(['策略','动作流','相对mean'],[[name[a],r['stream'],f"{r['change_pct']:+.2f}%"] for a,x in comparisons.items() for r in x['streams']])
    grouped=table(['维度','值','策略','TTC','相对mean'],[[r['dimension'],r['value'],name[r['arm']],f"{r['mean_ttc']:.2f}",f"{r['change_vs_mean_pct']:+.2f}%"] for r in groups])
    inside=comparisons['inside'];full=comparisons['full'];verdict='通过' if inside['passes'] else '未通过'
    text=f'''# 最高分并列集合内受限采样：独立新实例确认 v51

受限采样在五个未用实例上的平均TTC相对原mean变化为{inside['change_vs_mean_pct']:+.2f}%，{verdict}预注册确认门槛；相对完整采样变化为{inside['change_vs_full_pct']:+.2f}%。本轮没有重新选择或修改v50门控实现，也没有训练模型。

## 新实例完整结果

{tab}

{seeds}

{worlds}

{streams}

主假设始终是inside相对mean；full为预定对照，不在测试后挑选winner。确认门槛：总体至少降低3%、至少两个来源改善且最差来源退化<=2%、三条流各自总体改善、至少4/5新实例改善且最差实例退化<=2%。inside逐项判定为`{json.dumps(inside['gate'],ensure_ascii=False)}`；full同标准参考判定为`{json.dumps(full['gate'],ensure_ascii=False)}`。

inside相对full的工程非劣参考为`{json.dumps(noninferiority,ensure_ascii=False)}`：整体退化<=1%且最差来源退化<=2%；这不是统计非劣性检验。两者具体差值与逐来源结果全部保留，不据此调整策略。

## 算法与控制

直接复用了v50冻结policy和Observer。先以原mean权重求主评分最高集合T与原PDR二级选择m，再按sigma1高斯权重提出g；inside仅当g在T内时接受，否则回退m。每一步都选择当前原mean最高主评分机器。此条件接受算法与任意随机解并列不同，也不是作者已确认的并列实现。

原main和Lei均为相同来源90/91/92第2000回合冻结模型；task/AGV原确定性策略、公共状态/奖励、MS1/TS5/AS5、RMS、critic、noise、Adam、PopArt均不变。Lei保留其原层次策略和固定SCTA及本地实现说明。原mean相对Lei末期参考差距{summary['main_mean_vs_Lei_pct']:+.2f}%，inside相对Lei为{inside['change_vs_Lei_pct']:+.2f}%；同实例末期参考不改写v25 selected口径排名。

## 六工况与新实例分层

{grouped}

## 预算、独立性与复核

五个新实例153101..153105在代码、原模型、回归引用、动作流与门槛锁定后才打开，之前未用于v49/v50。新实例主方法630条、Lei90条，共720次；先行12条旧实例回归另计，全部732次推理。mean/native每模型30条；inside/full各三条流、每模型90条。每个随机结果都参与均值，无最好流/模型/实例选择。0新增训练、0优化器步、0正式模型替换。

90个配对是三个既有训练来源×六工况×五物理实例，不是90次独立训练；三条动作流只是有限Monte Carlo估计。当前确认不能保证其他训练初始化、分布或长期重训有效。即使通过，也只形成推理候选的独立验证证据，不证明作者实现错误或整个论文领先已复现。

全局RNG每排程后恢复，动作Generator隔离；新实例动作种子与v49实例不重合。原物理任务指纹须在主方法各臂和Lei间配对，所有排程核对物理完工与独立TTC、全状态签名和原EATP通道。原始轨迹保存当前可观测状态与动作；没有未来信息。配对前缀与实际门控由隔离只读复核给出。

计划SHA256为`{c.sha(c.STAGE/'plan.json')}`，源代码在运行前提交。全部原始结果在results/，summary.json保留逐来源/世界/工况/动作流、全部门槛和结果hash。独立复核部分将核对所有732次尝试及回归、540个配对前缀、源模型和实际选择。
'''
    c.REPORT.write_text(text,encoding='utf8')
    print(json.dumps(dict(means=means,inside=inside,full=full,noninferiority_reference=noninferiority),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
