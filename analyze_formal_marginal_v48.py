"""Prespecified frozen-policy TTC comparisons, with no model selection."""
import json
import statistics as st
import formal_marginal_v48 as c


def rows():
    return [c.read(p) for s in c.SEEDS for e in c.EPOCHS for p in sorted(c.dest(s,e).glob('c*_i*.json'))]


def table(head,rr):
    return '\n'.join(['|'+'|'.join(head)+'|','|'+'|'.join(['---']*len(head))+'|']+['|'+'|'.join(map(str,r))+'|' for r in rr])


def main():
    c.verify();rr=rows();assert len(rr)==216
    look={(r['seed'],r['epoch'],r['case_index'],r['instance'],r['mode'],r['rep']):r for r in rr}
    assert len(look)==216
    keys=[(s,ci,i) for s in c.SEEDS for ci in range(6) for i in c.INSTANCES]
    for s,ci,i in keys:
        assert len({r['workload_fingerprint'] for r in rr if r['seed']==s and r['case_index']==ci and r['instance']==i})==1
    def mean(mode,epoch,kk=keys,rep=0):return st.mean(look[(s,epoch,ci,i,mode,rep)]['ttc'] for s,ci,i in kk)
    values={mode:{str(ep):mean(mode,ep) for ep in c.EPOCHS} for mode in ['mean','mode512']}
    def comparison(kk):
        b0=mean('mean',300,kk);b1=mean('mean',2000,kk)
        a0=mean('mode512',300,kk);a1=mean('mode512',2000,kk)
        return dict(early_mean=b0,late_mean=b1,early_mode512=a0,late_mode512=a1,
            early_change_pct=(a0/b0-1)*100,final_change_pct=(a1/b1-1)*100,
            learning_DID=(a1-a0)-(b1-b0),mean_own_learning_pct=(b1/b0-1)*100,mode_own_learning_pct=(a1/a0-1)*100)
    overall=comparison(keys)
    by_seed=[dict(seed=s,**comparison([k for k in keys if k[0]==s])) for s in c.SEEDS]
    gates=dict(final_improves3pct=overall['final_change_pct']<=-3,
        two_sources_improve=sum(r['final_change_pct']<0 for r in by_seed)>=2,
        worst_source_le2pct=max(r['final_change_pct'] for r in by_seed)<=2,
        learning_DID_negative=overall['learning_DID']<0,
        two_source_DID_negative=sum(r['learning_DID']<0 for r in by_seed)>=2)
    sample=[]
    for rep in [1,2]:
        a=mean('sample',2000,rep=rep);b=mean('mean',2000)
        sample.append(dict(rep=rep,mean_ttc=a,change_pct=(a/b-1)*100))
    sample_seed=[]
    for s in c.SEEDS:
        kk=[k for k in keys if k[0]==s]
        a=st.mean([mean('sample',2000,kk,rep=r) for r in [1,2]])
        sample_seed.append(dict(seed=s,change_pct=(a/mean('mean',2000,kk)-1)*100))
    sample_mean=st.mean(r['mean_ttc'] for r in sample)
    sample_pct=(sample_mean/mean('mean',2000)-1)*100
    sample_gate=dict(improves3pct=sample_pct<=-3,two_sources_improve=sum(r['change_pct']<0 for r in sample_seed)>=2,
        worst_source_le2pct=max(r['change_pct'] for r in sample_seed)<=2,both_streams_improve=all(r['change_pct']<0 for r in sample))
    groups=[]
    for dim,vals,col in [('case',range(6),1),('instance',c.INSTANCES,2)]:
        for value in vals:groups.append(dict(dimension=dim,value=value,**comparison([k for k in keys if k[col]==value])))
    shadow=[]
    for ep in c.EPOCHS:
        for mode in ['mean','mode512']:
            active=[r for r in rr if r['epoch']==ep and r['mode']==mode];calls={};changes={}
            for r in active:
                for k,v in r['machine_calls'].items():calls[k]=calls.get(k,0)+v
                for k,v in r['shadow_mode512_changes'].items():changes[k]=changes.get(k,0)+v
            shadow.append(dict(epoch=ep,mode=mode,calls=calls,changes_vs_mean=changes))
    summary=dict(status='complete',physical_schedules=222,new_instance_schedules=216,regression_schedules=6,
        new_training_episodes=0,optimizer_steps=0,models=6,formal_models_replaced=False,
        values=values,overall=overall,per_seed=by_seed,groups=groups,mode_gate=gates,mode_passes=all(gates.values()),
        sampling=dict(mean_ttc=sample_mean,change_pct=sample_pct,streams=sample,per_seed=sample_seed,gate=sample_gate,passes=all(sample_gate.values())),
        own_trajectory_shadow=shadow,raw_result_hashes={str(p.relative_to(c.STAGE)):c.sha(p) for s in c.SEEDS for e in c.EPOCHS for p in c.dest(s,e).glob('c*_i*.json')})
    c.atomic(c.STAGE/'summary.json',summary)
    endpoint_table=table(['机器解码','第300回合TTC','第2000回合TTC','自身早→晚变化'],
        [[m,f"{values[m]['300']:.2f}",f"{values[m]['2000']:.2f}",f"{(values[m]['2000']/values[m]['300']-1)*100:+.2f}%"] for m in ['mean','mode512']])
    seeds=table(['来源','300回合mode变化','2000回合mode变化','学习DID'],
        [[r['seed'],f"{r['early_change_pct']:+.2f}%",f"{r['final_change_pct']:+.2f}%",f"{r['learning_DID']:+.2f}"] for r in by_seed])
    sampling=table(['固定机器采样流','2000回合TTC','相对原mean'],
        [[r['rep'],f"{r['mean_ttc']:.2f}",f"{r['change_pct']:+.2f}%"] for r in sample]+[['全部两流',f'{sample_mean:.2f}',f'{sample_pct:+.2f}%']])
    grouped=table(['分组维度','分组值','终点mode相对mean','学习DID'],
        [[r['dimension'],r['value'],f"{r['final_change_pct']:+.2f}%",f"{r['learning_DID']:+.2f}"] for r in groups])
    verdict='通过' if summary['mode_passes'] else '未通过'
    sample_verdict='通过' if summary['sampling']['passes'] else '未通过'
    text=f'''# 原正式Gaussian版训练采样与推理解码核查 v48

原正式Gaussian版的候选概率众数解码，末2000回合相对原mean的TTC变化为{overall['final_change_pct']:+.2f}%，学习差中之差为{overall['learning_DID']:+.2f} TTC，{verdict}预定门槛。仅机器恢复Gaussian采样的两流平均TTC变化为{sample_pct:+.2f}%，{sample_verdict}其预定门槛。这里未改变网络或开展新训练。

## 平均权重与解码后选择概率的众数

{endpoint_table}

{seeds}

负的TTC变化表示改善。DID=(mode晚−mode早)−(mean晚−mean早)，区分固定解码变化与早晚学习变化。三个来源是原seed90/91/92，第300与2000回合固定端点；未重新选模型。mode512是512次原Gaussian权重样本经过原硬解码后的选机频率众数。它与v42的带残差、含分类概率的候选策略不同，不使用softmax(PDR分数)冒充原Gaussian执行概率。

预定门槛：末期平均TTC至少改善3%，至少两个来源改善、最差来源退化不超过2%；声称改善学习还要求总体和至少两个来源DID<0。各项判定为`{json.dumps(gates,ensure_ascii=False)}`。

## 仅机器使用训练式Gaussian采样

{sampling}

逐来源变化为`{json.dumps(sample_seed,ensure_ascii=False)}`。两流全部保留，未选最好流。任务与AGV仍为确定性推理，所以这不等于全角色随机训练策略的完整期望回报。样本流只有两条，也不能把有限样本均值称为精确期望。

## 六工况与两个新实例

{grouped}

实例150101/150102在模型、噪声表和代码锁定后才打开。全部216条新实例排程加6条历史回归共222条推理；新增训练0回合、优化器0步。原mean与所有改动使用相同物理工作负载指纹。36个配对排程含三个既有训练来源、六工况和两个实例，不是36次独立训练。

## 控制与解释范围

mean沿用原Gaussian平均权重解码；mode512使用预先固定的256对正负Gaussian样本，众数并列优先保留mean选择。采样流使用独立Torch Generator，不消耗全局或环境随机数。所有模型、RMS、noise、critic、Adam和PopArt冻结，sigma1、MS1、TS5、AS5、硬MinMax和PDR并列规则保持。后续任务/AGV动作可因机器改变环境而自然变化。

候选结构的影子分歧保存在summary.json与全部轨迹中，属于各自访问状态，不能直接当作TTC贡献率。每个mean/mode配对的首次差异位置、共享前缀与实际执行一致性由独立复核给出；512与独立4096点的数值敏感性另列。此推理处理不证明作者代码有误，也不证明更换训练策略能改善长期成绩；原v25/v47与Lei结果保持不变。

计划SHA256为`{c.sha(c.STAGE/'plan.json')}`。源代码在运行前冻结提交，完整排程与压缩逐决策记录位于实验results/；summary.json包含全部组别与结果hash。下面的复核部分在全部排程后只读生成。
'''
    c.REPORT.write_text(text,encoding='utf8')
    print(json.dumps(dict(overall=overall,mode_gate=gates,sampling=summary['sampling']),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
