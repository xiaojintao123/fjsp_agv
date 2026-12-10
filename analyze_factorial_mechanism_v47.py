"""Fixed-endpoint factorial effects and original-Gaussian MS sensitivity."""
import json
import statistics as st
import subprocess

import factorial_mechanism_v47 as c


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding='utf8').splitlines() if s.strip()]


def main():
    plan=c.verify();models={};rows={};training=[]
    for seed in c.SEEDS:
        initial=[];histories={}
        for arm in c.ARMS:
            folder=c.folder(arm,seed)
            meta=c.read(folder/'protocol.json');initial.append(meta['initial_signature'])
            ev=c.read(folder/'evaluation.json');assert ev['plan_sha256']==c.sha(c.STAGE/'plan.json')
            history=lines(folder/'history.jsonl');updates=lines(folder/'updates.jsonl')
            assert len(history)==20 and [r['episode'] for r in history]==list(range(1,21))
            assert len(lines(folder/'attempts.jsonl'))==20
            assert all(u['density']['max_logp_error']<=1e-4 for u in updates)
            clip=[p for u in updates for p in u['machine_clip']]
            info=dict(arm=arm,seed=seed,episodes=20,MUC_updates=len(updates),
                actor_optimizer_steps=sum(sum(u['steps'].values()) for u in updates),
                max_logp_error=max((u['density']['max_logp_error'] for u in updates),default=0.),
                median_machine_grad_norm=st.median([r['norm'] for r in clip]) if clip else None,
                median_rule_gradient_energy=st.median([r['rule_fraction'] for r in clip]) if clip else None,
                median_residual_clip_factor=st.median([r['residual_factor'] for r in clip]) if clip else None)
            training.append(info);histories[arm]=history
            for ep in ['0','20']:
                assert len(ev['endpoints'][ep]['rows'])==12
                for r in ev['endpoints'][ep]['rows']:
                    key=(seed,r['case_index'],r['seed'])
                    rows[(arm,int(ep),*key)]=r
            models[(arm,seed)]=ev
        assert all(x==initial[0] for x in initial)
        for e in range(20):
            h=[histories[a][e] for a in c.ARMS]
            assert len({(r['case_index'],r['instance'],r['workload_fingerprint']) for r in h})==1
    keys=[(s,ci,i) for s in c.SEEDS for ci in range(6) for i in c.TEST_INSTANCES]
    for key in keys:
        for ep in [0,20]:
            assert len({rows[(a,ep,*key)]['workload_fingerprint'] for a in c.ARMS})==1
        for hard,block in [('hard_shared','hard_block'),('floor_shared','floor_block')]:
            assert rows[(hard,0,*key)]['ttc']==rows[(block,0,*key)]['ttc']
    values={a:{ep:st.mean(rows[(a,ep,*k)]['ttc'] for k in keys) for ep in [0,20]} for a in c.ARMS}
    base=values['hard_shared'];comparisons=[]
    for arm in c.ARMS:
        seed_effect=[]
        for seed in c.SEEDS:
            kk=[k for k in keys if k[0]==seed]
            aa={ep:st.mean(rows[(arm,ep,*k)]['ttc'] for k in kk) for ep in [0,20]}
            bb={ep:st.mean(rows[('hard_shared',ep,*k)]['ttc'] for k in kk) for ep in [0,20]}
            seed_effect.append(dict(seed=seed,initial_ttc=aa[0],final_ttc=aa[20],
                final_change_pct=(aa[20]/bb[20]-1)*100,learning_delta=aa[20]-aa[0],
                learning_DID=(aa[20]-aa[0])-(bb[20]-bb[0])))
        did=(values[arm][20]-values[arm][0])-(base[20]-base[0])
        change=(values[arm][20]/base[20]-1)*100
        wins=sum(rows[(arm,20,*k)]['ttc']<rows[('hard_shared',20,*k)]['ttc'] for k in keys)
        gate=dict(final_improves3pct=change<=-3,two_seeds_improve=sum(s['final_change_pct']<0 for s in seed_effect)>=2,
            worst_seed_le2pct=max(s['final_change_pct'] for s in seed_effect)<=2,
            DID_negative=did<0,two_seed_DID_negative=sum(s['learning_DID']<0 for s in seed_effect)>=2)
        comparisons.append(dict(arm=arm,initial_ttc=values[arm][0],final_ttc=values[arm][20],
            own_learning_change_pct=(values[arm][20]/values[arm][0]-1)*100,
            final_change_pct=change,initial_change_pct=(values[arm][0]/base[0]-1)*100,
            learning_DID=did,wins=wins,pairs=len(keys),per_seed=seed_effect,gate=gate,passes=all(gate.values())))
    delta={a:values[a][20]-values[a][0] for a in c.ARMS}
    factorial=dict(denominator_learning_effect=.5*((delta['floor_shared']-delta['hard_shared'])+(delta['floor_block']-delta['hard_block'])),
        clipping_learning_effect=.5*((delta['hard_block']-delta['hard_shared'])+(delta['floor_block']-delta['floor_shared'])),
        learning_interaction=(delta['floor_block']-delta['floor_shared'])-(delta['hard_block']-delta['hard_shared']))
    formal=[]
    fr=[r for seed in [90,91,92] for r in c.read(c.STAGE/'formal'/f'seed_{seed}.json')['rows']]
    for setting in [.999,1.,1.001]:
        rr=[r for r in fr if r['MS']==setting]
        bb=[next(b for b in fr if b['MS']==1. and b['seed']==r['seed'] and b['case_index']==r['case_index'] and b['instance']==r['instance']) for r in rr]
        assert all(r['workload_fingerprint']==b['workload_fingerprint'] for r,b in zip(rr,bb))
        by_seed=[]
        for seed in [90,91,92]:
            a=[r['ttc'] for r in rr if r['seed']==seed];b=[r['ttc'] for r in bb if r['seed']==seed]
            by_seed.append(dict(seed=seed,change_pct=(st.mean(a)/st.mean(b)-1)*100))
        formal.append(dict(MS=setting,mean_ttc=st.mean(r['ttc'] for r in rr),change_pct=(st.mean(r['ttc'] for r in rr)/st.mean(r['ttc'] for r in bb)-1)*100,
            wins=sum(r['ttc']<b['ttc'] for r,b in zip(rr,bb)),ties=sum(r['ttc']==b['ttc'] for r,b in zip(rr,bb)),pairs=len(rr),per_seed=by_seed,
            shadow_choice_changes=sum(r['machine']['changes_vs_MS1'] for r in rr),shadow_calls=sum(r['machine']['calls'] for r in rr)))
    result=dict(status='complete',comparisons=comparisons,factorial=factorial,training=training,formal_MS=formal,
        new_training_episodes=240,additional_preflight_episodes=0,candidate_unique_test_schedules=216,formal_inference_schedules=108,
        model_selection=False,formal_models_replaced=False,not_full_paper_replication=True)
    c.atomic(c.STAGE/'summary.json',result)
    table='\n'.join(f"|{r['arm']}|{r['initial_ttc']:.2f}|{r['final_ttc']:.2f}|{r['final_change_pct']:+.2f}%|{r['learning_DID']:+.2f}|{r['passes']}|" for r in comparisons)
    formal_table='\n'.join(f"|{r['MS']}|{r['mean_ttc']:.2f}|{r['change_pct']:+.2f}%|{r['wins']}/{r['pairs']}|{r['shadow_choice_changes']}/{r['shadow_calls']}|" for r in formal)
    text=f'''# 归一化分母与裁剪的隔离因果对照 v47

四组从相同历史post-MUC状态各继续20回合，三个来源共240个新增训练episode。固定终点20与起点0，训练完成并锁定后才打开两个新实例和全部六工况。没有选最佳模型或更换seed。v45条件基线没有接入。

| 机器分母与裁剪 | 起点TTC | 终点TTC | 终点相对hard_shared | 学习差中之差 | 预定筛选门槛 |
|---|---:|---:|---:|---:|---|
{table}

hard为原硬Min-Max，floor为max(range+1e-12,0.01)；shared为整actor范数1，block为规则与残差各范数1。差中之差=(本臂终点-本臂起点)-(hard_shared终点-hard_shared起点)，负值表示本轮学习变化相对原设置更好。直接改变分母带来的起点效果与后续学习效果分开，不称作训练收益。

学习变化的分母主效应{factorial['denominator_learning_effect']:+.2f} TTC，裁剪主效应{factorial['clipping_learning_effect']:+.2f} TTC，交互{factorial['learning_interaction']:+.2f} TTC。三个来源、六工况和两个实例的逐项结果见summary.json。固定20回合是局部机制筛选，不能证明长期2000回合或整篇论文优势。

## 正式Gaussian版MS边界

原v25三个来源第2000回合模型冻结，在另两个新实例、六工况下只改变MS，其余推理定义不变。

| MS | 平均TTC | 相对MS1 | 胜/36 | 各自访问状态中改变机器选择 |
|---|---:|---:|---:|---:|
{formal_table}

这些是固定模型推理敏感性，不能替代相应设置重新训练的结果。MS扰动未写回原配置或正式模型。

每轮真实行为概率在更新前按本臂分母重新核对；checkpoint恢复、物理完工、独立TTC、配对工作负载和原始数据/模型hash检查通过。所有MUC次数与优化器步数保留；相同episode预算不保证相同transition或更新次数。原有学习率horizon、gamma/lambda、PopArt、MS/TS/AS、sigma及AGV残差关闭定义保持。固定训练世界日程是本轮透明的局部协议，不冒称作者轨迹。
'''
    c.REPORT.write_text(text,encoding='utf8');(c.STAGE/'research/findings.md').write_text(text,encoding='utf8')
    (c.STAGE/'research/research-state.yaml').write_text('phase: factorial_computations_complete\nformal_models_replaced: false\n',encoding='utf8')
    c.verify();print(json.dumps(dict(candidate=[{k:r[k] for k in ['arm','final_change_pct','learning_DID','passes']} for r in comparisons],formal=formal),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
