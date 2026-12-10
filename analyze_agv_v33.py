"""Paired factorial analysis and candidate lock before fresh confirmation."""
import argparse
import statistics as st
import agv_common_v33 as c


def collect_development(plan):
    groups={(r,s):[] for r in c.RESIDUALS for s in c.SAMPLERS}
    candidates={a:[] for a in ('zero','bounded')}
    manifest={}
    for seed in plan['training_seeds']:
        for ci,case in enumerate(plan['cases']):
            for instance in plan['development_seeds']:
                fingerprint=None
                for residual in c.RESIDUALS:
                    for sampler in c.SAMPLERS:
                        reps=1 if sampler=='greedy' else plan['stochastic_repeats']
                        rr=[]
                        for rep in range(reps):
                            path=c.devpath(seed,ci,instance,residual,sampler,rep)
                            row=c.read(path)
                            assert row['plan_sha256']==c.sha(c.STAGE/'plan.json') and row['done']
                            assert row['optimizer_steps']==0 and row['frozen_parameters_and_RMS']
                            if fingerprint is None:fingerprint=row['workload_fingerprint']
                            assert fingerprint==row['workload_fingerprint']
                            if residual=='on' and sampler=='greedy':assert row['original_replay_passed']
                            manifest[path.relative_to(c.STAGE).as_posix()]=c.sha(path)
                            rr.append(row)
                        entry=dict(training_seed=seed,case_index=ci,instance=instance,ttc=st.mean(x['ttc'] for x in rr),
                                   repeats=len(rr),behavior=rr[0]['behavior'])
                        groups[residual,sampler].append(entry)
                        if residual=='off' and sampler=='greedy':candidates['zero'].append(entry)
                path=c.devpath(seed,ci,instance,'bounded','greedy',0);row=c.read(path)
                assert row['done'] and row['workload_fingerprint']==fingerprint and row['optimizer_steps']==0
                manifest[path.relative_to(c.STAGE).as_posix()]=c.sha(path)
                candidates['bounded'].append(dict(training_seed=seed,case_index=ci,instance=instance,ttc=row['ttc']))
    assert len(manifest)==540
    return groups,candidates,manifest


def lock():
    plan=c.verify();groups,candidates,manifest=collect_development(plan)
    means={f'{r}/{s}':st.mean(x['ttc'] for x in rows) for (r,s),rows in groups.items()}
    contrasts={}
    for sampler in c.SAMPLERS:
        on,off=groups['on',sampler],groups['off',sampler]
        contrasts[sampler]=dict(residual_off_change_pct=(means['off/'+sampler]/means['on/'+sampler]-1)*100,
            mean_paired_absolute_change=st.mean(b['ttc']-a['ttc'] for a,b in zip(on,off)),
            paired_wins=sum(b['ttc']<a['ttc'] for a,b in zip(on,off)),pairs=len(on),
            seed_changes_pct={str(seed):(st.mean(x['ttc'] for x in off if x['training_seed']==seed)/
                st.mean(x['ttc'] for x in on if x['training_seed']==seed)-1)*100 for seed in plan['training_seeds']})
    interactions={s:contrasts[s]['mean_paired_absolute_change']-contrasts['greedy']['mean_paired_absolute_change']
                  for s in c.SAMPLERS if s!='greedy'}
    candidate_means={a:st.mean(x['ttc'] for x in rows) for a,rows in candidates.items()}
    primary=min(candidate_means,key=lambda a:(candidate_means[a],0 if a=='zero' else 1))
    summary=dict(status='complete',means=means,residual_contrasts=contrasts,
                 sampling_residual_interactions_absolute=interactions,candidate_means=candidate_means,
                 candidates=candidates,primary=primary,anchors=36,rollouts=540,
                 training_causality_not_established=True,optimizer_steps=0)
    c.atomic(c.STAGE/'development_summary.json',summary)
    c.atomic(c.STAGE/'development_manifest.json',dict(files=manifest))
    receipt=dict(primary=primary,selection='lowest pooled development TTC across all seeds and conditions; zero wins exact ties',
        development_means=candidate_means,development_manifest_sha256=c.sha(c.STAGE/'development_manifest.json'),
        plan_sha256=c.sha(c.STAGE/'plan.json'),locked_before_confirmation=True,
        all_confirmation_methods=list(c.CONFIRM_ARMS),confirmation_seeds=plan['confirmation_seeds'])
    path=c.STAGE/'candidate_lock.json'
    if path.exists():assert c.read(path)==receipt
    else:
        assert not (c.STAGE/'confirmation').exists(),'Candidate lock must precede any new confirmation outcome'
        c.atomic(path,receipt)
    print('primary candidate locked:',primary,candidate_means,flush=True)


def report():
    import numpy as np
    plan=c.verify();dev=c.read(c.STAGE/'development_summary.json');selection=c.read(c.STAGE/'candidate_lock.json')
    arrays={};detail={};manifest={}
    for arm in c.CONFIRM_ARMS:
        arr=[]
        for seed in plan['training_seeds']:
            rows=[]
            for ci,case in enumerate(plan['cases']):
                for instance in plan['confirmation_seeds']:
                    path=c.confirmpath(arm,seed,ci,instance);row=c.read(path)
                    assert row['done'] and row['plan_sha256']==c.sha(c.STAGE/'plan.json')
                    assert row['candidate_lock_sha256']==c.sha(c.STAGE/'candidate_lock.json')
                    key=(seed,ci,instance)
                    signature=(row['case'],row['workload_fingerprint'])
                    if key in detail:assert detail[key]==signature
                    else:detail[key]=signature
                    rows.append(row['ttc']);manifest[path.relative_to(c.STAGE).as_posix()]=c.sha(path)
            arr.append(rows)
        arrays[arm]=np.asarray(arr,dtype='float64')
    assert len(manifest)==450
    means={a:float(x.mean()) for a,x in arrays.items()}
    comparisons={}
    for arm in ('zero','bounded'):
        comparisons[arm]={}
        for reference in ('attention','original','Lei'):
            a,b=arrays[arm],arrays[reference]
            case_changes=[float((a[:,ci*5:(ci+1)*5].mean()/b[:,ci*5:(ci+1)*5].mean()-1)*100) for ci in range(6)]
            comparisons[arm][reference]=dict(change_pct=float((a.mean()/b.mean()-1)*100),
                paired_wins=int((a<b-1e-7).sum()),ties=int((abs(a-b)<=1e-7).sum()),pairs=int(a.size),
                seed_changes_pct=((a.mean(1)/b.mean(1)-1)*100).tolist(),case_changes_pct=case_changes)
    primary=selection['primary'];comp=comparisons[primary]
    eligible=(comp['attention']['change_pct']<=-90 and comp['original']['change_pct']<=5
        and sum(v<=5 for v in comp['original']['seed_changes_pct'])>=2
        and max(comp['original']['case_changes_pct'])<=10 and comp['Lei']['change_pct']<=5)
    result=dict(status='complete',frozen_network_diagnosis=True,new_training_episodes=0,optimizer_steps=0,
        development=dev,confirmation=dict(means=means,comparisons=comparisons,rollouts=450,
            scenarios=30,training_sources=3,uncertainty_limit='Three model seeds; sampling repetitions are nested, not independent model seeds.'),
        primary_candidate=primary,short_training_candidate_gate=bool(eligible),training_started=False,
        original_models_replaced=False,all_results_retained=True,
        learning_effect_of_sampling_not_established=True)
    c.atomic(c.STAGE/'confirmation_manifest.json',dict(files=manifest))
    c.atomic(c.STAGE/'summary.json',result)
    lines=['# AGV 残差与采样策略拆分及候选验证（v33）','',
        '固定 v32 的 selected 检查点、任务/机器贪心决策及归一化，只干预 AGV。所有原模型和对照保持原值。',
        '这一轮分离执行时的作用，不能代替对采样如何影响训练的配对短训。','',
        '## 开发集 2×4 对照','', '| AGV 残差 | 贪心 | softmax | softmax+5%均匀 | 高斯权重σ=1 |','|---|---:|---:|---:|---:|']
    for residual in c.RESIDUALS:
        lines.append('| '+residual+' | '+' | '.join(f'{dev["means"][residual+"/"+s]:.2f}' for s in c.SAMPLERS)+' |')
    lines+=['','三个训练来源 seed × 六工况 × 两个开发实例；随机策略各两个配对重复。另验证幅度限制为 ±0.25 的残差候选，共 540 次完整仿真。',
        '5% 均匀混合在贪心推理中不改变排序；随机执行结果与历史学习效应不能混淆。',
        f'新实例打开前锁定的主候选为 {primary}；另一个候选也完整报告。','',
        '## 新实例固定模型验证','', '| 方法 | 平均 TTC（越低越好） |','|---|---:|']
    for arm in c.CONFIRM_ARMS:lines.append(f'| {arm} | {means[arm]:.2f} |')
    lines+=['','| 候选 | 相对原版 TTC | 相对 Lei TTC | 对原版配对胜数 |','|---|---:|---:|---:|']
    for arm in ('zero','bounded'):
        cc=comparisons[arm]
        lines.append(f'| {arm} | {cc["original"]["change_pct"]:+.2f}% | {cc["Lei"]["change_pct"]:+.2f}% | {cc["original"]["paired_wins"]}/90 |')
    lines+=['',f'预登记的后续短训候选门槛：{"通过" if eligible else "未通过"}。本轮没有启动新训练。',
        '门槛只判断是否值得开展新的配对短训，不等于已经实现主方法优势。即使冻结权重的推理修正改善，也不能推断新策略从头训练会稳定改善。',
        '本轮保留 990 条诊断/验证记录，另有 1 次记录封装修正前的技术预检重放；0 个训练回合、0 次优化器更新。全部结果保留；新确认实例已打开，后续正式确认必须使用其他实例。']
    dest=c.ROOT.parent/'output/AGV残差与采样拆分及候选验证-v33-2026-11-18.md'
    dest.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (c.RESEARCH/'findings.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (c.RESEARCH/'research-state.yaml').write_text('phase: complete\ntraining_started: false\nsummary: ../summary.json\n',encoding='utf-8')
    print(dest,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['lock','report']);a=p.parse_args()
    lock() if a.phase=='lock' else report()
