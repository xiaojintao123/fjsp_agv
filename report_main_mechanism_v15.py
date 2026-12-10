"""Describe frozen-checkpoint interventions without promoting a winning variant."""
import statistics as st
import main_followup_common_v15 as c


def change(a,b):return (b/a-1)*100 if a else None


def report():
    c.verify();plan=c.read(c.STAGE/'plan.json');lei=c.read(c.STAGE/'diagnosis/Lei_seed50/results.json')
    index=lambda data:{(r['case_index'],r['instance_seed']):r for r in data['rows']}
    reference=index(lei);comparisons=[];by_arm={}
    for arm in ('A','B'):
        all_pairs=[]
        for seed in (84,85,86):
            full=c.read(c.STAGE/f'diagnosis/{arm}_{seed}_MS1/results.json')
            off=c.read(c.STAGE/f'diagnosis/{arm}_{seed}_MS0/results.json')
            a,b=index(full),index(off);assert a.keys()==b.keys()==reference.keys() and len(a)==30
            for key in a:
                assert a[key]['workload_fingerprint']==b[key]['workload_fingerprint']==reference[key]['workload_fingerprint']
                all_pairs.append(dict(seed=seed,case=plan['cases'][key[0]],full=a[key],off=b[key]))
            probes=[p for r in full['rows'] for p in r['machine_probes']]
            choices=sum(r['machine_counts']['choices'] for r in full['rows'])
            counts={k:sum(r['machine_counts'].get(k,0) for r in full['rows']) for k in ('exact_top_ties','tie_resolution_changed_first')}
            comparisons.append(dict(arm=arm,seed=seed,main_ms1=full['mean_ttc'],main_ms0=off['mean_ttc'],
                ms0_change_pct=change(full['mean_ttc'],off['mean_ttc']),lei_reference=lei['mean_ttc'],
                lei_change_pct=change(full['mean_ttc'],lei['mean_ttc']),
                ms0_wins=sum(b[k]['ttc']<a[k]['ttc']-1e-7 for k in a),
                lei_wins=sum(reference[k]['ttc']<a[k]['ttc']-1e-7 for k in a),
                machine_choices=choices,exact_top_tie_rate=counts['exact_top_ties']/choices,
                tie_resolution_changed_first_rate=counts['tie_resolution_changed_first']/choices,
                same_state_ms_choice_change_rate=st.mean(p['ms0_choice']!=p['ms1_choice'] for p in probes),
                sampled_probes=len(probes),sampled_weight_l2=st.mean(p['weight_l2'] for p in probes),
                sampled_sdpt=st.mean(p['selected_sdpt'] for p in probes),sampled_sctm=st.mean(p['selected_sctm'] for p in probes),
                sampled_gaussian64_entropy=st.mean(p['gaussian64_decoded_entropy'] for p in probes),
                sampled_state_clip_boundary=st.mean(p['normalized_state_at_clip_boundary'] for p in probes)))
        groups={}
        for level in (.025,.05):
            subset=[p for p in all_pairs if p['case']['Ag']==level]
            a=st.mean(p['full']['ttc'] for p in subset);b=st.mean(p['off']['ttc'] for p in subset)
            groups[str(level)]=dict(MS1=a,MS0=b,MS0_change_pct=change(a,b),
                mean_accounting={condition:{kind:{name:st.mean(p[condition]['accounting'][kind].get(name,0.) for p in subset)
                    for name in set().union(*(p[condition]['accounting'][kind] for p in subset))}
                    for kind in ('job_state_minutes','overdue_cost_by_state','resource_minutes')} for condition in ('full','off')})
        by_arm[arm]=groups
    result=dict(status='complete',diagnostic_schedules=390,preflight_schedules=8,training_episodes_added=0,
        comparisons=comparisons,breakdown_levels=by_arm,paired_instance_fingerprints_verified=True,
        physical_cost_and_time_partitions_verified=True,checkpoint_selection_changed=False,
        main_training_seeds=[84,85,86],lei_training_seed=50,
        lei_scope='one frozen locally defined comparator model, not a matched multi-training-seed formal comparison',
        interpretation='MS removal is same-checkpoint intervention, not retrained ablation or an author-method repair',
        repair_gate=dict(status='semantic_review_required',confirmed_new_implementation_conflicts=[],
            automatic_formal_retraining_allowed=False,
            reason='Performance differences alone cannot establish a code conflict; preserve MS=1, sigma=1 and all public method settings'),
        first_stage=c.read(c.PREVIOUS/'results.json'),plan_sha256=c.sha(c.STAGE/'plan.json'))
    c.atomic(c.STAGE/'results.json',result)
    lines=['# 完整预算模型的机器决策、MS及Lei诊断（v15）','',
        '按用户要求，在v14全部新实例评估完成后运行。6个冻结模型各做MS=1/MS=0对照，另对冻结Lei seed50重放；6工况×5诊断实例，共390排程，预检另8次。新增训练0回合，所有模型、归一化、选模及原始结果保持冻结。','',
        '|主模型|MS1 TTC|MS0 TTC|MS0变化|MS0胜/30|Lei50 TTC|Lei变化|Lei胜/30|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in comparisons:
        lines.append(f'|{r["arm"]}{r["seed"]}|{r["main_ms1"]:.2f}|{r["main_ms0"]:.2f}|{r["ms0_change_pct"]:+.2f}%|{r["ms0_wins"]}|{r["lei_reference"]:.2f}|{r["lei_change_pct"]:+.2f}%|{r["lei_wins"]}|')
    lines+=['','负变化代表相对该行主模型MS1的TTC降低。Lei只有一个训练seed，表中重复使用同一个Lei模型；不能当作三个匹配训练seed的正式优越性检验。','',
        '|模型|实际机器并列率|并列处理改变第一候选|同状态MS改变选择|采样权重L2|采样高斯解码熵|','|---|---:|---:|---:|---:|---:|']
    for r in comparisons:
        lines.append(f'|{r["arm"]}{r["seed"]}|{r["exact_top_tie_rate"]:.2%}|{r["tie_resolution_changed_first_rate"]:.2%}|{r["same_state_ms_choice_change_rate"]:.2%}|{r["sampled_weight_l2"]:.3f}|{r["sampled_gaussian64_entropy"]:.3f}|')
    lines+=['','在每第50个机器决策上记录只读同状态探测，用独立局部随机生成器生成64个单位高斯样本；不推进额外仿真或改动实际选择。熵是采样估计，不能直接与Lei精确categorical熵作因果比较。','',
        '轻/重故障下的维修阻塞、机器排队、等待物流、载货运输及资源空闲见results.json的breakdown_levels。工件时间互斥分区；AGV等料及机器空闲属于并发资源时间，不能与工件时间相加。拖期状态积分表示拖期发生阶段，不等于因果贡献。','',
        '本结果需要结合代码和公开定义审查后决定修复与重训范围。MS=0更好、低熵或某个检查点胜出，都不自动证明原MS=1实现有错；当前程序不会按分数自动删除公开调整项，也不会把混合模型升级为正式模型。','']
    (c.ROOT.parent/'output/机器决策-MS-Lei后续诊断-v15-2026-11-08.md').write_text('\n'.join(lines),encoding='utf8')


if __name__=='__main__':report()
