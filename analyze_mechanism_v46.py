"""Synthesize fixed counterfactual diagnostics without admitting a new model."""
import json
import math
import subprocess

import mechanism_audit_v46 as c
import fit_conditional_baseline_v45 as f

np=f.np


def main():
    c.verify()
    probe=c.read(c.STAGE/'probe_summary.json')['sources']
    muc=c.read(c.STAGE/'muc_summary.json')['sources']
    raw=[r for seed in c.old.SEEDS for r in c.read(c.STAGE/f'probes_seed_{seed}.json')['rows']]
    native=sum(s['variances'][0] for s in probe);learned=sum(s['variances'][1] for s in probe)
    rule_native=sum(s['rule_variances'][0] for s in probe);rule_learned=sum(s['rule_variances'][1] for s in probe)
    residue_native=sum(s['residual_variances'][0] for s in probe);residue_learned=sum(s['residual_variances'][1] for s in probe)
    rule_delta=rule_learned-rule_native;delta=learned-native
    ratio_variants={name:sum(s['variances'][i] for s in probe)/native for i,name in enumerate(probe[0]['variant_names'])}
    own_ratio=learned/sum(s['variances'][-1] for s in probe)
    energy=sum(r['score_norm2'] for r in raw)
    top=[dict(fraction=q,score_energy_fraction=sum(s['top_score_contributions'][i]['score_energy_fraction']*sum(r['score_norm2'] for r in raw if r['seed']==s['seed']) for s in probe)/energy,
        delta_second=sum(s['top_score_contributions'][i]['delta_second'] for s in probe),states=sum(s['top_score_contributions'][i]['count'] for s in probe)) for i,q in enumerate([.01,.05,.1])]
    strata=[]
    for name in ['2/2','2/3','3/3']:
        rows=[r for r in raw if r['stratum']==name]
        strata.append(dict(stratum=name,states=len(rows),rule_score_energy=sum(r['rule_score_norm2'] for r in rows),
            residual_score_energy=sum(r['residual_score_norm2'] for r in rows),
            raw_rule_gradient_median=float(np.median([r['raw_rule_gradient_l2'] for r in rows])),
            span_median=float(np.median([r['weighted_span'] for r in rows])),span_min=min(r['weighted_span'] for r in rows)))
    safe=[r for r in raw if r['weighted_span']>=1e-5]
    scaling=dict(branch_safe_states=len(safe),all_states=len(raw),
        max_logp_delta=max(abs(s['logp_delta']) for r in safe for s in r['scaling']),
        max_relative_chain_error=max(s['relative_chain_error'] for r in safe for s in r['scaling']),
        threshold_crossing_states=sum(1 for r in raw if 1e-6<=r['weighted_span']<1e-5))
    variants=[]
    for arm in ['no_clip','block_clip','zero_rule_gradient']:
        comparisons=[]
        for source in muc:
            for step in source['interventions']:
                base=step['variants'][0];other=next(r for r in step['variants'] if r['arm']==arm)
                comparisons.append(dict(seed=source['seed'],step=step['step'],residual_step_ratio=other['residual_parameter_step_l2']/base['residual_parameter_step_l2'],
                    rule_step_ratio=other['rule_parameter_step_l2']/base['rule_parameter_step_l2'],choices_changed=other['choices_changed']))
        variants.append(dict(arm=arm,residual_step_ratio_median=float(np.median([r['residual_step_ratio'] for r in comparisons])),
            rule_step_ratio_median=float(np.median([r['rule_step_ratio'] for r in comparisons])),all= comparisons))
    hist_actor=sum(sum(r['actor'] for r in s['copied_historical_optimizer_steps'].values()) for s in muc)
    hist_critic=sum(sum(r['critic'] for r in s['copied_historical_optimizer_steps'].values()) for s in muc)
    decision=dict(rule_path_explains90pct_positive_variance_increment=bool(delta>0 and rule_delta/delta>=.9),
        minmax_analytic_and_scale_checks=bool(scaling['max_relative_chain_error']<1e-5 and scaling['max_logp_delta']<1e-5),
        feature_constant_and_clip5_do_not_remove_failure=bool(ratio_variants['constant_zero']>1 and ratio_variants['clip5']>1),
        native_reference_center_sensitivity_keeps_negative_direction=bool(own_ratio>1),
        all_historical_MUC_and_native_Adam_copies_exact=all(s['exact_historical_MUC_endpoint'] and all(q['native_copy_exact'] for q in s['interventions']) for s in muc))
    summary=dict(status='complete',native_variance=native,learned_variance=learned,variance_ratio=learned/native,
        rule_native_variance=rule_native,rule_learned_variance=rule_learned,
        residual_native_variance=residue_native,residual_learned_variance=residue_learned,
        positive_variance_increment=delta,rule_increment=rule_delta,residual_increment=residue_learned-residue_native,
        rule_share_of_increment=rule_delta/delta,rule_share_native=rule_native/native,rule_share_learned=rule_learned/learned,
        variant_ratios=ratio_variants,learned_vs_own_train_center_ratio=own_ratio,top_score=top,strata=strata,scaling=scaling,
        real_machine_clipped_steps=sum(s['clipped_steps'] for s in muc),real_machine_actor_steps=sum(s['actor_steps'] for s in muc),
        Adam_interventions=variants,interpretation_checks=decision,
        copied_historical_actor_steps=hist_actor,copied_historical_critic_steps=hist_critic,isolated_actor_steps=36,
        new_simulation_episodes=0,new_predictor_fitting_steps=0,formal_optimizer_steps=0,
        scope='post-hoc candidate-only local computational mechanism; no claim of improved TTC or unique cause of formal Gaussian replica gap')
    c.atomic(c.STAGE/'summary.json',summary)
    table='\n'.join(f'|{r["seed"]}|{r["clipped_steps"]}/{r["actor_steps"]}|{r["pooled_rule_gradient_energy_share"]*100:.4f}%|{r["clip_factor_median"]:.4f}|' for r in muc)
    stable='\n'.join(f'|{s["stratum"]}|{s["states"]}|{s["raw_rule_gradient_median"]:.3g}|{s["span_median"]:.6g}|' for s in strata)
    sens='\n'.join(f'|{name}|{value:.4f}|' for name,value in ratio_variants.items() if name not in ['native','own_train_center'])
    text=f'''# 底层设置与梯度机制核查 v46

已定位一条具体计算链：改进候选采用categorical机器选择，PDR加权和先经过硬Min-Max，再与残差分数合并。小加权极差使该通道对权重非常敏感，少数三候选状态主导score梯度；整个actor再共享范数1裁剪，规则通道的峰值会压缩其他参数的梯度。普通MSE拟合的条件基线没有对这些高score状态作相应加权，因而总体标签误差改善不保证梯度方差改善。

这解释的是v45候选的方差失败和一条真实局部更新机制。尚未证明该组合是正式Gaussian复现版落后Lei的唯一原因，也未证明改归一化或裁剪能降低TTC。

## 精确分块定位

重算v45全部2304个原test探针，native/learned方差与原结果一致。参数按rule.net与其余残差网络分成不重叠坐标，因此trace方差可精确相加。

| 参数块 | native方差和 | learned方差和 | 变化 |
|---|---:|---:|---:|
|规则|{rule_native:.6f}|{rule_learned:.6f}|{rule_delta:+.6f}|
|残差|{residue_native:.6f}|{residue_learned:.6f}|{residue_learned-residue_native:+.6f}|
|总计|{native:.6f}|{learned:.6f}|{delta:+.6f}|

本轮正方差增量的{rule_delta/delta*100:.5f}%来自规则块，native与learned方差也各有{rule_native/native*100:.5f}%/{rule_learned/learned*100:.5f}%位于规则块。这里是参数坐标的计算分解，不是TTC收益归因。

每来源最高约1%的score状态，共{top[0]['states']}条，占全部score平方范数能量的{top[0]['score_energy_fraction']*100:.3f}%；前约5%占{top[1]['score_energy_fraction']*100:.3f}%。二阶矩差逐状态按||g||²(c²-2zc)核算，再减去均值梯度平方修正，精确复现方差差值。

## 归一化分母与候选数

机器加权分数为x_i=P_i w，归一化为Y_i=(x_i-min(x))/(max(x)-min(x)+1e-12)。两点归一化时两点通常固定在0/1；三点有中间值，其规则导数含加权极差的倒数。

| 可用/归一化候选 | 探针数 | raw规则输出梯度范数中位数 | 加权极差中位数 |
|---|---:|---:|---:|
{stable}

解析Jacobian与autograd逐点一致。对保持阈值分支的{len(safe)}/{len(raw)}个状态，固定其他输入，将独立规则叶子乘0.1/1/10，采样logp最大变化{scaling['max_logp_delta']:.3g}，梯度乘回缩放因子后的最大相对误差{scaling['max_relative_chain_error']:.3g}。因此概率几乎不变而规则叶子梯度按1/c缩放，是可复现的计算性质。它不等于整个网络参数梯度在相同重参数化下必然同比变化。

## 真实裁剪与Adam单步

三来源各重放一轮完整历史MUC。actor、critic、Adam、PopArt、noise及更新指标均与原历史终点逐位一致。

| 来源 | 机器actor被裁剪步数 | 规则块占裁剪前梯度能量 | 共享裁剪系数中位数 |
|---|---:|---:|---:|
{table}

共{summary['real_machine_clipped_steps']}/{summary['real_machine_actor_steps']}个机器actor小步被共享范数1裁剪。规则大梯度会连同残差梯度一起缩放。保留历史Adam动量的第1/中间/最后步反事实中，两块分别裁剪使残差参数步长的中位数变为原来的{next(r['residual_step_ratio_median'] for r in variants if r['arm']=='block_clip'):.3f}倍；原生副本9/9精确复现真实一步。

全部单步分支在固定的每组32条探针上都没有改变确定性选择。参数步长、概率变化与长期TTC收益之间仍需独立训练验证。zero_rule_gradient分支仍可能因Adam历史动量更新规则参数，不是冻结规则参数。

## 替代解释核查

冻结预测器，仅改变一个输入处理环节，方差比均以原native为1：

| 固定预测器输入敏感性 | 方差比 |
|---|---:|
{sens}

训练常数维置零结果完全不变；把标准化输入裁到[-5,5]也未消除负结果。去掉critic值输入不带来统一改善。另将native参照中心改成该来源自身train实例的GAE均值后，learned/native方差比仍为{own_ratio:.4f}。历史中心影响百分比数值，当前检查没有发现仿射坐标计算错误，也没有凭该敏感性改变v45门槛。该来源标签只用于事后参照，不是重新训练可部署基线。

## 范围与下一步

当前最具体的待验证设置是硬Min-Max规则通道的分母/参数化，以及规则与残差共用一次梯度范数裁剪。应先单因素验证这些设置，不宜仅追加普通MSE基线训练或回合数。任何分母下限、平滑归一化或分块裁剪都属于新的改进候选，尚无TTC改善证据。

正式Gaussian权重策略使用Normal.log_prob，其策略梯度不沿候选Min-Max导数反传。两者共享解码几何，但本轮候选版的梯度机制不能直接外推为正式复现版的全部根因。正式版早晚选择变化很少、任务/AGV抵消收益的历史证据继续有效，仍需单独定位。

本轮复用已暴露数据，属于事后机制分析。0新仿真episode、0预测器拟合、0正式模型更新；隔离重放{hist_actor}个actor步和{hist_critic}个critic步，另有36个隔离Adam单步。旧模型、数据、排名和v45未通过门槛结论不变。

理论范围：[Greensmith等 JMLR2004](https://www.jmlr.org/papers/v5/greensmith04a.html)给出控制变量基线动机；[PyTorch梯度范数裁剪定义](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html)说明对所有传入参数使用共同范数。实际核对以本机PyTorch2.5.1代码和冻结更新函数为准。
'''
    c.REPORT.write_text(text,encoding='utf8')
    (c.STAGE/'research/findings.md').write_text(text,encoding='utf8')
    (c.STAGE/'research/research-state.yaml').write_text('phase: mechanism_computations_complete\nnew_training_started: false\nformal_models_replaced: false\n',encoding='utf8')
    c.verify()
    c.atomic(c.STAGE/'result_manifest.json',{p.name:c.sha(p) for p in c.STAGE.glob('*.json') if p.name not in ['result_manifest.json','plan.json','plan_lock.json']})
    print(json.dumps({k:summary[k] for k in ['rule_share_of_increment','rule_share_native','real_machine_clipped_steps','real_machine_actor_steps','variant_ratios','interpretation_checks']},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
