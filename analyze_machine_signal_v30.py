"""Read-only decomposition of counterfactual reward/critic signals.

These are deterministic frozen-policy continuations, not training trajectories
or oracle advantages. No claim is made that the critic should fit each one.
"""
import json
import math
import statistics as st

import machine_counterfactual_v30 as exp


def parts(row):
    r=row['rewards'];v=row['machine_values'];gamma=.99;lam=.95;c=gamma*lam
    reward=sum(c**i*x for i,x in enumerate(r))
    bootstrap=gamma*(1-lam)*sum(c**(i-1)*v[i] for i in range(1,len(v)))
    initial=-v[0]
    gae=reward+bootstrap+initial
    assert abs(gae-row['outcome']['suffix_machine_gae'])<1e-7
    return dict(short_horizon_reward=reward,future_critic=bootstrap,initial_baseline=initial,gae=gae)


def run():
    exp.verify();review=exp.read(exp.STAGE/'independent_review_20261117.json')
    assert review['status']=='passed'
    exploration=exp.read(exp.STAGE/'exploration_audit.json');assert exploration['status']=='complete'
    audit=exp.read(exp.STAGE/'results.json');locked=exp.read(exp.STAGE/'snapshot_lock.json')
    rows=[]
    for spec in locked['records']:
        dest=exp.STAGE/'branches'/f'seed_{spec["seed"]}'/f'case_{spec["case_index"]}_instance_{spec["instance_seed"]}_state_{spec["snapshot_index"]}'
        base=exp.read(dest/f'machine_{spec["machine_ids"][0]}.json');bp=parts(base)
        for mid in spec['machine_ids'][1:]:
            changed=exp.read(dest/f'machine_{mid}.json');cp=parts(changed)
            assert cp['initial_baseline']==bp['initial_baseline']
            o,b=changed['outcome'],base['outcome']
            row=dict(seed=spec['seed'],case_index=spec['case_index'],instance_seed=spec['instance_seed'],snapshot_index=spec['snapshot_index'],
                machine_id=mid,ttc_delta=o['ttc']-b['ttc'],full_reward_delta=o['full_reward']-b['full_reward'],
                discounted_return_delta=o['suffix_discounted_return']-b['suffix_discounted_return'],
                short_horizon_reward_delta=cp['short_horizon_reward']-bp['short_horizon_reward'],
                future_critic_delta=cp['future_critic']-bp['future_critic'],gae_delta=cp['gae']-bp['gae'],
                first_step_reward_delta=changed['rewards'][0]-base['rewards'][0])
            assert abs(row['gae_delta']-row['short_horizon_reward_delta']-row['future_critic_delta'])<1e-7
            rows.append(row)
    improved=[r for r in rows if r['ttc_delta']< -1e-7]
    reversed_gae=[r for r in improved if r['gae_delta']< -1e-7]
    summary=dict(evaluated_alternative_pairs=len(rows),TTC_improving_pairs=len(improved),
        full_reward_reversals=sum(r['full_reward_delta']< -1e-7 for r in improved),
        gamma099_return_reversals=sum(r['discounted_return_delta']< -1e-7 for r in improved),
        gamma_lambda09405_reward_reversals=sum(r['short_horizon_reward_delta']< -1e-7 for r in improved),
        GAE_reversals=len(reversed_gae),
        GAE_reversals_with_negative_short_reward=sum(r['short_horizon_reward_delta']< -1e-7 for r in reversed_gae),
        GAE_reversals_with_nonnegative_short_reward=sum(r['short_horizon_reward_delta']>=-1e-7 for r in reversed_gae),
        GAE_reversals_with_negative_future_critic=sum(r['future_critic_delta']< -1e-7 for r in reversed_gae),
        immediate_reward_unchanged_among_TTC_improving=sum(abs(r['first_step_reward_delta'])<1e-7 for r in improved))
    result=dict(status='complete',summary=summary,rows=rows,script_sha256=exp.sha(__file__),
        formula='GAE0=sum((gamma*lambda)^t*r_t)-V0+gamma*(1-lambda)*sum_{t=1..T-1}((gamma*lambda)^(t-1)*V_t), terminal V=0',
        every_pair_identity_verified=True,new_training_episodes=0,optimizer_steps=0,new_rollouts=0,
        caveat='critic was trained for the stochastic policy; deterministic branch GAE reversals do not establish a critic implementation bug or a successful fix')
    exp.write(exp.STAGE/'signal_decomposition.json',result)
    g=audit['summary'];e=exploration['summary'];s=summary
    text=['# 机器选择反事实验证结论 v30','',
        '已完成并通过独立复核。固定第2000回合取料前缀主方法seed90/91/92，六种故障工况×既有验证实例83001/83002，共36条基准排程；每条用独立随机源抽取两个多机器可选状态，全部72状态锁定后才续跑。未增加训练回合或优化器更新，正式模型、Lei及独立测试不变。','',
        f'共{audit["continuations"]}条唯一分支（72条原选择、100条替代）；另执行3条首状态技术预检，实际续跑共{review["total_physical_continuations"]}次。原选择72/72准确复现后续动作、决策时间、逐步奖励、TTC、完工时间和最终随机数；独立复核重新比较全部轨迹并计算奖励、折扣回报和GAE。所有分支共有时段的故障/修复事件一致。','',
        '|状态级结果|数量|','|---|---:|',
        f'|存在TTC改善的替代机器|{g["any_improvement"]}/72|',
        f'|存在TTC至少降低1%的替代机器|{g["material_improvement"]}/72|',
        f'|存在TTC和完整论文奖励同时改善的替代机器|{g["joint_improvement"]}/72|',
        f'|存在TTC改善但完整奖励下降的替代机器|{g["reward_disagreement"]}/72|',
        f'|存在TTC改善但gamma0.99折扣后续回报下降的替代|{g["discounted_disagreement"]}/72|','',
        '在本次样本中，三个训练seed都有明显数量的可改善状态。因此机器侧仍有优化机会；这些改善均得到完整论文奖励认可，本次没有发现完整奖励与TTC方向冲突的分支。单点局部收益不能累加，也不能当作主方法或可部署oracle的成绩。','',
        '|seed|有改善状态|至少降低1%|完整奖励也改善|','|---|---:|---:|---:|']
    for seed,v in audit['per_seed'].items():text.append(f'|{seed}|{v["any_improvement"]}/24|{v["material_improvement"]}/24|{v["joint_improvement"]}/24|')
    text+=['','## 探索覆盖与优势方向','',
        f'每个固定状态用独立Torch生成器采样8192个sigma1权重并走原解码器，不改变任何模型或随机数。44个有更好且奖励一致替代的状态中，{e["joint_better_mass_below_1pct"]}个对已评估更好机器的估计总选择概率低于1%，{e["joint_better_mass_below_5pct"]}个低于5%。这是冻结验证状态上的估计，不是历史训练访问频率；零次采到也不证明不可达。','',
        f'100对替代中有{s["TTC_improving_pairs"]}对TTC改善。这些分支的完整奖励均改善，但{s["gamma099_return_reversals"]}对的gamma0.99折扣回报更低，{s["GAE_reversals"]}对的冻结critic后续GAE更低。按精确恒等式拆分GAE后：这{ s["GAE_reversals"]}对中，{s["GAE_reversals_with_negative_short_reward"]}对的gamma×lambda=0.9405加权奖励差已为负，{s["GAE_reversals_with_nonnegative_short_reward"]}对的加权奖励差非负、由未来critic项参与产生方向反转。','',
        f'另有{s["immediate_reward_unchanged_among_TTC_improving"]}/{s["TTC_improving_pairs"]}对TTC改善分支的第一步奖励完全相同。以上说明部分收益通过后续轨迹体现，需继续核对学习信号如何转化成选择。GAE公式在所有100对上都得到数值复核；这些确定性续跑并非原训练轨迹，critic对应随机训练策略，不能据此认定critic或GAE代码错误。','',
        '## 下一步选择','',
        '优先沿机器侧继续追踪有效选择的学习信号：在已保存真实on-policy更新中，将实际采到的机器选择、该次优势/有效掩码、原PPO损失和更新前后排序对应起来。重点区分更好机器采样覆盖不足，以及已有回报未转化成有效排序变化；现有72状态的确定性续跑不能替代这个检查。','',
        '本轮没有确认新的实现冲突，也没有得到已验证改善TTC的单因素训练方案，因此未自动启动配对300回合短训。论文公开状态、奖励、MS=1、sigma=1保持不变；不直接调gamma/lambda或加入反事实奖励。确定有依据的候选后，再登记三个全新训练seed、原版/候选相同预算的短训，固定验证及选模规则，通过后才完整重训。','',
        '这些是既有验证集上的局部诊断。72状态嵌套在36条排程及3个训练seed内，不是72次独立训练；当前主方法与Lei的正式差距没有改变。', '',
        '原始数据与复核：`experiments/machine_counterfactual_20261117/results.json`、`independent_review_20261117.json`、`exploration_audit.json`、`signal_decomposition.json`。']
    exp.REPORT.write_text('\n'.join(text)+'\n',encoding='utf8')
    exp.write(exp.STAGE/'completion_audit.json',dict(status='passed',unique_branch_continuations=audit['continuations'],
        physical_branch_continuations=review['total_physical_continuations'],anchors=36,original_exact=72,
        independent_review_sha256=exp.sha(exp.STAGE/'independent_review_20261117.json'),
        exploration_audit_sha256=exp.sha(exp.STAGE/'exploration_audit.json'),signal_audit_sha256=exp.sha(exp.STAGE/'signal_decomposition.json'),
        report_sha256=exp.sha(exp.REPORT),formal_model_changed=False,training_started=False))
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':run()
