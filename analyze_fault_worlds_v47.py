"""World-cluster uncertainty and scalar-baseline variance decomposition."""
import math
import subprocess
import numpy as np
from analyze_precision_v44 import t_quantile
import fault_worlds_v47 as c
import baseline_worker_v45 as helper


def variance(z,pi,scores,offset):
    # z=[machines,arbitrary independent replicate axes]
    zz=(z-offset).reshape(len(pi),-1)
    g=(pi*zz.mean(1))@scores
    return float(pi@((scores*scores).sum(1)*(zz*zz).mean(1))-g@g),g


def main():
    plan=c.verify();assert c.read(c.STAGE/'preflight_gate.json')['status']=='passed'
    rows=[];total=0;law_error=0.;quad_error=0.;kernel_draws=[]
    for spec in plan['jobs']:
        name=c.key(spec);root=c.STAGE/'roots'/name;descriptor=c.read(root/'descriptor.json');pred=c.read(root/'predictions.json')
        assert c.sha(root/'predictions.json')==descriptor['predictions_sha256']
        source=c.ROOT/spec['source_root'];data=np.load(source/'scores.npz');pi=data['pi'];scores=data['scores'];n2=(scores*scores).sum(1);u=pi@scores
        aa=float(pi@n2-u@u);coeff=pi*(n2-scores@u)/aa
        raw=np.empty((len(pi),c.WORLDS,c.POLICIES))
        for world in descriptor['worlds']:
            wi=world['world'];assert c.sha(world['path'])==world['sha256'] and world['observable_sha256']==descriptor['signature_sha256']
            kernel_draws.extend(s['residual']/s['mtbf'] for s in world['schedules'])
            dest=c.STAGE/'results'/name/f'world_{wi}'
            reference=helper.old.read_compressed(dest/f"m{spec['original_machine']}_r0.json.gz")
            for mi,mid in enumerate(spec['machine_ids']):
                for ri in range(c.POLICIES):
                    row=helper.old.read_compressed(dest/f'm{mid}_r{ri}.json.gz');total+=1
                    assert row['state_sha256']==world['sha256'] and row['world_seed']==c.world_seed(spec,wi) and row['policy_seed']==c.policy_seed(spec,wi,ri)
                    assert row['plan_sha256']==c.sha(c.STAGE/'plan.json') and row['current_AGV_recomputed_after_machine']
                    assert row['outcome']['done'] and row['outcome']['ttc']==row['outcome']['independent_ttc']
                    helper.old.physical.fault_gate(reference,row)
                    raw[mi,wi,ri]=row['outcome']['suffix_machine_gae']
        a=spec['affine'];z=(raw-a['mu_raw'])/a['sd_raw']
        ordinary=np.einsum('m,mwr->wr',pi,z);optimal=np.einsum('m,mwr->wr',coeff,z)
        ord_world=ordinary.mean(1);opt_world=optimal.mean(1)
        grand=float(ordinary.mean());grand_opt=float(optimal.mean())
        world_se=float(ord_world.std(ddof=1)/math.sqrt(c.WORLDS))
        critical=t_quantile(1-.05/(2*6),c.WORLDS-1);interval=[grand-critical*world_se,grand+critical*world_se]
        world_variance=float(opt_world.var(ddof=1));within_policy_variance=float(optimal.var(axis=1,ddof=1).mean());mc_noise=within_policy_variance/c.POLICIES
        latent_unclipped=world_variance-mc_noise
        native,g0=variance(z,pi,scores,0.)
        within=[];world_grad=[];world_oracle=[];world_oracle_grad=[];common_within=[]
        for wi in range(c.WORLDS):
            vv,gg=variance(z[:,wi,:],pi,scores,0.);within.append(vv);world_grad.append(gg)
            ov,og=variance(z[:,wi,:],pi,scores,opt_world[wi]);world_oracle.append(ov);world_oracle_grad.append(og)
            common_within.append(variance(z[:,wi,:],pi,scores,grand_opt)[0])
        world_grad=np.stack(world_grad);between=float(((world_grad-world_grad.mean(0))**2).sum(1).mean())
        error=abs(native-float(np.mean(within))-between)/max(1.,abs(native));law_error=max(law_error,error);assert error<1e-8
        common_oracle=variance(z,pi,scores,grand_opt)[0]
        oracle_total=variance(z-opt_world[None,:,None],pi,scores,0.)[0]
        oracle_grad=np.stack(world_oracle_grad)
        oracle_between=float(((oracle_grad-oracle_grad.mean(0))**2).sum(1).mean())
        error=abs(oracle_total-float(np.mean(world_oracle))-oracle_between)/max(1.,abs(oracle_total))
        law_error=max(law_error,error);assert error<1e-8
        oracle_gap=common_oracle-oracle_total
        within_gain=float(np.mean(common_within))-float(np.mean(world_oracle))
        identity=aa*float(opt_world.var(ddof=0))
        error=abs(within_gain-identity)/max(1.,abs(common_oracle));quad_error=max(quad_error,error);assert error<1e-8
        assert abs(oracle_gap-(within_gain+between-oracle_between))/max(1.,abs(common_oracle))<1e-8
        oldraw=np.array([[helper.old.read_compressed(c.previous.OLD_STAGE/'continuations'/name/f'm{mid}_r{r}.json.gz')['outcome']['suffix_machine_gae'] for r in range(8)] for mid in spec['machine_ids']])
        oldz=(oldraw-a['mu_raw'])/a['sd_raw'];oldmean=float(pi@oldz.mean(1));oldoptimal=float(coeff@oldz.mean(1))
        learners=[]
        for arm in c.previous.ARMS:
            for family in c.previous.FAMILIES:
                cc=pred[arm][family];vv,_=variance(z,pi,scores,cc)
                learners.append(dict(arm=arm,family=family,offset=cc,variance=vv,variance_ratio=vv/max(native,1e-20),
                    prediction_minus_kernel_mean=cc-grand,kernel_mean_minus_old_world=grand-oldmean,
                    old_world_prediction_gap=cc-oldmean,regret_vs_common_score_optimal=aa*(cc-grand_opt)**2))
                assert abs((cc-grand)+(grand-oldmean)-(cc-oldmean))<1e-12
        primary=next(r for r in learners if r['arm']=='full_replay' and r['family']=='per_source')
        material=abs(primary['prediction_minus_kernel_mean'])>=.1
        excludes=primary['offset']<interval[0] or primary['offset']>interval[1]
        crossfit=[]
        for trainw,testw,trainr,testr in [(slice(0,4),slice(4,8),slice(0,2),slice(2,4)),(slice(4,8),slice(0,4),slice(2,4),slice(0,2))]:
            cc=float(optimal[trainw,trainr].mean());zz=z[:,testw,testr]
            testnative=variance(zz,pi,scores,0.)[0];testcommon=variance(zz,pi,scores,cc)[0]
            # Oracle sees the hidden world, but its offset is fitted on other
            # policy streams of that world. It is never a deployable predictor.
            oracle_offsets=[];oracle_values=[]
            indices=list(range(c.WORLDS))[testw]
            for wi in indices:
                cw=float(optimal[wi,trainr].mean());oracle_offsets.append(cw);oracle_values.append(variance(z[:,wi,testr],pi,scores,cw)[0])
            crossfit.append(dict(common_offset=cc,native_variance=testnative,heldout_world_common_variance=testcommon,
                hidden_world_oracle_variance=variance(zz-np.asarray(oracle_offsets)[None,:,None],pi,scores,0.)[0],
                hidden_world_oracle_mean_within_variance=float(np.mean(oracle_values)),
                learned_primary_variance=variance(zz,pi,scores,primary['offset'])[0]))
        rows.append(dict(seed=spec['seed'],case_index=spec['case_index'],case=spec['case'],
            primary_prediction=primary['offset'],old_fixed_world_mean=oldmean,old_fixed_world_score_optimal=oldoptimal,
            fault_kernel_ordinary_mean=grand,fault_kernel_score_optimal_mean=grand_opt,
            world_cluster_SE=world_se,approx_Bonferroni6_95_interval=interval,
            primary_material_gap=material,primary_prediction_outside_interval=excludes,
            discrepancy_not_explained_by_this_future_fault_kernel=bool(material and excludes),
            old_world_position_among8_new_worlds=float(np.mean(ord_world<=oldmean)),
            ordinary_world_means=ord_world.tolist(),score_optimal_world_means=opt_world.tolist(),
            score_optimal_between_world_sample_variance=world_variance,score_optimal_policy_MC_variance_of_world_mean=mc_noise,
            latent_world_optimal_offset_variance_unclipped=latent_unclipped,
            latent_world_optimal_offset_variance_estimate=max(0.,latent_unclipped),
            native_gradient_variance=native,mean_within_world_gradient_variance=float(np.mean(within)),between_world_mean_gradient_variance=between,
            common_fitted_oracle_variance=common_oracle,world_specific_fitted_oracle_variance=oracle_total,
            world_specific_oracle_within_variance=float(np.mean(world_oracle)),world_specific_oracle_between_gradient_variance=oracle_between,
            conditional_within_world_oracle_gain=within_gain,
            empirical_world_specific_oracle_headroom=oracle_gap,estimated_latent_offset_noise_term=aa*max(0.,latent_unclipped),
            learners=learners,crossfit=crossfit,score_coefficient=aa))
    assert total==plan['total_continuations']
    summary=dict(status='verified_complete',rows=rows,roots=6,future_fault_worlds=48,policies_per_world=4,
        completed=total,original_bridge_replays=6,PPO_optimizer_steps=0,auxiliary_optimizer_steps=0,
        formal_models_replaced=False,short_training_started=False,
        primary_remaining_material_discrepancies=sum(r['discrepancy_not_explained_by_this_future_fault_kernel'] for r in rows),
        max_total_variance_law_error=law_error,max_world_oracle_quadratic_identity_error=quad_error,
        normalized_residual_lifetime_draws=dict(n=len(kernel_draws),mean=float(np.mean(kernel_draws)),std=float(np.std(kernel_draws))),
        scope='partial future-fault kernel; existing repairs,future arrivals,and other latent factors fixed; remaining discrepancy is not established learnable error',
        plan_sha256=c.sha(c.STAGE/'plan.json'))
    c.atomic(c.STAGE/'summary.json',summary)
    focus=[r for r in rows if (r['seed'],r['case_index']) in ((410,5),(411,2))]
    lines=['# 条件基线未来故障与预测偏差拆分 v47','',
        '**完成6个冻结根、48个未来故障世界及'+str(total)+'条续跑；主模型和辅助头均0更新。**','',
        '只重采样当前健康机器的未来故障残余时间，采用本地原生指数分布；当前维修、过去事件、工件流保持原样。所有任务/机器/条件AGV状态、候选、critic值与选机概率在48个世界间逐位不变，6条原RNG后缀重放一致。','',
        '| 根状态 | 原预测 | 原固定世界均值 | 新故障世界平均 | world-cluster SE | 近似同时95%区间 | 仍有>=0.1差距且预测在区间外 |',
        '|---|---:|---:|---:|---:|---|---|']
    for r in rows:lines.append(f"| {r['seed']}/case{r['case_index']} | {r['primary_prediction']:.4f} | {r['old_fixed_world_mean']:.4f} | {r['fault_kernel_ordinary_mean']:.4f} | {r['world_cluster_SE']:.4f} | [{r['approx_Bonferroni6_95_interval'][0]:.4f}, {r['approx_Bonferroni6_95_interval'][1]:.4f}] | {r['discrepancy_not_explained_by_this_future_fault_kernel']} |")
    lines+=['','世界平均是每世界4条策略流、8个独立故障世界的均值，SE包含世界差异及有限策略MC噪声。主比较6根采用近似t(df7)+Bonferroni；8世界下重尾可能使区间覆盖不准，不能当严格证明。','',
        '## 原重点状态的差距拆分','',
        '| 根状态 | 原预测−原世界 | 原预测−故障平均 | 故障平均−原世界 | 估计世界特定最优偏移方差 |','|---|---:|---:|---:|---:|']
    for r in focus:
        p=next(x for x in r['learners'] if x['arm']=='full_replay' and x['family']=='per_source')
        lines.append(f"| {r['seed']}/case{r['case_index']} | {p['old_world_prediction_gap']:.4f} | {p['prediction_minus_kernel_mean']:.4f} | {p['kernel_mean_minus_old_world']:.4f} | {r['latent_world_optimal_offset_variance_estimate']:.5g} |")
    lines+=['','三个差值满足精确加法关系；不能把其平方随意当作互斥的原因比例。世界特定最优偏移的方差扣除了每世界4策略流的均值MC方差，未截断估计也保留；小样本下此估计仍可能不稳定。','',
        '## 方差与oracle范围','',
        '同时核对总梯度方差=世界内方差均值+世界均值梯度之间的方差，以及世界特定最优标量偏移的二次式。未来故障可能产生共同回报偏移，它在动作采样梯度中仍产生噪声；不能仅把“世界均值梯度的方差”当作全部故障噪声。',
        '所有已锁定v46辅助头均只读评估；没有用本轮世界结果拟合、校准或挑选新头。共同oracle及每世界oracle只用于诊断，后者需要隐藏未来世界信息，不能部署。4/4世界和2/2策略流的交叉评估及全部6个头/根结果已落盘。','',
        '## 下一步与限制','',
        '本轮只能判断哪些差距未被这部分未来故障随机性解释，不能宣布剩余差距一定可由现有池化输入学得。当前维修、未来新工件流和其他隐变量仍固定，公开状态与池化输入也可能不是完整Markov状态。',
        '若原预测仍明显偏离故障平均，应继续核对输入覆盖与校准，并进一步分离保留的隐变量；若差距主要来自世界差异，应先扩大独立扰动评估，再决定学习改动。当前不启动任何训练，不添加未来日历输入，不提供新的TTC或Lei优劣结论。','',
        f'方差恒等式最大相对误差：{law_error:.3g}；oracle二次式误差：{quad_error:.3g}。完整结果：{c.STAGE}']
    text='\n'.join(lines)+'\n';c.REPORT.write_text(text,encoding='utf8');(c.STAGE/'research/findings.md').write_text(text,encoding='utf8')
    (c.STAGE/'research/research-state.yaml').write_text('phase: verified_complete\nPPO_training_started: false\nauxiliary_training_started: false\n',encoding='utf8')
    with (c.STAGE/'research/research-log.md').open('a',encoding='utf8') as f:f.write('\nAll48 worlds and fixed4 policies/actions complete; all observable invariance,original bridges,common-world events and variance identities passed. No training.\n')
    c.verify()
    files={str(p.relative_to(c.STAGE)):c.sha(p) for p in c.STAGE.rglob('*') if p.is_file() and '.git' not in p.parts and p.name not in ('queue.json','result_manifest.json') and not p.name.endswith(('.out','.err','.tmp')) and 'progress' not in p.parts}
    c.atomic(c.STAGE/'result_manifest.json',dict(files=files,report_sha256=c.sha(c.REPORT)))
    subprocess.run(['git','-C',str(c.STAGE),'add','summary.json','preflight_gate.json','result_manifest.json','research'],check=True)
    subprocess.run(['git','-C',str(c.STAGE),'-c','user.name=Codex','-c','user.email=codex@local','commit','-qm','research(results): conditional future fault worlds and residual discrepancies'],check=True)
    print(c.previous.prior.json.dumps(dict(focus=focus,remaining=summary['primary_remaining_material_discrepancies'],total=total),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
