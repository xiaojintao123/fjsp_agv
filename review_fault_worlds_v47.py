"""Independent latent-kernel, observation and primary-mean verification."""
import math
import random
import shutil
import subprocess
from pathlib import Path
import numpy as np
from analyze_precision_v44 import t_quantile
import fault_worlds_v47 as c
import fault_world_worker_v47 as worker

REPORT=c.ROOT.parent/'output/未来故障噪声拆分复核结论-v47-2026-11-21.md'


def main():
    plan=c.verify();summary=c.read(c.STAGE/'summary.json');assert summary['status']=='verified_complete'
    original_manifest=c.read(c.STAGE/'result_manifest.json')
    for p,h in original_manifest['files'].items():assert c.sha(c.STAGE/p)==h,p
    assert c.sha(c.REPORT)==original_manifest['report_sha256']
    checked_worlds=0;maxmean=0.;maxlaw=0.;maxkernel=0.;validated=[]
    for seed in c.SEEDS:
        w,agents,*_=worker.helper.context(seed)
        for spec in [j for j in plan['jobs'] if j['seed']==seed]:
            name=c.key(spec);root=c.STAGE/'roots'/name;d=c.read(root/'descriptor.json')
            old=worker.old.load(spec['path']);w.configure('breakdown',old['case'])
            sig=worker.public_signature(w,agents,old)
            data=np.load(Path(spec['source_root'])/'scores.npz');pi=data['pi'];scores=data['scores'];gram=scores@scores.T
            z=[];leaf=np.zeros((len(pi),8,4))
            for world in d['worlds']:
                wi=world['world'];s=worker.old.load(world['path']);e=s['env'];now=e.current_time
                assert now==old['env'].current_time
                assert e.initial==old['env'].initial
                assert list(e.initial)==list(old['env'].initial)
                assert getattr(e,'_v30_events',[])==getattr(old['env'],'_v30_events',[])
                generator=random.Random(c.world_seed(spec,wi));healthy=[]
                e.cfg=w.config;mtbf=e._mtbf();e.cfg=None
                original_machines={m.machine_id:m for m in old['env'].machines}
                for m in sorted(e.machines,key=lambda m:m.machine_id):
                    m0=original_machines[m.machine_id]
                    assert m.machine_id==m0.machine_id
                    for f in ('broken_until','broken_since','current_repair_time','total_repair_time','busy_until','total_busy_time','n_breakdowns'):
                        assert getattr(m,f)==getattr(m0,f),(name,wi,f)
                    assert [j.job_id for j in m.input_buffer]==[j.job_id for j in m0.input_buffer]
                    assert [j.job_id for j in m.output_buffer]==[j.job_id for j in m0.output_buffer]
                    assert m.queue_operations==m0.queue_operations and m.queue_arrivals==m0.queue_arrivals
                    if not m0.is_broken(now):
                        expected=now+generator.expovariate(1./mtbf)
                        maxkernel=max(maxkernel,abs(m.next_failure_time-expected));assert m.next_failure_time==expected
                        healthy.append(m.machine_id)
                    else:assert m.next_failure_time==m0.next_failure_time
                assert generator.getstate()==e.rng.getstate()
                assert worker.digest(worker.public_signature(w,agents,s))==worker.digest(sig)==d['signature_sha256']
                checked_worlds+=1
                for mi,mid in enumerate(spec['machine_ids']):
                    for ri in range(4):
                        r=worker.old.read_compressed(c.STAGE/'results'/name/f'world_{wi}'/f'm{mid}_r{ri}.json.gz')
                        leaf[mi,wi,ri]=r['outcome']['suffix_machine_gae']
            a=spec['affine'];leaf=(leaf-a['mu_raw'])/a['sd_raw']
            means=(leaf*pi[:,None,None]).sum(0).mean(1);mean=float(means.mean());se=float(means.std(ddof=1)/math.sqrt(8))
            expected=next(r for r in summary['rows'] if r['seed']==seed and r['case_index']==spec['case_index'])
            maxmean=max(maxmean,abs(mean-expected['fault_kernel_ordinary_mean']),abs(se-expected['world_cluster_SE']))
            assert abs(mean-expected['fault_kernel_ordinary_mean'])<1e-12 and abs(se-expected['world_cluster_SE'])<1e-12
            width=t_quantile(1-.05/12,7)*se
            np.testing.assert_allclose([mean-width,mean+width],expected['approx_Bonferroni6_95_interval'],rtol=0,atol=1e-12)
            old_raw=np.array([[worker.old.read_compressed(c.previous.OLD_STAGE/'continuations'/name/f'm{mid}_r{ri}.json.gz')['outcome']['suffix_machine_gae'] for ri in range(8)] for mid in spec['machine_ids']])
            old_z=(old_raw-a['mu_raw'])/a['sd_raw'];old_policy_means=pi@old_z
            old_se=float(old_policy_means.std(ddof=1)/math.sqrt(8))
            difference_se=math.hypot(se,old_se)
            weighted=pi*leaf.reshape(len(pi),-1).mean(1)
            v=float(pi@(np.diag(gram)*(leaf*leaf).reshape(len(pi),-1).mean(1))-weighted@gram@weighted)
            maxlaw=max(maxlaw,abs(v-expected['native_gradient_variance'])/max(1.,abs(v)));assert maxlaw<1e-8
            def gram_variance(y):
                yy=y.reshape(len(pi),-1);ww=pi*yy.mean(1)
                return float(pi@(np.diag(gram)*(yy*yy).mean(1))-ww@gram@ww)
            aa=float(pi@np.diag(gram)-pi@gram@pi)
            coefficient=pi*(np.diag(gram)-gram@pi)/aa
            cw=np.einsum('m,mwr->wr',coefficient,leaf).mean(1)
            np.testing.assert_allclose(cw,expected['score_optimal_world_means'],rtol=1e-10,atol=1e-10)
            oracle_total=gram_variance(leaf-cw[None,:,None])
            oracle_within=float(np.mean([gram_variance(leaf[:,wi,:]-cw[wi]) for wi in range(8)]))
            common_within=float(np.mean([gram_variance(leaf[:,wi,:]-cw.mean()) for wi in range(8)]))
            for actual,reported in [(oracle_total,expected['world_specific_fitted_oracle_variance']),
                (oracle_within,expected['world_specific_oracle_within_variance']),
                (common_within-oracle_within,expected['conditional_within_world_oracle_gain'])]:
                assert abs(actual-reported)<1e-8*max(1.,abs(actual))
            assert abs(common_within-oracle_within-aa*cw.var())<1e-8*max(1.,abs(common_within))
            validated.append(dict(seed=seed,case_index=spec['case_index'],mean=mean,SE=se,interval=[mean-width,mean+width],prediction=expected['primary_prediction'],
                old_world=expected['old_fixed_world_mean'],old_world_policy_MC_SE=old_se,
                mean_change=mean-expected['old_fixed_world_mean'],mean_change_combined_MC_SE=difference_se,
                remaining=expected['discrepancy_not_explained_by_this_future_fault_kernel']))
    probe=c.read(c.STAGE/'repair_observability_probe.json')
    assert probe['probed_roots']==6 and probe['current_repair_clock_not_identified_in_probed_inputs']
    result=dict(status='verified_complete',independently_reconstructed_worlds=checked_worlds,
        native_exponential_timer_draws_exactly_reconstructed=True,post_draw_environment_RNG_matches=True,
        past_events_current_repairs_workloads_and_queues_preserved=True,
        all_current_inputs_recomputed_equal=True,primary_means_SE_intervals_and_Gram_variance_agree=True,
        oracle_total_within_world_accounting_independently_verified=True,
        technical_amendment_sha256=c.sha(c.STAGE/'technical_amendment.json'),
        max_absolute_mean_SE_error=maxmean,max_relative_Gram_error=maxlaw,max_timer_error=maxkernel,
        rows=validated,current_repair_times_hidden_in_all6_probed_inputs=True,
        PPO_optimizer_steps=0,auxiliary_optimizer_steps=0,formal_models_replaced=False,
        next_direction='sample unobserved ongoing repair residuals under their conditional law before interpreting any remaining gap as learnable calibration error',
        scope='future healthy-machine faults resampled; ongoing repair durations still frozen,so not full observation-conditional target',
        review_source_sha256=c.sha(__file__),summary_sha256=c.sha(c.STAGE/'summary.json'))
    c.atomic(c.STAGE/'independent_review.json',result)
    lines=['# 未来故障噪声拆分复核结论 v47','','**512条新续跑、48个未来故障世界与6条原轨迹重放完成；主模型及辅助头均0更新。**','',
        '本轮隔离当前健康机器的未来故障/维修随机性，保留已有维修、当前工件流与状态。48个世界的所有当前输入、候选与概率不变；复核按同一seed逐次重建原生指数抽样及抽样后的RNG状态，全部一致。','',
        '| 根 | 原预测 | 原世界均值 | 重采样世界平均±SE | 近似同时95%区间 | 尚未被本次新故障核解释的差距 |','|---|---:|---:|---:|---|---|']
    for r in validated:lines.append(f"| {r['seed']}/case{r['case_index']} | {r['prediction']:.4f} | {r['old_world']:.4f} | {r['mean']:.4f}±{r['SE']:.4f} | [{r['interval'][0]:.4f}, {r['interval'][1]:.4f}] | {r['remaining']} |")
    lines+=['','区间是8个世界cluster均值的近似t(df7)+六根Bonferroni诊断，有限世界和重尾条件下不是严格覆盖保证。表中False也可能是区间太宽或效应较小，不能解读为故障已经解释了全部差距。方差分解、两方向交叉评估与所有既有头的成绩保留。','',
        '旧世界均值也只由8条策略流估计。新旧均值变化混合了故障世界差异和两端策略MC误差，不能直接解读成因果解释比例。各根旧世界MCSE、均值差和合并SE已保存在independent_review.json。','',
        '## 新确认的观测限制','',
        '另行只读探针显示：六个根中，正在维修机器的剩余维修时间被改变后，全部当前策略输入不变。因此固定实际维修日历的oracle使用了策略看不到的信息。当前512条试验依照已登记方案仍保留这些维修完成时刻，不能把剩余差距全部归于网络拟合能力。',
        '下一步应对这些不可观测的现有维修残余时间做合规的条件重采样并再次验证输入不变，之后再判断可学的校准偏差；当前不修改输入、不引入未来日历、不开始主模型短训。未来工件流和其他隐变量也尚未重采样，仍需限定结论范围。','',
        '## 结果边界','',
        '只覆盖六个旧根、两个物理实例和三套冻结策略，当前不是全部六工况的性能复验。世界平均仍不是完整E[GAE|仅当前输入]真值。本轮没有新的TTC改善或Lei对比结论。',
        '复核确认原模型、已有维修、历史事件、队列、工作量、输入、概率及原生分布参数都按协议保持。所有原始轨迹、负结果与参数哈希保留。','',
        '[完整世界方差分析]('+c.REPORT.as_posix()+')',str(c.STAGE)]
    text='\n'.join(lines)+'\n';REPORT.write_text(text,encoding='utf8');(c.STAGE/'research/completion_review.md').write_text(text,encoding='utf8')
    sub=c.STAGE/'supplementary_source';sub.mkdir(exist_ok=True);shutil.copy2(__file__,sub/Path(__file__).name)
    files={str(p.relative_to(c.STAGE)):c.sha(p) for p in c.STAGE.rglob('*') if p.is_file() and '.git' not in p.parts and p.name not in ('queue.json','completion_manifest.json') and not p.name.endswith(('.out','.err','.tmp')) and 'progress' not in p.parts}
    c.atomic(c.STAGE/'completion_manifest.json',dict(files=files,report_sha256=c.sha(REPORT)))
    subprocess.run(['git','-C',str(c.STAGE),'add','independent_review.json','completion_manifest.json','research/completion_review.md','supplementary_source'],check=True)
    subprocess.run(['git','-C',str(c.STAGE),'-c','user.name=Codex','-c','user.email=codex@local','commit','-qm','research(review): validate conditional timers and ongoing repair observation limit'],check=True)
    print(c.previous.prior.json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
