"""Prospective paired-input results and independent numerical checks."""
import collections
import math
import shutil
import subprocess
import numpy as np
import torch
import scale_baseline_v46 as c
import scale_fit_v46 as fitting
import stage_credit_worker_v43 as physical


def ratio(rows,num,den):
    return sum(r[num] for r in rows)/max(sum(r[den] for r in rows),1e-20)


def main():
    plan=c.verify();lock=c.read(c.STAGE/'prediction_lock.json');selections=c.read(c.STAGE/'head_selection_lock.json')
    assert c.sha(c.STAGE/'head_selection_lock.json')==lock['head_selection_sha256']
    assert c.sha(c.STAGE/'predictive_results.json')==lock['predictive_sha256']
    pp=c.read(c.STAGE/'predictive_results.json');native_rows=[];vv=[]
    max_gram_error=0.;max_forward=0.;max_gradient=0.;count=0
    workload=collections.defaultdict(set);unique_test_ids=set();rows_count=0
    for job in plan['jobs']:
        receipt=c.read(c.prior.Path(job['path']).with_suffix('.json'))
        assert c.sha(job['path'])==receipt['data_sha256']
        workload[job['instance_seed']].add(str(receipt['workload_fingerprint']));unique_test_ids.add(job['instance_seed']);rows_count+=receipt['rows']
    assert len(unique_test_ids)==12 and all(len(v)==1 for v in workload.values())
    # Independent fit-data and selection audit, before interpreting outcomes.
    for name,sel in selections.items():
        train=[torch.load(j['path'],map_location='cpu',weights_only=False) for j in sel['training_instances']]
        train_ids={j['instance_seed'] for j in sel['training_instances']};val_ids={j['instance_seed'] for j in sel['validation_instances']}
        assert not train_ids&val_ids and not (train_ids|val_ids)&unique_test_ids
        if sel['family']=='leave_seed_out':assert all(j['seed']!=sel['seed'] for j in sel['training_instances']+sel['validation_instances'])
        x=np.concatenate([g['x'] for g in train]).astype(np.float32);y=np.concatenate([g['y'] for g in train]).astype(np.float32)
        folder=c.STAGE/'heads'/name;curve=c.read(folder/'curve.json')
        assert min(curve,key=lambda r:(r['validation_equal_instance_MSE'],r['epoch']))['epoch']==sel['selected_epoch']
        for epoch in range(0,31,5):
            saved=torch.load(folder/f'epoch_{epoch}.pth',map_location='cpu',weights_only=False);n=saved['norm']
            np.testing.assert_array_equal(n['x_mean'],x.mean(0));np.testing.assert_array_equal(n['x_std'],np.maximum(x.std(0),1e-5))
            assert n['scale_mean64']==float(x[:,-1].astype(float).mean()) and n['scale_std64']==max(float(x[:,-1].astype(float).std()),1e-5)
            assert n['y_mean']==float(y.mean()) and n['y_std']==max(float(y.std()),1e-5)
            if sel['arm']=='full_replay':
                old=torch.load(c.OLD_STAGE/'heads'/f"{sel['family']}_{sel['seed']}"/f'epoch_{epoch}.pth',map_location='cpu',weights_only=False)
                fitting.equal_state(saved['state'],old['state']);assert saved['record']==old['record']
            if sel['arm']=='scale_zero' and sel['family']=='per_source':
                other=torch.load(c.STAGE/'heads'/f"scale_precise_per_source_{sel['seed']}"/f'epoch_{epoch}.pth',map_location='cpu',weights_only=False)
                fitting.equal_state(saved['state'],other['state']);assert saved['record']==other['record']
        for endpoint in ('selected','final'):
            head,saved=fitting.load_head(sel[f'{endpoint}_path']);assert c.sha(sel[f'{endpoint}_path'])==sel[f'{endpoint}_sha256']
            for job in [j for j in plan['jobs'] if j['seed']==sel['seed']]:
                g=torch.load(job['path'],map_location='cpu',weights_only=False);a=g['affine']
                prediction=fitting.predict(head,g['x'],saved['norm'],sel['arm'])*a['popart_scale']
                r=next(r for r in pp if r['arm']==sel['arm'] and r['family']==sel['family'] and r['seed']==sel['seed'] and r['case_index']==job['case_index'] and r['instance_index']==job['index'] and r['endpoint']==endpoint)
                expected=float(np.mean((g['raw_gae']-prediction)**2));assert abs(expected-r['learned_MSE'])<=1e-10*max(1.,expected)
    for seed in c.SEEDS:
        for ci in range(6):
            name=c.prior.key(seed,ci);root=c.STAGE/'roots'/name;dest=c.STAGE/'continuations'/name
            for f,h in lock['roots'][name].items():assert c.sha(root/f)==h
            spec=c.read(root/'descriptor.json');pred=c.read(root/'predictions.json');a=spec['affine']
            assert c.read(dest/'bridge.json')['exact_suffix_RNG_norm']
            data=np.load(root/'scores.npz');pi=data['pi'];scores=data['scores'];gram=scores@scores.T;n2=np.diag(gram);u=pi@scores
            assert np.linalg.norm(u)/max(math.sqrt(float(pi@n2)),1e-20)<1e-5
            raw=[]
            for mid in spec['machine_ids']:
                rr=[]
                for stream in range(8):
                    row=physical.read_compressed(dest/f'm{mid}_r{stream}.json.gz');count+=1
                    assert row['state_sha256']==spec['sha256'] and row['policy_seed']==46000000+seed*100000+ci*1000+stream
                    assert row['plan_sha256']==c.sha(c.STAGE/'plan.json') and row['outcome']['done']
                    assert row['outcome']['ttc']==row['outcome']['independent_ttc'] and row['current_AGV_recomputed_after_machine']
                    physical.physical.fault_gate(c.read(spec['anchor_path']),row)
                    rr.append(row['outcome']['suffix_machine_gae'])
                raw.append(rr)
            z=(np.asarray(raw)-a['mu_raw'])/a['sd_raw'];weighted=pi*z.mean(1);g0=weighted@scores
            v0=float(pi@(n2*(z*z).mean(1))-weighted@gram@weighted)
            aa=float(pi@n2-pi@gram@pi);bb=float((pi*n2)@z.mean(1)-pi@gram@weighted)
            per_stream=np.einsum('k,kp,kr->rp',pi,scores,z)
            correction=float(np.var(per_stream,axis=0,ddof=1).sum()/8)
            native_rows.append(dict(seed=seed,case_index=ci,native_variance=v0,coefficient_a=aa,coefficient_b=bb,MC_bias_correction=correction))
            for arm in c.ARMS:
                for family in c.FAMILIES:
                    for endpoint in ('selected','final'):
                        offset=pred[arm][family][endpoint]['offset'];v=v0+aa*offset*offset-2*bb*offset
                        yz=z-offset;g1=(pi*yz.mean(1))@scores
                        direct=float(np.sum(pi*n2*(yz*yz).mean(1))-g1@g1)
                        error=abs(direct-v)/max(1.,abs(v));assert error<1e-8;max_gram_error=max(max_gram_error,error)
                        denom=max(1.,np.linalg.norm(g0),abs(offset)*math.sqrt(float(pi@n2)))
                        delta=float(np.linalg.norm(g1-g0)/denom);forward=float(np.linalg.norm(g1-g0+offset*u)/denom)
                        assert delta<1e-5 and forward<1e-12;max_gradient=max(max_gradient,delta);max_forward=max(max_forward,forward)
                        vv.append(dict(seed=seed,case_index=ci,arm=arm,family=family,endpoint=endpoint,native_variance=v0,learned_variance=v,
                            ratio=v/max(v0,1e-20),predicted_offset=offset,conditional_mean=float(pi@z.mean(1)),
                            score_optimal_offset=bb/aa,score_rms=math.sqrt(float(pi@n2)),MC_bias_correction=correction))
    assert count==lock['continuation_budget']
    c.atomic(c.STAGE/'root_variance_results.json',vv)
    comparisons=[]
    for arm in c.ARMS:
        for family in c.FAMILIES:
            for endpoint in ('selected','final'):
                p=[r for r in pp if (r['arm'],r['family'],r['endpoint'])==(arm,family,endpoint)]
                v=[r for r in vv if (r['arm'],r['family'],r['endpoint'])==(arm,family,endpoint)]
                pm=float(np.mean([r['ratio'] for r in p]));ps={str(s):float(np.mean([r['ratio'] for r in p if r['seed']==s])) for s in c.SEEDS}
                vm=ratio(v,'learned_variance','native_variance');vs={str(s):ratio([r for r in v if r['seed']==s],'learned_variance','native_variance') for s in c.SEEDS}
                vc={str(i):ratio([r for r in v if r['case_index']==i],'learned_variance','native_variance') for i in range(6)}
                pg=pm<=.9 and sum(x<1 for x in ps.values())>=2 and max(ps.values())<=1.05
                vg=vm<=.8 and sum(x<1 for x in vs.values())>=2 and max(vs.values())<=1.05 and sum(x<1 for x in vc.values())>=4
                rng=np.random.default_rng(460046);boot=[]
                for _ in range(2000):
                    cases=rng.integers(0,6,size=6);sample=[r for i in cases for r in v if r['case_index']==i]
                    boot.append(ratio(sample,'learned_variance','native_variance'))
                comparisons.append(dict(arm=arm,family=family,endpoint=endpoint,MSE_ratio=pm,MSE_seed_ratios=ps,predictive_gate=bool(pg),
                    variance_ratio=vm,variance_seed_ratios=vs,variance_case_ratios=vc,variance_gate=bool(vg),gate_pass=bool(pg and vg),
                    corrected_variance_ratio=sum(r['learned_variance']+r['MC_bias_correction'] for r in v)/sum(r['native_variance']+r['MC_bias_correction'] for r in v),
                    shared_case_bootstrap95=np.quantile(boot,[.025,.975]).tolist()))
    effects=[]
    for num,den in [('scale_precise','full_replay'),('scale_zero','scale_precise')]:
        for family in c.FAMILIES:
            for endpoint in ('selected','final'):
                p=[r for r in pp if (r['arm'],r['family'],r['endpoint'])==(num,family,endpoint)]
                v=[r for r in vv if (r['arm'],r['family'],r['endpoint'])==(num,family,endpoint)]
                qp=[];qv=[]
                for r in p:
                    other=next(x for x in pp if (x['arm'],x['family'],x['endpoint'],x['seed'],x['case_index'],x['instance_index'])==(den,family,endpoint,r['seed'],r['case_index'],r['instance_index']))
                    qp.append(dict(seed=r['seed'],ratio=r['learned_MSE']/max(other['learned_MSE'],1e-20)))
                for r in v:
                    other=next(x for x in vv if (x['arm'],x['family'],x['endpoint'],x['seed'],x['case_index'])==(den,family,endpoint,r['seed'],r['case_index']))
                    qv.append(dict(seed=r['seed'],numerator=r['learned_variance'],denominator=other['learned_variance']))
                pm=float(np.mean([r['ratio'] for r in qp]));ps={str(s):float(np.mean([r['ratio'] for r in qp if r['seed']==s])) for s in c.SEEDS}
                vm=ratio(qv,'numerator','denominator');vs={str(s):ratio([r for r in qv if r['seed']==s],'numerator','denominator') for s in c.SEEDS}
                supported=pm<=.95 and sum(x<1 for x in ps.values())>=2 and max(ps.values())<=1.05 and vm<=.9 and sum(x<1 for x in vs.values())>=2 and max(vs.values())<=1.05
                effects.append(dict(contrast=f'{num}/{den}',family=family,endpoint=endpoint,MSE_ratio=pm,MSE_seed_ratios=ps,
                    variance_ratio=vm,variance_seed_ratios=vs,stable_relative_effect=bool(supported)))
    admission={arm:all(r['gate_pass'] for r in comparisons if r['arm']==arm and r['endpoint']=='selected') for arm in c.ARMS if arm!='full_replay'}
    fitgate=c.read(c.STAGE/'fit_gate.json')
    summary=dict(status='independently_verified_complete',comparisons=comparisons,effects=effects,candidate_admission=admission,
        new_frozen_schedules=36,unique_new_test_instances=12,root_policy_instance_pairs=18,unique_root_instances=6,
        bridge_replays=18,fresh_continuations=count,auxiliary_heads=18,auxiliary_optimizer_steps=fitgate['auxiliary_optimizer_steps'],
        PPO_optimizer_steps=0,formal_models_replaced=False,short_training_started=False,source_dataset_rows=rows_count,
        full_replay_all6_heads_bitwise=True,positive_control_all3_precise_zero_heads_bitwise=True,
        independent_normalizer_selection_prediction_and_Gram_checks=True,max_direct_Gram_relative_error=max_gram_error,
        max_forward_identity_relative_error=max_forward,max_mean_gradient_score_scaled_shift=max_gradient,
        plan_sha256=c.sha(c.STAGE/'plan.json'),scope='auxiliary generalization/score variance only; no TTC improvement or Lei claim')
    c.atomic(c.STAGE/'summary.json',summary)
    lines=['# 辅助基线尺度输入对照 v46','','先完成既有退化状态的偏差分解，再独立比较：原实现、仅最后尺度列统计修正、仅屏蔽该列。调度模型与原优化器保持冻结。','',
        '已完成36次冻结策略排程（12个全新物理实例、六工况各2个、三个源策略共享），18个根状态、18次原RNG精确桥接及'+str(count)+'条新续跑。18个辅助头在新测试采集前完成选模并锁定。','',
        '| 组别 | 头家族 | 口径 | MSE/原生 | 梯度方差/原生 | 预测门槛 | 方差门槛 |','|---|---|---|---:|---:|---|---|']
    for r in comparisons:lines.append(f"| {r['arm']} | {r['family']} | {r['endpoint']} | {r['MSE_ratio']:.4f} | {r['variance_ratio']:.4f} | {r['predictive_gate']} | {r['variance_gate']} |")
    lines+=['','比值小于1更好；原生参考仍为历史冻结优势仿射坐标。selected按原验证集选择，final为第30轮，所有结果保留。','',
        '| 单因素比值 | 家族 | 口径 | MSE比 | 方差比 | 相对改善门槛 |','|---|---|---|---:|---:|---|']
    for r in effects:lines.append(f"| {r['contrast']} | {r['family']} | {r['endpoint']} | {r['MSE_ratio']:.4f} | {r['variance_ratio']:.4f} | {r['stable_relative_effect']} |")
    lines+=['','## 分seed与结论','']
    for r in comparisons:
        if r['endpoint']=='selected':lines.append(r['arm']+' / '+r['family']+'：MSE '+c.prior.json.dumps(r['MSE_seed_ratios'])+'；梯度方差 '+c.prior.json.dumps(r['variance_seed_ratios']))
    lines+=['','候选绝对门槛：'+c.prior.json.dumps(admission)+'。本轮不启动任何PPO短训。','',
        '原实现六个头的全部七个检查点及曲线与v45逐位一致；同策略下尺度是常数，精确统计组和屏蔽组的三个头逐位一致。其余输入坐标、标签尺度、网络、初始化、样本顺序和预算不变。独立复算训练统计、选模、测试预测及直接向量/Gram方差，全部通过。','',
        '## 解释边界','',
        '旧18根状态审计是回顾性线索，未用于本次新测试拟合、标准化或选模。本次只有辅助头学习，没有主模型TTC改善或超过Lei的证据。尺度屏蔽不能自动修复任务/机器策略或联合信用分配。',
        '根方差仅6个新物理实例×三个策略，每动作8条未来策略流且外生故障世界冻结；共享工况bootstrap是有限样本敏感性，不是训练seed总体置信保证。两个验证/测试实例共享故障工况但物理实例独立；测试全部12个实例均参与预测MSE。',
        '全部原始预测、负结果、末轮、seed及工况比值见summary.json、predictive_results.json与root_variance_results.json。任何后续改动须另行登记并用新独立测试，不依据当前排名削弱Lei或追加主模型回合。', '',str(c.STAGE)]
    text='\n'.join(lines)+'\n';c.REPORT.write_text(text,encoding='utf8')
    (c.STAGE/'research/findings.md').write_text(text,encoding='utf8')
    (c.STAGE/'research/research-state.yaml').write_text('phase: independently_verified_complete\nPPO_training_started: false\n',encoding='utf8')
    with (c.STAGE/'research/research-log.md').open('a',encoding='utf8') as f:f.write('\nCompleted all preregistered fits,control checks,new instances,bridges and fixed future streams. All endpoints retained; no PPO starts.\n')
    c.verify()
    files={str(p.relative_to(c.STAGE)):c.sha(p) for p in c.STAGE.rglob('*') if p.is_file() and '.git' not in p.parts and p.name not in ('queue.json','result_manifest.json') and not p.name.endswith(('.out','.err','.tmp')) and 'progress' not in p.parts}
    c.atomic(c.STAGE/'result_manifest.json',dict(files=files,report_sha256=c.sha(c.REPORT)))
    subprocess.run(['git','-C',str(c.STAGE),'add','summary.json','fit_gate.json','head_selection_lock.json','prediction_lock.json','predictive_results.json','root_variance_results.json','result_manifest.json','research'],check=True)
    subprocess.run(['git','-C',str(c.STAGE),'-c','user.name=Codex','-c','user.email=codex@local','commit','-qm','research(results): retain prospective isolated scale comparison'],check=True)
    print(c.prior.json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
