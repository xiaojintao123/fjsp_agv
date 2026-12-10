"""Read-only isolated action audit and independent confirmation aggregation."""
import gzip
import json
import statistics as st
import subprocess
import machine_tie_confirmation_v51 as c


def trace(row):
    path=c.STAGE/row['trace'];assert c.sha(path)==row['trace_sha256']
    with gzip.open(path,'rt',encoding='utf8') as f:return json.load(f)


def prefix(a,b,kind):
    common=['role','clock','input_sha256','value']
    machine_common=['state','critic_state','features','mask','mu','mean_choice','mean_top']
    if kind=='inside_full':machine_common+=['z','sampled_choice']
    for j,(x,y) in enumerate(zip(a,b)):
        assert all(x[k]==y[k] for k in common),('shared prefix mismatch',kind,j,x['role'])
        if x['role']=='machine':assert all(x[k]==y[k] for k in machine_common)
        else:assert x['raw']==y['raw']
        if x['index']!=y['index']:
            assert x['role']=='machine';m=x['mean_choice']
            if kind=='inside_mean':
                assert y['index']==m and x['mean_top'][x['index']] and sum(x['mean_top'])>1
                assert x['index']==x['sampled_choice'] and x['accepted']
            else:
                g=x['sampled_choice'];assert not x['mean_top'][g]
                assert x['index']==m and y['index']==g and not x['accepted'] and y['accepted']
            return dict(first_difference_position=j,first_difference_role='machine',complete_actions_equal=False,
                mean_tied_top=sum(x['mean_top'])>1)
    assert len(a)==len(b)
    return dict(first_difference_position=None,first_difference_role=None,complete_actions_equal=True)


def main():
    c.verify();c.prior.verify()
    jobs=[(['audit','--method',m,'--seed',str(s)],f'audit_{m}_{s}',c.STAGE/'audits'/f'{m}_{s}.json') for m in ['main','Lei'] for s in c.SEEDS]
    c.pool(jobs,'independent_source_and_action_review')
    plan=c.read(c.STAGE/'plan.json');summary=c.read(c.STAGE/'summary.json')
    rows=[c.read(p) for p in (c.STAGE/'results').glob('*/*/seed_*/c*_i*_r*.json')]
    assert len(rows)==720
    look={(r['arm'],r['seed'],r['case_index'],r['instance'],r['rep']):r for r in rows};assert len(look)==720
    attempts=regression_records=0
    for method in ['main','Lei']:
        for seed in c.SEEDS:
            for arm in (c.ARMS if method=='main' else ['native']):
                folder=c.dest(method,arm,seed)
                aa=[json.loads(x) for x in (folder/'attempts.jsonl').read_text(encoding='utf8').splitlines() if x.strip()]
                expected=31 if method=='Lei' or arm=='mean' else 91
                assert len(aa)==expected and len({(x['case_index'],x['instance'],x['rep']) for x in aa})==expected;attempts+=len(aa)
                reg=c.read(folder/'regression.json');assert reg['status']=='passed'
                ref=plan['regressions'][f'{method}/{arm}/{seed}'];old=c.read(ref['path']);old=old['row'] if ref['nested'] else old
                assert reg['row']['ttc']==old['ttc'] and reg['row']['reward']==old['reward']
                assert reg['row']['workload_fingerprint']==old['workload_fingerprint']
                with gzip.open(ref['trace'],'rt',encoding='utf8') as f:oldtrace=json.load(f)
                assert trace(reg['row'])==oldtrace;regression_records+=len(oldtrace)
    assert attempts==732
    for r in rows:
        assert r['done'] and r['model_state_unchanged'] and r['global_rng_restored']
        assert abs(r['ttc']-r['independent_ttc'])<1e-7
    keys=[(s,ci,i) for s in c.SEEDS for ci in range(6) for i in c.INSTANCES]
    def avg(arm,kk=keys,stream=None):
        reps=[0] if arm in ['mean','native'] else ([stream] if stream else [1,2,3])
        return st.mean(st.mean(look[(arm,s,ci,i,r)]['ttc'] for r in reps) for s,ci,i in kk)
    for a,val in summary['means'].items():assert abs(avg(a)-val)<1e-8
    for arm in ['inside','full']:
        comp=summary['comparisons'][arm];pct=(avg(arm)/avg('mean')-1)*100
        assert abs(pct-comp['change_vs_mean_pct'])<1e-10
        perseed=[(avg(arm,[k for k in keys if k[0]==s])/avg('mean',[k for k in keys if k[0]==s])-1)*100 for s in c.SEEDS]
        perworld=[(avg(arm,[k for k in keys if k[2]==i])/avg('mean',[k for k in keys if k[2]==i])-1)*100 for i in c.INSTANCES]
        perstream=[(avg(arm,stream=r)/avg('mean')-1)*100 for r in [1,2,3]]
        for s,val in zip(c.SEEDS,perseed):assert abs(next(x['change_vs_mean_pct'] for x in comp['per_seed'] if x['seed']==s)-val)<1e-10
        for i,val in zip(c.INSTANCES,perworld):assert abs(next(x['change_pct'] for x in comp['per_world'] if x['instance']==i)-val)<1e-10
        for r,val in zip([1,2,3],perstream):assert abs(next(x['change_pct'] for x in comp['streams'] if x['stream']==r)-val)<1e-10
        gate=dict(improves3pct=pct<=-3,two_sources_improve=sum(x<0 for x in perseed)>=2,
            worst_source_le2pct=max(perseed)<=2,all_streams_improve=all(x<0 for x in perstream),
            four_of_five_worlds_improve=sum(x<0 for x in perworld)>=4,worst_world_le2pct=max(perworld)<=2)
        assert gate==comp['gate'] and all(gate.values())==comp['passes']
    ni=dict(overall_le1pct=(avg('inside')/avg('full')-1)*100<=1,
        worst_source_le2pct=max((avg('inside',[k for k in keys if k[0]==s])/avg('full',[k for k in keys if k[0]==s])-1)*100 for s in c.SEEDS)<=2)
    assert ni==summary['inside_noninferiority_reference']
    prefixes=[]
    for s,ci,i in keys:
        fp={r['workload_fingerprint'] for r in rows if (r['seed'],r['case_index'],r['instance'])==(s,ci,i)};assert len(fp)==1
        mean=trace(look[('mean',s,ci,i,0)])
        for r in [1,2,3]:
            inside=trace(look[('inside',s,ci,i,r)]);full=trace(look[('full',s,ci,i,r)])
            for kind,other in [('inside_mean',mean),('inside_full',full)]:
                prefixes.append(dict(kind=kind,seed=s,case_index=ci,instance=i,stream=r,**prefix(inside,other,kind)))
    assert len(prefixes)==540
    for p,h in summary['raw_result_hashes'].items():assert c.sha(c.STAGE/p)==h
    c.atomic(c.STAGE/'prefix_checks.json',dict(status='passed',pairs=prefixes))
    audits=[c.read(c.STAGE/'audits'/f'{m}_{s}.json') for m in ['main','Lei'] for s in c.SEEDS]
    assert sum(x['schedules'] for x in audits)==720 and all(x['status']=='passed' for x in audits)
    result=dict(status='verified_complete',physical_schedule_attempts=732,new_instance_schedules=720,regressions=12,
        new_training_episodes=0,optimizer_steps=0,formal_models_replaced=False,independent_new_instance_validation=True,
        action_records_checked=sum(x['action_records'] for x in audits),source_actor_checks=sum(x['source_actor_checks'] for x in audits),
        exact_regression_trace_records=regression_records,shared_prefix_pairs=540,all_confirmation_gates_recomputed=True,
        summary_sha256=c.sha(c.STAGE/'summary.json'),source_sha256=c.sha(__file__))
    c.atomic(c.STAGE/'independent_review.json',result)
    appendix=f'''\n## 独立复核收据\n\n全部732条尝试、720条新实例结果、12条原生/候选回归数量完整，未替换实例、来源或流。12条回归的{regression_records}条原轨迹记录逐项精确重现。各模型/方法在隔离进程核对，独立重放{result['action_records_checked']}条机器记录及每次z，从源checkpoint重算{result['source_actor_checks']}条状态输出；主评分最高集合、提案、门控、实际权重和选机与保存结果一致，Lei原选择保持不变。\n\n540个配对前缀通过：270个inside/mean首个动作分歧为同输入的并列集合内改选；270个inside/full首个分歧为full接受集合外提案而inside拒绝。此前所有角色的输入、执行和critic值一致；未执行的调试权重与mean未使用的噪声不被误当成物理状态分歧。完整记录在prefix_checks.json。\n\n所有物理完工TTC、工作负载指纹、原始结果/源代码/模型hash及总体、来源、实例、动作流门槛和工程非劣参考均重新计算通过。0新增训练、0优化器步、0正式模型替换。\n'''
    with c.REPORT.open('a',encoding='utf8') as f:f.write(appendix)
    (c.STAGE/'final_report.md').write_bytes(c.REPORT.read_bytes())
    (c.STAGE/'research/findings.md').write_bytes(c.REPORT.read_bytes())
    (c.STAGE/'research/research-state.yaml').write_text('phase: verified_complete\nnew_training_episodes: 0\nphysical_schedules: 732\n',encoding='utf8')
    with (c.STAGE/'research/research-log.md').open('a',encoding='utf8') as f:f.write('\nCompleted all732 schedules,untouched five-world holdout,all streams and isolated action/prefix/gate review. No policy or model selection.\n')
    c.atomic(c.STAGE/'queue.json',dict(status='verified_complete',report=str(c.REPORT)))
    c.verify();c.prior.verify()
    manifest={str(p.relative_to(c.STAGE)).replace('\\','/'):c.sha(p) for p in sorted(c.STAGE.rglob('*')) if p.is_file() and '.git' not in p.relative_to(c.STAGE).parts and p.name not in ['manifest.json','completion_review.json']}
    c.atomic(c.STAGE/'manifest.json',dict(files=manifest,report_sha256=c.sha(c.REPORT)))
    c.atomic(c.STAGE/'completion_review.json',dict(status='verified_complete',physical_schedules=732,new_instance_schedules=720,
        new_training_episodes=0,optimizer_steps=0,formal_models_replaced=False,plan_sha256=c.sha(c.STAGE/'plan.json'),
        manifest_sha256=c.sha(c.STAGE/'manifest.json'),report_sha256=c.sha(c.REPORT),independent_review_sha256=c.sha(c.STAGE/'independent_review.json')))
    paths=[str(p.relative_to(c.STAGE)) for p in c.STAGE.rglob('*') if p.is_file() and '.git' not in p.relative_to(c.STAGE).parts and p.suffix in ['.json','.jsonl','.py','.md','.yaml']]
    subprocess.run(['git','-C',str(c.STAGE),'add','--',*paths],check=True)
    subprocess.run(['git','-C',str(c.STAGE),'commit','--quiet','-m','research(results): independently reviewed held-out mean-top sampling confirmation'],check=True)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
