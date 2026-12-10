"""Independent receipt, aggregation and physical-prefix checks for v52."""
import collections
import gzip
import json
import statistics as st
import machine_tie_rule_ablation_v52 as c

def trace(r):
    path=c.trace_path(r);assert c.sha(path)==r['trace_sha256']
    with gzip.open(path,'rt',encoding='utf8') as f:return json.load(f)

def prefix(a,b,shared_z):
    for j,(x,y) in enumerate(zip(a,b)):
        assert all(x[k]==y[k] for k in ['role','clock','input_sha256','value']),('physical prefix',j,x['role'])
        if x['role']=='machine':
            for k in ['state','critic_state','features','mask','mu','mean_choice','mean_top']:assert x[k]==y[k],(j,k)
            if shared_z:assert x['z']==y['z']
        else:assert x['raw']==y['raw']
        if x['index']!=y['index']:
            assert x['role']=='machine' and x['mean_top'][x['index']] and x['mean_top'][y['index']] and sum(x['mean_top'])>1
            return dict(complete_actions_equal=False,position=j,mean_top_size=sum(x['mean_top']),new_adjustment=x['features'][x['index']][3],reference_adjustment=y['features'][y['index']][3])
    assert len(a)==len(b)
    return dict(complete_actions_equal=True,position=None)

def main():
    plan=c.verify(True)
    c.pool([(['audit','--seed',str(s)],f'audit_main_{s}',c.STAGE/'audits'/f'main_{s}.json') for s in c.SEEDS], 'independent_rule_and_prefix_review')
    new=[c.read(p) for p in (c.STAGE/'results').glob('*/seed_*/c*_i*_r*.json')];assert len(new)==630
    cached=c.cache_rows();rr=cached+new;assert len(rr)==1350
    look={(r['arm'],r['seed'],r['case_index'],r['instance'],r['rep']):r for r in rr};assert len(look)==1350
    arms=['mean','inside','full',*c.ARMS,'native'];det={'mean','native','adjust_top'}
    keys=[(s,ci,i) for s in c.SEEDS for ci in range(6) for i in c.INSTANCES]
    expected={(a,s,ci,i,r) for a in arms for s,ci,i in keys for r in ([0] if a in det else [1,2,3])};assert set(look)==expected
    attempts=reg_records=0
    for seed in c.SEEDS:
        for arm in [*c.ARMS,'mean','inside']:
            folder=c.dest(arm,seed);aa=[json.loads(x) for x in (folder/'attempts.jsonl').read_text('utf8').splitlines() if x.strip()]
            expected_count=1 if arm in ['mean','inside'] else (30 if arm=='adjust_top' else 90)
            assert len(aa)==expected_count and len({(x['case_index'],x['instance'],x['rep']) for x in aa})==expected_count;attempts+=len(aa)
            if arm in ['mean','inside']:
                reg=c.read(folder/'regression.json');assert reg['status']=='passed';r=reg['row'];ref=plan['regressions'][f'{arm}/{seed}'];old=c.read(ref['path'])
                assert r['ttc']==old['ttc'] and r['reward']==old['reward'] and r['workload_fingerprint']==old['workload_fingerprint']
                with gzip.open(c.prior.STAGE/old['trace'],'rt',encoding='utf8') as f:oldtrace=json.load(f)
                assert trace(r)==oldtrace;reg_records+=len(oldtrace)
    assert attempts==636
    for r in new:assert r['done'] and r['model_state_unchanged'] and r['global_rng_restored'] and abs(r['ttc']-r['independent_ttc'])<1e-7
    for ci in range(6):
        fingerprints=[]
        for i in c.INSTANCES:
            fp={r['workload_fingerprint'] for r in rr if r['case_index']==ci and r['instance']==i};assert len(fp)==1;fingerprints+=list(fp)
        assert len(set(fingerprints))==5
    def value(a,k,stream=None):
        s,ci,i=k;reps=[0] if a in det else ([stream] if stream is not None else [1,2,3])
        return st.mean(look[(a,s,ci,i,r)]['ttc'] for r in reps)
    def avg(a,kk=keys,stream=None):return st.mean(value(a,k,stream) for k in kk)
    summary=c.read(c.STAGE/'summary.json')
    for a,m in summary['means'].items():assert abs(avg(a)-m)<1e-8
    for a in c.ARMS:
        comp=summary['comparisons'][a];pct=(avg(a)/avg('mean')-1)*100;ipct=(avg(a)/avg('inside')-1)*100
        assert abs(comp['change_vs_mean_pct']-pct)<1e-10 and abs(comp['change_vs_inside_pct']-ipct)<1e-10
        ps=[(avg(a,[k for k in keys if k[0]==s])/avg('mean',[k for k in keys if k[0]==s])-1)*100 for s in c.SEEDS]
        pi=[(avg(a,[k for k in keys if k[0]==s])/avg('inside',[k for k in keys if k[0]==s])-1)*100 for s in c.SEEDS]
        pw=[(avg(a,[k for k in keys if k[2]==i])/avg('mean',[k for k in keys if k[2]==i])-1)*100 for i in c.INSTANCES]
        streams=[] if a in det else [(avg(a,stream=r)/avg('mean')-1)*100 for r in [1,2,3]]
        for x,y in zip(comp['per_seed'],ps):assert abs(x['change_vs_mean_pct']-y)<1e-10
        for x,y in zip(comp['per_seed'],pi):assert abs(x['change_vs_inside_pct']-y)<1e-10
        for x,y in zip(comp['per_world'],pw):assert abs(x['change_vs_mean_pct']-y)<1e-10
        for x,y in zip(comp['streams'],streams):assert abs(x['change_vs_mean_pct']-y)<1e-10
        gate=dict(improves3pct=pct<=-3,two_sources_improve=sum(x<0 for x in ps)>=2,worst_source_le2pct=max(ps)<=2,
            four_of_five_worlds_improve=sum(x<0 for x in pw)>=4,worst_world_le2pct=max(pw)<=2)
        if streams:gate['all_streams_improve']=all(x<0 for x in streams)
        ni=dict(overall_le1pct=ipct<=1,worst_source_le2pct=max(pi)<=2)
        assert comp['gate']==gate and comp['passes_mean_gate']==all(gate.values())
        assert comp['inside_engineering_reference']==ni and comp['passes_inside_reference']==all(ni.values())
        assert comp['wins_vs_mean']==sum(value(a,k)<value('mean',k) for k in keys)
        assert comp['wins_vs_inside']==sum(value(a,k)<value('inside',k) for k in keys)
    prefixes=[]
    for s,ci,i in keys:
        mean=trace(look[('mean',s,ci,i,0)]);inside={r:trace(look[('inside',s,ci,i,r)]) for r in [1,2,3]}
        for arm in c.ARMS:
            for rep in ([0] if arm=='adjust_top' else [1,2,3]):
                current=trace(look[(arm,s,ci,i,rep)])
                for reference,other in [('mean',mean),('inside',inside[1 if arm=='adjust_top' else rep])]:
                    result=prefix(current,other,reference=='inside' and arm!='adjust_top')
                    prefixes.append(dict(arm=arm,seed=s,case_index=ci,instance=i,stream=rep,reference=reference,**result))
    assert len(prefixes)==1260;c.atomic(c.STAGE/'prefix_checks.json',dict(status='passed',pairs=prefixes))
    for p,h in summary['raw_result_hashes'].items():assert c.sha(c.STAGE/p)==h,p
    audits=[c.read(c.STAGE/'audits'/f'main_{s}.json') for s in c.SEEDS]
    assert sum(x['schedules'] for x in audits)==630 and sum(x['source_actor_state_checks'] for x in audits)==1890
    counts={arm:{k:sum(x['arm_counts'][arm][k] for x in audits) for k in ['machine_calls','changes_vs_current_mean']} for arm in c.ARMS}
    result=dict(status='verified_complete',physical_schedule_attempts=636,new_policy_schedules=630,cached_schedules_hash_verified=720,exact_regressions=6,
        exact_regression_trace_records=reg_records,machine_decoder_records_recomputed=sum(x['machine_decoder_records_recomputed'] for x in audits),
        source_actor_state_checks=1890,shared_prefix_pairs=1260,identical_physical_prefix_pairs=sum(x['complete_actions_equal'] for x in prefixes),arm_action_counts=counts,
        all_engineering_gates_recomputed=True,independent_new_instance_validation=False,new_training_episodes=0,optimizer_steps=0,formal_models_replaced=False,
        summary_sha256=c.sha(c.STAGE/'summary.json'),source_sha256=c.sha(__file__))
    c.atomic(c.STAGE/'independent_review.json',result)
    appendix=f'''\n## 独立审计收据\n\n全部636次新尝试完整，包括630条新策略排程和6条精确回归；未补实例或替换流。原回归的{reg_records}条完整记录精确重现。全部720条缓存结果及轨迹hash核对一致，只作原冻结参考。\n\n三个隔离来源进程逐项重算新策略全部{result['machine_decoder_records_recomputed']}条机器记录的z、原mean最高分集合、原mean/零中心提案解码、CDF均匀选择或调整项优先、实际权重与执行索引。另核对1890个源actor状态（每排程首/中/末），这不是把每个机器状态都重新送入actor。没有新Lei模拟，也未声称本轮重算全部Lei动作。动作计数为`{counts}`，属于各臂自己的轨迹，不能当成同状态TTC贡献拆分。\n\n1260组共享前缀通过；其中完整执行相同{result['identical_physical_prefix_pairs']}组，其余首次执行分歧均为同一原mean最高分并列集合内改选，未推翻严格主评分排序。全部完工/独立TTC、跨来源/工况/臂的物理输入、全状态签名、RNG恢复和工程门槛复算一致。确认的是审计程序与收据一致，不代表每个工程门槛都通过；实际通过/失败见上表与summary。\n'''
    with c.REPORT.open('a',encoding='utf8') as f:f.write(appendix)
    (c.STAGE/'final_report.md').write_bytes(c.REPORT.read_bytes());(c.STAGE/'research/findings.md').write_bytes(c.REPORT.read_bytes())
    (c.STAGE/'research/research-state.yaml').write_text('phase: verified_complete\nnew_training_episodes: 0\nphysical_schedules: 636\nindependent_new_instance_validation: false\n',encoding='utf8')
    with (c.STAGE/'research/research-log.md').open('a',encoding='utf8') as f:f.write('\nCompleted all636 new inferences,all720 cached hashes,three frozen rule controls and isolated decoder/source/prefix audits. Kept all outcomes;no retuning.\n')
    c.atomic(c.STAGE/'queue.json',dict(status='verified_complete',report=str(c.REPORT)))
    c.verify(True)
    manifest={str(p.relative_to(c.STAGE)).replace('\\','/'):c.sha(p) for p in sorted(c.STAGE.rglob('*')) if p.is_file() and '.git' not in p.relative_to(c.STAGE).parts and p.name not in ['manifest.json','completion_review.json']}
    c.atomic(c.STAGE/'manifest.json',dict(files=manifest,report_sha256=c.sha(c.REPORT)))
    c.atomic(c.STAGE/'completion_review.json',dict(status='verified_complete',physical_schedules=636,new_policy_schedules=630,cached_schedules=720,
        new_training_episodes=0,optimizer_steps=0,formal_models_replaced=False,independent_new_instance_validation=False,plan_sha256=c.sha(c.STAGE/'plan.json'),
        manifest_sha256=c.sha(c.STAGE/'manifest.json'),report_sha256=c.sha(c.REPORT),independent_review_sha256=c.sha(c.STAGE/'independent_review.json')))
    c.archive('research(results): independently audited three tie-rule controls')
    print(result,flush=True)

if __name__=='__main__':main()
