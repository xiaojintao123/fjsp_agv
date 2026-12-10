"""Independent raw frequency, TTC and physical-prefix audit."""
import collections
import gzip
import json
import statistics as st
import machine_frequency_matching_v53 as c
from review_machine_tie_rule_ablation_v52 import prefix

def trace(row):
    path=c.trace_path(row);assert c.sha(path)==row['trace_sha256']
    with gzip.open(path,'rt',encoding='utf8') as f:return json.load(f)
def count(records):
    machines=[x for x in records if x['role']=='machine'];geometry=collections.defaultdict(lambda:dict(eligible=0,changes=0))
    cc=dict(machine_calls=len(machines),eligible=0,changes=0)
    for x in machines:
        if sum(x['mean_top'])<2:assert x['index']==x['mean_choice'];continue
        changed=int(x['index']!=x['mean_choice']);cc['eligible']+=1;cc['changes']+=changed
        key='/'.join(map(str,[sum(a>0 for a in x['mask']),sum(a!=0 for a in x['mask']),sum(x['mean_top'])]))
        geometry[key]['eligible']+=1;geometry[key]['changes']+=changed
    return cc,dict(geometry)
def add(target,values):
    for k,v in values.items():target[k]=target.get(k,0)+v

def main():
    plan=c.verify(True)
    c.pool([(['audit','--seed',str(s)],f'audit_main_{s}',c.STAGE/'audits'/f'main_{s}.json') for s in c.SEEDS], 'independent_frequency_and_prefix_review')
    new=[c.read(p) for p in (c.STAGE/'results').glob('*/seed_*/c*_i*_r*.json')];assert len(new)==540
    rr=c.cache_rows()+new;assert len(rr)==1890
    look={(r['arm'],r['seed'],r['case_index'],r['instance'],r['rep']):r for r in rr};assert len(look)==1890
    keys=[(s,ci,i) for s in c.SEEDS for ci in range(6) for i in c.INSTANCES]
    arms=['mean','inside','rate_global','rate_case','zero_inside','uniform_top','adjust_top','full','native'];det={'mean','native','adjust_top'}
    expected={(a,s,ci,i,r) for a in arms for s,ci,i in keys for r in ([0] if a in det else [1,2,3])};assert set(look)==expected
    attempts=regression_records=0
    for seed in c.SEEDS:
        for arm in [*c.ARMS,'mean','inside']:
            folder=c.dest(arm,seed);attempt=[json.loads(x) for x in (folder/'attempts.jsonl').read_text('utf8').splitlines() if x.strip()]
            number=90 if arm in c.ARMS else 1
            assert len(attempt)==number and len({(x['case_index'],x['instance'],x['rep']) for x in attempt})==number;attempts+=len(attempt)
            if arm in ['mean','inside']:
                reg=c.read(folder/'regression.json');assert reg['status']=='passed';row=reg['row'];ref=plan['regressions'][f'{arm}/{seed}'];old=c.read(ref['path'])
                assert row['ttc']==old['ttc'] and row['reward']==old['reward'] and row['workload_fingerprint']==old['workload_fingerprint']
                with gzip.open(c.prior.prior.STAGE/old['trace'],'rt',encoding='utf8') as f:oldtrace=json.load(f)
                assert trace(row)==oldtrace;regression_records+=len(oldtrace)
    assert attempts==546
    for row in new:assert row['done'] and row['model_state_unchanged'] and row['global_rng_restored'] and abs(row['ttc']-row['independent_ttc'])<1e-7
    for ci in range(6):
        fingerprints=[]
        for i in c.INSTANCES:
            group={r['workload_fingerprint'] for r in rr if r['case_index']==ci and r['instance']==i};assert len(group)==1;fingerprints+=list(group)
        assert len(set(fingerprints))==5
    calibration=c.read(c.STAGE/'calibration.json');ref_counts=collections.defaultdict(dict);ref_geometry=collections.defaultdict(dict)
    calibrated_schedules={(x['seed'],x['case_index'],x['instance'],x['stream']):x for x in calibration['per_schedule']};assert len(calibrated_schedules)==270
    new_counts={a:collections.defaultdict(dict) for a in c.ARMS};new_geometry={a:collections.defaultdict(dict) for a in c.ARMS};prefixes=[]
    for seed,ci,i in keys:
        mean=trace(look[('mean',seed,ci,i,0)]);inside={rep:trace(look[('inside',seed,ci,i,rep)]) for rep in [1,2,3]}
        group=f'{seed}/{ci}'
        for rep,records in inside.items():
            cc,geo=count(records);add(ref_counts[group],cc)
            assert all(cc[k]==calibrated_schedules[(seed,ci,i,rep)][k] for k in cc)
            for suffix,x in geo.items():add(ref_geometry[f'{group}/{suffix}'],x)
        for arm in c.ARMS:
            for rep in [1,2,3]:
                row=look[(arm,seed,ci,i,rep)];records=trace(row);cc,geo=count(records)
                assert row['frequency_counts']==cc and row['frequency_geometry']==geo
                add(new_counts[arm][group],cc)
                for suffix,x in geo.items():add(new_geometry[arm][f'{group}/{suffix}'],x)
                for reference,other in [('mean',mean),('inside',inside[rep])]:
                    result=prefix(records,other,reference=='inside')
                    prefixes.append(dict(arm=arm,seed=seed,case_index=ci,instance=i,stream=rep,reference=reference,**result))
    assert len(prefixes)==1080
    for group,values in ref_counts.items():
        old=calibration['source_case_counts'][group]
        assert all(values[k]==old[k] for k in values) and old['rate']==values['changes']/values['eligible']
    assert set(ref_counts)==set(calibration['source_case_counts']) and set(ref_geometry)==set(calibration['geometry_counts'])
    for group,values in ref_geometry.items():assert all(values[k]==calibration['geometry_counts'][group][k] for k in values)
    total={f:sum(x[f] for x in ref_counts.values()) for f in ['machine_calls','eligible','changes']}
    assert total=={k:calibration['global_counts'][k] for k in total} and calibration['global_counts']['rate']==total['changes']/total['eligible']
    for seed in c.SEEDS:
        source_total={f:sum(x[f] for k,x in ref_counts.items() if k.startswith(f'{seed}/')) for f in ['machine_calls','eligible','changes']}
        source_calibration=calibration['source_counts'][str(seed)]
        assert all(source_total[k]==source_calibration[k] for k in source_total)
        assert source_calibration['rate']==source_total['changes']/source_total['eligible']
    for item in calibration['source_rows']:
        assert c.sha(item['path'])==item['sha256'] and c.sha(item['trace'])==item['trace_sha256']
    summary=c.read(c.STAGE/'summary.json');independent_frequency={}
    for arm in c.ARMS:
        detail=summary['frequency'][arm];groups={}
        for key,cc in new_counts[arm].items():
            seed,ci=map(int,key.split('/'));p=c.probability(calibration,arm,seed,ci);actual=cc['changes']/cc['eligible'];ref=ref_counts[key]['changes']/ref_counts[key]['eligible']
            groups[key]=dict(**cc,assigned=p,actual=actual,reference=ref,assignment_error=100*(actual-p),reference_error=100*(actual-ref))
            record=detail['per_source_case'][key]
            assert record['eligible']==cc['eligible'] and record['changes']==cc['changes']
            assert record['actual_rate']==actual and record['assigned_rate']==p and record['reference_rate']==ref
            assert record['assignment_error_pp']==groups[key]['assignment_error'] and record['reference_error_pp']==groups[key]['reference_error']
        def grouped(values,ref):
            n=sum(x['eligible'] for x in values);changes=sum(x['changes'] for x in values);target=sum(x['eligible']*x['assigned'] for x in values)/n
            return dict(eligible=n,changes=changes,actual=changes/n,assigned=target,assignment_error=100*(changes/n-target),reference_error=100*(changes/n-ref))
        sources={str(seed):grouped([x for k,x in groups.items() if k.startswith(f'{seed}/')],calibration['source_counts'][str(seed)]['rate']) for seed in c.SEEDS}
        allgroups=grouped(list(groups.values()),calibration['global_counts']['rate'])
        for key,expected_values in [('overall',allgroups)]:
            assert abs(detail[key]['actual_rate']-expected_values['actual'])<1e-14
            assert abs(detail[key]['assignment_error_pp']-expected_values['assignment_error'])<1e-12
            assert abs(detail[key]['reference_error_pp']-expected_values['reference_error'])<1e-12
        for seed,values in sources.items():
            record=detail['per_source'][seed]
            assert record['actual_rate']==values['actual'] and abs(record['assignment_error_pp']-values['assignment_error'])<1e-12 and record['reference_error_pp']==values['reference_error']
        gates=dict(overall_assignment_le1pp=abs(allgroups['assignment_error'])<=1,source_assignment_le2pp=max(abs(x['assignment_error']) for x in sources.values())<=2,
            source_case_assignment_le3pp=max(abs(x['assignment_error']) for x in groups.values())<=3,overall_reference_le1pp=abs(allgroups['reference_error'])<=1)
        if arm=='rate_case':gates.update(source_reference_le2pp=max(abs(x['reference_error']) for x in sources.values())<=2,source_case_reference_le3pp=max(abs(x['reference_error']) for x in groups.values())<=3)
        assert gates==detail['gates'] and detail['passes']==all(gates.values())
        reported={x['key']:x for x in detail['geometry']};assert set(reported)==set(new_geometry[arm])
        for key,values in new_geometry[arm].items():assert all(values[k]==reported[key][k] for k in values)
        independent_frequency[arm]=dict(passes=all(gates.values()),gates=gates,overall=allgroups)
    def value(arm,key,stream=None):
        seed,ci,i=key;reps=[0] if arm in det else ([stream] if stream is not None else [1,2,3])
        return st.mean(look[(arm,seed,ci,i,r)]['ttc'] for r in reps)
    def avg(arm,kk=keys,stream=None):return st.mean(value(arm,k,stream) for k in kk)
    for arm,reported in summary['means'].items():assert abs(avg(arm)-reported)<1e-8
    for arm in c.ARMS:
        record=summary['comparisons'][arm];pct=100*(avg(arm)/avg('mean')-1);ipct=100*(avg(arm)/avg('inside')-1)
        assert abs(pct-record['change_vs_mean_pct'])<1e-10 and abs(ipct-record['change_vs_inside_pct'])<1e-10
        source_mean=[100*(avg(arm,[k for k in keys if k[0]==s])/avg('mean',[k for k in keys if k[0]==s])-1) for s in c.SEEDS]
        source_inside=[100*(avg(arm,[k for k in keys if k[0]==s])/avg('inside',[k for k in keys if k[0]==s])-1) for s in c.SEEDS]
        worlds=[100*(avg(arm,[k for k in keys if k[2]==i])/avg('mean',[k for k in keys if k[2]==i])-1) for i in c.INSTANCES]
        streams=[100*(avg(arm,stream=r)/avg('mean')-1) for r in [1,2,3]]
        for x,y,z in zip(record['per_seed'],source_mean,source_inside):assert abs(x['change_vs_mean_pct']-y)<1e-10 and abs(x['change_vs_inside_pct']-z)<1e-10
        for x,y in zip(record['per_world'],worlds):assert abs(x['change_vs_mean_pct']-y)<1e-10
        for x,y in zip(record['streams'],streams):assert abs(x['change_vs_mean_pct']-y)<1e-10
        gate=dict(improves3pct=pct<=-3,two_sources_improve=sum(x<0 for x in source_mean)>=2,worst_source_le2pct=max(source_mean)<=2,four_of_five_worlds_improve=sum(x<0 for x in worlds)>=4,
            worst_world_le2pct=max(worlds)<=2,all_streams_improve=all(x<0 for x in streams))
        ni=dict(overall_le1pct=ipct<=1,worst_source_le2pct=max(source_inside)<=2)
        assert gate==record['mean_gate'] and record['passes_mean_gate']==all(gate.values())
        assert ni==record['inside_engineering_reference'] and record['passes_inside_reference']==all(ni.values())
        assert record['frequency_quality_passes']==independent_frequency[arm]['passes']
        assert record['fixed_frequency_sufficient_on_exposed_cases']==(independent_frequency[arm]['passes'] and all(ni.values()))
        assert record['wins_vs_mean']==sum(value(arm,k)<value('mean',k) for k in keys) and record['wins_vs_inside']==sum(value(arm,k)<value('inside',k) for k in keys)
    for path,digest in summary['raw_result_hashes'].items():assert c.sha(c.STAGE/path)==digest
    c.atomic(c.STAGE/'prefix_checks.json',dict(status='passed',pairs=prefixes))
    audits=[c.read(c.STAGE/'audits'/f'main_{s}.json') for s in c.SEEDS]
    assert sum(x['schedules'] for x in audits)==540 and sum(x['source_actor_state_checks'] for x in audits)==1620
    result=dict(status='verified_complete',physical_schedule_attempts=546,new_policy_schedules=540,cached_schedules_hash_verified=1350,exact_regressions=6,exact_regression_trace_records=regression_records,
        machine_decoder_records_recomputed=sum(x['machine_decoder_records_recomputed'] for x in audits),source_actor_state_checks=1620,shared_prefix_pairs=1080,
        identical_physical_pairs=sum(x['complete_actions_equal'] for x in prefixes),reference_calibration_recounted=True,frequency=independent_frequency,
        all_frequency_and_TTC_gates_recomputed=True,new_training_episodes=0,optimizer_steps=0,formal_models_replaced=False,independent_new_instance_validation=False,
        summary_sha256=c.sha(c.STAGE/'summary.json'),source_sha256=c.sha(__file__))
    c.atomic(c.STAGE/'independent_review.json',result)
    with c.REPORT.open('a',encoding='utf8') as f:f.write(f'''\n## 独立审计收据\n\n全部546次新尝试完整，包括540条控制和6条精确回归；原回归{regression_records}条记录精确重现。1350条缓存与轨迹hash一致，未作为新增推理计数。原inside270条轨迹重新逐项计数，360893次机器调用、90010次可并列、12925次改选与冻结校准相同，18组及54个几何分层均精确一致。\n\n三个隔离来源进程逐项重算新控制全部{result['machine_decoder_records_recomputed']}条机器记录的z、原mean/T、rho/u/v、实际二级选机与原mu权重；源actor另抽样核对1620个状态（每排程首中末），没有把全量解码核对写成全量actor重算。1080组共享前缀通过，完整执行相同{result['identical_physical_pairs']}组，其余首次分歧均在相同原最高分并列集合内。\n\n原始轨迹重聚合校准/新频率及几何计数、分配目标/参考频率误差、所有质量和TTC门槛、物理完工与独立TTC、原输入指纹、模型全状态签名、全局RNG恢复、来源/结果hash均复核一致。审计通过表示这些证据一致，不代表全部质量或TTC门槛通过；各项结果见前文和summary。0新训练、0优化器步、0正式模型替换。\n''')
    (c.STAGE/'final_report.md').write_bytes(c.REPORT.read_bytes());(c.STAGE/'research/findings.md').write_bytes(c.REPORT.read_bytes())
    (c.STAGE/'research/research-state.yaml').write_text('phase: verified_complete\nnew_training_episodes: 0\nphysical_schedules: 546\nindependent_new_instance_validation: false\n',encoding='utf8')
    with (c.STAGE/'research/research-log.md').open('a',encoding='utf8') as f:f.write('\nCompleted all546 new inferences,1350 cached hashes,raw calibration/frequency recounts and separate frequency/TTC gates. No new-data recalibration or retuning.\n')
    c.atomic(c.STAGE/'queue.json',dict(status='verified_complete',report=str(c.REPORT)));c.verify(True)
    manifest={str(p.relative_to(c.STAGE)).replace('\\','/'):c.sha(p) for p in sorted(c.STAGE.rglob('*')) if p.is_file() and '.git' not in p.relative_to(c.STAGE).parts and p.name not in ['manifest.json','completion_review.json']}
    c.atomic(c.STAGE/'manifest.json',dict(files=manifest,report_sha256=c.sha(c.REPORT)))
    c.atomic(c.STAGE/'completion_review.json',dict(status='verified_complete',physical_schedules=546,new_policy_schedules=540,cached_schedules=1350,new_training_episodes=0,optimizer_steps=0,
        formal_models_replaced=False,independent_new_instance_validation=False,plan_sha256=c.sha(c.STAGE/'plan.json'),calibration_sha256=c.sha(c.STAGE/'calibration.json'),
        manifest_sha256=c.sha(c.STAGE/'manifest.json'),report_sha256=c.sha(c.REPORT),independent_review_sha256=c.sha(c.STAGE/'independent_review.json')))
    c.archive('research(results): independently audited frozen frequency controls')
    print(result,flush=True)
if __name__=='__main__':main()
