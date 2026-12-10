"""Summarize all registered v39 traces without selecting a favorable subset."""
import json
import math
import pickle
import statistics as st
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import machine_sequence_v39 as c


def mean(values):
    values=list(values)
    return st.mean(values) if values else None


def fraction(rows,predicate):
    return sum(predicate(r) for r in rows)/len(rows) if rows else None


def probe_summary(rows):
    records=[d['machine'] for row in rows for d in row['trace']['decisions'] if 'machine' in d and d['machine']['feasible']>1]
    changed=[m for m in records if m['full_choice']!=m['shadow_choices']['original_original_RMS']]
    result=dict(nonforced=len(records),
        full_disagrees_original_rate=fraction(records,lambda m:m['full_choice']!=m['shadow_choices']['original_original_RMS']),
        rule_disagrees_original_rate=fraction(records,lambda m:m['rule_choice']!=m['shadow_choices']['original_original_RMS']),
        residual_changes_rule_rate=fraction(records,lambda m:m['full_choice']!=m['rule_choice']),
        residual_toward_original_rate=fraction(records,lambda m:m['rule_choice']!=m['shadow_choices']['original_original_RMS'] and m['full_choice']==m['shadow_choices']['original_original_RMS']),
        residual_away_original_rate=fraction(records,lambda m:m['rule_choice']==m['shadow_choices']['original_original_RMS'] and m['full_choice']!=m['shadow_choices']['original_original_RMS']),
        attention_RMS_swap_changes_choice_rate=fraction(records,lambda m:m['full_choice']!=m['shadow_choices']['attention_original_RMS']),
        original_RMS_swap_changes_choice_rate=fraction(records,lambda m:m['shadow_choices']['original_attention_RMS']!=m['shadow_choices']['original_original_RMS']),
        RMS_same_attention_disagreement_rate=fraction(records,lambda m:m['full_choice']!=m['shadow_choices']['original_attention_RMS']),
        residual_span_exceeds_prior_rate=fraction(records,lambda m:m['residual_span']>m['prior_span']),
        mean_prior_span=mean(m['prior_span'] for m in records),mean_residual_span=mean(m['residual_span'] for m in records),
        mean_candidate_rule_L1_direction=[mean(m['rule_weights'][i]/max(sum(abs(w) for w in m['rule_weights']),1e-12) for m in records) for i in range(3)],
        mean_original_rule_L1_direction=[mean(m['reference_weights']['original_original_RMS'][i]/max(sum(abs(w) for w in m['reference_weights']['original_original_RMS']),1e-12) for m in records) for i in range(3)],
        candidate_negative_weight_rate=[fraction(records,lambda m:m['rule_weights'][i]<0) for i in range(3)],
        changed_comparisons=len(changed),
        changed_original_minus_full_features=[mean(m['features'][m['shadow_choices']['original_original_RMS']][i]-m['features'][m['full_choice']][i] for m in changed) for i in range(4)],
        changed_original_minus_full_queue_length=mean(m['input_queue_lengths'][m['shadow_choices']['original_original_RMS']]-m['input_queue_lengths'][m['full_choice']] for m in changed),
        changed_original_minus_full_running_remaining=mean(m['current_remaining_processing'][m['shadow_choices']['original_original_RMS']]-m['current_remaining_processing'][m['full_choice']] for m in changed),
        full_best_SCTM_rate=fraction(records,lambda m:m['features'][m['full_choice']][2]>=max(f[2] for f,v in zip(m['features'],m['mask']) if v>0)-1e-7),
        original_best_SCTM_rate=fraction(records,lambda m:m['features'][m['shadow_choices']['original_original_RMS']][2]>=max(f[2] for f,v in zip(m['features'],m['mask']) if v>0)-1e-7))
    strata=Counter(f'{m["feasible"]}/{m["normalization_candidates"]}' for m in records)
    result['stratum_counts']=dict(strata)
    result['by_stratum']={}
    for key,n in strata.items():
        rr=[m for m in records if f'{m["feasible"]}/{m["normalization_candidates"]}'==key]
        result['by_stratum'][key]=dict(count=n,full_disagrees_original_rate=fraction(rr,lambda m:m['full_choice']!=m['shadow_choices']['original_original_RMS']),
            residual_changes_rule_rate=fraction(rr,lambda m:m['full_choice']!=m['rule_choice']),
            original_best_SCTM_rate=fraction(rr,lambda m:m['features'][m['shadow_choices']['original_original_RMS']][2]>=max(f[2] for f,v in zip(m['features'],m['mask']) if v>0)-1e-7))
    return result


def assignments(row):
    result=defaultdict(list)
    for d in row['trace']['decisions']:
        a=d['action'];result[(a['job_id'],a['op_idx'],a['task_type'])].append(a)
    return result


def assignment_comparison(base,alt):
    a,b=assignments(base),assignments(alt);shared=sorted(set(a)&set(b))
    machine_keys=[k for k in shared if k[-1]=='to_machine']
    def rank(row):
        seq=[];seen=set()
        for d in row['trace']['decisions']:
            a=d['action'];key=(a['job_id'],a['op_idx'],a['task_type'])
            if key in shared_set and key not in seen:seq.append(key);seen.add(key)
        return {k:i for i,k in enumerate(seq)}
    shared_set=set(shared);ra,rb=rank(base),rank(alt);n=len(shared)
    rho=1-6*sum((ra[k]-rb[k])**2 for k in shared)/(n*(n*n-1)) if n>1 else None
    return dict(shared_operations=n,shared_machine_operations=len(machine_keys),
        first_machine_assignment_changed=sum(a[k][0]['machine_id']!=b[k][0]['machine_id'] for k in machine_keys),
        first_AGV_assignment_changed=sum(a[k][0]['agv_id']!=b[k][0]['agv_id'] for k in shared),
        first_assignment_mean_time_delta=mean(b[k][0]['time']-a[k][0]['time'] for k in shared),
        first_assignment_order_spearman=rho,
        repeated_assignments_base=sum(len(v)-1 for v in a.values()),repeated_assignments_alt=sum(len(v)-1 for v in b.values()),
        only_base_keys=len(set(a)-set(b)),only_alt_keys=len(set(b)-set(a)))


def pair(spec,base,alt):
    bt,at=base['trace'],alt['trace']
    phase={k:at['phase_tardiness'].get(k,0.)-bt['phase_tardiness'].get(k,0.) for k in c.PHASES}
    delta=alt['outcome']['ttc']-base['outcome']['ttc']
    assert abs(sum(phase.values())-delta)<1e-5
    bj={j['job_id']:j for j in bt['jobs']};aj={j['job_id']:j for j in at['jobs']}
    assert bj.keys()==aj.keys()
    jobs=[]
    for jid,b in bj.items():
        a=aj[jid]
        assert (a['due_date'],a['weight'],a['initial_ttc_prefix'])==(b['due_date'],b['weight'],b['initial_ttc_prefix'])
        pd={k:a['phase_tardiness'].get(k,0.)-b['phase_tardiness'].get(k,0.) for k in c.PHASES}
        d=a['ttc']-b['ttc'];assert abs(sum(pd.values())-d)<1e-6
        jobs.append(dict(job_id=jid,due_date=a['due_date'],weight=a['weight'],baseline_TTC=b['ttc'],alternative_TTC=a['ttc'],TTC_delta=d,
            completion_delta=a['completion_time']-b['completion_time'],phase_delta=pd))
    assert abs(sum(j['TTC_delta'] for j in jobs)-delta)<1e-6
    acts_b=[d['action'] for d in bt['decisions']];acts_a=[d['action'] for d in at['decisions']]
    divergent=next((i for i,(b,a) in enumerate(zip(acts_b,acts_a)) if b!=a),None)
    first=dict(index=divergent,baseline=acts_b[divergent],alternative=acts_a[divergent]) if divergent is not None else None
    for row in (base,alt):
        records=[d['machine'] for d in row['trace']['decisions'] if 'machine' in d and d['machine']['feasible']>1]
        actual=sum(m['selected_index']!=m['full_choice'] for m in records)
        assert actual==row['overrides']['changed_machine_decisions']
        if row['horizon']=='remaining':assert len(records)==row['overrides']['used_nonforced_machine_decisions']
    # Exploratory offline work accounting; both branches have the same initial prefix.
    env=pickle.loads(Path(spec['snapshot']['path']).read_bytes())['env']
    initial_jobs={j.job_id:j for j in list(env.jobs)+list(env.future_jobs)}
    running_prefix={}
    for machine in env.machines:
        if machine.current_job is None:continue
        job=machine.current_job;op=job.operations[job.current_op_idx]
        duration=op['processing_times'][machine.machine_id]
        running_prefix[job.job_id]=duration-(machine.busy_until-env.current_time)
    successful={};wasted={}
    for key,row in (('base',base),('alt',alt)):
        last={(d['action']['job_id'],d['action']['op_idx']):d['action']['machine_id']
              for d in row['trace']['decisions'] if d['action']['machine_id'] is not None}
        successful[key]={}
        for jid,job in initial_jobs.items():
            durations=[]
            for index in range(job.current_op_idx,len(job.operations)):
                op=job.operations[index];mid=last.get((jid,index),op['machine_id'])
                assert mid is not None,(jid,index)
                durations.append(op['processing_times'][mid])
            successful[key][jid]=sum(durations)
        physical={j['job_id']:j['phase_time'].get('processing',0.) for j in row['trace']['jobs']}
        assert abs(sum(physical.values())-row['trace']['machine_time'].get('busy',0.))<1e-6
        wasted[key]={jid:physical[jid]-successful[key][jid]+running_prefix.get(jid,0.) for jid in physical}
        assert min(wasted[key].values())>-1e-6
    for job in jobs:
        jid=job['job_id'];job['successful_processing_delta']=successful['alt'][jid]-successful['base'][jid]
        job['repeated_processing_delta']=wasted['alt'][jid]-wasted['base'][jid]
    work=dict(baseline_successful_remaining_processing=sum(successful['base'].values()),
        alternative_successful_remaining_processing=sum(successful['alt'].values()),
        successful_processing_delta=sum(successful['alt'].values())-sum(successful['base'].values()),
        baseline_repeated_processing=sum(wasted['base'].values()),alternative_repeated_processing=sum(wasted['alt'].values()),
        repeated_processing_delta=sum(wasted['alt'].values())-sum(wasted['base'].values()),exploratory=True)
    assert abs(work['successful_processing_delta']+work['repeated_processing_delta']-(at['machine_time'].get('busy',0.)-bt['machine_time'].get('busy',0.)))<1e-6
    anchor=c.read(spec['anchor_path'])
    return dict(source=spec['source'],case_index=spec['case_index'],instance=spec['instance'],stratum=spec['snapshot']['stratum'],
        baseline_TTC=base['outcome']['ttc'],alternative_TTC=alt['outcome']['ttc'],TTC_delta=delta,
        TTC_change_pct=100*delta/base['outcome']['ttc'],reward_delta=alt['outcome']['full_reward']-base['outcome']['full_reward'],
        idle_penalty_delta=alt['outcome']['idle_penalty']-base['outcome']['idle_penalty'],
        phase_TTC_delta=phase,machine_time_delta={k:at['machine_time'].get(k,0.)-bt['machine_time'].get(k,0.) for k in set(at['machine_time'])|set(bt['machine_time'])},
        agv_time_delta={k:at['agv_time'].get(k,0.)-bt['agv_time'].get(k,0.) for k in set(at['agv_time'])|set(bt['agv_time'])},
        initial_time=bt['initial_time'],initial_decision=base['initial_decision_index'],baseline_total_decisions=len(anchor['actions']),
        baseline_suffix_decisions=len(acts_b),baseline_suffix_decision_fraction=len(acts_b)/len(anchor['actions']),
        used_nonforced=alt['overrides']['used_nonforced_machine_decisions'],changed_machines=alt['overrides']['changed_machine_decisions'],
        baseline_nonforced=sum('machine' in d and d['machine']['feasible']>1 for d in bt['decisions']),
        first_divergence=first,assignments=assignment_comparison(base,alt),
        jobs_TTC_improved=sum(j['TTC_delta']<-1e-7 for j in jobs),jobs_TTC_worsened=sum(j['TTC_delta']>1e-7 for j in jobs),
        newly_tardy_jobs=sum(j['baseline_TTC']==0 and j['alternative_TTC']>1e-7 for j in jobs),
        no_longer_tardy_jobs=sum(j['alternative_TTC']==0 and j['baseline_TTC']>1e-7 for j in jobs),
        processing_work=work,jobs=jobs)


def aggregate(rows):
    return dict(anchors=len(rows),baseline_mean_TTC=mean(r['baseline_TTC'] for r in rows),alternative_mean_TTC=mean(r['alternative_TTC'] for r in rows),
        ratio_of_mean_TTC_change_pct=100*(mean(r['alternative_TTC'] for r in rows)/mean(r['baseline_TTC'] for r in rows)-1),
        mean_paired_TTC_change_pct=mean(r['TTC_change_pct'] for r in rows),TTC_wins=sum(r['TTC_delta']<-1e-7 for r in rows),
        joint_wins=sum(r['TTC_delta']<-1e-7 and r['reward_delta']>1e-7 for r in rows),mean_reward_delta=mean(r['reward_delta'] for r in rows),
        mean_used_nonforced=mean(r['used_nonforced'] for r in rows),mean_changed_machines=mean(r['changed_machines'] for r in rows),
        changed_fraction=sum(r['changed_machines'] for r in rows)/sum(r['used_nonforced'] for r in rows),
        mean_baseline_suffix_decision_fraction=mean(r['baseline_suffix_decision_fraction'] for r in rows),
        mean_baseline_nonforced=mean(r['baseline_nonforced'] for r in rows),
        mean_phase_TTC_delta={k:mean(r['phase_TTC_delta'][k] for r in rows) for k in c.PHASES},
        mean_machine_time_delta={k:mean(r['machine_time_delta'].get(k,0.) for r in rows) for k in sorted({k for r in rows for k in r['machine_time_delta']})},
        mean_agv_time_delta={k:mean(r['agv_time_delta'].get(k,0.) for r in rows) for k in sorted({k for r in rows for k in r['agv_time_delta']})},
        assignment_machine_change_rate=sum(r['assignments']['first_machine_assignment_changed'] for r in rows)/sum(r['assignments']['shared_machine_operations'] for r in rows),
        assignment_AGV_change_rate=sum(r['assignments']['first_AGV_assignment_changed'] for r in rows)/sum(r['assignments']['shared_operations'] for r in rows),
        mean_assignment_order_spearman=mean(r['assignments']['first_assignment_order_spearman'] for r in rows),
        jobs_improved=sum(r['jobs_TTC_improved'] for r in rows),jobs_worsened=sum(r['jobs_TTC_worsened'] for r in rows),
        newly_tardy_jobs=sum(r['newly_tardy_jobs'] for r in rows),no_longer_tardy_jobs=sum(r['no_longer_tardy_jobs'] for r in rows),
        exploratory_mean_successful_processing_delta=mean(r['processing_work']['successful_processing_delta'] for r in rows),
        exploratory_mean_repeated_processing_delta=mean(r['processing_work']['repeated_processing_delta'] for r in rows))


def main():
    p=c.verify();assert c.read(c.STAGE/'queue.json')['status'] in ('traces_complete','complete')
    rows=[];pairs=[];manifest={};maxerror=0.
    for spec in p['records']:
        branches={h:c.load_trace(spec,h) for h in c.HORIZONS}
        for h,r in branches.items():
            assert r['all_v38_actions_rewards_values_outcome_exact'] and r['fault_stream_gate']['same_exogenous_events']
            assert r['plan_sha256']==c.sha(c.STAGE/'plan.json')
            assert r['v38_reference_sha256']==c.sha(c.previous.destination(spec)/f'h{h}.json')
            assert r['new_training_episodes']==r['optimizer_steps']==0
            for e in r['trace']['accounting_errors'].values():maxerror=max(maxerror,abs(e));assert abs(e)<1e-5
            rows.append(r)
            for ext in ('json.gz','meta.json'):
                path=c.folder(spec)/f'h{h}.{ext}';manifest[path.relative_to(c.STAGE).as_posix()]=c.sha(path)
        pairs.append(pair(spec,branches['0'],branches['remaining']))
    assert len(rows)==48 and len(pairs)==24
    summary=dict(status='complete',sources=p['sources'],anchors=24,exact_replay_traces=48,
        by_seed={str(seed):aggregate([r for r in pairs if r['source']==seed]) for seed in p['sources']},
        by_seed_instance={f'{seed}/{instance}':aggregate([r for r in pairs if r['source']==seed and r['instance']==instance]) for seed in p['sources'] for instance in (97011,97012)},
        by_seed_case={f'{seed}/{case}':aggregate([r for r in pairs if r['source']==seed and r['case_index']==case]) for seed in p['sources'] for case in range(6)},
        probes={f'{seed}/{h}':probe_summary([r for r in rows if r['source']==seed and r['horizon']==h]) for seed in p['sources'] for h in c.HORIZONS},
        pairs=pairs,new_training_episodes=0,optimizer_steps=0,formal_models_replaced=False,independent_test=False)
    # Full-episode machine-package comparison is an existing exposed reference, not a newly selected evaluation.
    import role_gap_v34 as role
    oldmanifest=c.read(role.STAGE/'result_manifest.json')['files'];existing={}
    for seed in p['sources']:
        values={m:[] for m in (0,2)}
        for spec in [s for s in p['records'] if s['source']==seed]:
            for m in values:
                path=role.resultpath(seed,spec['case_index'],spec['instance'],m)
                assert c.sha(path)==oldmanifest[path.relative_to(role.STAGE).as_posix()]
                values[m].append(c.read(path)['ttc'])
        existing[str(seed)]=dict(original_full_episode_machine_package_TTC_change_pct=100*(st.mean(values[2])/st.mean(values[0])-1),baseline_mean_TTC=st.mean(values[0]))
        assert math.isclose(st.mean(values[0]),summary['by_seed'][str(seed)]['baseline_mean_TTC'],abs_tol=1e-7)
    summary['existing_v34_reference']=existing
    c.atomic(c.STAGE/'summary.json',summary);c.atomic(c.STAGE/'result_manifest.json',dict(files=manifest))
    c.atomic(c.STAGE/'completion_review.json',dict(status='verified_complete',traces=48,paired_anchors=24,
        maximum_accounting_error=maxerror,per_job_TTC_difference_identity=True,phase_difference_sums_to_TTC=True,
        all_v38_actions_rewards_values_outcomes_exact=True,all_shadow_choices_match_actual_intervention=True,
        exploratory_processing_work_identity=True,
        exploratory_processing_work_definition='successful processing durations from final operation machine assignments; actual physical processing minus successful work, with common initial running prefix, is repeated/lost work',
        frozen_source_chain_verified=True,result_manifest_sha256=c.sha(c.STAGE/'result_manifest.json'),
        new_training_episodes=0,optimizer_steps=0,formal_models_replaced=False))
    # Narrative is written after inspecting the complete, immutable numerical summary.
    c.atomic(c.STAGE/'queue.json',dict(status='complete',phase='numerical_analysis_complete',new_training_episodes=0))
    print(json.dumps(dict(status='complete',traces=48,by_seed=summary['by_seed'],existing_v34_reference=existing),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
