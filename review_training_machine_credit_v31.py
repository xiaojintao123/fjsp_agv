"""Independently check v31 saved trajectories, pairing and arithmetic."""
import math
import statistics as st

import training_machine_credit_v31 as exp


def run():
    p=exp.verify();locked=exp.read(exp.STAGE/'state_lock.json');result=exp.read(exp.STAGE/'results.json')
    assert exp.read(exp.STAGE/'original_gate.json')['exact_recorded_stochastic_suffixes']==12
    controls=0;branches=0;paired=[];trace_paths=[];all_states=[]
    for spec in locked['states']:
        assert exp.sha(spec['path'])==spec['sha256'] and exp.sha(spec['anchor_path'])==spec['anchor_sha256']
        anchor=exp.read(spec['anchor_path']);state=next(r for r in result['states'] if (r['seed'],r['state_index'])==(spec['seed'],spec['state_index']))
        saved={}
        for mid in spec['machine_ids']:
            saved[mid]=[]
            for rep in range(4):
                path=exp.branch_path(spec,mid,rep);row=exp.read(path);trace_paths.append(path)
                assert row['state_sha256']==spec['sha256'] and row['plan_sha256']==exp.sha(exp.STAGE/'plan.json')
                assert (row['seed'],row['state_index'],row['machine_id'],row['replicate'])==(spec['seed'],spec['state_index'],mid,rep)
                o=row['outcome'];assert o['done'] and math.isfinite(o['ttc'])
                assert len(row['actions'])==len(row['rewards'])==len(row['machine_values'])
                base_action=anchor['actions'][spec['decision_index']]
                first=row['actions'][0]
                for key in ('time','task_index','job_id','op_idx','task_type','agv_id'):assert first[key]==base_action[key]
                assert first['machine_id']==mid
                full_reward=sum(anchor['rewards'][:spec['decision_index']]+row['rewards'])
                assert full_reward==o['full_reward']
                assert sum(.99**i*r for i,r in enumerate(row['rewards']))==o['suffix_discounted_return']
                gae=0.
                for i in reversed(range(len(row['rewards']))):
                    nv=row['machine_values'][i+1] if i+1<len(row['machine_values']) else 0.
                    gae=row['rewards'][i]+.99*nv-row['machine_values'][i]+.99*.95*gae
                assert abs(gae-o['suffix_machine_gae'])<1e-7
                horizon=min(anchor['outcome']['makespan'],o['makespan'])
                assert [e for e in anchor['outcome']['fault_events'] if e[2]<=horizon]==[e for e in o['fault_events'] if e[2]<=horizon]
                if mid==spec['original_machine'] and rep==0:
                    idx=spec['decision_index'];assert row['actions']==anchor['actions'][idx:]
                    assert row['rewards']==anchor['rewards'][idx:] and row['machine_values']==anchor['machine_values'][idx:]
                    for key in ('ttc','makespan','cum_machine_idle','completion_times','fault_events'):
                        assert o[key]==anchor['outcome'][key]
                    assert abs(o['suffix_machine_gae']-state['raw_recorded_GAE'])<1e-7
                    assert row['recorded_stochastic_suffix_and_norm_exact'];controls+=1
                saved[mid].append(row);branches+=1
        comparisons=[]
        for mid in spec['machine_ids'][1:]:
            reference=next(d for d in state['comparisons'] if d['machine_id']==mid)
            base=saved[spec['original_machine']];other=saved[mid]
            dt=[];dr=[];dg=[];dd=[];wins=0
            for rep,(a,b) in enumerate(zip(other,base)):
                horizon=min(a['outcome']['makespan'],b['outcome']['makespan'])
                assert [e for e in a['outcome']['fault_events'] if e[2]<=horizon]==[e for e in b['outcome']['fault_events'] if e[2]<=horizon]
                oa,ob=a['outcome'],b['outcome']
                dt.append(oa['ttc']-ob['ttc']);dr.append(oa['full_reward']-ob['full_reward'])
                dg.append(oa['suffix_machine_gae']-ob['suffix_machine_gae']);dd.append(oa['suffix_discounted_return']-ob['suffix_discounted_return'])
                assert abs(dr[-1]+dt[-1]+oa['idle_penalty']-ob['idle_penalty'])<1e-4
                assert dt[-1]==reference['deltas'][rep]['ttc_delta'] and dr[-1]==reference['deltas'][rep]['reward_delta']
                wins+=int(dt[-1]< -1e-7 and dr[-1]>1e-7)
            bmean=st.mean(r['outcome']['ttc'] for r in base);amean=st.mean(r['outcome']['ttc'] for r in other)
            assert (amean/bmean-1)*100==reference['mean_ttc_change_pct']
            assert st.mean(dr)==reference['mean_reward_delta'] and st.mean(dg)==reference['mean_gae_delta']
            assert st.mean(dd)==reference['mean_discounted_return_delta'] and wins==reference['paired_joint_wins']
            consistent=(amean/bmean<=.99 and st.mean(dr)>0 and wins>=3)
            assert consistent==reference['pilot_consistent_improvement']
            if consistent:paired.append((state,reference))
            comparisons.append(reference)
        all_states.append(state)
    s=result['summary'];assert branches==locked['continuations']==s['unique_continuations'] and controls==12
    assert len({(a['seed'],a['state_index']) for a,b in paired})==s['states_with_pilot_consistent_better_machine']
    assert len(paired)==s['pilot_consistent_better_pairs']
    assert sum(b['probability_before']<.05 for a,b in paired)==s['those_pairs_probability_below_5pct']
    assert sum(b['probability_delta']<0 for a,b in paired)==s['those_pairs_probability_decreased']
    assert sum(a['standardized_recorded_GAE']>0 for a,b in paired)==s['those_pairs_recorded_original_advantage_positive']
    manifest={str(path.relative_to(exp.ROOT)):exp.sha(path) for path in trace_paths}
    output=dict(status='passed',states=12,recorded_stochastic_suffixes_exact=controls,unique_continuations=branches,
        action_task_AGV_pairing_exact=True,all_common_horizon_fault_events_equal=True,
        full_reward_discounted_return_GAE_and_pilot_pattern_recomputed=True,
        all_original_models_and_sources_verified=True,summary=s,trace_manifest=manifest,
        result_sha256=exp.sha(exp.STAGE/'results.json'),script_sha256=exp.sha(__file__),new_training_episodes=0,optimizer_steps=0)
    exp.write(exp.STAGE/'independent_review_20261117.json',output)
    text=exp.REPORT.read_text(encoding='utf8')
    marker='\n## 独立复核\n'
    if marker in text:text=text[:text.index(marker)]
    text+=marker+'\n全部'+str(branches)+'条唯一分支的任务/AGV配对、原后缀、逐步奖励、折扣回报、GAE、共有时段故障事件及筛选描述指标已重新核算，结果一致；全部分支文件哈希保留。原源代码、输入、模型哈希核验通过。\n'
    exp.REPORT.write_text(text,encoding='utf8')
    copy=exp.STAGE/'analysis_source'/__file__.replace('\\','/').split('/')[-1]
    copy.parent.mkdir(exist_ok=True);copy.write_bytes(open(__file__,'rb').read())
    exp.write(exp.STAGE/'completion_audit.json',dict(status='passed',summary=s,report=str(exp.REPORT),report_sha256=exp.sha(exp.REPORT),
        independent_review_sha256=exp.sha(exp.STAGE/'independent_review_20261117.json'),original_models_unchanged=True,
        formal_model_changed=False,new_training_episodes=0,optimizer_steps=0,short_training_started=False))
    print(s,flush=True)


if __name__=='__main__':run()
