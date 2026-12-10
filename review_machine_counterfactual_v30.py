"""Read-only independent arithmetic/trace review and decoded exploration audit."""
from pathlib import Path
import argparse
import json
import math
import pickle
import statistics as st

import machine_counterfactual_v30 as exp


def independent_review():
    p=exp.verify();locked=exp.read(exp.STAGE/'snapshot_lock.json');result=exp.read(exp.STAGE/'results.json')
    pairs=[];originals=0;files=0;anchors=set();checks=[]
    for spec in locked['records']:
        assert exp.sha(spec['anchor_path'])==spec['anchor_sha256']
        snap=spec['snapshot'];assert exp.sha(snap['path'])==snap['sha256']
        a=exp.read(spec['anchor_path']);anchors.add(spec['anchor_path']);idx=snap['decision_index']
        dest=exp.STAGE/'branches'/f'seed_{spec["seed"]}'/f'case_{spec["case_index"]}_instance_{spec["instance_seed"]}_state_{spec["snapshot_index"]}'
        rows=[exp.read(dest/f'machine_{mid}.json') for mid in spec['machine_ids']];base=rows[0];files+=len(rows)
        assert base['actions']==a['actions'][idx:] and base['rewards']==a['rewards'][idx:]
        assert base['machine_values']==a['machine_values'][idx:]
        assert base['outcome']['ttc']==a['outcome']['ttc'] and base['outcome']['full_reward']==a['full_reward']
        assert base['outcome']['completion_times']==a['outcome']['completion_times']
        assert base['outcome']['fault_events']==a['outcome']['fault_events']
        assert base['original_suffix_exact'];originals+=1
        changes=[]
        for r in rows:
            assert r['snapshot_sha256']==snap['sha256'] and r['plan_sha256']==exp.sha(exp.STAGE/'plan.json')
            assert r['actions'][0]['job_id']==snap['current_task']['job_id']
            assert r['actions'][0]['op_idx']==snap['current_task']['op_idx']
            assert r['actions'][0]['agv_id']==snap['current_task']['agv_id']
            assert r['actions'][0]['machine_id']==r['machine_id']
            oo=r['outcome'];assert oo['done'] and math.isfinite(oo['ttc'])
            expected=sum(a['rewards'][:idx]+r['rewards']);assert expected==oo['full_reward']
            assert abs(oo['full_reward']-(a['initial_ewt']-oo['ttc']-oo['idle_penalty']))<1e-4
            discounted=sum(.99**i*v for i,v in enumerate(r['rewards']))
            assert discounted==oo['suffix_discounted_return']
            advantage=0.
            for i in reversed(range(len(r['rewards']))):
                nv=r['machine_values'][i+1] if i+1<len(r['machine_values']) else 0.
                advantage=r['rewards'][i]+.99*nv-r['machine_values'][i]+.99*.95*advantage
            assert abs(advantage-oo['suffix_machine_gae'])<1e-7
            horizon=min(a['outcome']['makespan'],oo['makespan'])
            assert [e for e in a['outcome']['fault_events'] if e[2]<=horizon]==[e for e in oo['fault_events'] if e[2]<=horizon]
            if not r['original_choice']:
                bb=base['outcome']
                d=dict(ttc_delta=oo['ttc']-bb['ttc'],ttc_change_pct=(oo['ttc']/bb['ttc']-1)*100,
                       full_reward_delta=oo['full_reward']-bb['full_reward'],discounted_return_delta=oo['suffix_discounted_return']-bb['suffix_discounted_return'])
                changes.append(d);pairs.append(d)
        checks.append(dict(seed=spec['seed'],any_improvement=any(d['ttc_delta']< -1e-7 for d in changes),
            material_improvement=any(d['ttc_change_pct']<=-1. for d in changes),
            joint_improvement=any(d['ttc_delta']< -1e-7 and d['full_reward_delta']>1e-7 for d in changes),
            reward_disagreement=any(d['ttc_delta']< -1e-7 and d['full_reward_delta']< -1e-7 for d in changes),
            discounted_disagreement=any(d['ttc_delta']< -1e-7 and d['discounted_return_delta']< -1e-7 for d in changes)))
    assert len(anchors)==36 and originals==72 and files==locked['continuations']
    for key in ('any_improvement','material_improvement','joint_improvement','reward_disagreement','discounted_disagreement'):
        assert sum(r[key] for r in checks)==result['summary'][key],key
    for seed in exp.SEEDS:
        for key in ('any_improvement','material_improvement','joint_improvement','reward_disagreement','discounted_disagreement'):
            assert sum(r[key] for r in checks if r['seed']==seed)==result['per_seed'][str(seed)][key]
    technical=exp.read(exp.STAGE/'preflight/seed_90/results.json')['continuations']
    output=dict(status='passed',anchors=36,original_suffix_gates=originals,continuations=files,alternative_pairs=len(pairs),
        extra_technical_preflight_continuations=technical,total_physical_continuations=files+technical,
        full_action_reward_completion_traces_independently_compared=True,reward_and_discount_and_GAE_recomputed=True,
        fault_events_within_common_horizon_equal=True,all_snapshot_source_and_model_hashes_verified=True,
        summary=result['summary'],new_training_episodes=0,optimizer_steps=0,
        review_script_sha256=exp.sha(__file__),plan_sha256=exp.sha(exp.STAGE/'plan.json'))
    exp.write(exp.STAGE/'independent_review_20261117.json',output)
    print(json.dumps(output,ensure_ascii=False,indent=2),flush=True)


def exploration():
    """No simulation or optimization; assess sigma1 decoding at saved states."""
    exp.verify();assert exp.read(exp.STAGE/'independent_review_20261117.json')['status']=='passed'
    locked=exp.read(exp.STAGE/'snapshot_lock.json');out=[];samples=8192
    for seed in exp.SEEDS:
        w,agents=exp.context(seed);tm,torch,np,sa=w.tm,w.torch,w.np,w.sa
        sig=w.initial_signatures(agents);normal=sa.state_norm_state_dict()
        for spec in [r for r in locked['records'] if r['seed']==seed]:
            assert exp.sha(spec['snapshot']['path'])==spec['snapshot']['sha256']
            s=pickle.loads(Path(spec['snapshot']['path']).read_bytes());env=s['env'];env.cfg=w.config
            w.configure('breakdown',exp.read(exp.STAGE/'plan.json')['cases'][spec['case_index']])
            task=env.task_pool[s['original_action'][0]]
            mids,features=tm.machine_candidate_features(env,task)
            np.testing.assert_array_equal(features,np.asarray(s['machine_features']))
            a=agents['machine'];f,m=a._feats_tensor(features,s['machine_mask'])
            state=torch.as_tensor(s['machine_state'],dtype=torch.float32)[None]
            generator=torch.Generator().manual_seed(30000000+seed*1000+spec['case_index']*10+spec['instance_seed']-83000+spec['snapshot_index']*100)
            before=exp.global_rng(w)
            with torch.no_grad():
                mean,std=a.actor(state);np.testing.assert_array_equal(mean[0].numpy(),np.asarray(s['machine_mean'],dtype=np.float32))
                choice=int(tm.select_candidate_indices('machine',mean,f,m,a.logit_scale))
                assert mids[choice]==s['original_action'][1]
                raw=mean+std*torch.randn(samples,3,generator=generator)
                ids=tm.select_candidate_indices('machine',raw,f.expand(samples,-1,-1),m.expand(samples,-1),a.logit_scale)
                counts=torch.bincount(ids,minlength=len(mids)).tolist()
            exp.assert_equal(before,exp.global_rng(w))
            pairrows=[r for r in exp.read(exp.STAGE/'results.json')['alternative_pairs'] if
                (r['seed'],r['case_index'],r['instance_seed'],r['snapshot_index'])==
                (seed,spec['case_index'],spec['instance_seed'],spec['snapshot_index'])]
            probs={str(mid):counts[i]/samples for i,mid in enumerate(mids)}
            better=[r for r in pairrows if r['ttc_delta']< -1e-7 and r['full_reward_delta']>1e-7]
            row=dict(seed=seed,case_index=spec['case_index'],instance_seed=spec['instance_seed'],snapshot_index=spec['snapshot_index'],
                candidates=list(mids),mask=s['machine_mask'],original_machine=s['original_action'][1],samples=samples,
                decoded_probabilities=probs,empirical_mass_on_evaluated_joint_better_machines=sum(probs[str(r['machine_id'])] for r in better),
                joint_better_machines=[r['machine_id'] for r in better],all_pairs=pairrows)
            out.append(row)
        assert sig==w.initial_signatures(agents)
        from main_followup_common_v15 import norm_equal
        norm_equal(normal,sa.state_norm_state_dict(),np)
    relevant=[r for r in out if r['joint_better_machines']]
    summary=dict(states=len(out),states_with_joint_better_evaluated_machines=len(relevant),
        joint_better_mass_below_1pct=sum(r['empirical_mass_on_evaluated_joint_better_machines']<.01 for r in relevant),
        joint_better_mass_below_5pct=sum(r['empirical_mass_on_evaluated_joint_better_machines']<.05 for r in relevant),
        mean_joint_better_mass=st.mean(r['empirical_mass_on_evaluated_joint_better_machines'] for r in relevant) if relevant else None,
        TTC_improving_pairs=sum(r['ttc_delta']< -1e-7 for r in exp.read(exp.STAGE/'results.json')['alternative_pairs']),
        TTC_improving_but_GAE_lower_pairs=sum(r['ttc_delta']< -1e-7 and r['gae_delta']< -1e-7 for r in exp.read(exp.STAGE/'results.json')['alternative_pairs']))
    result=dict(status='complete',summary=summary,rows=out,new_rollouts=0,training_episodes=0,optimizer_steps=0,
        script_sha256=exp.sha(__file__),snapshot_lock_sha256=exp.sha(exp.STAGE/'snapshot_lock.json'),
        limitations='8192 independent Gaussian weight samples per frozen deterministic validation state; not historical training visitation or evidence of unreachability when zero samples')
    exp.write(exp.STAGE/'exploration_audit.json',result)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['review','exploration']);a=p.parse_args()
    independent_review() if a.mode=='review' else exploration()
