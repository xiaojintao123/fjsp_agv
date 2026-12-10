"""Complete-case analysis of the registered actual PPO replay observations."""
import gzip
import json
import math
import shutil
import statistics as st
from collections import defaultdict
import machine_ppo_audit_v40 as c


def independent_math(input_path,post_path):
    import torch
    import numpy as np
    payload=torch.load(input_path,map_location='cpu',weights_only=False)
    after=torch.load(post_path,map_location='cpu',weights_only=False)
    b=payload['buffer'];n=len(b['rewards']);adv=np.zeros(n);returns=np.zeros(n);next_adv=0.;next_return=0.
    for i in range(n-1,-1,-1):
        keep=0. if b['dones'][i] else 1.
        next_value=float(b['values'][i+1]) if i+1<n else 0.
        delta=float(b['rewards'][i])+.99*keep*next_value-float(b['values'][i])
        next_adv=delta+.99*.95*keep*next_adv
        next_return=float(b['rewards'][i])+.99*keep*next_return
        adv[i],returns[i]=next_adv,next_return
    error=float(np.max(np.abs(adv-np.asarray(payload['joint_raw_advantages']['machine']))))
    assert error<1e-7,error
    before=payload['machine']['popart'];batch=len(returns);total=before['count']+batch
    difference=float(returns.mean())-before['mean']
    expected_mean=before['mean']+difference*batch/total
    expected_var=(before['var']*before['count']+float(returns.var())*batch+difference*difference*before['count']*batch/total)/total
    assert math.isclose(expected_mean,after['popart']['mean'],rel_tol=1e-12,abs_tol=1e-8)
    assert math.isclose(expected_var,after['popart']['var'],rel_tol=1e-12,abs_tol=1e-8)
    assert total==after['popart']['count']
    counts=[];active=np.asarray(b['policy_masks'])>0
    for features,mask,index in zip(b['cands'],b['cand_masks'],b['act_idx']):
        mask=np.ones(len(features)) if mask is None else np.asarray(mask)
        assert mask[int(index)]>0
        counts.append(int((mask>0).sum()))
        assert np.array_equal(np.asarray(features)[:,2],np.asarray(features)[:,3])
    counts=np.asarray(counts)
    return dict(raw_GAE_max_error=error,PopArt_stats_match=True,rows=n,active_rows=int(active.sum()),
        forced_active_rows=int((active&(counts==1)).sum()),effective_rows=int((active&(counts>1)).sum()),
        active_chosen_mask_valid=True,MS_feature_matches_SCTM=True)


def merge(groups):
    result={}
    for group in groups:
        for key,value in group.items():
            target=result.setdefault(key,dict(rows=0,sums=defaultdict(float)))
            target['rows']+=value['rows']
            for k,v in value['sums'].items():target['sums'][k]+=v
    for value in result.values():value['means']={k:v/value['rows'] for k,v in value['sums'].items()}
    return result


def summarize(updates):
    steps=[s for u in updates for s in u['steps']]
    minibatch=merge(s['groups'] for s in steps)
    whole=merge(u['whole_update']['groups'] for u in updates)
    energy=minibatch['all_effective']['sums']
    gradient={}
    for name in ('rule','state_query','embed','score'):
        gradient[name]=dict(mean_preclip_gradient=st.mean(s['clip']['group_preclip_gradient_norm'].get(name,0.) for s in steps),
            mean_parameter_step=st.mean(s['group_parameter_step_norm'].get(name,0.) for s in steps))
    return dict(actual_update_cycles=len(updates),copied_machine_actor_steps=len(steps),
        buffer_rows=sum(u['buffer_rows'] for u in updates),
        minibatch_exposures=minibatch,whole_update_records=whole,
        actor_objective_improved_steps=sum(s['objective']['after']>s['objective']['before']+1e-10 for s in steps),
        actor_objective_decreased_steps=sum(s['objective']['after']<s['objective']['before']-1e-10 for s in steps),
        mean_actor_objective_change=st.mean(s['objective']['after']-s['objective']['before'] for s in steps),
        mean_whole_actor_objective_change=st.mean(u['whole_update']['objective']['after']-u['whole_update']['objective']['before'] for u in updates),
        gradient_clipped_steps=sum(s['clip']['preclip_norm']>1. for s in steps),
        mean_preclip_gradient_norm=st.mean(s['clip']['preclip_norm'] for s in steps),parameter_groups=gradient,
        rule_output_radial_energy_share=energy['raw_radial_energy']/energy['raw_delta_energy'] if energy['raw_delta_energy'] else None,
        max_behavior_logp_error=max(u['cached_behavior_logp_max_error'] for u in updates),
        max_reconstructed_actor_loss_error=max(u.get('reconstructed_actual_actor_loss_error',0.) for u in updates),
        joint_raw_advantages={role:dict(mean_correlation=st.mean(u['joint_raw_advantage'][role]['correlation'] for u in updates),
            mean_sign_agreement=st.mean(u['joint_raw_advantage'][role]['sign_agreement'] for u in updates)) for role in ('task','agv')})


def run():
    p=c.verify();assert c.read(c.STAGE/'queue.json')['status'] in ('replay_complete','complete')
    by_seed={};all_updates=[];receipts=[];manifest={};math_checks=[];cases=[]
    for seed in c.SEEDS:
        dest=c.STAGE/'replays'/f'seed_{seed}';receipt=c.read(dest/'result.json');receipts.append(receipt)
        assert receipt['numeric_endpoint_exact'] and receipt['history_updates_validation_exact'] and receipt['update_cycles']==3
        updates=[]
        history={r['episode']:r for r in c.lines(c.source(seed)/'history.jsonl')}
        native_updates={r['episode']:r for r in c.lines(c.source(seed)/'updates.jsonl')}
        for ref in receipt['updates']:
            assert c.sha(ref['path'])==ref['sha256']
            with gzip.open(ref['path'],'rt',encoding='utf8') as f:r=json.load(f)
            assert r['plan_sha256']==c.sha(c.STAGE/'plan.json') and r['actual_standardized_advantage_reconstructed']
            assert r['copied_machine_actor_steps']==len(r['steps'])
            objective_error=abs(-st.mean(step['objective']['before'] for step in r['steps'])-native_updates[r['episode']]['metrics']['machine']['actor_loss'])
            assert objective_error<2e-6,objective_error
            r['reconstructed_actual_actor_loss_error']=objective_error
            cases.append(dict(seed=seed,episode=r['episode'],update=r['update'],problem=history[r['episode']]['problem'],buffer_rows=r['buffer_rows']))
            math_checks.append(dict(seed=seed,update=r['update'],**independent_math(dest/f'update_{r["update"]}_input.pth',dest/f'update_{r["update"]}_post.pth')))
            for step in r['steps']:
                assert step['behavior_logp_error']<2e-6
                for group in step['groups'].values():
                    assert all(math.isfinite(x) for x in group['sums'].values())
            updates.append(r)
        assert sum(len(r['steps']) for r in updates)==receipt['copied_machine_actor_steps']
        by_seed[str(seed)]=summarize(updates);all_updates.extend(updates)
        for file in dest.iterdir():manifest[file.relative_to(c.STAGE).as_posix()]=c.sha(file)
    result=dict(status='complete',historical_training_episodes_replayed=30,old_validation_schedules_replayed=36,actual_update_cycles=9,
        copied_machine_actor_steps=sum(r['copied_machine_actor_steps'] for r in receipts),
        copied_machine_critic_steps=sum(r['copied_machine_critic_steps'] for r in receipts),
        copied_all_actor_steps=sum(r['copied_all_actor_steps'] for r in receipts),copied_all_critic_steps=sum(r['copied_all_critic_steps'] for r in receipts),
        by_seed=by_seed,all=summarize(all_updates),new_training_episodes=0,formal_optimizer_steps=0,
        formal_models_replaced=False,independent_TTC_test=False,independent_math_checks=math_checks,audited_update_cases=cases)
    c.atomic(c.STAGE/'summary.json',result);c.atomic(c.STAGE/'result_manifest.json',dict(files=manifest))
    c.atomic(c.STAGE/'completion_review.json',dict(status='verified_complete',numeric_endpoints_exact=3,
        history_update_validation_exact=True,independent_GAE_standardized_advantage_verified=True,
        reconstructed_actor_objective_matches_native_loss=True,
        copied_optimizer_steps_explicitly_counted=True,source_hashes_unchanged=True,
        new_training_episodes=0,formal_optimizer_steps=0,result_manifest_sha256=c.sha(c.STAGE/'result_manifest.json')))
    c.atomic(c.STAGE/'queue.json',dict(status='complete',phase='numerical_analysis_complete',new_training_episodes=0))
    print(json.dumps(dict(status='complete',copied_machine_actor_steps=result['copied_machine_actor_steps'],
        by_seed={seed:dict(whole=r['whole_update_records']['all_effective']['means'],
            minibatch=r['minibatch_exposures']['all_effective']['means'],
            objective_improved_steps=r['actor_objective_improved_steps'],steps=r['copied_machine_actor_steps'],
            objective_gain=r['mean_actor_objective_change'],whole_objective_gain=r['mean_whole_actor_objective_change'],
            parameter_groups=r['parameter_groups'],joint=r['joint_raw_advantages']) for seed,r in by_seed.items()}),ensure_ascii=False,indent=2))


if __name__=='__main__':run()
