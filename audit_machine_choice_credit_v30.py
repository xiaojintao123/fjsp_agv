"""Read-only actual cached action/mask/advantage/decoded-probability audit.

Uses original v29 input and unchanged control output; no replay optimizer steps.
Counterfactual TTC labels are not transferred to unrelated training states.
"""
import copy
import json
import math
import statistics as st

import machine_counterfactual_v30 as exp


def run():
    import machine_update_trial_v29 as prior
    prior.verify();exp.verify();rows=[]
    for seed in exp.SEEDS:
        w,_=exp.context(seed);tm,torch,np=w.tm,w.torch,w.np
        folder=prior.STAGE/'captures'/f'seed_{seed}'
        receipt=exp.read(folder/'capture.json');ref=receipt['bundles']['control_clip1']
        assert exp.sha(ref['path'])==ref['sha256'] and receipt['original_control_window_numeric_endpoint_exact']
        source=folder/'original_machine_update_input.pth';source_hash=exp.sha(source)
        saved=torch.load(source,map_location='cpu',weights_only=False)
        post=torch.load(ref['path'],map_location='cpu',weights_only=False)['agents']['machine']
        b=saved['buffer'];states=torch.as_tensor(np.asarray(b['states']),dtype=torch.float32)
        pre=tm.PPOAgent(states.shape[1],3,name='machine');after=tm.PPOAgent(states.shape[1],3,name='machine')
        prior.restore(pre,saved['machine']);prior.restore(after,post)
        pre.actor.eval();after.actor.eval()
        signatures=w.initial_signatures({'machine':pre});norm=copy.deepcopy(w.sa.state_norm_state_dict())
        with torch.no_grad():mu,std=pre.actor(states);new_mu,new_std=after.actor(states)
        active=np.asarray(b['policy_masks'])>0
        counts=np.asarray([int((np.asarray(m)>0).sum()) if m is not None else 0 for m in b['cand_masks']])
        assert np.array_equal(active,counts>0)
        eligible=np.flatnonzero(active & (counts>1));forced=int((active & (counts==1)).sum())
        rawadv,_=tm.compute_gae(b['rewards'],b['values'],b['dones'],.99,.95)
        advantage=tm.standardize_advantages(torch.as_tensor(rawadv/after.popart.rms.std,dtype=torch.float32),
                                         torch.as_tensor(active,dtype=torch.float32),active_only=True)
        actions=torch.as_tensor(np.asarray(b['actions']),dtype=torch.float32)
        lp=torch.distributions.Normal(mu,std).log_prob(actions).sum(-1).numpy()
        error=float(np.max(np.abs(lp[active]-np.asarray(b['log_probs'])[active])))
        assert error<2e-5
        samples=[];greedy_matches=0
        indices=[int(eligible[int(i)]) for i in np.linspace(0,len(eligible)-1,min(256,len(eligible)))]
        before_rng=exp.global_rng(w)
        with torch.no_grad():
            for index in indices:
                f,m=pre._feats_tensor(b['cands'][index],b['cand_masks'][index]);actual=int(b['act_idx'][index])
                chosen=int(tm.select_candidate_indices('machine',actions[index:index+1],f,m,pre.logit_scale))
                assert chosen==actual
                old_greedy=int(tm.select_candidate_indices('machine',mu[index:index+1],f,m,pre.logit_scale))
                new_greedy=int(tm.select_candidate_indices('machine',new_mu[index:index+1],f,m,after.logit_scale))
                greedy_matches+=int(actual==old_greedy)
                gen=torch.Generator().manual_seed(31000000+seed*10000+index)
                eps=torch.randn(2048,3,generator=gen);prob=[]
                for mean,scale in ((mu[index],std[index]),(new_mu[index],new_std[index])):
                    ids=tm.select_candidate_indices('machine',mean+scale*eps,f.expand(2048,-1,-1),m.expand(2048,-1),pre.logit_scale)
                    prob.append(float((ids==actual).float().mean()))
                samples.append(dict(index=index,actual_choice=actual,old_greedy=old_greedy,new_greedy=new_greedy,
                    standardized_actual_advantage=float(advantage[index]),old_actual_choice_probability=prob[0],
                    new_actual_choice_probability=prob[1],probability_delta=prob[1]-prob[0]))
        exp.assert_equal(before_rng,exp.global_rng(w));assert signatures==w.initial_signatures({'machine':pre})
        from main_followup_common_v15 import norm_equal
        norm_equal(norm,w.sa.state_norm_state_dict(),np);assert exp.sha(source)==source_hash
        rr=dict(seed=seed,episode=receipt['episode'],buffer_rows=len(states),active_rows=int(active.sum()),
            forced_single_candidate_rows=forced,forced_share_of_active_pct=forced/active.sum()*100,
            mask_matches_action_availability=True,behavior_log_probability_max_abs_error=error,
            probed_nonforced_states=len(samples),actual_choice_matches_old_greedy=greedy_matches,
            whole_original_update_greedy_changes=sum(s['old_greedy']!=s['new_greedy'] for s in samples),
            mean_abs_actual_choice_probability_change=st.mean(abs(s['probability_delta']) for s in samples),
            mean_advantage_weighted_probability_delta=st.mean(s['standardized_actual_advantage']*s['probability_delta'] for s in samples),
            nonzero_probability_changes=sum(abs(s['probability_delta'])>0 for s in samples),
            source_input_sha256=source_hash,control_bundle_sha256=ref['sha256'],samples=samples)
        rows.append(rr)
    n=sum(r['probed_nonforced_states'] for r in rows)
    summary=dict(buffers=3,total_rows=sum(r['buffer_rows'] for r in rows),probed_nonforced_states=n,
        whole_original_update_greedy_changes=sum(r['whole_original_update_greedy_changes'] for r in rows),
        nonzero_probability_changes=sum(r['nonzero_probability_changes'] for r in rows),
        mean_abs_actual_choice_probability_change=st.mean(s['probability_delta'].__abs__() for r in rows for s in r['samples']),
        mean_advantage_weighted_probability_delta=st.mean(s['standardized_actual_advantage']*s['probability_delta'] for r in rows for s in r['samples']),
        forced_share_of_active_pct=sum(r['forced_single_candidate_rows'] for r in rows)/sum(r['active_rows'] for r in rows)*100)
    result=dict(status='complete',summary=summary,rows=rows,script_sha256=exp.sha(__file__),new_rollouts=0,new_training_episodes=0,optimizer_steps=0,
        scope='first original late-window machine update per seed; cached normalized states, actual Gaussian weights and GAE; pre/post outputs already saved',
        caveat='Monte Carlo probabilities2048 common-noise samples; an individual advantage is not an oracle label; does not establish a bug or benefit from changing masks')
    exp.write(exp.STAGE/'actual_choice_credit_audit.json',result)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':run()
