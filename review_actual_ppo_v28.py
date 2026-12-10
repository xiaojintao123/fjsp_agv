"""Audit replay traces; probe whole-window actor/RMS endpoints on saved states."""
from pathlib import Path
import copy
import itertools
import json
import math
import statistics as st

import replay_actual_ppo_v28 as d


def main():
    p=d.verify();result=d.read(d.STAGE/'results.json');assert result['status']=='complete'
    allrows=[];groups=[];cycles=0
    for spec in p['windows']:
        folder=d.STAGE/'replays'/spec['cell']/f'seed_{spec["seed"]}'/spec['phase']
        r=d.read(folder/'results.json');assert r['numeric_replay_bitwise_equal'] and r['validation_exact'] and r['all_history_and_update_metrics_exact']
        source=Path(spec['source'])
        assert d.sha(source/'runtime_previous.pth')==r['source_previous_sha256']
        assert d.sha(source/'runtime_latest.pth')==r['source_final_sha256']
        trace=d.lines(folder/'minibatches.jsonl');assert len(trace)==r['copied_actor_optimizer_steps']
        assert len({(x['episode'],x['role'],x['epoch'],x['minibatch_offset']) for x in trace})==len(trace)
        old_history={x['episode']:x for x in d.lines(source/'history.jsonl')}
        hh=d.lines(folder/'replayed_history.jsonl')
        assert [x['episode'] for x in hh]==list(range(spec['start_episode']+1,spec['end_episode']+1))
        assert all(x==old_history[x['episode']] for x in hh)
        old_updates={x['episode']:x for x in d.lines(source/'updates.jsonl')}
        for update in r['joint_update_records']:
            cycles+=1;n=update['rows'];expected_steps=8*math.ceil(n/512)
            assert update['shared_rewards_dones_returns_exact']
            assert update['known_reward_terms']+update['unknown_reward_terms']==n
            for role in d.ROLES:
                rr=[x for x in trace if x['episode']==update['episode'] and x['role']==role]
                assert len(rr)==expected_steps==update['actor_steps'][role]
                assert {(x['epoch'],x['minibatch_offset']) for x in rr}==set(itertools.product(range(8),range(0,n,512)))
                for x in rr:
                    assert x['batch_rows']==min(512,n-x['minibatch_offset'])
                    assert x['parameter_gradient_clipped']==(x['preclip_gradient_norm']>1.)
                    assert 0<=x['mean_choice_changed_probes']<=x['nonforced_probes']<=32
                    assert x['output_radial_energy']<=x['output_delta_energy']+1e-12
                    assert x['sampled_choice_replay_verified']
                for key in ('actor_loss','critic_loss'):
                    assert math.isclose(st.mean(x[key] for x in rr),old_updates[update['episode']]['metrics'][role][key],rel_tol=1e-12,abs_tol=1e-12)
        allrows.extend(dict(x,cell=spec['cell'],phase=spec['phase'],seed=spec['seed']) for x in trace)
    assert len(allrows)==7584 and cycles==22
    for cell,phase,role in itertools.product(('pickup_prefix','literal'),('early','late'),d.ROLES):
        rr=[x for x in allrows if x['cell']==cell and x['phase']==phase and x['role']==role]
        active=sum(x['active_rows'] for x in rr);energy=sum(x['output_delta_energy'] for x in rr);probes=sum(x['nonforced_probes'] for x in rr)
        groups.append(dict(cell=cell,phase=phase,role=role,actor_steps=len(rr),gradient_clip_rate=st.mean(x['parameter_gradient_clipped'] for x in rr),
            PPO_ratio_clip_rate=sum(x['PPO_ratio_clipped_rows'] for x in rr)/active,
            output_radial_energy_share=sum(x['output_radial_energy'] for x in rr)/energy,
            outward_state_fraction=sum(x['output_outward_rows'] for x in rr)/active,
            probe_observations=probes,probe_choice_changes=sum(x['mean_choice_changed_probes'] for x in rr)))
    review=dict(status='passed',windows=12,replayed_recorded_episodes=120,replayed_recorded_validations=360,
        copied_actor_steps=7584,actual_update_cycles=22,all_original_history_and_update_losses_recomputed=True,
        original_hashes_unchanged=True,numeric_endpoint_gates_all_passed=True,new_training_episodes=0,original_optimizer_steps=0,groups=groups)
    d.write(d.STAGE/'independent_review_20261117.json',review)

    # This supplemental analysis is registered separately after replay outcomes
    # are known. It uses the existing prefix snapshot bank, not new shop runs.
    inputs={}
    for seed in (90,91,92):
        snap=d.prior.prior.STAGE/'diagnosis/main/pickup_prefix'/f'seed_{seed}/snapshots.json'
        inputs[snap.relative_to(d.ROOT).as_posix()]=d.sha(snap)
    bank_plan=dict(post_hoc=True,purpose='distinguish adjacent-step probes from cumulative whole-window decision changes',
        semantic='pickup_prefix',training_seeds=[90,91,92],snapshots='v26 endpoint-origin nonforced raw states; two jnew150 fault levels and validation83000',
        modes=['start_actor/start_RMS','start_actor/end_RMS','end_actor/start_RMS','end_actor/end_RMS'],
        new_shop_schedules=0,new_training_episodes=0,optimizer_steps=0,script_sha256=d.sha(__file__),locked_snapshots=inputs)
    target=d.STAGE/'endpoint_bank_plan.json'
    if target.exists():assert d.read(target)==bank_plan
    else:
        d.write(target,bank_plan);(d.STAGE/'source'/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    import train_eatp_full_main_v25 as w
    np,torch,sa,tm=w.np,w.torch,w.sa,w.tm;torch.set_num_threads(1)
    rows=[]
    for seed in (90,91,92):
        snaps=d.read(d.ROOT/next(name for name in inputs if f'seed_{seed}/' in name))['rows']
        for phase,end in (('early',300),('late',2000)):
            spec=next(x for x in p['windows'] if x['cell']=='pickup_prefix' and x['seed']==seed and x['phase']==phase)
            actors={};norms={}
            for label,name in (('start','runtime_previous.pth'),('end','runtime_latest.pth')):
                s=torch.load(Path(spec['source'])/name,map_location='cpu',weights_only=False)
                w.prepare('pickup_prefix');w.configure('breakdown',s['cycle']['case']);sa._NORMS.clear();dims=sa.get_state_dims()
                actors[label]={}
                for role in d.ROLES:
                    a=tm.PPOAgent(dims[role],sa.CAND_W_DIM[role],name=role)
                    a.actor.load_state_dict(s['agents'][role]['actor']);a.actor.eval();actors[label][role]=a
                norms[label]=copy.deepcopy(s['norm'])
            for snap in snaps:
                if snap['origin_epoch']!=end:continue
                role=snap['role'];f=torch.tensor(snap['features'],dtype=torch.float32)[None];m=torch.tensor(snap['mask'],dtype=torch.float32)[None]
                outputs={}
                with torch.no_grad():
                    for ae,ne in itertools.product(('start','end'),repeat=2):
                        sa.load_state_norm(norms[ne]);sa.set_norm_training(False)
                        state=sa.get_norm(role,len(snap['raw_state']))(np.asarray(snap['raw_state'],dtype=np.float32))
                        a=actors[ae][role];mean,_=a.actor(torch.tensor(state)[None]);choice=int(tm.select_candidate_indices(role,mean,f,m,a.logit_scale))
                        if ae==ne=='end':
                            assert choice==snap['choice'];np.testing.assert_array_equal(state,np.asarray(snap['normalized_state'],dtype=np.float32))
                        outputs[f'{ae}/{ne}']=dict(choice=choice,raw_l2=float(mean.norm()))
                rows.append(dict(seed=seed,phase=phase,role=role,case_index=snap['case_index'],outputs=outputs))
    summaries=[]
    for phase,role in itertools.product(('early','late'),d.ROLES):
        rr=[x for x in rows if x['phase']==phase and x['role']==role]
        summaries.append(dict(phase=phase,role=role,snapshots=len(rr),
            paired_actor_RMS_choice_changes=sum(x['outputs']['start/start']['choice']!=x['outputs']['end/end']['choice'] for x in rr),
            actor_only_fixed_start_RMS_choice_changes=sum(x['outputs']['start/start']['choice']!=x['outputs']['end/start']['choice'] for x in rr),
            RMS_only_fixed_start_actor_choice_changes=sum(x['outputs']['start/start']['choice']!=x['outputs']['start/end']['choice'] for x in rr)))
    for name,h in inputs.items():assert d.sha(d.ROOT/name)==h
    assert d.sha(__file__)==bank_plan['script_sha256']==d.sha(d.STAGE/'source'/Path(__file__).name)
    d.verify();assert len(rows)==864
    d.write(d.STAGE/'endpoint_bank_results.json',dict(status='complete',rows=rows,summary=summaries,source_end_inputs_and_choices_exact=True,
        scope='fixed endpoint-origin states, exploratory within-method temporal comparison; not full trajectories or independent instances',new_training_episodes=0,optimizer_steps=0))
    print(json.dumps(dict(replay_review='passed',copied_actor_steps=7584,update_cycles=22,endpoint_bank=summaries),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
