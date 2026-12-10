"""Repair only the offline v34 selector replay, preserving all frozen rollouts.

The registered shadow scorer used argmax for native Gaussian agents, omitting
their learned-PDR secondary ordering for exact machine-priority ties. Use the
existing frozen original selector and retain its native replay assertion.
"""
import json
import math
import subprocess
from pathlib import Path

import role_gap_v34 as c


def shadows(seed, rows):
    import candidate_policy_v32 as policy
    # Rollout workers were isolated per seed. Repeated offline context loads
    # must likewise construct native Gaussian agents from the frozen base class.
    policy.tm.PPOAgent=policy.BASE_AGENT
    model, aa, norms, episode, refs = c.context(seed)
    torch, np, sa = model.torch, model.np, model.sa
    before = {a:c.frozen.parameter_hash(v) for a,v in aa.items()}
    outputs = []
    for row in rows:
        if row['mask'] not in (0,7):
            continue
        for role in c.ROLES:
            for snap in row['samples'][role]:
                f,m = aa['attention'][role]._feats_tensor(snap['features'],snap['mask'])
                valid=m[0]>0; k=sa.CAND_PDR_K[role]; modes={}
                for actor_owner,norm_owner,nores in [('attention','attention',False),('attention','attention',True),('attention','original',False),('attention','original',True),('original','original',False),('original','attention',False)]:
                    a=aa[actor_owner][role]
                    n=sa.RunningNorm(len(snap['raw_state']))
                    n.load_state_dict(norms[norm_owner][role])
                    state=n(np.asarray(snap['raw_state'],dtype=np.float32))
                    native=(actor_owner==norm_owner==row['owners'][role] and not nores)
                    if native:
                        np.testing.assert_array_equal(state,np.asarray(snap['normalized_state'],dtype=np.float32))
                    with torch.no_grad():
                        raw,_=a.actor(torch.as_tensor(state)[None])
                        prior=policy.ORIGINAL_LOGITS(role,raw[:,:k],f,m,1.)
                        residual=torch.zeros_like(prior)
                        if actor_owner=='attention' and role!='agv' and not nores:
                            residual=a.actor.residual(raw[:,k:],f,m)
                        scores=(prior+residual).masked_fill(m<=0,model.tm.MASKNEG)
                        if actor_owner=='attention':
                            lp=scores.log_softmax(-1)
                            lu=-(m>0).sum(-1,keepdim=True).to(scores.dtype).log()
                            scores=torch.logaddexp(lp+math.log1p(-.05),lu+math.log(.05)).masked_fill(m<=0,model.tm.MASKNEG)
                            choice=int(scores.argmax(-1).item())
                        else:
                            previous_mode=policy.MODE
                            try:
                                policy.MODE='original'
                                choice=int(policy.ORIGINAL_SELECT(role,raw,f,m,1.).item())
                            finally:
                                policy.MODE=previous_mode
                        assert bool(valid[choice])
                        if native:
                            assert choice==snap['choice'],(seed,role,row['mask'],choice,snap['choice'])
                            np.testing.assert_array_equal(raw[0].numpy(),np.asarray(snap['actor_output'],dtype=np.float32))
                        adj=f[0,:,-1]
                        deficit=float(adj[valid].max()-adj[choice])
                        span=lambda x:float(x[0,valid].max()-x[0,valid].min())
                        key=actor_owner+'/'+norm_owner+('/nores' if nores else '/native')
                        modes[key]=dict(choice=choice,adjustment_deficit=deficit,prior_span=span(prior),residual_span=span(residual),clip_fraction=float(np.mean(np.abs(state)>=7.99999)),
                            priority_tied_candidates=int(((scores[0]==scores[0,valid].max())&valid).sum()),
                            choice_differs_from_plain_argmax=choice!=int(scores.argmax(-1).item()))
                outputs.append(dict(seed=seed,case_index=row['case_index'],instance=row['instance'],origin_mask=row['mask'],role=role,decision_call=snap['decision_call'],time=snap['time'],modes=modes))
    assert before=={a:c.frozen.parameter_hash(v) for a,v in aa.items()}
    c.atomic(c.STAGE/'shadows'/f'seed_{seed}.json',dict(status='complete',samples=len(outputs),rows=outputs,model_optimizer_unchanged=True,new_training_episodes=0,
        selector_replay='original frozen selector with learned-PDR exact machine tie resolution; attention mixed-logit argmax',review_source_sha256=c.sha(__file__)))
    return outputs


def main():
    c.verify()
    amendment=c.STAGE/'analysis_review.json'
    if not amendment.exists():
        failure=c.read(c.STAGE/'queue.json')
        c.atomic(c.STAGE/'analysis_failure_before_review.json',failure)
        initial=c.STAGE/'shadows/seed_310.json'
        if initial.exists():
            (c.STAGE/'shadows_seed310_before_final_review.json').write_bytes(initial.read_bytes())
        (c.STAGE/'source'/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
        c.atomic(amendment,dict(reason='Offline native original shadow argmax omitted existing learned-PDR exact machine tie resolution. Restore existing original selector. Reset native base agent factory before repeated in-process checkpoint contexts, matching isolated rollout workers. No rollout or model change.',
            analysis_source=Path(__file__).name,sha256=c.sha(__file__),rollouts_unchanged=True,new_rollouts=0,new_training_episodes=0,
            prior_failure=failure,registered_source_unchanged=True))
        with (c.STAGE/'research/research-log.md').open('a',encoding='utf8') as f:
            f.write('\nAnalysis technical correction: all288 rollouts and72 native endpoint replays completed; offline shadow analysis failed because native original exact machine tie resolution was omitted by plain argmax. Restored frozen ORIGINAL_SELECT without weakening native replay gate. No rollout, training, or registered source changes.\n')
        subprocess.run(['git','-C',str(c.STAGE),'add','analysis_review.json','analysis_failure_before_review.json','source/review_role_gap_v34.py','research/research-log.md'],check=True)
        subprocess.run(['git','-C',str(c.STAGE),'commit','--quiet','-m','research(review): restore original machine tie rule in offline replay'],check=True)
    assert c.sha(__file__)==c.read(amendment)['sha256']
    c.shadows=shadows
    c.analyze()


if __name__=='__main__':
    main()
