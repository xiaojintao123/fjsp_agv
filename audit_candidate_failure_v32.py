"""Exploratory frozen-score audit after the unsuccessful v32 pilot.

No optimizer steps, new trajectories, checkpoint selection, or training changes.
Fixed late-buffer observations are shared across checkpoints; their normalizer
coordinates are intentionally held fixed. This is not a historical choice-rate
measurement and cannot prove the causal reason for the failed PPO updates.
"""
import argparse
import math
import candidate_common_v32 as c
import train_candidate_v32 as driver


def audit(seed):
    plan=c.verify()
    model,agents,cycle,episode,prepare=driver.setup('attention',seed)
    import candidate_policy_v32 as policy
    torch,np=model.torch,model.np
    folder=c.folder('attention',seed)
    runtime_path=folder/'runtime_latest.pth'
    runtime=torch.load(runtime_path,map_location='cpu',weights_only=False)
    assert runtime['episode']==300
    fixed={}
    for role in agents:
        b=runtime['buffers'][role]
        eligible=[i for i,(active,candidates,mask) in enumerate(zip(b['policy_masks'],b['cands'],b['cand_masks']))
                  if active and sum(1 for x in (mask if mask is not None else [1]*len(candidates)) if x>0)>1]
        indices=np.random.default_rng(13200+seed).choice(eligible,min(96,len(eligible)),replace=False).tolist()
        fixed[role]=indices
    dest=c.STAGE/'diagnostics/failure_audit'
    c.atomic(dest/f'fixed_samples_{seed}.json',dict(exploratory=True,seed=seed,
        runtime_sha256=c.sha(runtime_path),indices=fixed,script_sha256=c.sha(__file__),
        no_new_training_or_rollouts=True,normalizer_coordinates='fixed recorded late-training observations'))
    rows=[]
    for ep in (100,200,300):
        checkpoint=folder/'checkpoints'/f'ep_{ep}'
        for name,digest in c.read(checkpoint/'checkpoint_manifest.json')['files'].items():
            assert c.sha(checkpoint/name)==digest
        saved=torch.load(checkpoint/'model.pth',map_location='cpu',weights_only=False)
        for role,a in agents.items():
            indices=fixed[role]
            if not indices:continue
            a.actor.load_state_dict(saved['agents'][role]['actor'])
            b=runtime['buffers'][role]
            nmax=max(len(b['cands'][i]) for i in indices)
            features=np.zeros((len(indices),nmax,model.sa.CAND_FEAT_DIM[role]),dtype='float32')
            masks=np.zeros((len(indices),nmax),dtype='float32')
            for j,i in enumerate(indices):
                f=b['cands'][i];n=len(f);features[j,:n]=f
                masks[j,:n]=b['cand_masks'][i] if b['cand_masks'][i] is not None else 1
            states=torch.tensor(np.asarray([b['states'][i] for i in indices],dtype='float32'))
            f,m=torch.tensor(features),torch.tensor(masks)
            valid=m>0
            with torch.no_grad():
                raw,_=a.actor(states)
                k=model.sa.CAND_PDR_K[role]
                prior=policy.ORIGINAL_LOGITS(role,raw[:,:k],f,m,1.)
                residual=a.actor.residual(raw[:,k:],f,m)
                logits=policy.logits(role,raw,f,m,1.)
                dist=torch.distributions.Categorical(logits=logits)
                choice=logits.argmax(-1)
                prior_choice=prior.argmax(-1)
                def span(x):
                    return x.masked_fill(~valid,-torch.inf).max(-1).values-x.masked_fill(~valid,torch.inf).min(-1).values
                prior_span,residual_span=span(prior),span(residual)
                adjustment=f[:,:,-1]
                picked=adjustment.gather(1,choice[:,None]).squeeze(1)
                top=adjustment.masked_fill(~valid,-torch.inf).max(-1).values
                deficit=top-picked
                row=dict(seed=seed,checkpoint_episode=ep,role=role,samples=len(indices),
                    prior_span_mean=float(prior_span.mean()),residual_span_mean=float(residual_span.mean()),
                    residual_larger_than_prior_rate=float((residual_span>prior_span).float().mean()),
                    choice_changed_vs_current_rule_prior_rate=float((choice!=prior_choice).float().mean()),
                    adjustment_deficit_mean=float(deficit.mean()),
                    maximum_adjustment_choice_rate=float((deficit<1e-6).float().mean()),
                    relative_entropy_mean=float((dist.entropy()/valid.sum(-1).float().log()).mean()),
                    mean_max_probability=float(dist.probs.max(-1).values.mean()))
                if ep==300:
                    chosen=torch.tensor([b['act_idx'][i] for i in indices])
                    observed=torch.tensor([b['log_probs'][i] for i in indices])
                    error=(dist.log_prob(chosen)-observed).abs()
                    row['late_buffer_log_probability_max_error']=float(error.max())
                    assert float(error.max())<1e-4
                rows.append(row)
    c.verify()
    c.atomic(dest/f'seed_{seed}.json',dict(status='complete',exploratory=True,rows=rows,
        new_training_episodes=0,new_rollouts=0,optimizer_steps=0,
        limitations='Up to 96 nonforced observations per role from final residual training buffer per seed. Same normalized inputs across checkpoints; not historical selection rates or independent causal validation.'))
    for row in rows:
        print(f"seed{seed} ep{row['checkpoint_episode']} {row['role']}: residual span={row['residual_span_mean']:.3f} prior={row['prior_span_mean']:.3f}, prior-choice change={row['choice_changed_vs_current_rule_prior_rate']:.1%}, max-adjustment choice={row['maximum_adjustment_choice_rate']:.1%}",flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);a=p.parse_args();audit(a.seed)
