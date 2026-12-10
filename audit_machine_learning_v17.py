"""Read-only cached-transition audit: no optimizer step or new shop episode."""
from pathlib import Path
import copy,gc,hashlib,json,math,statistics as st,time
import fault_full_budget_v14 as w

STAGE=w.ROOT/'experiments/machine_learning_audit_20261110'

def cosine(a,b):
    den=float(a.norm()*b.norm());return float(w.torch.dot(a,b))/den if den else None

def gradient_audit(arm,seed):
    folder=w.STAGE/'training'/arm/f'seed_{seed}'
    path=folder/'runtime_latest.pth';saved=w.torch.load(path,map_location='cpu',weights_only=False)
    b=saved['buffers']['machine'];active=w.np.asarray(b['policy_masks'])>0
    if not len(active) or not active.any():
        path=folder/'runtime_previous.pth';saved=w.torch.load(path,map_location='cpu',weights_only=False)
        b=saved['buffers']['machine'];active=w.np.asarray(b['policy_masks'])>0
    assert len(active)>0 and active.any()
    w.prepare(arm);a=w.tm.PPOAgent(saved['dims']['machine'],3,name='machine')
    for part in ('actor','critic'):getattr(a,part).load_state_dict(saved['agents']['machine'][part])
    a.popart.rms.__dict__.update(saved['agents']['machine']['popart'])
    before=w.initial_signatures({'machine':a})
    states=w.torch.as_tensor(w.np.asarray(b['states']),dtype=w.torch.float32)
    critic_states=w.torch.as_tensor(w.np.asarray(b['critic_states']),dtype=w.torch.float32)
    actions=w.torch.as_tensor(w.np.asarray(b['actions']),dtype=w.torch.float32)
    old_lp=w.torch.as_tensor(b['log_probs'],dtype=w.torch.float32)
    mask=w.torch.as_tensor(active,dtype=w.torch.float32)
    rewards=w.np.asarray(b['rewards']);values=w.np.asarray(b['values'])
    _,returns=w.tm.compute_gae(rewards,values,b['dones'],a.gamma,.95)
    with w.torch.no_grad():
        mean,std=a.actor(states);dist=w.torch.distributions.Normal(mean,std)
        lp=dist.log_prob(actions).sum(-1)
        lp_delta=(lp-old_lp)[active].abs()
        predicted=a.critic(critic_states).squeeze(-1)*a.popart.rms.std+a.popart.rms.mean
        value_error=w.np.asarray(predicted)-values
    assert bool(w.torch.all(std==1)) and a.actor.log_std is None
    assert float(lp_delta.max())<=1e-4,'Stored behavior density is inconsistent with frozen actor'
    normalizer=copy.deepcopy(a.popart);normalizer.update_stats(returns)
    gradients={};signals={};details={}
    for lam in (.95,.99,1.):
        advantage,rtg=w.tm.compute_gae(rewards,values,b['dones'],a.gamma,lam)
        w.np.testing.assert_array_equal(returns,rtg)
        _,advantage=normalizer.normalize(returns,advantage)
        adv=w.tm.standardize_advantages(w.torch.as_tensor(advantage,dtype=w.torch.float32),mask,active_only=True)
        a.opt_actor.zero_grad(set_to_none=True)
        mu,sigma=a.actor(states);distribution=w.torch.distributions.Normal(mu,sigma)
        logp=distribution.log_prob(actions).sum(-1);ratio=(logp-old_lp).exp()
        entropy=distribution.entropy().sum(-1).mean()
        loss=-(w.torch.minimum(ratio*adv,ratio.clamp(1-a.clip_eps,1+a.clip_eps)*adv)*mask).sum()/mask.sum()-a.entropy_coef*entropy
        loss.backward()
        g=w.torch.cat([p.grad.detach().flatten() if p.grad is not None else w.torch.zeros_like(p).flatten() for p in a.actor.parameters()])
        assert bool(w.torch.isfinite(g).all())
        gradients[str(lam)]=g.clone();signals[str(lam)]=adv.detach().numpy()[active]
        details[str(lam)]=dict(full_cached_batch_gradient_norm=float(g.norm()),
            would_clip_at_norm1=bool(float(g.norm())>1),surrogate_loss=float(loss.detach()),
            gaussian_entropy=float(entropy.detach()),entropy_requires_gradient=bool(entropy.requires_grad))
    for lam in ('0.95','0.99'):
        x,y=signals[lam],signals['1.0']
        details[lam].update(correlation_with_lambda1=float(w.np.corrcoef(x,y)[0,1]),
            sign_disagreement_with_lambda1=float(w.np.mean((x>0)!=(y>0))),
            gradient_cosine_with_lambda1=cosine(gradients[lam],gradients['1.0']))
    assert before==w.initial_signatures({'machine':a})
    variance=float(w.np.var(returns))
    row=dict(arm=arm,seed=seed,checkpoint_episode=saved['episode'],pending_cached_transitions=len(active),
        active_machine_transitions=int(active.sum()),cached_completed_episodes=int(sum(b['dones'])),
        maximum_active_logprob_error=float(lp_delta.max()),maximum_stored_value_forward_error=float(w.np.abs(value_error).max()),
        critic_explained_variance_vs_discounted_return=1-float(w.np.var(returns-values))/variance if variance else None,
        hypotheses=details,model_parameters_unchanged=True,runtime_sha256=w.sha(path),
        runtime_path=str(path),limit='Latest nonempty pending cache, falling back to previous snapshot if the last update cleared the buffer. May be below MUC6400. Full-cache gradients are not per-minibatch clipping rates or proof of future performance.')
    del saved,a,states,critic_states,gradients,signals;gc.collect()
    return row

def constructive_check():
    w.prepare('A');result=[]
    for seed in (84,85,86):
        path=w.ROOT/'experiments/paired_lei_20261108/training'/f'seed_{seed}/runtime_latest.pth'
        state=w.torch.load(path,map_location='cpu',weights_only=False);b=state['buffers']['machine']
        selected=[i for i,p in enumerate(b['policy_masks']) if p]
        if len(selected)>300:selected=[selected[int(i)] for i in w.np.linspace(0,len(selected)-1,300)]
        successes=forced=low_rank=0;certificates=[]
        for i in selected:
            f=w.np.asarray(b['cands'][i],dtype=w.np.float32);m=w.np.asarray(b['cand_masks'][i],dtype=w.np.float32)
            target=int(b['act_idx'][i]);assert m[target]>0
            if (m>0).sum()==1:forced+=1
            f4=w.np.concatenate([f,f[:,2:3]],axis=1)
            tf=w.torch.as_tensor(f4)[None];tm=w.torch.as_tensor(m)[None]
            candidates=[w.np.zeros(3,dtype=w.np.float32)]
            desired=w.np.zeros(len(f));desired[target]=1.
            matrix=(f[1:]-f[0]).astype('float64');rhs=desired[1:]-desired[0]
            solution,_,rank,_=w.np.linalg.lstsq(matrix,rhs,rcond=1e-7)
            low_rank+=int(rank<len(f)-1)
            # This construction is sufficient, not an exhaustive infeasibility test.
            for scale in (.1,1.,10.,100.):candidates.append((solution*scale).astype('float32'))
            success=False
            for weights in candidates:
                actual=int(w.tm.select_candidate_indices('machine',w.torch.as_tensor(weights)[None],tf,tm,6.).item())
                if actual==target:
                    success=True;certificates.append(float(w.np.linalg.norm(weights)));break
            successes+=int(success)
        result.append(dict(training_seed=seed,cached_Lei_machine_states=len(selected),forced_single_machine_states=forced,
            actual_float32_decoder_certified_reachable=successes,constructive_reachability_lower_bound=successes/len(selected) if selected else None,
            low_affine_rank_states=low_rank,median_certificate_weight_norm=st.median(certificates) if certificates else None,
            unresolved_states=len(selected)-successes,source_runtime_sha256=w.sha(path)))
        del state;gc.collect()
    return result

def main():
    w.verify();STAGE.mkdir(parents=True,exist_ok=True)
    inputs={str(Path(__file__).resolve()):w.sha(Path(__file__))}
    c=Path(__file__);copy_path=STAGE/'source'/f'{c.stem}_{w.sha(c)[:12]}.py';copy_path.parent.mkdir(exist_ok=True)
    if copy_path.exists():assert w.sha(copy_path)==w.sha(c)
    else:copy_path.write_bytes(c.read_bytes())
    rows=[]
    for seed in (84,85,86):
        for arm in ('A','B'):
            w.atomic(STAGE/'progress.json',dict(status='running',job=f'gradient_{arm}_{seed}',completed=len(rows),total=6))
            row=gradient_audit(arm,seed);rows.append(row);w.atomic(STAGE/f'gradient_{arm}_{seed}.json',row)
            print('gradient audit',arm,seed,row['pending_cached_transitions'],flush=True)
    reach=constructive_check();w.verify()
    result=dict(status='complete',gradient_audits=rows,decoder_reachability=reach,source_sha256=w.sha(Path(__file__)),
        new_shop_episodes=0,optimizer_steps=0,model_parameters_changed=False,
        scope='Read-only cached training-state calculations; no selection, testing, retraining or imitation of Lei',
        gaussian_machine_entropy_at_std1=1.5*(1+math.log(2*math.pi)))
    w.atomic(STAGE/'results.json',result);w.atomic(STAGE/'progress.json',dict(status='complete',completed=6,total=6))

if __name__=='__main__':main()
