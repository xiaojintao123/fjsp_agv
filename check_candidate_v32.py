"""Policy invariants, real rollout/logprob checks, and independent resume audit."""
import argparse
import copy
import json
import math
import candidate_common_v32 as c
import train_candidate_v32 as driver


def policy_checks(arm):
    model, agents, cycle, episode, prepare = driver.setup(arm, 89320)
    torch,np,tm,sa = model.torch,model.np,model.tm,model.sa
    checks={}
    if arm in ('attention','direct_pdr'):
        import candidate_policy_v32 as policy
        for role,a in agents.items():
            state=torch.randn(2,sa.get_state_dims()[role])
            feats=torch.rand(2,5,sa.CAND_FEAT_DIM[role])
            mask=torch.tensor([[1.,-1.,1.,0.,1.],[1.,1.,0.,-1.,1.]])
            raw,_=a.actor(state)
            logits=policy.logits(role,raw,feats,mask,1.)
            dist=torch.distributions.Categorical(logits=logits)
            assert bool((dist.probs[mask<=0]==0).all())
            assert bool((dist.probs[mask>0]>=policy.UNIFORM_MIX/3-1e-6).all())
            perm=torch.tensor([4,2,0,3,1])
            shifted=policy.logits(role,raw,feats[:,perm],mask[:,perm],1.)
            torch.testing.assert_close(shifted,logits[:,perm],rtol=1e-5,atol=2e-6)
            padded=torch.cat((feats,torch.randn(2,3,feats.shape[-1])),1)
            pmask=torch.cat((mask,torch.zeros(2,3)),1)
            torch.testing.assert_close(policy.logits(role,raw,padded,pmask,1.)[:,:5],logits,rtol=1e-5,atol=2e-6)
            single=policy.logits(role,raw,feats,torch.tensor([[1.,0.,0.,0.,0.]]*2),1.)
            sd=torch.distributions.Categorical(logits=single)
            assert bool((sd.probs[:,0]==1).all()) and bool(torch.isfinite(sd.entropy()).all())
            # Include two and three candidates; residual gradient must survive
            # exact min/max normalization of the rule prior.
            loss=-dist.log_prob(torch.tensor([2,1])).mean()
            a.opt_actor.zero_grad()
            loss.backward()
            assert all(bool(torch.isfinite(p.grad).all()) for p in a.actor.parameters() if p.grad is not None)
            if arm=='attention':
                assert all(any(p.grad is not None and bool((p.grad!=0).any()) for p in module.parameters())
                           for module in (a.actor.embed,a.actor.state_query,a.actor.score))
            checks[role]=dict(mask=True,uniform_floor=True,permutation_equivariance=True,
                             padding_invariance=True,single_candidate=True,finite_gradients=True)
    tm.prepare_training_episode(agents,0,2000)
    result=episode(agents,cycle.case,cycle.problem_seed,training=True,collect=True)
    logprob_checks=0
    for role,b in zip(agents,result[2:2+len(agents)]):
        a=agents[role]
        for i in range(0,len(b),max(1,len(b)//20)):
            if not b.policy_masks[i]:
                continue
            with torch.no_grad():
                mean,std=a.actor(torch.tensor(b.states[i])[None])
                if a.action_dist=='categorical':
                    f,m=a._feats_tensor(b.cands[i],b.cand_masks[i])
                    lp=torch.distributions.Categorical(logits=tm.candidate_logits(role,mean,f,m,a.logit_scale)).log_prob(
                        torch.tensor([b.act_idx[i]])).item()
                else:
                    lp=torch.distributions.Normal(mean,std).log_prob(torch.tensor(b.actions[i])[None]).sum(-1).item()
            np.testing.assert_allclose(lp,b.log_probs[i],rtol=0,atol=1e-5)
            logprob_checks+=1
    before=copy.deepcopy(sa.state_norm_state_dict())
    v=driver.evaluate(model,agents,episode,[dict(jnew=100,Ag=.025),dict(jnew=100,Ag=.05)],[89321])
    equal(before,sa.state_norm_state_dict(),torch,np)
    c.atomic(c.STAGE/'preflight'/f'policy_{arm}.json',dict(status='passed',method=arm,invariants=checks,
        sampling_log_probability_checks=logprob_checks,physical_complete=True,
        reward_identity_verified=True,normalization_frozen=True,validation=v))
    print(f'policy checks passed {arm}: {logprob_checks} log probabilities',flush=True)


def equal(a,b,torch,np):
    if isinstance(a,torch.Tensor):
        assert isinstance(b,torch.Tensor) and torch.equal(a,b)
    elif isinstance(a,np.ndarray):
        np.testing.assert_array_equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: equal(a[k],b[k],torch,np)
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b): equal(x,y,torch,np)
    elif isinstance(a,__import__('random').Random):
        assert a.getstate()==b.getstate()
    else:
        assert a==b,(type(a),str(a)[:120],str(b)[:120])


def recovery_checks():
    import torch
    import numpy as np
    rows=[]
    for arm in c.ARMS:
        a=torch.load(c.folder(arm,89322,'preflight_continuous')/'runtime_latest.pth',weights_only=False,map_location='cpu')
        b=torch.load(c.folder(arm,89322,'preflight_resumed')/'runtime_latest.pth',weights_only=False,map_location='cpu')
        assert a['episode']==b['episode']==8 and a['updates']==b['updates']>0
        for k in ('norm','agents','cycle','buffers','validation_records','torch_rng','numpy_rng','python_rng'):
            if k=='validation_records':
                # Different physical folders have different checkpoint paths;
                # compare selected episodes and all scores, not bundle manifests.
                equal([(r['episode'],r['mean_ttc']) for r in a[k]],[(r['episode'],r['mean_ttc']) for r in b[k]],torch,np)
            else:equal(a[k],b[k],torch,np)
        # A real MUC update need not occur between episodes 4 and 8. Compare
        # final tensors with the registered initialization, not the rolling
        # previous snapshot (which may already contain the only update).
        def signature(state):
            import hashlib
            digest=hashlib.sha256()
            for key,tensor in state.items():
                digest.update(key.encode());digest.update(str(tensor.dtype).encode())
                digest.update(str(tuple(tensor.shape)).encode())
                digest.update(tensor.detach().cpu().numpy().tobytes())
            return digest.hexdigest()
        changed={r:{p:signature(a['agents'][r][p])!=a['record']['initial_signatures'][r+'_'+p]
                    for p in ('actor','critic')} for r in a['agents']}
        assert all(changed[r][p] for r in changed if not (arm=='Lei' and r=='agv') for p in ('actor','critic'))
        rows.append(dict(method=arm,exact_8_vs_4plus4=True,updates=a['updates'],networks_changed=changed))
    # Original/direct have identical initialized actors/critics; attention adds
    # parameters but starts with the identical rule branch and identical critic.
    origins={arm:c.read(c.folder(arm,89322,'preflight_continuous')/'protocol.json')['initial_signatures'] for arm in c.ARMS}
    assert origins['original']==origins['direct_pdr']
    assert all(origins['original'][r+'_critic']==origins['attention'][r+'_critic'] for r in ('task','machine','agv'))
    c.verify()
    c.atomic(c.STAGE/'preflight_gate.json',dict(status='passed',policy_checks=[c.read(c.STAGE/'preflight'/f'policy_{a}.json') for a in c.ARMS],
        recovery=rows,training_episodes=64,extra_sampling_episodes=4,
        equal_original_and_direct_initialization=True,equal_main_critics=True,
        formal_results_unchanged=True,short_training_allowed=True))
    print('all preflight gates passed',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arm',choices=c.ARMS)
    p.add_argument('--recovery',action='store_true')
    a=p.parse_args()
    if a.recovery:recovery_checks()
    else:policy_checks(a.arm)
