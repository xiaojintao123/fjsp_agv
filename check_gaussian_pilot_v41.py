"""Probability, analytical gradient and native-update preservation gates."""
import copy
import hashlib
import json
import numpy as np
import gaussian_pilot_v41 as c
import joint_machine_policy_v41 as p
import train_candidate_v32 as driver
from check_candidate_v32 import equal


def run():
    plan=c.verify();seed=89410
    w,baseline,cycle,episode,prepare=p.setup('baseline',seed)
    initial=copy.deepcopy(driver.capture(w,baseline));initial_rng=driver.rng(w)
    w,joint,cycle,episode,prepare=p.setup('gaussian_joint',seed)
    equal(initial,driver.capture(w,joint),w.torch,w.np);equal(initial_rng,driver.rng(w),w.torch,w.np)
    assert hashlib.sha256(p.GENERATED_UPDATE.encode()).hexdigest()==plan['generated_update_sha256']
    torch=w.torch;agent=joint['machine'];dim=w.sa.get_state_dims()['machine']
    states=torch.zeros(4,dim)
    features=torch.tensor([[[1.,0.,1.,1.],[0.,1.,0.,0.],[.3,.4,.5,.5]]]*4)
    masks=torch.tensor([[1.,1.,0.],[1.,1.,1.],[1.,-1.,1.],[1.,0.,0.]])
    raw=agent.actor(states)[0]
    offset=torch.tensor([[.3,-.2,.1],[-.1,.4,.2],[.25,.2,-.3],[0.,0.,0.]])
    latent=raw[:,:3].detach()+offset;indices=torch.tensor([0,1,2,0])
    lp,entropy=p.statistics(agent,raw,features,masks,latent,indices)
    gradient=torch.autograd.grad(lp.sum(),raw,retain_graph=True)[0]
    expected=offset*((masks>0).sum(-1)>1)[:,None]
    torch.testing.assert_close(gradient[:,:3],expected,rtol=0,atol=2e-6)
    assert float(gradient[:,3:].norm())>0
    conditional=torch.distributions.Categorical(logits=p.logits(agent,torch.cat((latent,raw[:,3:]),-1),features,masks))
    manual=torch.distributions.Normal(raw[:,:3],torch.ones_like(raw[:,:3])).log_prob(latent).sum(-1)
    manual=manual*((masks>0).sum(-1)>1)+conditional.log_prob(indices)
    torch.testing.assert_close(lp,manual,rtol=0,atol=1e-6)
    assert bool((conditional.probs[masks<=0]==0).all())
    assert bool((conditional.probs[masks>0]>=(.05/(masks>0).sum(-1,keepdim=True)).expand_as(masks)[masks>0]-1e-6).all())
    assert float(lp[-1])==0. and float(entropy[-1])==0.
    cached_checks=0
    for row in range(4):
        feats=features[row].numpy();mask=masks[row].numpy();state=states[row].numpy();cs=np.zeros(agent.critic_state_dim,dtype=np.float32)
        for _ in range(8):
            sampled,choice,stored,value=p.act(agent,state,feats,False,mask,cs)
            f,m=agent._feats_tensor(feats,mask)
            with torch.no_grad():
                mean=agent.actor(torch.as_tensor(state)[None])[0]
                restored=p.statistics(agent,mean,f,m,torch.as_tensor(sampled[:3])[None],torch.tensor([choice]))[0].item()
            assert abs(restored-stored)<2e-6 and mask[choice]>0
            cached_checks+=1
    # Mean inference must equal the baseline's original categorical definition.
    with torch.no_grad():
        mean=agent.actor(states)[0]
        torch.testing.assert_close(p.logits(agent,mean,features,masks),p.base.logits('machine',mean,features,masks,1.),rtol=0,atol=0)

    def forced_buffer(model,a):
        b=model.tm.RolloutBuffer();rng=np.random.default_rng(84101)
        for i in range(16):
            state=rng.normal(size=dim).astype(np.float32);cs=rng.normal(size=a.critic_state_dim+a.noise_len).astype(np.float32)
            with torch.no_grad():action=a.actor(torch.as_tensor(state)[None])[0][0].numpy()
            b.add(state,action,0.,float((i%5)-2),0.,(i+1)%8==0,act_idx=0,cand=np.ones((1,4),dtype=np.float32),cand_mask=np.ones(1,dtype=np.float32),critic_state=cs,policy_mask=1.)
        return b
    fixture=forced_buffer(w,agent);results={};states_after={}
    for arm in p.ARMS:
        model,agents,cycle,episode,prepare=p.setup(arm,seed);a=agents['machine'];a.update_epochs=1
        model.torch.manual_seed(84102)
        results[arm]=a.update(copy.deepcopy(fixture))
        states_after[arm]=copy.deepcopy(driver.capture(model,{'machine':a}))
    equal(results['baseline'],results['gaussian_joint'],torch,np)
    equal(states_after['baseline'],states_after['gaussian_joint'],torch,np)

    # A genuine joint-density optimizer step on nonforced synthetic transitions.
    w,agents,cycle,episode,prepare=p.setup('gaussian_joint',seed);a=agents['machine'];a.update_epochs=1
    b=w.tm.RolloutBuffer();rng=np.random.default_rng(84103)
    for i in range(24):
        state=rng.normal(size=dim).astype(np.float32);f=features[i%3].numpy();m=masks[i%3].numpy()
        cs=rng.normal(size=a.critic_state_dim).astype(np.float32)
        sampled,index,stored,value=p.act(a,state,f,False,m,cs)
        b.add(state,sampled,stored,float((i%7)-3),value,(i+1)%8==0,act_idx=index,cand=f,cand_mask=m,
            critic_state=np.concatenate((cs,a.noise.copy())),policy_mask=1.)
    from train_gaussian_pilot_v41 import validate_buffer
    check=validate_buffer(w,a,b,'gaussian_joint')
    before={k:v.detach().clone() for k,v in a.actor.state_dict().items()}
    metrics=a.update(b)
    assert all(np.isfinite(v) for v in metrics.values())
    assert any(not torch.equal(before[k],v) for k,v in a.actor.state_dict().items() if k.startswith('rule.'))
    assert any(not torch.equal(before[k],v) for k,v in a.actor.state_dict().items() if k.startswith(('score.','embed.','state_query.')))
    assert all(bool(torch.isfinite(v).all()) for v in a.actor.parameters())
    c.atomic(c.STAGE/'preflight/policy_checks.json',dict(status='passed',paired_initial_numeric_state_and_RNG_equal=True,
        joint_logp_factorization=True,Gaussian_score_gradient_analytical=True,cached_latent_detached_in_conditional=True,
        residual_gradient_present=True,masked_candidates_zero_probability=True,uniform_floor=True,forced_machine_delta=True,
        cached_sampling_logp_checks=cached_checks,mean_inference_exact_baseline=True,native_forced_update_actor_critic_Adam_PopArt_exact=True,
        nonforced_joint_update_finite_and_both_branches_changed=True,synthetic_buffer_density_check=check,
        additional_environment_episodes=0,synthetic_machine_actor_steps=3,synthetic_machine_critic_steps=3,
        plan_sha256=c.sha(c.STAGE/'plan.json')))
    print('all joint-machine policy gates passed; no physical training episodes used',flush=True)


if __name__=='__main__':run()
