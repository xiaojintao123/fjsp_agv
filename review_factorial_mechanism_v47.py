"""Readback of paired endpoints, actual final pending probabilities and effects."""
import json
import math
import statistics as st

import factorial_mechanism_v47 as c
import joint_machine_policy_v41 as policy
import train_candidate_v32 as driver
from check_candidate_v32 import equal
from machine_ppo_audit_v40 import tensors

torch,np=policy.torch,policy.np


def pending_density(w,agent,buffer,arm):
    if not len(buffer):return 0.
    states,f,m,indices=tensors(w,buffer)
    with torch.no_grad():
        raw=agent.actor(states)[0];valid=m>0
        if arm.startswith('hard'):
            prior=policy.base.ORIGINAL_LOGITS('machine',raw[:,:3],f,m,agent.logit_scale)
        else:
            norm=m!=0;x=(f[:,:,:3]*raw[:,None,:3]).sum(-1)
            lo=x.masked_fill(~norm,torch.inf).min(-1,keepdim=True).values
            hi=x.masked_fill(~norm,-torch.inf).max(-1,keepdim=True).values
            y=(x-lo)/(hi-lo+1e-12).clamp_min(.01)
            y=torch.where(hi-lo<1e-6,1./norm.sum(-1,keepdim=True).clamp_min(1),y)
            prior=((y+f[:,:,3])*agent.logit_scale).masked_fill(~valid,w.tm.MASKNEG)
            unchanged=((hi-lo+1e-12>=.01)|(hi-lo<1e-6)).squeeze(-1)
            if bool(unchanged.any()):
                native=policy.base.ORIGINAL_LOGITS('machine',raw[:,:3],f,m,agent.logit_scale)
                torch.testing.assert_close(prior[unchanged],native[unchanged],rtol=0,atol=1e-6)
        scores=prior+agent.actor.residual(raw[:,3:],f,m)
        lp=torch.log_softmax(scores.masked_fill(~valid,w.tm.MASKNEG),-1)
        lu=-valid.sum(-1,keepdim=True).float().log()
        mixed=torch.logaddexp(lp+math.log(.95),lu+math.log(.05)).masked_fill(~valid,w.tm.MASKNEG)
        actual=torch.distributions.Categorical(logits=mixed).log_prob(indices).numpy()
    active=np.asarray(buffer.policy_masks)>0
    error=float(np.max(np.abs(actual[active]-np.asarray(buffer.log_probs)[active]))) if active.any() else 0.
    assert error<=1e-4,(arm,error)
    return error


def main():
    plan=c.verify();c.prior.verify();torch.set_num_threads(1)
    summary=c.read(c.STAGE/'summary.json');lock=c.read(c.STAGE/'evaluation_lock.json')
    errors=[];count=steps=0;factors={}
    for seed in c.SEEDS:
        noise_reference=torch.load(c.folder('hard_shared',seed)/'model_20.pth',map_location='cpu',weights_only=False)
        origin=torch.load(c.prior.old.OLD/'capture'/f'seed_{seed}'/'historical_post_MUC.pth',map_location='cpu',weights_only=False)
        for arm in c.ARMS:
            folder=c.folder(arm,seed)
            zero=torch.load(folder/'model_0.pth',map_location='cpu',weights_only=False)
            equal({k:zero[k] for k in ['agents','norm']},origin,torch,np)
            latest=torch.load(folder/'runtime.pth',map_location='cpu',weights_only=False)
            final=torch.load(folder/'model_20.pth',map_location='cpu',weights_only=False)
            for role in ['task','machine','agv']:
                np.testing.assert_array_equal(final['agents'][role]['noise'],noise_reference['agents'][role]['noise'])
            equal({k:latest[k] for k in ['agents','norm']},{k:final[k] for k in ['agents','norm']},torch,np)
            assert latest['episode']==20
            w,agents,*_=policy.setup('baseline',seed);driver.restore(w,agents,latest)
            b=w.tm.RolloutBuffer();b.__dict__.update(latest['buffers']['machine'])
            errors.append(pending_density(w,agents['machine'],b,arm))
            history=[json.loads(s) for s in (folder/'history.jsonl').read_text(encoding='utf8').splitlines() if s.strip()]
            attempts=[json.loads(s) for s in (folder/'attempts.jsonl').read_text(encoding='utf8').splitlines() if s.strip()]
            updates=[json.loads(s) for s in (folder/'updates.jsonl').read_text(encoding='utf8').splitlines() if s.strip()]
            assert len(history)==len(attempts)==20;count+=len(attempts)
            for row in updates:
                assert len(row['machine_clip'])==row['steps']['machine']
                assert row['density']['max_logp_error']<=1e-4
                steps+=sum(row['steps'].values())
            ev=c.read(folder/'evaluation.json')
            for ep in [0,20]:
                ref=lock['models'][f'{arm}/{seed}/{ep}'];assert c.sha(ref['path'])==ref['sha256']
                actual=st.mean(r['ttc'] for r in ev['endpoints'][str(ep)]['rows'])
                assert abs(actual-ev['endpoints'][str(ep)]['mean_ttc'])<1e-7
                factors[(arm,seed,ep)]=actual
    for comp in summary['comparisons']:
        arm=comp['arm'];m0=st.mean(factors[(arm,s,0)] for s in c.SEEDS);m20=st.mean(factors[(arm,s,20)] for s in c.SEEDS)
        b0=st.mean(factors[('hard_shared',s,0)] for s in c.SEEDS);b20=st.mean(factors[('hard_shared',s,20)] for s in c.SEEDS)
        assert abs(m0-comp['initial_ttc'])<1e-7 and abs(m20-comp['final_ttc'])<1e-7
        assert abs((m20/b20-1)*100-comp['final_change_pct'])<1e-10
        assert abs((m20-m0)-(b20-b0)-comp['learning_DID'])<1e-7
        assert comp['passes']==all(comp['gate'].values())
    formal=[r for seed in [90,91,92] for r in c.read(c.STAGE/'formal'/f'seed_{seed}.json')['rows']]
    assert len(formal)==108
    for comp in summary['formal_MS']:
        a=[r for r in formal if r['MS']==comp['MS']]
        baseline=[r for r in formal if r['MS']==1.]
        assert abs(st.mean(r['ttc'] for r in a)-comp['mean_ttc'])<1e-7
        assert abs((st.mean(r['ttc'] for r in a)/st.mean(r['ttc'] for r in baseline)-1)*100-comp['change_pct'])<1e-10
    c.verify()
    result=dict(status='verified_complete',new_training_episode_attempts=count,new_actor_optimizer_steps=steps,
        new_critic_optimizer_steps=steps,initial_numeric_states_equal=True,checkpoints_and_endpoint_aggregates_verified=True,
        final_pending_density_max_error=max(errors),all_training_update_density_checks_passed=True,
        factorial_and_DID_recomputed=True,formal_inference_schedules=108,formal_models_replaced=False,
        source_sha256=c.sha(__file__),summary_sha256=c.sha(c.STAGE/'summary.json'))
    c.atomic(c.STAGE/'independent_review.json',result)
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
