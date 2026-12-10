"""Common-state action distributions at early/late fault checkpoints."""
import copy
import numpy as np
import torch
import diagnose_v8_breakdown_ms as d

def main():
    d.runner.ex.prepare();d.configure('breakdown',dict(jnew=100,Ag=.025))
    model=d.V8/'results/breakdown/seed_50/checkpoints'
    early,_=d.load_agents(str(model/'ep_100'));en=copy.deepcopy(d.sa.state_norm_state_dict())
    late,_=d.load_agents(str(model/'ep_2000'));ln=copy.deepcopy(d.sa.state_norm_state_dict())
    original=d.tm.PPOAgent.act;norm_call=d.sa.RunningNorm.__call__
    raw_states={};stats=[];rng=np.random.default_rng(2026110201)
    def capture(self,x):
        for role,norm in d.sa._NORMS.items():
            if norm is self:raw_states[role]=np.asarray(x).copy();break
        return norm_call(self,x)
    d.sa.RunningNorm.__call__=capture
    tick={role:0 for role in early}
    def act(self,state,feats,deterministic=False,mask=None,critic_state=None):
        result=original(self,state,feats,deterministic,mask,critic_state)
        role=self.name;tick[role]+=1
        if tick[role]%20:return result
        raw_state=raw_states[role]
        row=dict(role=role,candidates=len(feats),available=int(np.sum(np.asarray(mask)>0)) if mask is not None else len(feats),conditions={})
        noise=rng.normal(size=(128,d.sa.CAND_PDR_K[role])).astype(np.float32)
        for label,agent,norms in [('early',early[role],en),('late',late[role],ln),('late_actor_early_norm',late[role],en)]:
            n=norms[role]
            obs=np.clip((raw_state-n['mean'].astype(np.float32))/np.sqrt(n['var'].astype(np.float32)+1e-4),-8,8).astype(np.float32)
            with torch.no_grad():
                mean,std=agent.actor(torch.from_numpy(obs).unsqueeze(0));assert torch.all(std==1)
                f,m=agent._feats_tensor(feats,mask)
                logits=d.tm.candidate_logits(role,mean,f,m,1.)
                chosen=int(logits.argmax(-1).item())
                samples=mean+torch.from_numpy(noise)
                sampled=d.tm.candidate_logits(role,samples,f.expand(128,-1,-1),m.expand(128,-1),1.).argmax(-1).numpy()
            probs=np.bincount(sampled,minlength=len(feats))/128
            entropy=-float(np.sum(probs[probs>0]*np.log(probs[probs>0])))
            row['conditions'][label]=dict(chosen=chosen,raw_mean=mean[0].numpy().tolist(),
                entropy=entropy,greedy_probability=float(probs[chosen]),raw_l2=float(torch.linalg.vector_norm(mean)))
        stats.append(row)
        return result
    d.tm.PPOAgent.act=act;d.tm.ShopEnv=d.TraceEnv
    try:
        for ag in (.025,.05):
            for j in (100,150,200):
                d.configure('breakdown',dict(jnew=j,Ag=ag));d.sa.load_state_norm(en);d.sa.set_norm_training(False)
                r=d.tm.collect_episode(early['task'],early['machine'],early['agv'],seed=62001,training=False,collect=False)
                assert r[-1]['done']
                matching=[x for x in d.read(d.STAGE/'diagnosis_results.json')['rows'] if x['job'].get('label')=='v8_ep100' and x['job']['group']=='breakdown' and x['job']['instance_seed']==62001 and x['job']['case']==dict(jnew=j,Ag=ag)]
                np.testing.assert_allclose(r[0],matching[0]['result']['ttc'],rtol=0,atol=1e-7)
                print(f'common-state distributions Ag={ag} Jnew={j} complete',flush=True)
    finally:d.tm.PPOAgent.act=original;d.sa.RunningNorm.__call__=norm_call
    summary={}
    for role in early:
        a=[x for x in stats if x['role']==role]
        summary[role]=dict(states=len(a),changed_fraction=float(np.mean([x['conditions']['early']['chosen']!=x['conditions']['late']['chosen'] for x in a])),
            conditions={label:{key:float(np.mean([x['conditions'][label][key] for x in a])) for key in ('entropy','greedy_probability','raw_l2')}
                        for label in ('early','late','late_actor_early_norm')})
    d.atomic(d.STAGE/'policy_drift_results.json',dict(status='complete',schedules=6,sample_stride=20,gaussian_samples_per_state=128,
        same_state_comparison=True,baseline_schedule_unchanged=True,summary=summary,rows=stats,
        scope='Common states from six ep100 trajectories; empirical decoded exploration under fixed sigma=1; not additional training'))
    print(summary,flush=True)

if __name__=='__main__':main()
