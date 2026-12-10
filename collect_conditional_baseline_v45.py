"""Observe inputs before machine sampling; labels are attached after the episode."""
import argparse
import copy
import inspect
import random
import time
from types import MethodType

import conditional_baseline_v45 as c
import joint_machine_policy_v41 as policy
import train_candidate_v32 as driver
from check_candidate_v32 import equal

torch, np = policy.torch, policy.np


def feature_vector(state, critic_state, candidates, mask, probabilities, value):
    """Allowlisted upstream arrays only. No environment, chosen action, or label."""
    state=np.asarray(state,dtype=np.float64)
    critic_state=np.asarray(critic_state,dtype=np.float64)
    candidates=np.asarray(candidates,dtype=np.float64)
    mask=np.asarray(mask)
    probabilities=np.asarray(probabilities,dtype=np.float64)[mask>0]
    probabilities=probabilities/probabilities.sum()
    parts=[state,critic_state]
    for valid in (mask>0,mask!=0):
        f=candidates[valid]
        parts.extend([f.min(0),f.max(0),f.mean(0),f.std(0)])
    parts.append(np.asarray([(mask>0).sum(),(mask!=0).sum(),
        -np.sum(probabilities*np.log(np.maximum(probabilities,1e-30))),
        np.sum(probabilities**2),probabilities.max(),probabilities.min(),probabilities.std(),float(value)/10000.]))
    out=np.concatenate(parts).astype(np.float32)
    assert np.isfinite(out).all() and out.shape==(87,),out.shape
    return out


def context(seed):
    w,agents,_,episode,prepare=policy.setup('baseline',seed)
    source=torch.load(c.OLD/'capture'/f'seed_{seed}'/'frozen_policy.pth',map_location='cpu',weights_only=False)
    driver.restore(w,agents,source);prepare()
    return w,agents,episode,prepare,source


def native_distribution(agent,state,features,mask):
    with torch.no_grad():
        raw=agent.actor(torch.as_tensor(state,dtype=torch.float32)[None])[0]
        f,m=agent._feats_tensor(features,mask)
        return torch.distributions.Categorical(logits=policy.base.logits('machine',raw,f,m,agent.logit_scale))


def reference_coordinates(seed):
    d=c.read(c.V44/'descriptors'/f'seed_{seed}_state_0'/'descriptor.json')
    return dict(center=d['scale']*d['normalization_mean_scaled'],scale=d['raw_advantage_scale'])


def independent_gae(rewards,values,dones):
    output=np.zeros(len(rewards),dtype=np.float64)
    following=0.
    for i in range(len(output)-1,-1,-1):
        nonterminal=1.-float(dones[i])
        next_value=float(values[i+1]) if i+1<len(output) else 0.
        delta=float(rewards[i])+.99*next_value*nonterminal-float(values[i])
        following=delta+.99*.95*nonterminal*following
        output[i]=following
    return output


def collect(seed, limit=None):
    plan=c.verify();torch.set_num_threads(1)
    w,agents,episode,prepare,source=context(seed)
    dest=c.STAGE/'data'/f'seed_{seed}';dest.mkdir(parents=True,exist_ok=True)
    source_agents=copy.deepcopy(driver.capture(w,agents)['agents'])
    selected_jobs=[j for j in plan['jobs'] if j['seed']==seed]
    count=0
    for job in selected_jobs:
        path=dest/(job['key']+'.npz');receipt=path.with_suffix('.json')
        if path.exists() and receipt.exists():
            assert c.sha(path)==c.read(receipt)['data_sha256'];count+=1
            continue
        started=time.perf_counter()
        rng_seed=45000000+seed*100000+job['case_index']*1000+job['instance']
        def reset():
            driver.restore(w,agents,source);prepare()
            torch.manual_seed(rng_seed);np.random.seed(rng_seed);random.seed(rng_seed)
        reset()
        is_control=seed==410 and job['key']==c.job_key(410,0,145001)
        bare=None
        if is_control:
            bare=episode(agents,job['case'],job['instance'],training=True,collect=True)
            bare_norm=copy.deepcopy(w.sa.state_norm_state_dict());bare_rng=driver.rng(w)
            reset()
        rows=[];original=agents['machine'].act
        def observe(agent,state,feats,deterministic=False,mask=None,critic_state=None):
            frame=inspect.currentframe().f_back
            assert frame.f_code is w.tm.collect_episode.__code__
            index=int(frame.f_locals['decisions']);del frame
            m=np.asarray(mask)
            if (m>0).sum()>=2:
                rng_before=torch.get_rng_state().clone()
                dist=native_distribution(agent,state,feats,mask)
                probabilities=dist.probs[0].detach().numpy().copy()
                value=agent.value_only(critic_state)
                x=feature_vector(state,critic_state,feats,mask,probabilities,value)
                assert torch.equal(rng_before,torch.get_rng_state())
                # Selection and all downstream AGV information still do not exist here.
                row=dict(index=index,x=x,state=np.asarray(state).copy(),critic=np.asarray(critic_state).copy(),
                         features=np.asarray(feats).copy(),mask=m.copy(),probabilities=probabilities,value=float(value))
                rows.append(row)
            return original(state,feats,deterministic,mask,critic_state)
        agents['machine'].act=MethodType(observe,agents['machine'])
        try:
            result=episode(agents,job['case'],job['instance'],training=True,collect=True)
        finally:
            agents['machine'].act=original
        assert result[-1]['done'] and result[1]>0 and len(rows)>=32
        if bare is not None:
            equal([vars(b) for b in bare[2:5]],[vars(b) for b in result[2:5]],torch,np)
            assert bare[0:2]==result[0:2]
            equal(bare_norm,w.sa.state_norm_state_dict(),torch,np)
            equal(bare_rng,driver.rng(w),torch,np)
            c.atomic(c.STAGE/'observer_control.json',dict(status='passed',full_buffers_RMS_RNG_exact=True,
                extra_physical_episodes=1,RL_optimizer_steps=0,key=job['key']))
        equal(source_agents,driver.capture(w,agents)['agents'],torch,np)
        b=result[3]
        raw_gae=w.tm.compute_gae(b.rewards,b.values,b.dones,.99,.95)[0]
        independent=independent_gae(b.rewards,b.values,b.dones)
        np.testing.assert_allclose(raw_gae,independent,rtol=0,atol=1e-7)
        sampling=np.random.default_rng(450000000+seed*100000+job['case_index']*1000+job['instance'])
        chosen=np.sort(sampling.choice(len(rows),min(256,len(rows)),replace=False))
        kept=[rows[int(i)] for i in chosen]
        probes=np.sort(sampling.choice(len(kept),32,replace=False))
        features=np.zeros((len(kept),3,4),np.float32);masks=np.zeros((len(kept),3),np.float32)
        probs=np.zeros((len(kept),3),np.float32)
        errors=[];permutation_errors=[]
        for i,row in enumerate(kept):
            bi=row['index'];n=len(row['mask'])
            assert n<=3 and b.policy_masks[bi]>0
            np.testing.assert_array_equal(row['state'],b.states[bi])
            np.testing.assert_array_equal(row['features'],b.cands[bi])
            assert abs(row['value']-b.values[bi])<1e-7
            errors.append(abs(np.log(row['probabilities'][b.act_idx[bi]])-b.log_probs[bi]))
            features[i,:n]=row['features'];masks[i,:n]=row['mask'];probs[i,:n]=row['probabilities']
            order=np.arange(n)[::-1]
            perm=feature_vector(row['state'],row['critic'],row['features'][order],row['mask'][order],row['probabilities'][order],row['value'])
            permutation_errors.append(float(np.max(np.abs(perm-row['x']))))
        assert max(errors)<1e-4 and max(permutation_errors)<1e-5
        ids=np.array([r['index'] for r in kept])
        coords=reference_coordinates(seed)
        y=raw_gae[ids]
        z=(y-coords['center'])/coords['scale']
        np.testing.assert_allclose(z-(y-coords['center'])/coords['scale'],0,atol=1e-12)
        payload=dict(x=np.stack([r['x'] for r in kept]),y=y,z=z,transition_indices=ids,
            states=np.stack([r['state'] for r in kept]),critic_states=np.stack([r['critic'] for r in kept]),
            candidate_features=features,candidate_masks=masks,probabilities=probs,
            action_indices=np.asarray(b.act_idx,dtype=np.int64)[ids],log_probs=np.asarray(b.log_probs)[ids],
            probe_indices=probes,rewards=np.asarray(b.rewards),values=np.asarray(b.values),dones=np.asarray(b.dones),
            reference_center=np.array(coords['center']),reference_scale=np.array(coords['scale']))
        temp=path.with_name(path.stem+'.next.npz');np.savez_compressed(temp,**payload);temp.replace(path)
        c.atomic(receipt,dict(status='complete',**job,rows=len(kept),available_rows=len(rows),score_probes=32,
            decisions=result[1],ttc=result[0],reward=result[-1]['reward_total'],fingerprint=result[-1]['workload_fingerprint'],
            feature_dimension=87,pre_machine_capture=True,permutation_max_error=max(permutation_errors),
            native_logp_max_error=float(max(errors)),independent_GAE_max_error=float(np.max(np.abs(raw_gae-independent))),
            all_network_optimizer_PopArt_noise_unchanged=True,RL_optimizer_steps=0,
            data_sha256=c.sha(path),plan_sha256=c.sha(c.STAGE/'plan.json'),wall_seconds=time.perf_counter()-started))
        count+=1
        c.atomic(dest/'progress.json',dict(status='running',completed=count,total=len(selected_jobs),last_key=job['key']))
        print(seed,count,'/',len(selected_jobs),job['key'],f'{time.perf_counter()-started:.1f}s',flush=True)
        if limit is not None and count>=limit:return
    c.verify()
    c.atomic(dest/'complete.json',dict(status='complete',episodes=count,rows=sum(c.read(p)['rows'] for p in dest.glob('s*.json')),
        source_policy_sha256=c.sha(c.OLD/'capture'/f'seed_{seed}'/'frozen_policy.pth'),RL_optimizer_steps=0))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,choices=c.SEEDS,required=True);parser.add_argument('--limit',type=int)
    args=parser.parse_args();collect(args.seed,args.limit)
