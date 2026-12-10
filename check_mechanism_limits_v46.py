"""Supplementary epsilon-exact checks and formal Gaussian decoder geometry."""
import argparse
import copy
import json
import math
import subprocess

import mechanism_audit_v46 as c
import fit_conditional_baseline_v45 as f

torch,np=f.torch,f.np
ORIGINAL_STAGE=c.ROOT/'experiments/long_training_diagnosis_20261116'


def register():
    c.verify();assert not (c.STAGE/'supplement_plan.json').exists()
    refs={}
    for seed in [90,91,92]:
        for n in ['snapshots.json','replay.json']:
            p=ORIGINAL_STAGE/'diagnosis/main/pickup_prefix'/f'seed_{seed}'/n;refs[str(p)]=c.sha(p)
    p=ORIGINAL_STAGE/'rank_probe_results.json';refs[str(p)]=c.sha(p)
    plan=dict(purpose='explain failed strict inverse-scale check using the actual epsilon; separately check formal Gaussian priority-adjustment geometry',
        reason='strict 1/c approximation failed on small two-candidate gradients while probabilities remained invariant; retain this failed check',
        frozen_refs=refs,source_sha256=c.sha(__file__),main_plan_sha256=c.sha(c.STAGE/'plan.json'),
        epsilon_check='all2304 original probe states, scale0.1/1/10; analytic categorical-mixture derivative uses actual fixed epsilon1e-12, every state retained; report errors and 2-vs-3 normalization strata',
        formal_check='all864 saved formal main task/machine/agv snapshots of seeds90/91/92 from original v26; no new rollout/model load',
        geometry='for normalized PDR term in[0,1], adjustment coefficient5 excludes any valid candidate whose adjustment priority is more than0.2 below the maximum; compute candidate support upper bounds for original5 vs diagnostic1, verify actual task/agv choice within original bound',
        scope='post-hoc computational derivation; support upper bound is not an executable policy or TTC effect; Gaussian Normal.log_prob has no derivative through candidate decode',
        new_simulation_episodes=0,optimizer_steps=0)
    c.atomic(c.STAGE/'supplement_plan.json',plan)
    folder=c.STAGE/'supplement_source';folder.mkdir()
    (folder/'check_mechanism_limits_v46.py').write_bytes(c.ROOT.joinpath('check_mechanism_limits_v46.py').read_bytes())
    subprocess.run(['git','-C',str(c.STAGE),'add','supplement_plan.json','supplement_source'],check=True)
    subprocess.run(['git','-C',str(c.STAGE),'commit','--quiet','-m','research(protocol): epsilon-exact derivative and formal decoder support limits'],check=True)


def verify():
    c.verify();p=c.read(c.STAGE/'supplement_plan.json')
    assert c.sha(__file__)==c.sha(c.STAGE/'supplement_source/check_mechanism_limits_v46.py')==p['source_sha256']
    for n,d in p['frozen_refs'].items():assert c.sha(n)==d,n
    return p


def run():
    verify();torch.set_num_threads(1);errors=[]
    for seed in c.old.SEEDS:
        w,agents,*_=f.collection.context(seed);agent=agents['machine'];actor=copy.deepcopy(agent.actor).double()
        jobs={j['key']:j for j in c.read(c.old.STAGE/'plan.json')['jobs']}
        for key in sorted({r['job'] for r in c.read(c.STAGE/f'probes_seed_{seed}.json')['rows']}):
            d=f.load_job(jobs[key])
            for ix in d['probe_indices']:
                state=torch.tensor(d['states'][ix],dtype=torch.float64)[None]
                features=torch.tensor(d['candidate_features'][ix],dtype=torch.float64)[None]
                mask=torch.tensor(d['candidate_masks'][ix],dtype=torch.float64)[None]
                raw=actor(state)[0].detach();index=int(d['action_indices'][ix]);P=features[0,:,:3].numpy();valid=(mask[0].numpy()>0);norm=(mask[0].numpy()!=0)
                for scale in [.1,1.,10.]:
                    leaf=raw.clone();leaf[:,:3]*=scale;leaf.requires_grad_()
                    native=torch.distributions.Categorical(logits=f.probe_logits(actor,leaf,features,mask,agent.logit_scale))
                    gradient=torch.autograd.grad(native.log_prob(torch.tensor([index])).sum(),leaf)[0][0,:3].detach().numpy()
                    with torch.no_grad():
                        prior=f.collection.policy.base.ORIGINAL_LOGITS('machine',leaf[:,:3],features,mask,agent.logit_scale)
                        ss=prior+actor.residual(leaf[:,3:],features,mask)
                        soft=torch.softmax(ss.masked_fill(mask<=0,f.collection.policy.base.tm.MASKNEG),-1)[0].numpy()
                    weights=leaf[0,:3].detach().numpy();x=P@weights;ids=np.flatnonzero(norm)
                    lo=int(ids[np.argmin(x[norm])]);hi=int(ids[np.argmax(x[norm])]);span=float(x[hi]-x[lo]);J=np.zeros_like(P)
                    if span>=1e-6:J=((P-P[lo])*(span+1e-12)-(x-x[lo])[:,None]*(P[hi]-P[lo]))/(span+1e-12)**2
                    mix=f.collection.policy.base.UNIFORM_MIX
                    alpha=(1-mix)*soft[index]/((1-mix)*soft[index]+mix/valid.sum())
                    indicator=np.zeros(len(soft));indicator[index]=1
                    analytic=alpha*((indicator-soft)@J)*agent.logit_scale
                    error=float(np.linalg.norm(gradient-analytic)/max(1.,np.linalg.norm(gradient)))
                    assert error<1e-6,(seed,key,int(ix),scale,error)
                    errors.append(dict(seed=seed,job=key,probe=int(ix),normalization_candidates=int(norm.sum()),scale=scale,error=error))
        print('epsilon-exact',seed,flush=True)
    geometry=[]
    for seed in [90,91,92]:
        folder=ORIGINAL_STAGE/'diagnosis/main/pickup_prefix'/f'seed_{seed}'
        snaps=c.read(folder/'snapshots.json')['rows']
        replays=c.read(folder/'replay.json')['rows']
        assert len(snaps)==len(replays)
        for snap,replay in zip(snaps,replays):
            role=snap['role'];features=np.asarray(snap['features']);valid=np.asarray(snap['mask'])>0
            assert role==replay['role']
            if role not in ['task','agv']:continue
            adj=features[:,-1];best=float(adj[valid].max())
            support5=valid & (5*(best-adj)<=1+2e-6)
            support1=valid & ((best-adj)<=1+2e-6)
            assert support5[int(snap['choice'])]
            for mode,out in replay['outputs'].items():assert support5[out['choice']]
            geometry.append(dict(seed=seed,role=role,origin=snap['origin_epoch'],valid=int(valid.sum()),
                support_upper5=int(support5.sum()),support_upper1=int(support1.sum()),sole_candidate5=int(support5.sum())==1))
    support=[]
    for role in ['task','agv']:
        rr=[r for r in geometry if r['role']==role]
        support.append(dict(role=role,snapshots=len(rr),mean_candidates=float(np.mean([r['valid'] for r in rr])),
            mean_support_upper5=float(np.mean([r['support_upper5'] for r in rr])),
            mean_support_upper1=float(np.mean([r['support_upper1'] for r in rr])),
            sole_support5_rate=float(np.mean([r['sole_candidate5'] for r in rr])),
            mean_excluded_fraction=float(np.mean([1-r['support_upper5']/r['valid'] for r in rr]))))
    result=dict(status='verified_complete',epsilon_derivative_checks=len(errors),max_epsilon_exact_error=max(r['error'] for r in errors),
        strict_zero_epsilon_inverse_scale_check_remains_failed=True,epsilon_explanation='fixed epsilon leaves O(epsilon/span^2) endpoint derivatives; pure1/c approximation need not hold for nearly-zero two-point derivatives',
        formal_support=support,formal_geometry_rows=geometry,new_simulation_episodes=0,optimizer_steps=0,
        gaussian_negative_control='Normal.log_prob score is with respect to sampled weights, not derivative through candidate normalization; formal support bound concerns forward action geometry only')
    c.atomic(c.STAGE/'supplement_results.json',result);verify()
    print(json.dumps({k:result[k] for k in ['max_epsilon_exact_error','formal_support']},ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['register','run']);args=parser.parse_args()
    globals()[args.command]()
