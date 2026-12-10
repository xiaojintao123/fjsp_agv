"""No-training task/machine crossovers, MS interventions and policy-drift probes.

Every source uses its OWN saved normalizers. Inference uses the exact frozen
actor and decoder functions; critics and the inactive admission head are omitted.
Both endpoint schedules must match the previous independently verified results.
"""
from pathlib import Path
import argparse, copy, hashlib, math, time
from collections import Counter, defaultdict
import numpy as np
import torch
import diagnose_v8_breakdown_ms as d

OUT = d.ROOT/'experiments/lowlevel_diagnosis_20261103'
PRIOR = d.ROOT/'experiments/lei_mechanism_audit_20261103'
FAMILIES = ('nominal','breakdown','rework','transport')
BASE_ARMS = ('MM','LM','ML','LL','MM_ms_off','LM_ms_off')
DRIFT_ARMS = ('late_task','late_machine','late_both','late_norm_only')
MAIN_LOGITS = d.tm.candidate_logits

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

class Policy:
    def __init__(self, label, agents, norms, decoder):
        self.label, self.agents, self.norms, self.decoder = label, agents, norms, decoder
        self.before = copy.deepcopy({k:v.state_dict() for k,v in norms.items()})
    def check(self):
        for role, norm in self.norms.items():
            assert not norm.training
            for key,value in norm.state_dict().items():
                np.testing.assert_array_equal(value, self.before[role][key])
    def state(self, role, env, gs, task=None):
        d.sa._NORMS = self.norms
        if role == 'task':
            return d.sa.build_task_state(env, gs)
        return d.sa.build_machine_state(env, task, gs)
    def scores(self, role, raw, feats, mask, ms_off=False):
        f = torch.as_tensor(feats, dtype=torch.float32).unsqueeze(0)
        if self.decoder == 'Lei' and role == 'machine':
            f = f[:,:,:3]
        m = torch.as_tensor(mask, dtype=torch.float32).unsqueeze(0)
        if self.decoder == 'Lei':
            return ((self.agents[role].actor.embed(f)*raw.unsqueeze(1)).sum(-1)/math.sqrt(32)).masked_fill(m<=0,d.tm.MASKNEG)
        d.sa.set_ablations(('ms',) if ms_off else ())
        try:
            return MAIN_LOGITS(role, raw, f, m, 1.)
        finally:
            d.sa.set_ablations(())
    @torch.no_grad()
    def infer(self, role, env, gs, feats, mask, task=None, ms_off=False):
        obs = self.state(role, env, gs, task)
        raw,std = self.agents[role].actor(torch.from_numpy(obs).unsqueeze(0))
        assert bool(torch.all(std == 1))
        scores = self.scores(role, raw, feats, mask, ms_off)
        return int(scores.argmax(-1).item()), raw, scores[0].numpy(), obs

def load(family):
    from run_drl_comparison_v8 import verify
    from evaluate_drl_comparison_v8 import hash_path, load_ppo
    verify();d.runner.ex.prepare()
    base = d.V8/'results'/family/'seed_50'
    original = d.read(d.V8/'results'/family/'results.json')
    d.configure(family,original['cases'][0]);d.sa._NORMS.clear()
    agents,_ = d.load_agents(str(base/'best'))
    policies = {'M':Policy('M',agents,copy.deepcopy(d.sa._NORMS),'main')}
    hashes = {'main_best':hash_path(base/'best')}
    best = d.read(base/'best/caliber.json')['BEST_EPISODE']
    paths = {'main_best':base/'best'}
    if best != 2000:
        path = base/'checkpoints/ep_2000'
        agents,_ = d.load_agents(str(path))
        policies['Z'] = Policy('Z',agents,copy.deepcopy(d.sa._NORMS),'main')
        policies['N'] = Policy('N',policies['M'].agents,copy.deepcopy(policies['Z'].norms),'main')
        policies['A'] = Policy('A',policies['Z'].agents,copy.deepcopy(policies['M'].norms),'main')
        paths['main_last'] = path;hashes['main_last'] = hash_path(path)
    # All main checkpoints are loaded before the Lei adapter changes module globals.
    path = d.STAGE/'comparison/Lei'/family/'seed_50/best'
    adapter,agents,_ = load_ppo('Lei',path)
    policies['L'] = Policy('L',agents,copy.deepcopy(d.sa._NORMS),'Lei')
    paths['Lei_best'] = path;hashes['Lei_best'] = hash_path(path)
    for policy in policies.values():
        for norm in policy.norms.values():norm.training=False
    return policies, original, hashes, paths, best

def sources(arm):
    return {'MM':('M','M'), 'LM':('L','M'), 'ML':('M','L'), 'LL':('L','L'),
        'MM_ms_off':('M','M'), 'LM_ms_off':('L','M'),
        'late_task':('Z','M'), 'late_machine':('M','Z'),
        'late_both':('Z','Z'), 'late_norm_only':('N','N')}[arm]

def entropy(probs):
    p=np.asarray(probs);p=p[p>0]
    return -float(np.sum(p*np.log(p)))

@torch.no_grad()
def probe(policies, role, env, gs, feats, mask, task, rng, decision):
    valid=np.flatnonzero(np.asarray(mask)>0)
    row=dict(role=role,decision=decision,candidates=len(feats),valid=len(valid),conditions={})
    noise=rng.normal(size=(128,d.sa.CAND_PDR_K[role])).astype(np.float32)
    for name in ('M','L','Z','A','N'):
        if name not in policies:continue
        p=policies[name]
        choice,raw,scores,obs=p.infer(role,env,gs,feats,mask,task)
        if p.decoder=='main':
            draws=p.scores(role,raw+torch.from_numpy(noise),feats,mask).argmax(-1).numpy()
            probs=np.bincount(draws,minlength=len(feats))/128
        else:
            probs=torch.softmax(torch.from_numpy(scores),dim=0).numpy()
        row['conditions'][name]=dict(choice=choice,raw_l2=float(torch.linalg.vector_norm(raw)),
            entropy=entropy(probs),normalized_entropy=entropy(probs)/math.log(len(valid)),
            greedy_probability=float(probs[choice]),clip_fraction=float(np.mean(np.abs(obs)>=7.9999)))
        if name=='M' and role=='machine':
            for scale in (2.,4.):
                scores2=p.scores(role,raw*scale,feats,mask)
                idx=int(scores2.argmax(-1).item())
                draws2=p.scores(role,raw*scale+torch.from_numpy(noise),feats,mask).argmax(-1).numpy()
                probs2=np.bincount(draws2,minlength=len(feats))/128
                row['conditions'][f'M_scale_{int(scale)}']=dict(choice=idx,
                    same_greedy=idx==choice,entropy=entropy(probs2),
                    normalized_entropy=entropy(probs2)/math.log(len(valid)),greedy_probability=float(probs2[idx]))
            off=p.scores(role,raw,feats,mask,True)[0].numpy()
            off_draws=p.scores(role,raw+torch.from_numpy(noise),feats,mask,True).argmax(-1).numpy()
            off_probs=np.bincount(off_draws,minlength=len(feats))/128
            off_idx=int(np.argmax(off))
            row['conditions']['M_ms_off']=dict(choice=off_idx,entropy=entropy(off_probs),
                normalized_entropy=entropy(off_probs)/math.log(len(valid)),greedy_probability=float(off_probs[off_idx]))
    return row

def static_job(job):
    return [job.arrival_time,job.due_date,job.weight,
        [{k:v for k,v in op.items() if k!='machine_id'} for op in job.operations]]

def episode(policies,family,case,seed,repeat,arm,with_probes=False):
    d.configure(family,case);d.config.EVALUATION_FUZZY_SEED=seed+1000000*repeat
    env=d.TraceEnv(seed=seed);env.reset()
    initial={j.job_id:copy.deepcopy(static_job(j)) for j in list(env.jobs)+list(env.future_jobs)}
    prev_ewt=initial_ewt=d.tm.compute_ewt(env);prev_idle=env.cum_machine_idle_time
    task_source,machine_source=sources(arm)
    tp,mp=policies[task_source],policies[machine_source]
    counts=Counter();sums=defaultdict(float);probes=[]
    rng=np.random.default_rng(2026110300+seed+1000000*repeat)
    decisions=0;reward_sum=0.;env.step()
    while not env.done and decisions<20000:
        assert env._is_decision_point() and env.task_pool
        gs=d.sa.get_global_state(env)
        tc=d.sa.task_candidate_features(env);mask=d.sa.task_candidate_mask(env)
        ti,tw,_,_=tp.infer('task',env,gs,tc,mask)
        assert mask[ti]>0
        task=env.task_pool[ti]
        ready=bool(env._task_ready(task['job'],task))
        counts['task']+=1;counts['ready_task']+=int(ready)
        sums['selected_seat']+=float(tc[ti,5]);sums['selected_bewt']+=float(tc[ti,0])
        valid=np.flatnonzero(mask>0)
        excluded=5*(float(tc[valid,5].max())-tc[valid,5])>1.000001
        counts['task_valid_candidates']+=len(valid);counts['task_candidates_outside_TS_bound']+=int(excluded.sum())
        if with_probes and counts['task']%20==0 and len(valid)>1:
            probes.append(probe(policies,'task',env,gs,tc,mask,None,rng,decisions))
        mid=None
        if task['type']=='to_machine':
            mids,mc=d.sa.machine_candidate_features(env,task)
            mm=np.asarray([1. if env.machine_available(m) else -1. for m in mids],dtype=np.float32)
            mi,mw,_,_=mp.infer('machine',env,gs,mc,mm,task,arm.endswith('ms_off'))
            assert mm[mi]>0
            mid=mids[mi];counts['machine']+=1
            sums['selected_sdpt']+=float(mc[mi,1]);sums['selected_sctm']+=float(mc[mi,2])
            sums['selected_ctm']+=d.sa._machine_ctm(env,env.machines[mid])
            op=task['job'].operations[task['op_idx']]
            sums['selected_own_pt']+=float(op['processing_times'][mid])
            if mp.decoder=='main':
                full=mp.scores('machine',mw,mc,mm)[0].numpy()
                off=mp.scores('machine',mw,mc,mm,True)[0].numpy()
                v=np.flatnonzero(mm>0)
                ties=int(np.sum(full[v]==full[v].max()))
                counts['main_machine']+=1;counts['ms_changes_choice']+=int(np.argmax(full)!=np.argmax(off))
                counts['ms_top_tie']+=int(ties>1);counts['two_valid_machines']+=int(len(v)==2)
                if len(mids)==len(v)==2:
                    opposition=(int(np.argmax(off))!=int(np.argmax(mc[:,2])) and np.ptp(off)>1e-6 and np.ptp(mc[:,2])>.999)
                    counts['two_machine_opposition']+=int(opposition)
                    counts['opposition_tie']+=int(opposition and ties>1)
            if with_probes and counts['machine']%20==0 and np.sum(mm>0)>1:
                probes.append(probe(policies,'machine',env,gs,mc,mm,task,rng,decisions))
        aids,ac=d.sa.agv_candidate_features(env,task)
        aid=aids[int(np.argmax(ac[:,1]))]
        env.step((ti,mid,aid));env.step();decisions+=1
        reward,prev_ewt,prev_idle=d.tm.compute_reward(env,prev_ewt,prev_idle);reward_sum+=reward
    cost=env.finalize()
    assert env.done and len(env.jobs)==len(initial) and all(j.completed and j.location=='finished' for j in env.jobs)
    assert all(static_job(j)==initial[j.job_id] for j in env.jobs)
    independent=sum(j.weight*max(0.,j.completion_time-j.due_date) for j in env.jobs)
    np.testing.assert_allclose(cost,independent,rtol=0,atol=1e-7)
    np.testing.assert_allclose(reward_sum,initial_ewt-d.tm.compute_ewt(env)-d.tm.ALPHA_IDLE*env.cum_machine_idle_time/len(env.machines),rtol=1e-8,atol=1e-5)
    for p in policies.values():p.check()
    return dict(ttc=cost,done=True,independent_ttc=independent,decisions=decisions,
        original_instance_preserved=True,all_physically_finished=True,fingerprint=env.signature,
        makespan=env.current_time,agv_wait=env.agv_wait_total,machine_idle=env.cum_machine_idle_time,
        counts=dict(counts),sums=dict(sums),probes=probes)

def previous(family,arm):
    label='main_scta' if arm=='MM' else 'immediate' if family=='breakdown' else 'immediate_control'
    rows=d.read(PRIOR/family/label/'results.json')['rows']
    return {(r['case_index'],r['seed'],r['repeat']):r for r in rows}

def run(family,arms,preflight=False):
    from run_drl_comparison_v8 import verify
    from evaluate_drl_comparison_v8 import hash_path
    policies,original,hashes,paths,best=load(family)
    drift=[a for a in arms if a in DRIFT_ARMS]
    assert not drift or 'Z' in policies, 'No drift intervention when best is already episode 2000'
    golden={a:previous(family,a) for a in ('MM','LL')}
    for arm in arms:
        dest=(OUT/'preflight' if preflight else OUT)/family/arm
        dest.mkdir(parents=True,exist_ok=True)
        jobs=[(ci,seed,rep) for ci in range(len(original['cases']))
            for seed in original['test_seeds'][:2] for rep in range(original['repetitions'])]
        if preflight:jobs=jobs[:1]
        protocol=dict(family=family,arm=arm,sources=sources(arm),jobs=jobs,
            checkpoints=hashes,best_episode=best,source_hash=sha(__file__),training_episodes_added=0,
            own_saved_normalizers=True,release='immediate',agv='SCTA',
            probes=dict(stride=20,gaussian_samples=128,on_trajectories=['MM','LL']),
            purpose='same-checkpoint diagnosis; no test checkpoint selection or training')
        # JSON canonicalization converts the tuples in jobs/sources to lists.
        import json
        protocol=json.loads(json.dumps(protocol))
        if (dest/'protocol.json').exists():assert d.read(dest/'protocol.json')==protocol
        else:d.atomic(dest/'protocol.json',protocol)
        rows=[];started=time.time()
        for ji,(ci,seed,rep) in enumerate(jobs):
            file=dest/f'case_{ci:02d}_seed_{seed}_repeat_{rep}.json'
            if file.exists():row=d.read(file)
            else:
                result=episode(policies,family,original['cases'][ci],seed,rep,arm,with_probes=arm in ('MM','LL'))
                row=dict(family=family,arm=arm,case_index=ci,case=original['cases'][ci],seed=seed,repeat=rep,**result)
                if arm in golden:
                    reference=golden[arm][(ci,seed,rep)]
                    np.testing.assert_allclose(row['ttc'],reference['ttc'],rtol=0,atol=1e-7)
                    assert row['fingerprint']==reference['fingerprint']
                    row['original_endpoint_matched']=True
                d.atomic(file,row)
            rows.append(row)
            d.atomic(dest/'progress.json',dict(status='running',completed=ji+1,total=len(jobs),seconds=time.time()-started))
            print(f'{family} {arm} {ji+1}/{len(jobs)} TTC={row["ttc"]:.2f}',flush=True)
        verify()
        assert all(hash_path(path)==hashes[k] for k,path in paths.items())
        d.atomic(dest/'results.json',dict(status='complete',protocol=protocol,rows=rows,schedules=len(rows),
            frozen_normalizers=True,formal_core_unchanged=True,training_episodes_added=0))
        d.atomic(dest/'progress.json',dict(status='complete',completed=len(rows),total=len(jobs),seconds=time.time()-started))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--family',choices=FAMILIES,required=True)
    p.add_argument('--arms',nargs='+',choices=BASE_ARMS+DRIFT_ARMS,default=list(BASE_ARMS))
    p.add_argument('--preflight',action='store_true');a=p.parse_args();run(a.family,a.arms,a.preflight)
