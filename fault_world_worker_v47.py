"""Only hidden healthy-machine future timers and future fault RNG are resampled."""
import argparse
import copy
import hashlib
import json
import random
import time
import numpy as np
import torch
import fault_worlds_v47 as c
import baseline_worker_v45 as helper
import scale_fit_v46 as fitting

old=helper.old


def public_signature(w,agents,snapshot):
    norm=copy.deepcopy(w.sa.state_norm_state_dict());rng=old.physical.global_rng(w)
    env=copy.deepcopy(snapshot['env']);env.cfg=w.config;env._attribute_cache.clear()
    w.configure('breakdown',snapshot['case']);w.sa.load_state_norm(snapshot['norm']);w.sa.set_norm_training(False)
    try:
        task=env.task_pool[snapshot['task_index']];gs=w.tm.get_global_state(env)
        ts=w.tm.build_task_state(env,gs);ms=w.tm.build_machine_state(env,task,gs)
        mids,mc=w.tm.machine_candidate_features(env,task)
        mm=np.array([1. if env.machine_available(mid) else -1. for mid in mids],dtype=np.float32)
        aids,ac=w.tm.agv_candidate_features(env,task)
        agv={str(mid):w.tm.build_agv_state(env,task,gs,machine_id=mid).tolist() for mid in mids}
        return dict(time=env.current_time,task_state=ts.tolist(),machine_state=ms.tolist(),
            task_features=np.asarray(w.tm.task_candidate_features(env)).tolist(),task_mask=np.asarray(w.tm.task_candidate_mask(env)).tolist(),
            mids=list(mids),machine_features=np.asarray(mc).tolist(),machine_mask=mm.tolist(),aids=list(aids),agv_features=np.asarray(ac).tolist(),
            conditional_AGV_states=agv,machine_value=agents['machine'].value_only(ts),
            machine_probabilities=old.native_prob(w,agents['machine'],ms,mc,mm).tolist())
    finally:w.sa.load_state_norm(norm);old.physical.restore_rng(w,rng)


def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def prepare(seed):
    plan=c.verify();w,agents,*_=helper.context(seed)
    before=copy.deepcopy(old.driver.capture(w,agents)['agents']);selections=c.read(c.previous.STAGE/'head_selection_lock.json')
    descriptors=[]
    for spec in [j for j in plan['jobs'] if j['seed']==seed]:
        name=c.key(spec);dest=c.STAGE/'roots'/name;dest.mkdir(exist_ok=True)
        s=old.load(spec['path']);w.configure('breakdown',s['case']);env=s['env'];env.cfg=w.config
        assert env._disruption_on('breakdown') and not env._disruption_on('rework') and not env._disruption_on('transport')
        assert hasattr(env,'future_jobs')
        s['env'].cfg=None
        signature=public_signature(w,agents,s)
        np.testing.assert_allclose(signature['machine_state'],s['machine_state'],atol=2e-6,rtol=0)
        np.testing.assert_allclose(signature['task_state'],s['critic_state'],atol=2e-6,rtol=0)
        np.testing.assert_allclose(signature['machine_features'],s['machine_features'],atol=2e-6,rtol=0)
        np.testing.assert_allclose(signature['machine_probabilities'],s['original_probabilities'],atol=1e-7,rtol=0)
        predictions={}
        old_predictions=c.read(c.ROOT/spec['source_root']/'predictions.json')
        for arm in c.previous.ARMS:
            predictions[arm]={}
            for family in c.previous.FAMILIES:
                selection=selections[f'{arm}_{family}_{seed}'];head,saved=fitting.load_head(selection['selected_path'])
                raw=float(fitting.predict(head,s['x'][None],saved['norm'],arm)[0]*spec['affine']['popart_scale'])
                predictions[arm][family]=(raw-spec['affine']['mu_raw'])/spec['affine']['sd_raw']
                if arm=='full_replay':
                    assert abs(predictions[arm][family]-old_predictions[family]['selected']['offset'])<1e-6
        c.atomic(dest/'predictions.json',predictions);c.atomic(dest/'public_signature.json',signature)
        # Original-world bridge verifies the unchanged continuation before novel outcomes.
        row,end_rng,end_norm=old.continuation(w,agents,spec,spec['original_machine'],0)
        anchor=c.read(spec['anchor_path']);di=s['decision_index']
        for k in ('actions','rewards','machine_values'):assert row[k]==anchor[k][di:],k
        for k in ('ttc','makespan','final_ewt','cum_machine_idle','completion_times','fault_events'):assert row['outcome'][k]==anchor['outcome'][k],k
        source=c.ROOT/spec['source_root']
        old.equal(end_rng,old.load(source/'ending_rng.pkl'),torch,np);old.equal(end_norm,old.load(source/'ending_norm.pkl'),torch,np)
        c.atomic(dest/'bridge.json',dict(status='passed',exact_original_suffix_RNG_norm=True))
        worlds=[]
        for wi in range(c.WORLDS):
            world=copy.deepcopy(s);e=world['env'];e.cfg=w.config;e.rng=random.Random(c.world_seed(spec,wi))
            schedules=[];now=e.current_time;repairs_before={m.machine_id:(m.broken_until,m.broken_since,m.current_repair_time,m.total_repair_time) for m in e.machines}
            for m in sorted(e.machines,key=lambda x:x.machine_id):
                if not m.is_broken(now):
                    assert m.next_failure_time>now
                    previous=m.next_failure_time;e._schedule_next_failure(m,now)
                    schedules.append(dict(machine=m.machine_id,old=previous,new=m.next_failure_time,residual=m.next_failure_time-now,mtbf=e._mtbf()))
            assert all(repairs_before[m.machine_id]==(m.broken_until,m.broken_since,m.current_repair_time,m.total_repair_time) for m in e.machines)
            assert getattr(e,'_v30_events',[])==getattr(s['env'],'_v30_events',[])
            e.cfg=None
            current=public_signature(w,agents,world);assert digest(current)==digest(signature),'future timer changed an observable input'
            path=dest/f'world_{wi}.pkl';old.put(path,world)
            worlds.append(dict(world=wi,path=str(path),sha256=c.sha(path),environment_seed=c.world_seed(spec,wi),
                schedules=schedules,observable_sha256=digest(current)))
        descriptor=dict(spec=spec,worlds=worlds,signature_sha256=digest(signature),predictions_sha256=c.sha(dest/'predictions.json'),
            original_snapshot_sha256=spec['sha256'],ongoing_repairs_preserved=True,models_unchanged=True)
        c.atomic(dest/'descriptor.json',descriptor);descriptors.append(dict(job=name,descriptor_sha256=c.sha(dest/'descriptor.json')))
        old.equal(before,old.driver.capture(w,agents)['agents'],torch,np)
        print(name,'8 worlds observation-identical; original bridge exact',flush=True)
    c.verify();c.atomic(c.STAGE/'progress'/f'prepare_{seed}.json',dict(status='passed',seed=seed,descriptors=descriptors,worlds=16,bridges=2,PPO_optimizer_steps=0,auxiliary_optimizer_steps=0))


def run(seed):
    plan=c.verify();assert c.read(c.STAGE/'preflight_gate.json')['status']=='passed'
    w,agents,*_=helper.context(seed);before=copy.deepcopy(old.driver.capture(w,agents)['agents'])
    for source in [j for j in plan['jobs'] if j['seed']==seed]:
        name=c.key(source);descriptor=c.read(c.STAGE/'roots'/name/'descriptor.json')
        for world in descriptor['worlds']:
            wi=world['world'];spec=dict(source,path=world['path'],sha256=world['sha256']);assert c.sha(spec['path'])==spec['sha256']
            dest=c.STAGE/'results'/name/f'world_{wi}';dest.mkdir(parents=True,exist_ok=True)
            order=[source['original_machine']]+[m for m in source['machine_ids'] if m!=source['original_machine']]
            reference=None
            for ri in range(c.POLICIES):
                explicit=c.policy_seed(spec,wi,ri);offset=explicit-(43000000+seed*1000+spec['state_index']*10)
                for mid in order:
                    path=dest/f'm{mid}_r{ri}.json.gz'
                    if path.exists():
                        row=old.read_compressed(path);assert row['plan_sha256']==c.sha(c.STAGE/'plan.json') and row['policy_seed']==explicit and row['world']==wi
                    else:
                        start=time.perf_counter();row,_,_=old.continuation(w,agents,spec,mid,offset)
                        assert torch.initial_seed()==explicit
                        row.update(helper_replicate_offset=row['replicate'],v43_helper_plan_sha256=row['plan_sha256'],
                            world=wi,replicate=ri,world_seed=c.world_seed(source,wi),policy_seed=explicit,plan_sha256=c.sha(c.STAGE/'plan.json'),wall_seconds=time.perf_counter()-start)
                        if reference is None:reference=row
                        row['same_world_fault_gate']=old.physical.fault_gate(reference,row)
                        old.equal(before,old.driver.capture(w,agents)['agents'],torch,np);old.compressed(path,row)
                    if reference is None:reference=row
                    old.physical.fault_gate(reference,row)
                c.atomic(c.STAGE/'progress'/f'run_{seed}.json',dict(seed=seed,case_index=spec['case_index'],world=wi,complete_policy_streams=ri+1,PPO_optimizer_steps=0))
            print(name,'world',wi+1,'/8 complete',flush=True)
    c.verify()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','run']);p.add_argument('--seed',type=int,required=True);a=p.parse_args()
    prepare(a.seed) if a.command=='prepare' else run(a.seed)
