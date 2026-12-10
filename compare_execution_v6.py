"""Paired complete-grid decoder diagnostics; frozen old actors are transfers."""
import os
os.environ['MAPPO_STRICT']='1'
from pathlib import Path
import argparse,hashlib,json,time
import numpy as np
import config,train_mappo as tm,agent.state_action as sa
from env.shop_env import ShopEnv as BaseEnv
from composite_pdr import generate_composite_pdrs
from paper_v5_protocol import configure,test_cases
from paper_v5_experiment import prepare,atomic,core_hash
from _eval_kit import load_agents

METHODS=([f'R{i}' for i in range(1,11)]+[f'R{i}_adjusted' for i in range(1,11)]+
         ['zero_raw','equal_positive','v5_model','v5_no_ts','v5_no_ms','v5_no_as','v5_no_adjust'])

class AuditEnv(BaseEnv):
    last=None
    def reset(self):
        result=super().reset()
        assert not self.cfg.AGV_RESERVE_WITHOUT_WAIT
        assert all(a.reserve_without_wait is False for a in self.agvs)
        self.audit=dict(decisions=0,ready_opportunities=0,missed_ready=0,busy_agv_assignments=0,float32_rank_ties=0)
        jobs=list(self.jobs)+list(self.future_jobs)
        self.fingerprint=hashlib.sha256(json.dumps([
            [j.job_id,j.arrival_time,j.due_date,j.weight,j.operations] for j in jobs],sort_keys=True).encode()).hexdigest()
        AuditEnv.last=self
        return result

    def step(self,action=None):
        if action is not None:
            ti,mid,aid=action;task=self.task_pool[ti]
            self.audit['decisions']+=1
            valid=np.flatnonzero(sa.task_candidate_mask(self)>0)
            if any(self._task_ready(self.task_pool[i]['job'],self.task_pool[i]) for i in valid):
                self.audit['ready_opportunities']+=1
                self.audit['missed_ready']+=int(not self._task_ready(task['job'],task))
            self.audit['busy_agv_assignments']+=int(not self.agvs[aid].is_idle)
        return super().step(action)

def constant_policy(raw):
    def choose(env):
        ti=sa.decode_task_action(np.full(5,raw),env);task=env.task_pool[ti]
        mid=sa.decode_machine_action(np.full(3,raw),env,task) if task['type']=='to_machine' else None
        aid=sa.decode_agv_action(np.full(3,raw),env,task)
        return ti,mid,aid
    return choose

def audited_pure_policy(rule,ri):
    """Check rankings from raw production attributes, independently of normalization."""
    def choose(env):
        action=rule.get_action(env);ti,mid,aid=action
        valid=np.flatnonzero(sa.task_candidate_mask(env)>0);values=[]
        if rule.ready_only:
            ready=[i for i in valid if env._task_ready(env.task_pool[i]['job'],env.task_pool[i])]
            if ready:valid=np.asarray(ready)
        for i in valid:
            t=env.task_pool[i];j=t['job'];rt=env.remaining_processing(j)+env.remaining_delivery(j)
            if ri in (0,1):v=j.weight*max(0,env.current_time+rt-j.due_date)
            elif ri==2:v=-rt
            elif ri in (3,4):
                p=env.remaining_processing(j);v=-(j.due_date-env.current_time)/p if p>0 else -10.
            elif ri in (5,6):v=-j.due_date
            elif ri==7:
                idx=min(int(t.get('op_idx',0)),len(j.operations)-1)
                v=j.weight/max(float(j.operations[idx]['processing_time']),1e-9)
            else:v=-(j.due_date-env.current_time-rt)/rt if rt>0 else -10.
            values.append(v)
        values=np.asarray(values);chosen=values[list(valid).index(ti)]
        assert chosen>=values.max()-max(1e-5,2e-6*np.ptp(values)),('task rule mismatch',ri,chosen,values.max())
        task=env.task_pool[ti]
        if mid is not None:
            candidates=env.candidate_machines(task['machine_type']);ctms=[]
            for m in candidates:
                c=max(env.current_time,m.busy_until)
                for j in m.input_buffer:
                    idx=m.queue_operations.get(j.job_id,j.current_op_idx)
                    if idx<len(j.operations):
                        op=j.operations[idx];c+=(op.get('processing_times') or {}).get(m.machine_id,op['processing_time'])
                ctms.append(c)
            c=ctms[[m.machine_id for m in candidates].index(mid)]
            tolerance=max(1e-5,2*np.finfo(np.float32).eps*max(abs(x) for x in ctms))
            assert c<=min(ctms)+tolerance,('machine rule mismatch',ri)
            env.audit['float32_rank_ties']+=int(c>min(ctms)+1e-5)
        src=task.get('from') or task['job'].location
        costs=[env._agv_projected_free_time(a)+(env.leg_transport(env._agv_projected_location(a),src) if ri not in (0,3,5,8) else 0.) for a in env.agvs]
        tolerance=max(1e-5,2*np.finfo(np.float32).eps*max(abs(x) for x in costs))
        assert costs[aid]<=min(costs)+tolerance,('AGV rule mismatch',ri,env.current_time,aid,costs)
        env.audit['float32_rank_ties']+=int(costs[aid]>min(costs)+1e-5)
        return action
    return choose

def adjusted_policy(rule):
    """Diagnostic composite rule plus the actor's fixed 5/1/5 adjustment."""
    def choose(env):
        valid=np.flatnonzero(sa.task_candidate_mask(env)>0)
        feats=sa.task_candidate_features(env)
        if rule.wspt:
            values=[]
            for i in valid:
                t=env.task_pool[i];j=t['job'];idx=min(int(t.get('op_idx',0)),len(j.operations)-1)
                values.append(j.weight/max(float(j.operations[idx]['processing_time']),1e-9))
            pdr=sa._minmax(np.asarray(values),larger_better=True)
        else:
            pdr=sa._minmax(feats[valid,:5]@rule.task_weights,larger_better=True)
        ti=int(valid[np.argmax(pdr+config.W_ADJ_VALUES['task']*feats[valid,5])])
        task=env.task_pool[ti];mid=None
        if task['type']=='to_machine':
            ids,f=sa.machine_candidate_features(env,task)
            scores=sa._minmax(f[:,:3]@rule.machine_weights,larger_better=True)+config.W_ADJ_VALUES['machine']*f[:,3]
            mid=ids[int(np.argmax(scores))]
        ids,f=sa.agv_candidate_features(env,task)
        scores=sa._minmax(f[:,:3]@rule.agv_weights,larger_better=True)+config.W_ADJ_VALUES['agv']*f[:,3]
        return ti,mid,ids[int(np.argmax(scores))]
    return choose

def measure(env,cost):
    assert env.done and np.isfinite(cost)
    assert len(env.jobs)==env.n_total_jobs and all(j.completed for j in env.jobs)
    direct=sum(j.weight*max(0,j.completion_time-j.due_date) for j in env.jobs)
    assert np.isclose(cost,direct,rtol=1e-10,atol=1e-6)
    return dict(ttc=float(cost),done=True,makespan=float(env.current_time),fingerprint=env.fingerprint,
                agv_wait=float(env.agv_wait_total),machine_utilization=float(np.mean([m.utilization(env.current_time) for m in env.machines])),
                **env.audit)

def run(family,out,old_root,limit=0,shard=0,shards=1):
    prepare();tm.ShopEnv=AuditEnv
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    model=Path(old_root)/'results'/family/'seed_50/best'
    sa._NORMS.clear();agents=load_agents(str(model))[0]
    config.AGV_RESERVE_WITHOUT_WAIT=False
    sa.set_norm_training(False)
    cases=test_cases(family);seeds=list(range(20001,20006)) if family=='nominal' else list(range(62001,62011))
    repeats=5 if family=='transport' else 1
    if limit:cases=cases[:1];seeds=seeds[:limit];repeats=1
    protocol=dict(family=family,methods=METHODS,cases=cases,seeds=seeds,repeats=repeats,source_hash=core_hash(),
                  method_version=config.METHOD_VERSION,shard=shard,shards=shards,model_path=str(model),model_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in model.iterdir() if p.is_file()},
                  scope='diagnostic transfer of v5 checkpoint into corrected execution; no new training; adjusted rules are additional controls')
    protocol_path=out/'protocol.json'
    if protocol_path.exists():assert json.loads(protocol_path.read_text(encoding='utf8'))==protocol
    else:atomic(protocol_path,protocol)
    rows_path=out/'rows.jsonl'
    existing=[json.loads(x) for x in rows_path.read_text(encoding='utf8').splitlines()] if rows_path.exists() else []
    keys={(r['case_index'],r['seed'],r['repeat'],r['method']) for r in existing}
    fingerprints={(r['case_index'],r['seed']):r['fingerprint'] for r in existing}
    batches=[(ci,sd,r) for ci in range(len(cases)) for sd in seeds for r in range(repeats)]
    selected=set(b for i,b in enumerate(batches) if i%shards==shard)
    total=len(selected)*len(METHODS);done=len(keys);start=time.time()
    atomic(out/'progress.json',dict(status='running',completed=done,total=total))
    try:
        for ci,case in enumerate(cases):
            for seed in seeds:
                for repeat in range(repeats):
                    if (ci,seed,repeat) not in selected:continue
                    for method in METHODS:
                        if (ci,seed,repeat,method) in keys:continue
                        configure(family,case);config.AGV_RESERVE_WITHOUT_WAIT=False
                        config.W_ADJ_VALUES=dict(task=5.,machine=1.,agv=5.)
                        config.EVALUATION_FUZZY_SEED=seed+1000000*repeat
                        sa.set_ablations(());sa.set_norm_training(False)
                        if method.startswith('v5_'):
                            ablations={'v5_no_ts':('ts',),'v5_no_ms':('ms',),'v5_no_as':('as',),'v5_no_adjust':('ts','ms','as')}
                            sa.set_ablations(ablations.get(method,()))
                            r=tm.collect_episode(agents['task'],agents['machine'],agents['agv'],seed=seed,training=False,collect=False)
                            env=AuditEnv.last;cost=r[0]
                        else:
                            if method.startswith('R'):
                                ri=int(method.split('_')[0][1:])-1;rule=generate_composite_pdrs()[ri]
                                choose=adjusted_policy(rule) if method.endswith('_adjusted') else audited_pure_policy(rule,ri)
                            else:choose=constant_policy(0. if method=='zero_raw' else 1.)
                            env=AuditEnv(seed=seed);cost=env.run_episode(choose)
                        row=dict(case_index=ci,case=case,seed=seed,repeat=repeat,method=method,**measure(env,cost))
                        fkey=(ci,seed)
                        if fkey in fingerprints:assert row['fingerprint']==fingerprints[fkey]
                        fingerprints[fkey]=row['fingerprint']
                        with rows_path.open('a',encoding='utf8') as f:f.write(json.dumps(row)+'\n')
                        done+=1
                        atomic(out/'progress.json',dict(status='running',completed=done,total=total,last_method=method,case_index=ci,
                                                       seed=seed,repeat=repeat,seconds=time.time()-start))
                    print(f'{family} {done}/{total} case={ci} seed={seed} repeat={repeat}',flush=True)
        assert done==total
        atomic(out/'progress.json',dict(status='complete',completed=done,total=total,seconds=time.time()-start))
    except Exception as e:
        atomic(out/'progress.json',dict(status='failed',completed=done,total=total,error=str(e)));raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--family',choices=['nominal','transport'],required=True)
    p.add_argument('--out',required=True);p.add_argument('--old-root',required=True);p.add_argument('--limit',type=int,default=0)
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1)
    a=p.parse_args();assert 0<=a.shard<a.shards;run(a.family,a.out,a.old_root,a.limit,a.shard,a.shards)
