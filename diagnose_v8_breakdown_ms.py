"""Paired mechanism diagnostics; frozen v8 source/models are never modified."""
from pathlib import Path
import os,sys,json,time,hashlib,argparse
ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/v8_followup_20261102'
V8=ROOT/'experiments/paper_state_fix_20261030'
V7=ROOT/'experiments/reference_alignment_20261029'
TABLE=ROOT/'experiments/table_iii_v8_20261031'
sys.path.insert(0,str(V8/'source_v8'))
os.environ['FJSP_V8_OUT']=str(STAGE/'unused_training')
import numpy as np
import torch
import paper_v8_experiment as runner
import train_mappo as tm
import agent.state_action as sa
import config
from paper_v8_protocol import configure
from _eval_kit import load_agents
from env.shop_env import ShopEnv

def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def atomic(p,x):runner.ex.atomic(p,x)

class TraceEnv(ShopEnv):
    last=None
    def reset(self):
        result=super().reset();TraceEnv.last=self
        self.signature=hashlib.sha256(json.dumps([[j.job_id,j.arrival_time,j.due_date,j.weight,j.operations]
             for j in list(self.jobs)+list(self.future_jobs)],sort_keys=True).encode()).hexdigest()
        self.machine_records=[];self.events=[];self.state_stats={k:[] for k in ('task','machine','agv')}
        return result
    def _break_machine(self,m,t):
        before=self.n_rescheduled
        running=m.current_job is not None
        super()._break_machine(m,t)
        self.events.append(dict(kind='failure',time=t,machine=m.machine_id,running=running,
                                rescheduled=self.n_rescheduled-before,repair=m.current_repair_time))
    def _repair_machine(self,m,t):
        before=self.n_rescheduled
        super()._repair_machine(m,t)
        self.events.append(dict(kind='repair',time=t,machine=m.machine_id,
                                rescheduled=self.n_rescheduled-before))

ORIGINAL_ACT=tm.PPOAgent.act
VARIANT='X'
def traced_act(self,state,feats,deterministic=False,mask=None,critic_state=None):
    obs=np.asarray(state)
    TraceEnv.last.state_stats[self.name].append(float(np.mean(np.abs(obs)>=7.9999)))
    out=ORIGINAL_ACT(self,state,feats,deterministic,mask,critic_state)
    if self.name!='machine':return out
    raw,chosen,lp,value=out
    f,m=self._feats_tensor(feats,mask)
    r=torch.as_tensor(raw[None],dtype=f.dtype,device=f.device)
    flags=('ms',) if VARIANT=='MS_off' else ()
    sa.set_ablations(())
    full=tm.candidate_logits('machine',r,f,m,1.)[0].cpu().numpy()
    sa.set_ablations(('ms',))
    off=tm.candidate_logits('machine',r,f,m,1.)[0].cpu().numpy()
    sa.set_ablations(flags)
    valid=np.flatnonzero(np.asarray(mask)>0) if mask is not None else np.arange(len(feats))
    best=float(full[valid].max());ties=valid[np.abs(full[valid]-best)<=1e-7]
    strict_ties=valid[full[valid]==best]
    if VARIANT=='tie_SCTM' and len(strict_ties)>1:
        chosen=int(strict_ties[np.argmax(np.asarray(feats)[strict_ties,2])])
        out=(raw,chosen,lp,value)
    assert chosen in valid
    if VARIANT!='tie_SCTM':assert chosen==int(np.argmax(off if VARIANT=='MS_off' else full))
    env=TraceEnv.last
    full_idx=int(np.argmax(full));off_idx=int(np.argmax(off))
    env.machine_records.append(dict(candidates=len(feats),available=len(valid),
        changed=bool(full_idx!=off_idx),ties=len(ties),strict_ties=len(strict_ties),
        selected=int(chosen),full_index=full_idx,off_index=off_idx,
        sctm_full=float(feats[full_idx,2]),sctm_off=float(feats[off_idx,2]),
        sdpt_full=float(feats[full_idx,1]),sdpt_off=float(feats[off_idx,1]),
        raw=[float(x) for x in raw]))
    return out

def one(model,family,case,seed,variant='X',override=None):
    global VARIANT
    VARIANT=variant
    configure(family,case)
    agents,_=load_agents(str(model))
    cal=read(Path(model)/'caliber.json')
    configure(family,case)
    config.MACHINE_STATE_SF5_PAPER=cal.get('MACHINE_STATE_SF5_PAPER',False)
    if override is not None:
        agents,norms=override;sa.load_state_norm(norms);sa.set_norm_training(False)
    sa.set_ablations(('ms',) if variant=='MS_off' else ())
    tm.ShopEnv=TraceEnv;tm.PPOAgent.act=traced_act
    try:
        r=tm.collect_episode(agents['task'],agents['machine'],agents['agv'],seed=seed,training=False,collect=False)
        env=TraceEnv.last
        assert r[-1]['done'] and all(j.completed and j.location=='finished' for j in env.jobs)
        cost=sum(j.weight*max(0.,j.completion_time-j.due_date) for j in env.jobs)
        assert np.isclose(cost,r[0],rtol=0,atol=1e-7)
        a=env.machine_records
        raw=np.asarray([x['raw'] for x in a])
        machines=dict(decisions=len(a),two_candidates=sum(x['candidates']==2 for x in a),
            changed=sum(x['changed'] for x in a),ties=sum(x['ties']>1 for x in a),
            strict_ties=sum(x['strict_ties']>1 for x in a),
            changed_two=sum(x['changed'] and x['candidates']==2 for x in a),
            changed_tied=sum(x['changed'] and x['strict_ties']>1 for x in a),
            sctm_gain=float(np.mean([x['sctm_full']-x['sctm_off'] for x in a])),
            sdpt_gain=float(np.mean([x['sdpt_full']-x['sdpt_off'] for x in a])),
            raw_mean=raw.mean(axis=0).tolist(),raw_std=raw.std(axis=0).tolist())
        return dict(ttc=cost,done=True,decisions=r[1],fingerprint=env.signature,
            makespan=env.current_time,agv_wait=env.agv_wait_total,
            machine_idle=env.cum_machine_idle_time,failures=env.n_breakdowns,
            repairs=env.n_repairs,interrupted=env.jobs_interrupted,rescheduled=env.n_rescheduled,
            machine=machines,events=env.events,
            idle_reward_penalty=10*env.cum_machine_idle_time/len(env.machines),
            utilization=[m.utilization(env.current_time) for m in env.machines],
            state_clip_fraction={k:float(np.mean(v)) for k,v in env.state_stats.items()})
    finally:
        tm.PPOAgent.act=ORIGINAL_ACT;tm.ShopEnv=ShopEnv;sa.set_ablations(())

def diagnostics():
    runner.ex.prepare();STAGE.mkdir(parents=True,exist_ok=True)
    manifest={str(V8/'source_v8'/k):v for k,v in read(V8/'source_v8_hashes.json').items()}
    for path,h in manifest.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h
    jobs=[]
    # Predetermined coverage; no selection based on test performance.
    items=read(TABLE/'test_instances.json')
    for seed in (50,54,59):
        model=V8/'results/nominal/seed_50/best' if seed==50 else TABLE/f'results/nominal/seed_{seed}/best'
        for i in (0,5,10,15):
            item=items[i]
            for variant in ('X','MS_off','tie_SCTM'):
                jobs.append(dict(group='MS',model_seed=seed,model=str(model),family='nominal',
                    case=item['case'],instance_seed=item['seed'],variant=variant,table_index=i))
    # Same generator seeds across checkpoints; six fault levels/scales represented.
    for label,model in [('v7_best',V7/'results/breakdown/seed_50/best'),
                        ('v8_ep100',V8/'results/breakdown/seed_50/checkpoints/ep_100'),
                        ('v8_ep1000',V8/'results/breakdown/seed_50/checkpoints/ep_1000'),
                        ('v8_ep2000',V8/'results/breakdown/seed_50/checkpoints/ep_2000')]:
        for ag in (.025,.05):
            for j in (100,150,200):
                for sd in (62001,62002):
                    jobs.append(dict(group='breakdown',label=label,model=str(model),family='breakdown',
                        case=dict(jnew=j,Ag=ag),instance_seed=sd,variant='X'))
    # Isolate the MS component in the fault model, on the same predetermined grid.
    for ag in (.025,.05):
        for j in (100,150,200):
            for sd in (62001,62002):
                jobs.append(dict(group='breakdown_ms',label='v8_ep100',model=str(V8/'results/breakdown/seed_50/best'),
                    family='breakdown',case=dict(jnew=j,Ag=ag),instance_seed=sd,variant='MS_off'))
    dest=STAGE/'diagnosis';dest.mkdir(exist_ok=True)
    for i,job in enumerate(jobs):
        p=dest/f'row_{i:03d}.json'
        if p.exists():assert read(p)['job']==job
        else:
            result=one(job['model'],job['family'],job['case'],job['instance_seed'],job['variant'])
            if job['group']=='MS' and job['variant'] in ('X','MS_off'):
                old=read(TABLE/f'evaluation/seed_{job["model_seed"]}.json')
                key='X' if job['variant']=='X' else 'MS'
                np.testing.assert_allclose(result['ttc'],old['results'][key][job['table_index']]['ttc'],rtol=0,atol=1e-7)
            atomic(p,dict(job=job,result=result))
        atomic(STAGE/'diagnosis_status.json',dict(status='running',completed=i+1,total=len(jobs)))
        print(f'diagnosis {i+1}/{len(jobs)} {job["group"]} {job.get("label",job.get("model_seed"))} {job["variant"]}',flush=True)
    rows=[read(dest/f'row_{i:03d}.json') for i in range(len(jobs))]
    for path,h in manifest.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h
    atomic(STAGE/'diagnosis_results.json',dict(status='complete',schedules=len(rows),rows=rows,
        core_unchanged=True,scope='Paired mechanism diagnostics; tie_SCTM is a diagnostic, not a paper method change'))
    atomic(STAGE/'diagnosis_status.json',dict(status='complete',completed=len(rows),total=len(rows)))

def hybrids(seed=62001):
    import copy
    runner.ex.prepare();configure('breakdown',dict(jnew=100,Ag=.025))
    early_path=V8/'results/breakdown/seed_50/checkpoints/ep_100'
    late_path=V8/'results/breakdown/seed_50/checkpoints/ep_2000'
    early,_=load_agents(str(early_path));en=copy.deepcopy(sa.state_norm_state_dict())
    late,_=load_agents(str(late_path));ln=copy.deepcopy(sa.state_norm_state_dict())
    settings={}
    for role in ('task','machine','agv'):
        settings['late_'+role]=({k:late[k] if k==role else early[k] for k in early},
                               {k:ln[k] if k==role else en[k] for k in en})
    settings['late_all_norm_only']=(early,ln)
    settings['late_all_actor_only']=(late,en)
    dest=STAGE/('hybrid' if seed==62001 else f'hybrid_seed{seed}');dest.mkdir(exist_ok=True);rows=[]
    for label,over in settings.items():
        for ag in (.025,.05):
            for j in (100,150,200):
                p=dest/f'{label}_{ag}_{j}.json'
                if p.exists():row=read(p)
                else:
                    row=dict(label=label,case=dict(jnew=j,Ag=ag),seed=seed,
                        result=one(early_path,'breakdown',dict(jnew=j,Ag=ag),seed,override=over))
                    atomic(p,row)
                rows.append(row);print(f'hybrid {len(rows)}/30 {label} Ag={ag} J={j}',flush=True)
    atomic(STAGE/('hybrid_results.json' if seed==62001 else f'hybrid_results_seed{seed}.json'),dict(status='complete',schedules=30,rows=rows,
        scope='One-component interventions between v8 ep100 and ep2000, each actor coupled with its own normalizer except named norm/actor-only controls'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['diagnostics','hybrids'],nargs='?',default='diagnostics');p.add_argument('--seed',type=int,default=62001);a=p.parse_args()
    if a.mode=='hybrids':hybrids(a.seed)
    else:diagnostics()
