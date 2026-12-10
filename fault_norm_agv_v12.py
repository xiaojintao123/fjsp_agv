"""Frozen-network 2x2x2 normalization/AGV diagnosis with event-time accounting."""
from pathlib import Path
from collections import Counter, defaultdict
import copy
import hashlib
import json
import math
import reference_screen_v10 as base

ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/fault_norm_agv_20261104'
MODEL=base.V8/'results/breakdown/seed_50/best'
LATE=base.V8/'results/breakdown/seed_50/checkpoints/ep_2000'
tm,sa,config,np,torch=base.tm,base.sa,base.config,base.np,base.torch
read,atomic,sha=base.read,base.atomic,base.sha
JOB_STATES=('processing','repair_wait','machine_queue','logistics_wait','loaded_transport')
ARMS={f't{t}_m{m}_{a}':dict(task_norm=t,machine_norm=m,agv=a)
      for a in ('learned','scta') for t in ('best','late') for m in ('best','late')}
CURRENT_ARM=None
PROBE_NORMS=None
POLICY_PROBES=None


def verify():
    base.verify()
    plan=STAGE/'plan.json'
    if plan.exists():
        assert sha(plan)==read(STAGE/'plan_lock.json')['sha256']
        for rel,value in read(plan)['locked_inputs'].items(): assert sha(ROOT/rel)==value,rel
    manifest=STAGE/'implementation_hashes.json'
    if manifest.exists():
        for name,value in read(manifest).items(): assert sha(ROOT/name)==value,name


class TimeLedger:
    """Job states partition residence time; resource times have separate units."""
    def __init__(self):
        self.job_time=defaultdict(Counter);self.job_late=defaultdict(Counter)
        self.resource=Counter();self.segments=0

    def integrate(self,env,start,end):
        dt=end-start
        if dt<=0:return
        self.segments+=1
        processing={m.current_job.job_id:m for m in env.machines if m.current_job is not None}
        loaded=set();queued={};types=defaultdict(list)
        for m in env.machines:
            types[m.machine_type].append(m)
            down=max(0.,min(end,m.broken_until)-start) if m.broken_until>start else 0.
            self.resource['machine_repair']+=down
            self.resource['machine_processing' if m.current_job is not None else 'machine_available_idle']+=dt-down
            for job in m.input_buffer:
                idx=m.queue_operations.get(job.job_id,job.current_op_idx)
                if (job.current_op_idx==idx and job.deliveries_completed>idx
                        and job.location==f'machine_{m.machine_id}'):
                    queued[job.job_id]=m
        down_types={mt:all(m.is_broken(start) for m in machines) for mt,machines in types.items()}
        for agv in env.agvs:
            task=agv.current_task
            phase=getattr(agv,'phase',None) if task else None
            kind={None:'agv_idle','pickup':'agv_empty_travel','waiting':'agv_material_wait','delivery':'agv_loaded_travel'}[phase]
            self.resource[kind]+=dt
            if phase=='delivery':
                assert not task.get('cancelled')
                assert task['job'].job_id not in loaded
                loaded.add(task['job'].job_id)
        assert not (set(processing)&loaded), 'A job cannot be processing and in loaded transport'
        for job in env.jobs:
            if job.completed:continue
            if job.job_id in processing:
                state='repair_wait' if processing[job.job_id].is_broken(start) else 'processing'
            elif job.job_id in loaded:state='loaded_transport'
            elif job.job_id in queued:
                state='repair_wait' if queued[job.job_id].is_broken(start) else 'machine_queue'
            else:
                op=job.current_operation()
                state=('repair_wait' if op is not None and down_types.get(op['machine_type'],False)
                       else 'logistics_wait')
            assert job.arrival_time<=start+1e-7
            self.job_time[job.job_id][state]+=dt
            overdue=max(0.,end-max(start,job.due_date))
            self.job_late[job.job_id][state]+=job.weight*overdue


class AuditEnv(base.ShopEnv):
    last=None
    def __init__(self,*args,**kwargs):
        self._audit_ready=False;self._clock=0.
        super().__init__(*args,**kwargs)

    @property
    def current_time(self):return self._clock

    @current_time.setter
    def current_time(self,value):
        value=float(value)
        if self._audit_ready:
            assert value>=self._clock
            self.ledger.integrate(self,self._clock,value)
        self._clock=value

    def reset(self):
        self._audit_ready=False
        result=super().reset()
        self.ledger=TimeLedger();self.events=[];self.cancelled_wait=0.;self.lost_processing=0.
        self.initial={j.job_id:copy.deepcopy(base.static_job(j)) for j in list(self.jobs)+list(self.future_jobs)}
        self.signature=hashlib.sha256(json.dumps(self.initial,sort_keys=True).encode()).hexdigest()
        self._audit_ready=True;AuditEnv.last=self
        return result

    def _break_machine(self,m,t):
        job=m.current_job
        loss=0.
        if job is not None:
            op=job.current_operation();pts=op.get('processing_times',{})
            duration=pts.get(m.machine_id,op['processing_time'])
            loss=max(0.,duration-max(0.,m.busy_until-t))
        super()._break_machine(m,t)
        self.lost_processing+=loss
        self.events.append(dict(kind='failure',time=t,machine=m.machine_id,
            interrupted_job=job.job_id if job is not None else None,
            repair_duration=m.current_repair_time,lost_processing=loss))

    def _repair_machine(self,m,t):
        super()._repair_machine(m,t)
        self.events.append(dict(kind='repair',time=t,machine=m.machine_id))

    def _reschedule_operation(self,job,index,reason):
        waiting=[(a,a.current_task,max(0.,self.current_time-a.current_task['pickup_end']))
                 for a in self.agvs if a.current_task and a.current_task['job'] is job
                 and a.current_task['op_idx']>=index and getattr(a,'phase',None)=='waiting']
        result=super()._reschedule_operation(job,index,reason)
        for agv,task,duration in waiting:
            if agv.current_task is not task:self.cancelled_wait+=duration
        return result

    def accounting(self,cost):
        resource=dict(self.ledger.resource);rows=[];totals=Counter();late_totals=Counter()
        for job in self.jobs:
            times={k:self.ledger.job_time[job.job_id][k] for k in JOB_STATES}
            late={k:self.ledger.job_late[job.job_id][k] for k in JOB_STATES}
            cycle=job.completion_time-job.arrival_time
            assert math.isclose(math.fsum(times.values()),cycle,rel_tol=1e-9,abs_tol=1e-6)
            target=job.weight*max(0.,job.completion_time-job.due_date)
            assert math.isclose(math.fsum(late.values()),target,rel_tol=1e-9,abs_tol=1e-6)
            totals.update(times);late_totals.update(late)
            rows.append(dict(id=job.job_id,arrival=job.arrival_time,due=job.due_date,
                completion=job.completion_time,weight=job.weight,cycle=cycle,ttc=target,
                state_minutes=times,overdue_weighted_minutes=late))
        assert math.isclose(math.fsum(late_totals.values()),cost,rel_tol=1e-9,abs_tol=1e-5)
        assert math.isclose(sum(resource.get(k,0.) for k in ('machine_processing','machine_repair','machine_available_idle')),
            len(self.machines)*self.current_time,rel_tol=1e-9,abs_tol=1e-5)
        assert math.isclose(sum(resource.get(k,0.) for k in ('agv_idle','agv_empty_travel','agv_material_wait','agv_loaded_travel')),
            len(self.agvs)*self.current_time,rel_tol=1e-9,abs_tol=1e-5)
        assert math.isclose(resource.get('machine_available_idle',0.),self.cum_machine_idle_time,rel_tol=1e-9,abs_tol=1e-5)
        assert math.isclose(resource.get('machine_processing',0.),sum(m.total_busy_time for m in self.machines),rel_tol=1e-9,abs_tol=1e-5)
        remaining_wait=sum(max(0.,self.current_time-a.current_task['pickup_end']) for a in self.agvs
            if a.current_task and getattr(a,'phase',None)=='waiting')
        resource['agv_material_wait_legacy_counter']=self.agv_wait_total
        resource['agv_material_wait_cancelled']=self.cancelled_wait
        resource['agv_material_wait_still_active']=remaining_wait
        assert math.isclose(resource.get('agv_material_wait',0.),self.agv_wait_total+self.cancelled_wait+remaining_wait,
            rel_tol=1e-9,abs_tol=1e-5)
        return dict(job_state_minutes=dict(totals),overdue_cost_by_state=dict(late_totals),resource_minutes=resource,
            lost_processing_minutes=self.lost_processing,per_job=rows,segments=self.ledger.segments,
            residence_partition_verified=True,ttc_partition_verified=True,resource_partitions_verified=True)


class LoggedNorm(sa.RunningNorm):
    def __init__(self,role,state):
        super().__init__(len(state['mean']));self.load_state_dict(state);self.role=role
        self.samples=0;self.clipped=np.zeros(len(self.mean),dtype=np.int64)
        self.max_abs_z=np.zeros(len(self.mean));self.sum_abs_z=np.zeros(len(self.mean))
        self.context_active=True;self.active_samples=0;self.inactive_samples=0
        self.active_clipped=np.zeros(len(self.mean),dtype=np.int64)

    def __call__(self,x):
        assert not self.training
        raw=np.asarray(x,dtype=np.float32)
        assert np.isfinite(raw).all()
        self.last_raw=raw.copy()
        if self.context_active:self.active_samples+=1
        else:self.inactive_samples+=1
        if self.count>=self.WARMUP:
            z=(raw-self.mean.astype(np.float32))/np.sqrt(self.var.astype(np.float32)+self.eps)
            self.clipped+=(np.abs(z)>self.clip)
            if self.context_active:self.active_clipped+=(np.abs(z)>self.clip)
            self.max_abs_z=np.maximum(self.max_abs_z,np.abs(z))
            self.sum_abs_z+=np.abs(z)
        self.samples+=1
        return super().__call__(raw)

    def summary(self):
        return dict(samples=self.samples,clip_fraction=float(self.clipped.sum()/max(1,self.samples*len(self.mean))),
            clip_fraction_by_feature=(self.clipped/max(1,self.samples)).tolist(),
            max_abs_z_by_feature=self.max_abs_z.tolist(),mean_abs_z_by_feature=(self.sum_abs_z/max(1,self.samples)).tolist(),
            statistical_count=self.count,used_by_policy=self.role!='agv' or CURRENT_ARM['agv']=='learned',
            active_samples=self.active_samples,inactive_samples=self.inactive_samples,
            active_clipped_values=int(self.active_clipped.sum()),
            active_clip_fraction=float(self.active_clipped.sum()/max(1,self.active_samples*len(self.mean))))


def load():
    base.prepare('baseline')
    agents=base.load_model(MODEL)
    best=copy.deepcopy(sa.state_norm_state_dict())
    late=torch.load(LATE/'state_norm.pth',map_location='cpu',weights_only=False)
    assert late['dims']==sa.get_state_dims()
    # Validate the complete late payload before constructing any mixed-role set.
    sa.load_state_norm(late['norm'],expected_dims=late['dims'])
    late=copy.deepcopy(sa.state_norm_state_dict())
    sa.load_state_norm(best,expected_dims=sa.get_state_dims())
    return agents,best,late


def install_norms(arm,best,late,logged):
    selected={role:copy.deepcopy((late if arm.get(role+'_norm','best')=='late' else best)[role])
              for role in ('task','machine','agv')}
    sa.load_state_norm(selected,expected_dims={r:len(sd['mean']) for r,sd in best.items()})
    if logged:sa._NORMS={role:LoggedNorm(role,sd) for role,sd in selected.items()}
    sa.set_norm_training(False)
    return selected


def choose(self,state,feats,deterministic=False,mask=None,critic_state=None):
    assert deterministic
    assert self.actor.log_std is None and float(self.actor.std_value)==1.
    result=base.ORIGINAL_ACT(self,state,feats,deterministic,mask,critic_state)
    raw,chosen,lp,val=result
    if self.name=='agv' and CURRENT_ARM['agv']=='scta':
        chosen=int(np.asarray(feats)[:,1].argmax())
        return raw,chosen,lp,val
    f,m=self._feats_tensor(feats,mask)
    with torch.no_grad():
        expected=tm.select_candidate_indices(self.name,torch.as_tensor(raw)[None],f,m,self.logit_scale)
    assert chosen==int(expected.item()) and bool(m[0,chosen]>0)
    if self.name in ('task','machine') and hasattr(sa._NORMS[self.name],'last_raw'):
        POLICY_PROBES[self.name+'_seen']+=1
        if POLICY_PROBES[self.name+'_seen']%20==0:
            raw_state=sa._NORMS[self.name].last_raw
            alternatives=[]
            with torch.no_grad():
                for snapshot in ('best','late'):
                    sd=PROBE_NORMS[snapshot][self.name]
                    z=(raw_state-np.asarray(sd['mean'],dtype=np.float32))/np.sqrt(np.asarray(sd['var'],dtype=np.float32)+sd['eps'])
                    obs=torch.as_tensor(np.clip(z,-sd['clip'],sd['clip']).astype(np.float32))[None]
                    mean,_=self.actor(obs)
                    alternatives.append(int(tm.select_candidate_indices(self.name,mean,f,m,self.logit_scale).item()))
            POLICY_PROBES[self.name+'_probed']+=1
            POLICY_PROBES[self.name+'_changed']+=int(alternatives[0]!=alternatives[1])
    return result


def episode(agents,best,late,arm_name,case,seed,instrument=True):
    global CURRENT_ARM,PROBE_NORMS,POLICY_PROBES
    CURRENT_ARM=ARMS[arm_name]
    PROBE_NORMS=dict(best=best,late=late);POLICY_PROBES=Counter()
    base.prepare('baseline',agents);base.configure('breakdown',case)
    before=install_norms(CURRENT_ARM,best,late,instrument)
    config.MACHINE_TIE_POLICY='first';config.MACHINE_MEAN_L2_CAP=0.
    original_env,original_act,original_machine=tm.ShopEnv,tm.PPOAgent.act,tm.build_machine_state
    def contextual_machine(env,task,gs=None):
        norm=sa._NORMS.get('machine')
        if isinstance(norm,LoggedNorm):norm.context_active=task['type']=='to_machine'
        return original_machine(env,task,gs)
    if not instrument:
        class PlainEnv(base.ShopEnv):
            last=None
            def reset(self):
                result=super().reset();PlainEnv.last=self;return result
        tm.ShopEnv=PlainEnv
    else:tm.ShopEnv=AuditEnv
    tm.PPOAgent.act=choose
    tm.build_machine_state=contextual_machine
    try:
        result=tm.collect_episode(agents['task'],agents['machine'],agents['agv'],seed=seed,training=False,collect=False)
        env=AuditEnv.last if instrument else PlainEnv.last
    finally:tm.ShopEnv=original_env;tm.PPOAgent.act=original_act;tm.build_machine_state=original_machine
    assert result[-1]['done'] and env.done and all(j.completed and j.location=='finished' for j in env.jobs)
    cost=math.fsum(j.weight*max(0.,j.completion_time-j.due_date) for j in env.jobs)
    np.testing.assert_allclose(cost,result[0],rtol=0,atol=1e-7)
    np.testing.assert_allclose(result[-1]['reward_total'],result[-1]['reward_expected'],rtol=1e-8,atol=1e-5)
    after=sa.state_norm_state_dict()
    for role in before:
        for key,value in before[role].items():np.testing.assert_array_equal(value,after[role][key])
    out=dict(ttc=cost,done=True,independent_ttc=cost,decisions=result[1],makespan=env.current_time,
        completion_times={j.job_id:j.completion_time for j in env.jobs},frozen_normalizers=True,
        failures=env.n_breakdowns,repairs=env.n_repairs,rescheduled=env.n_rescheduled,interrupted=env.jobs_interrupted,
        same_state_normalizer_probes=dict(POLICY_PROBES))
    if instrument:
        assert all(base.static_job(j)==env.initial[j.job_id] for j in env.jobs)
        out.update(workload_fingerprint=env.signature,original_instance_preserved=True,
            accounting=env.accounting(cost),normalization={r:n.summary() for r,n in sa._NORMS.items()},events=env.events)
    return out
