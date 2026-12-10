"""Read-only diagnostic contract and time accounting; no torch imports."""
from pathlib import Path
from collections import Counter,defaultdict
import hashlib
import json
import math
import os
import time

ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/main_mechanism_20261108'
PREVIOUS=ROOT/'experiments/fault_full_budget_20261105'
JOB_STATES=('processing','repair_wait','machine_queue','logistics_wait','loaded_transport')


def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    for i in range(100):
        try:os.replace(temp,path);return
        except PermissionError:
            if i==99:raise
            time.sleep(.03)


def verify():
    assert sha(STAGE/'plan.json')==read(STAGE/'plan_lock.json')['sha256']
    for name,expected in read(STAGE/'implementation_hashes.json').items():
        assert sha(ROOT/name)==expected,name
        assert sha(STAGE/'source'/name)==expected,name
    for rel,expected in read(STAGE/'plan.json')['locked_dependencies'].items():assert sha(ROOT/rel)==expected,rel


def static_jobs(jobs):
    return {j.job_id:[j.arrival_time,j.due_date,j.weight,
        [{k:v for k,v in op.items() if k!='machine_id'} for op in j.operations]] for j in jobs}


def fingerprint(inputs):return hashlib.sha256(json.dumps(inputs,sort_keys=True).encode()).hexdigest()


class Ledger:
    def __init__(self):self.job_time=defaultdict(Counter);self.job_late=defaultdict(Counter);self.resource=Counter()
    def integrate(self,env,start,end):
        dt=end-start
        if dt<=0:return
        processing={m.current_job.job_id:m for m in env.machines if m.current_job is not None}
        loaded=set();queued={};types=defaultdict(list)
        for m in env.machines:
            types[m.machine_type].append(m)
            down=max(0.,min(end,m.broken_until)-start) if m.broken_until>start else 0.
            self.resource['machine_repair']+=down
            self.resource['machine_processing' if m.current_job is not None else 'machine_available_idle']+=dt-down
            for j in m.input_buffer:
                idx=m.queue_operations.get(j.job_id,j.current_op_idx)
                if j.current_op_idx==idx and j.deliveries_completed>idx and j.location==f'machine_{m.machine_id}':queued[j.job_id]=m
        down_types={mt:all(m.is_broken(start) for m in machines) for mt,machines in types.items()}
        for agv in env.agvs:
            task=agv.current_task;phase=getattr(agv,'phase',None) if task else None
            self.resource[{None:'agv_idle','pickup':'agv_empty_travel','waiting':'agv_material_wait','delivery':'agv_loaded_travel'}[phase]]+=dt
            if phase=='delivery':
                assert not task.get('cancelled') and task['job'].job_id not in loaded
                loaded.add(task['job'].job_id)
        assert not (set(processing)&loaded)
        for j in env.jobs:
            if j.completed:continue
            if j.job_id in processing:state='repair_wait' if processing[j.job_id].is_broken(start) else 'processing'
            elif j.job_id in loaded:state='loaded_transport'
            elif j.job_id in queued:state='repair_wait' if queued[j.job_id].is_broken(start) else 'machine_queue'
            else:
                op=j.current_operation()
                state='repair_wait' if op is not None and down_types.get(op['machine_type'],False) else 'logistics_wait'
            assert j.arrival_time<=start+1e-7
            self.job_time[j.job_id][state]+=dt
            self.job_late[j.job_id][state]+=j.weight*max(0.,end-max(start,j.due_date))


class AccountingMixin:
    """Observe time assignments without adding events or changing decisions."""
    def __init__(self,*a,**kw):
        self.v15_ready=False;self.v15_clock=0.
        super().__init__(*a,**kw)
    @property
    def current_time(self):return self.v15_clock
    @current_time.setter
    def current_time(self,value):
        value=float(value)
        if self.v15_ready:
            assert value>=self.v15_clock
            self.v15_ledger.integrate(self,self.v15_clock,value)
        self.v15_clock=value
    def reset(self):
        self.v15_ready=False
        result=super().reset()
        self.v15_ledger=Ledger();self.v15_initial=static_jobs(list(self.jobs)+list(self.future_jobs))
        self.v15_ready=True
        return result
    def accounting(self,cost):
        assert self.done and all(j.completed and j.location=='finished' for j in self.jobs)
        assert static_jobs(self.jobs)==self.v15_initial
        times=Counter();late=Counter()
        for j in self.jobs:
            jt=self.v15_ledger.job_time[j.job_id];jl=self.v15_ledger.job_late[j.job_id]
            assert math.isclose(math.fsum(jt.values()),j.completion_time-j.arrival_time,rel_tol=1e-9,abs_tol=1e-6)
            assert math.isclose(math.fsum(jl.values()),j.weight*max(0.,j.completion_time-j.due_date),rel_tol=1e-9,abs_tol=1e-6)
            times.update(jt);late.update(jl)
        resource=self.v15_ledger.resource
        assert math.isclose(math.fsum(late.values()),cost,rel_tol=1e-9,abs_tol=1e-5)
        assert math.isclose(math.fsum(resource[k] for k in ('machine_processing','machine_repair','machine_available_idle')),
            len(self.machines)*self.current_time,rel_tol=1e-9,abs_tol=1e-5)
        assert math.isclose(math.fsum(resource[k] for k in ('agv_idle','agv_empty_travel','agv_material_wait','agv_loaded_travel')),
            len(self.agvs)*self.current_time,rel_tol=1e-9,abs_tol=1e-5)
        assert math.isclose(resource['machine_available_idle'],self.cum_machine_idle_time,rel_tol=1e-9,abs_tol=1e-5)
        return dict(job_state_minutes=dict(times),overdue_cost_by_state=dict(late),resource_minutes=dict(resource),
            job_partition_verified=True,ttc_partition_verified=True,resource_partition_verified=True)


def norm_equal(before,after,np):
    assert before.keys()==after.keys()
    for name,state in before.items():
        assert state.keys()==after[name].keys()
        for key,value in state.items():np.testing.assert_array_equal(value,after[name][key])


def model_lock(arm,seed):return read(STAGE/'plan.json')['main_models'][f'{arm}/{seed}']
