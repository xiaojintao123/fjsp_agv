"""Mechanism counterfactuals; never select a formal protocol by paper-score proximity."""
from pathlib import Path
import os,sys,json,hashlib,time,argparse
ROOT=Path(__file__).resolve().parent;STAGE=ROOT/'experiments/paper_execution_fix_20261029';SOURCE=STAGE/'source_v6'
OUT=STAGE/'mechanism_diagnosis';OUT.mkdir(exist_ok=True)
os.environ['MAPPO_STRICT']='1';sys.path.insert(0,str(SOURCE))
import numpy as np
import paper_v5_experiment as ex
import agent.state_action as sa
import env.shop_env as shop
from env.machine import Machine as BaseMachine
from paper_v5_protocol import configure
from composite_pdr import generate_composite_pdrs

class DiagMachine(BaseMachine):
    arrival_fcfs=False
    def __init__(self,*a):
        super().__init__(*a);self.arrivals={};self.arrival_counter=0
    def ready(self,j):
        i=self.queue_operations.get(j.job_id,j.current_op_idx)
        return j.current_op_idx==i and j.deliveries_completed>i and j.location==f'machine_{self.machine_id}'
    def add_to_input_buffer(self,j):
        super().add_to_input_buffer(j);key=(j.job_id,self.queue_operations[j.job_id])
        if key not in self.arrivals:self.arrivals[key]=self.arrival_counter;self.arrival_counter+=1
    def pick_next_job(self):
        if not self.arrival_fcfs:return super().pick_next_job()
        ready=[j for j in self.input_buffer if self.ready(j)]
        if not ready:return None
        j=min(ready,key=lambda j:self.arrivals[(j.job_id,self.queue_operations[j.job_id])])
        self.input_buffer.remove(j);self.queue_operations.pop(j.job_id);return j
    def finish_processing(self,t):
        j=self.current_job;super().finish_processing(t)
        if j is not None and j.current_op_idx==len(j.operations):j.analysis_processing_finished=t

class DiagEnv(shop.ShopEnv):
    last=None
    @property
    def current_time(self):return getattr(self,'_clock',0.)
    @current_time.setter
    def current_time(self,value):
        old=getattr(self,'_clock',0.);dt=value-old
        if dt>0 and getattr(self,'observing',False):
            self.stats['vehicle_wait_integral']+=dt*sum(a.current_task is not None and a.phase=='waiting' for a in self.agvs)
            for m in self.machines:
                if m.current_job is None:
                    self.stats['machine_idle_integral']+=dt
                    if m.input_buffer and not m.ready(m.input_buffer[0]):
                        self.stats['future_head_idle_integral']+=dt
                        if any(m.ready(j) for j in m.input_buffer):self.stats['ready_behind_head_idle_integral']+=dt
        self._clock=value
    def reset(self):
        self.observing=False;result=super().reset();self.observing=True
        self.stats=dict(vehicle_wait_integral=0.,machine_idle_integral=0.,future_head_idle_integral=0.,ready_behind_head_idle_integral=0.,
                        decisions=0,ready_opportunities=0,missed_ready=0,chosen_unready=0,finished_ready_opportunities=0,missed_finished_ready=0)
        self.fingerprint=hashlib.sha256(json.dumps([[j.job_id,j.arrival_time,j.due_date,j.weight,j.operations] for j in list(self.jobs)+list(self.future_jobs)],sort_keys=True).encode()).hexdigest()
        DiagEnv.last=self;return result
    def step(self,action=None):
        if action is not None:
            t=self.task_pool[action[0]];ready=self._task_ready(t['job'],t);self.stats['decisions']+=1;self.stats['chosen_unready']+=not ready
            if any(self._task_ready(x['job'],x) for x in self.task_pool):
                self.stats['ready_opportunities']+=1;self.stats['missed_ready']+=not ready
            if any(x['type']=='to_finished' and self._task_ready(x['job'],x) for x in self.task_pool):
                self.stats['finished_ready_opportunities']+=1;self.stats['missed_finished_ready']+=not(t['type']=='to_finished' and ready)
        return super().step(action)

def zero(env):
    ti=sa.decode_task_action(np.zeros(5),env);t=env.task_pool[ti]
    mid=sa.decode_machine_action(np.zeros(3),env,t) if t['type']=='to_machine' else None
    return ti,mid,sa.decode_agv_action(np.zeros(3),env,t)

def cr_limit(rule):
    old=rule.decide_task
    def choose(env):
        candidates=[i for i,t in enumerate(env.task_pool) if env.remaining_processing(t['job'])==0 and t['job'].due_date<env.current_time]
        return min(candidates,key=lambda i:env.task_pool[i]['job'].due_date) if candidates else old(env)
    rule.decide_task=choose
    return rule.get_action

def main(family):
    ex.prepare();shop.Machine=DiagMachine;ex.tm.ShopEnv=DiagEnv;sa._NORMS.clear()
    agents=ex.load_agents(str(STAGE/'results'/family/'seed_50/best'))[0];base_features=sa.task_candidate_features
    methods=[f'R{i}' for i in range(1,11)]+[f'R{i}_ready_priority' for i in range(1,11)]+['zero_literal','v6_model','zero_prefix','v6_prefix','zero_reversed_seat',
             'R1_arrival_fcfs','R6_arrival_fcfs','R10_arrival_fcfs','v6_arrival_fcfs','R4_cr_zero_limit','R5_cr_zero_limit']
    rows=[];started=time.time();seeds=range(20001,20004) if family=='nominal' else range(62001,62004)
    for jnew in (100,200):
        for sd in seeds:
            fingerprint=None
            for method in methods:
                configure(family,dict(jnew=jnew));ex.config.AGV_RESERVE_WITHOUT_WAIT=False;ex.config.EVALUATION_FUZZY_SEED=sd
                ex.config.W_ADJ_VALUES=dict(task=5.,machine=1.,agv=5.);sa.set_norm_training(False);sa.set_ablations(())
                DiagMachine.arrival_fcfs='arrival_fcfs' in method
                if 'prefix' in method:ex.config.EATP_INDEX_MODE='pickup_prefix'
                def features(env):
                    f=base_features(env)
                    if f is not None and method=='zero_reversed_seat':
                        f=f.copy();f[:,5]=sa._minmax(np.array([sa._job_eatp(env,t['job'],t) for t in env.task_pool]),larger_better=True)
                    return f
                sa.task_candidate_features=features;ex.tm.task_candidate_features=features
                if method.startswith('v6_') or method=='v6_model':
                    r=ex.tm.collect_episode(agents['task'],agents['machine'],agents['agv'],seed=sd,training=False,collect=False);e=DiagEnv.last;cost=r[0]
                else:
                    if method.startswith('R'):
                        ri=int(method.split('_')[0][1:])-1;rule=generate_composite_pdrs()[ri]
                        if 'ready_priority' in method:rule.ready_only=True
                        choose=cr_limit(rule) if 'cr_zero_limit' in method else rule.get_action
                    else:choose=zero
                    e=DiagEnv(seed=sd);cost=e.run_episode(choose)
                assert e.done and all(j.completed for j in e.jobs) and np.isfinite(cost)
                if fingerprint is not None:assert e.fingerprint==fingerprint
                fingerprint=e.fingerprint
                independent=sum(j.weight*max(0,j.completion_time-j.due_date) for j in e.jobs);assert abs(independent-cost)<1e-6
                row=dict(family=family,jnew=jnew,seed=sd,method=method,ttc=cost,makespan=e.current_time,fingerprint=e.fingerprint,
                         machine_utilization=float(np.mean([m.utilization(e.current_time) for m in e.machines])),
                         final_delivery_lag_mean=float(np.mean([j.completion_time-j.analysis_processing_finished for j in e.jobs])),**e.stats)
                rows.append(row)
                (OUT/f'{family}_progress.json').write_text(json.dumps(dict(completed=len(rows),total=186,last_method=method,status='running')),encoding='utf8')
            print(family,jnew,sd,'complete',flush=True)
            (OUT/f'{family}_partial.json').write_text(json.dumps(rows,indent=2),encoding='utf8')
    sa.task_candidate_features=base_features;ex.tm.task_candidate_features=base_features
    (OUT/f'{family}.json').write_text(json.dumps(dict(rows=rows,all_completed=True,schedules=len(rows),seconds=time.time()-started,
        scope='3 fixed instances at each of Jnew100/200; single fuzzy realization; diagnostic counterfactuals; frozen v6 actor not retrained'),indent=2),encoding='utf8')
    (OUT/f'{family}_progress.json').write_text(json.dumps(dict(status='complete',completed=len(rows),total=186)),encoding='utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--family',choices=['nominal','transport'],required=True);a=p.parse_args();main(a.family)
