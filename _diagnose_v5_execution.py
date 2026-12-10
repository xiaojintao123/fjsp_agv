"""Read-only v5 sensitivity experiment; preserve all formal source/results."""
from pathlib import Path
import os,sys,json,hashlib
ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/paper_definition_audit_20261028'
SOURCE=STAGE/'source_v5';OUT=STAGE/'gap_analysis_20261029';OUT.mkdir(exist_ok=True)
os.environ['MAPPO_STRICT']='1';os.chdir(SOURCE);sys.path.insert(0,str(SOURCE))
import numpy as np
import paper_v5_experiment as ex
from paper_v5_protocol import configure
from env.shop_env import ShopEnv as FrozenEnv
from composite_pdr import generate_composite_pdrs

class ProbeEnv(FrozenEnv):
    honor_flag=False
    last=None
    def reset(self):
        state=super().reset()
        if self.honor_flag:
            for a in self.agvs:a.reserve_without_wait=bool(self.cfg.AGV_RESERVE_WITHOUT_WAIT)
        self.ready_opportunities=self.missed_ready=self.selections=0
        jobs=list(self.jobs)+list(self.future_jobs)
        self.instance_fingerprint=hashlib.sha256(json.dumps([
            [j.job_id,j.arrival_time,j.due_date,j.weight,j.operations] for j in jobs],sort_keys=True).encode()).hexdigest()
        ProbeEnv.last=self
        return state

    def step(self,action=None):
        if action is not None:
            task=self.task_pool[action[0]];self.selections+=1
            if any(self._task_ready(t['job'],t) for t in self.task_pool):
                self.ready_opportunities+=1;self.missed_ready+=not self._task_ready(task['job'],task)
        return super().step(action)

def summarize(env,cost):
    assert env.done and np.isfinite(cost)
    return dict(ttc=float(cost),done=env.done,makespan=env.current_time,
        agv_wait=env.agv_wait_total,machine_utilization=float(np.mean([m.utilization(env.current_time) for m in env.machines])),
        missed_ready_fraction=env.missed_ready/max(env.ready_opportunities,1),fingerprint=env.instance_fingerprint)

def reproduction():
    configure('nominal',dict(jnew=0));e=FrozenEnv(seed=9);e.reset();j=e.jobs[0]
    mid=next(iter(j.operations[0]['processing_times']));e.step((0,mid,0))
    idx=next(i for i,t in enumerate(e.task_pool) if t['job'] is j)
    mid2=next(iter(j.operations[1]['processing_times']));e.step((idx,mid2,1))
    a=e.agvs[1]
    return dict(config_reserve_without_wait=e.cfg.AGV_RESERVE_WITHOUT_WAIT,
                effective_agv_value=getattr(a,'reserve_without_wait',True),
                is_idle=a.is_idle,queued_tasks=len(a.task_list),departed=a.current_task is not None)

def main():
    ex.prepare();ex.tm.ShopEnv=ProbeEnv
    repro=reproduction();print(json.dumps(dict(reproduction=repro)),flush=True)
    rows=[];fingerprints={}
    for family in ('nominal','transport'):
        agents=ex.load_agents(str(STAGE/'results'/family/'seed_50/best'))[0]
        for variant in ('v5_actual','honor_disabled_reservation'):
            ProbeEnv.honor_flag=variant!='v5_actual'
            for seed in (62001,62002,62003):
                configure(family,dict(jnew=100));ex.sa.set_norm_training(False)
                ex.config.EVALUATION_FUZZY_SEED=seed
                r=ex.tm.collect_episode(agents['task'],agents['machine'],agents['agv'],seed=seed,training=False,collect=False)
                row=dict(family=family,variant=variant,seed=seed,method='MAPPO',**summarize(ProbeEnv.last,r[0]));rows.append(row)
                for ri in (0,5,9):
                    p=generate_composite_pdrs()[ri];e=ProbeEnv(seed=seed);cost=e.run_episode(p.get_action)
                    rows.append(dict(family=family,variant=variant,seed=seed,method=f'R{ri+1}',**summarize(e,cost)))
                for row in rows[-4:]:
                    key=(family,seed)
                    if key in fingerprints:assert fingerprints[key]==row['fingerprint']
                    fingerprints[key]=row['fingerprint']
            print(f'{family} {variant} completed',flush=True)
            (OUT/'execution_probe_partial.json').write_text(json.dumps(dict(reproduction=repro,rows=rows),indent=2),encoding='utf8')
    summary={}
    for family in ('nominal','transport'):
        summary[family]={}
        for variant in ('v5_actual','honor_disabled_reservation'):
            summary[family][variant]={}
            for method in ('MAPPO','R1','R6','R10'):
                group=[r for r in rows if r['family']==family and r['variant']==variant and r['method']==method]
                summary[family][variant][method]={k:float(np.mean([r[k] for r in group]))
                    for k in ('ttc','agv_wait','machine_utilization','missed_ready_fraction')}
    result=dict(scope='diagnostic only: 3 fixed instances per family, one fuzzy realization, no retraining',
        reproduction=repro,all_completed=True,schedules=len(rows),rows=rows,summary=summary)
    (OUT/'execution_probe.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(dict(summary=summary,schedules=len(rows))),flush=True)

if __name__=='__main__':main()
