"""Sensitivity to reservation-order vs physical-arrival FCFS; diagnostic only."""
import _diagnose_v5_execution as p
import env.shop_env as shop
from env.machine import Machine as FrozenMachine

class ProbeMachine(FrozenMachine):
    use_arrival_order=False
    def __init__(self,*args):
        super().__init__(*args);self.arrival_order={};self.arrival_counter=0
        self.head_block_events=0

    def available(self,job):
        i=self.queue_operations.get(job.job_id,job.current_op_idx)
        return (job.current_op_idx==i and job.deliveries_completed>i
                and job.location==f'machine_{self.machine_id}')

    def add_to_input_buffer(self,job):
        super().add_to_input_buffer(job)
        key=(job.job_id,self.queue_operations.get(job.job_id,job.current_op_idx))
        if key not in self.arrival_order:
            self.arrival_counter+=1;self.arrival_order[key]=self.arrival_counter

    def pick_next_job(self):
        ready=[j for j in self.input_buffer if self.available(j)]
        if ready and not self.available(self.input_buffer[0]):self.head_block_events+=1
        if not self.use_arrival_order:return super().pick_next_job()
        if not ready:return None
        job=min(ready,key=lambda j:self.arrival_order.get((j.job_id,self.queue_operations[j.job_id]),float('inf')))
        self.input_buffer.remove(job);self.queue_operations.pop(job.job_id,None)
        return job

def main():
    p.ex.prepare();p.ex.tm.ShopEnv=p.ProbeEnv;shop.Machine=ProbeMachine
    p.ProbeEnv.honor_flag=True;rows=[]
    for family in ('nominal','transport'):
        agents=p.ex.load_agents(str(p.STAGE/'results'/family/'seed_50/best'))[0]
        for variant in ('reservation_fcfs','arrival_fcfs'):
            ProbeMachine.use_arrival_order=variant=='arrival_fcfs'
            for seed in (62001,62002,62003):
                p.configure(family,dict(jnew=100));p.ex.config.EVALUATION_FUZZY_SEED=seed;p.ex.sa.set_norm_training(False)
                r=p.ex.tm.collect_episode(agents['task'],agents['machine'],agents['agv'],seed=seed,training=False,collect=False)
                e=p.ProbeEnv.last;rows.append(dict(family=family,variant=variant,seed=seed,method='MAPPO',
                    blocked_events=sum(m.head_block_events for m in e.machines),**p.summarize(e,r[0])))
                for ri in (0,5,9):
                    policy=p.generate_composite_pdrs()[ri];e=p.ProbeEnv(seed=seed);cost=e.run_episode(policy.get_action)
                    rows.append(dict(family=family,variant=variant,seed=seed,method=f'R{ri+1}',
                        blocked_events=sum(m.head_block_events for m in e.machines),**p.summarize(e,cost)))
            print(family,variant,'complete',flush=True)
    summary={}
    for family in ('nominal','transport'):
        summary[family]={}
        for variant in ('reservation_fcfs','arrival_fcfs'):
            summary[family][variant]={}
            for method in ('MAPPO','R1','R6','R10'):
                group=[r for r in rows if r['family']==family and r['variant']==variant and r['method']==method]
                summary[family][variant][method]={k:float(p.np.mean([r[k] for r in group]))
                    for k in ('ttc','agv_wait','machine_utilization','blocked_events')}
    result=dict(scope='Diagnostic only: 3 instances, one realization; frozen v5 policies; AGV configuration honored in both variants',rows=rows,summary=summary,all_completed=True)
    (p.OUT/'fcfs_probe.json').write_text(p.json.dumps(result,indent=2),encoding='utf8')
    print(p.json.dumps(summary),flush=True)

if __name__=='__main__':main()
