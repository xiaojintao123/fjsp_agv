"""Small controlled sensitivity probe; never replaces the formal Fig.7(c) data."""
import json,time
import numpy as np
import fig7c_repeated_eval as e

class TracedEnv(e.RepeatedTransportEnv):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.selected_ready=[]
        self.ready_opportunities=0
        self.missed_ready=0

    def step(self,action=None):
        if action is not None:
            task=self.task_pool[action[0]]
            chosen_ready=bool(self._task_ready(task['job'],task))
            self.selected_ready.append(chosen_ready)
            if any(self._task_ready(t['job'],t) for t in self.task_pool):
                self.ready_opportunities+=1
                self.missed_ready+=not chosen_ready
        return super().step(action)

def stats(env,cost):
    assert env.done and np.isfinite(cost)
    return dict(ttc=float(cost),decisions=len(env.selected_ready),
        unready_selection_fraction=1-float(np.mean(env.selected_ready)),
        ready_opportunities=env.ready_opportunities,missed_ready=env.missed_ready,
        missed_ready_fraction_at_opportunity=env.missed_ready/max(env.ready_opportunities,1),
        agv_wait_minutes=float(env.agv_wait_total),
        agv_wait_capacity_fraction=float(env.agv_wait_total/(env.current_time*len(env.agvs))),
        machine_utilization=float(np.mean([m.utilization(env.current_time) for m in env.machines])),done=env.done)

def main():
    e.prepare(100);agents=e.pd.load_agents(str(e.MODEL))[0]
    e.pd.tm.ShopEnv=TracedEnv;e.pd.sa.set_norm_training(False)
    rows=[]
    for seed in (62001,62002,62003):
        e.pd.set_case('transport',dict(jnew=100));TracedEnv.realization_seed=seed
        r=e.pd.tm.collect_episode(agents['task'],agents['machine'],agents['agv'],
                                  seed=seed,training=False,collect=False)
        rows.append(dict(seed=seed,method='MAPPO',variant='full',**stats(e.RepeatedTransportEnv.last_env,r[0])))
        for ri in (0,5,9):
            for ready in (False,True):
                e.pd.set_case('transport',dict(jnew=100));TracedEnv.realization_seed=seed
                p=e.pd.generate_composite_pdrs()[ri];p.ready_only=ready
                env=TracedEnv(seed=seed);cost=env.run_episode(p.get_action)
                rows.append(dict(seed=seed,method=f'R{ri+1}',variant='ready' if ready else 'full',**stats(env,cost)))
        print(f'completed seed {seed}',flush=True)
    summary={}
    for method in ('MAPPO','R1','R6','R10'):
        for variant in ('full','ready'):
            group=[r for r in rows if r['method']==method and r['variant']==variant]
            if group:summary[method+'/'+variant]={k:float(np.mean([r[k] for r in group]))
                for k in ('ttc','unready_selection_fraction','agv_wait_minutes','agv_wait_capacity_fraction',
                          'machine_utilization','missed_ready_fraction_at_opportunity')}
    data=e.read(e.OUT/'fig7_results.json');b=np.array(data['baseline_ttc']);x=np.array(data['models']['50']['ttc'])
    result=dict(scope='diagnostic only: jnew100, 3 instances, 1 transport realization; not paper results',
        rows=rows,summary=summary,formal_rule_duplicates=dict(R4_R9=bool(np.array_equal(b[:,3],b[:,8])),
        R5_R10=bool(np.array_equal(b[:,4],b[:,9]))),formal_mean_model_ttc=float(x.mean()),
        formal_mean_baseline_ttc=float(b.mean()))
    (e.OUT/'gap_diagnostic.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
