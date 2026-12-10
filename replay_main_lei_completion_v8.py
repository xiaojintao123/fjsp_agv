"""Fresh post-completion replay of main/Lei, without modifying frozen results."""
import argparse
from pathlib import Path
import numpy as np
import diagnose_v8_breakdown_ms as d

def main(method):
    d.runner.ex.prepare();rows=[]
    for family in ('nominal','breakdown','rework','transport'):
        original=d.read(d.V8/'results'/family/'results.json');case=original['cases'][0];seed=original['test_seeds'][0]
        d.configure(family,case)
        if method=='main':
            agents,_=d.load_agents(str(d.V8/'results'/family/'seed_50/best'))
            expected=original['model_ttc_repeats'][0][0][0];d.tm.ShopEnv=d.TraceEnv
        else:
            from evaluate_drl_comparison_v8 import load_ppo
            _,agents,_=load_ppo('Lei',d.STAGE/'comparison/Lei'/family/'seed_50/best')
            saved=d.read(d.STAGE/'comparison_evaluation/Lei'/family/'results.json')
            expected=saved['ttc_repeats'][0][0][0]
        d.configure(family,case);d.config.EVALUATION_FUZZY_SEED=seed;d.sa.set_norm_training(False)
        result=d.tm.collect_episode(agents['task'],agents['machine'],agents['agv'],seed=seed,training=False,collect=False)
        env=d.TraceEnv.last
        assert env.done and all(j.completed and j.location=='finished' for j in env.jobs)
        if method=='Lei':assert not env.held
        cost=sum(j.weight*max(0.,j.completion_time-j.due_date) for j in env.jobs)
        np.testing.assert_allclose(cost,expected,rtol=0,atol=1e-7);np.testing.assert_allclose(cost,result[0],rtol=0,atol=1e-7)
        reference=d.TraceEnv(seed=seed);reference.reset()
        jobs={j.job_id:j for j in list(reference.jobs)+list(reference.future_jobs)}
        assert {j.job_id for j in env.jobs}==jobs.keys()
        assert all((j.due_date,j.arrival_time,j.weight)==(jobs[j.job_id].due_date,jobs[j.job_id].arrival_time,jobs[j.job_id].weight) for j in env.jobs)
        rows.append(dict(method=method,family=family,seed=seed,case=case,cost=cost,saved_cost=expected,
            completed_jobs=len(env.jobs),all_physically_finished=True,all_original_due_dates_used=True,original_arrivals_and_weights_unchanged=True,
            holding_wait=result[-1].get('holding_wait'),admission=result[-1].get('admission')))
        print(f'{method} {family} actual completion and independent TTC replay matched',flush=True)
    d.atomic(d.STAGE/f'completion_replay_{method}_20261103.json',dict(status='passed',schedules=4,rows=rows,
        scope='one predetermined instance, first transport repeat, per family; not exhaustive replay of all tests'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--method',choices=['main','Lei'],required=True);a=p.parse_args();main(a.method)
