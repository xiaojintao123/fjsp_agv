"""Deterministically replay one saved test instance per family and independently sum job costs."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/paper_state_fix_20261030'
sys.path.insert(0,str(STAGE/'source_v8'))
import numpy as np
import paper_v8_experiment as runner
ex=runner.ex
from paper_v8_protocol import configure
from _eval_kit import load_agents
from env.shop_env import ShopEnv
from composite_pdr import generate_composite_pdrs
import train_mappo as tm

def independent(env):
    assert env.done and all(j.completed and j.location=='finished' for j in env.jobs)
    return sum(j.weight*max(0.,j.completion_time-j.due_date) for j in env.jobs)

def main():
    ex.prepare();rows=[]
    captured=[]
    class TrackingEnv(ShopEnv):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs);captured.append(self)
    tm.ShopEnv=TrackingEnv
    for family in ('nominal','transport','breakdown','rework'):
        data=json.loads((STAGE/'results'/family/'results.json').read_text(encoding='utf8'))
        case=data['cases'][0];seed=data['test_seeds'][0]
        configure(family,case)
        agents=load_agents(str(STAGE/'results'/family/'seed_50/best'))[0]
        configure(family,case)
        ex.config.EVALUATION_FUZZY_SEED=seed
        result=tm.collect_episode(agents['task'],agents['machine'],agents['agv'],seed=seed,training=False,collect=False)
        env=captured[-1]
        cost=independent(env);saved=data['model_ttc_repeats'][0][0][0]
        assert np.isclose(cost,result[0],rtol=0,atol=1e-7)
        assert np.isclose(cost,saved,rtol=0,atol=1e-7),(family,cost,saved)
        rows.append(dict(family=family,method='model',seed=seed,cost=cost,saved_cost=saved,jobs=len(env.jobs)))
        configure(family,case);ex.config.EVALUATION_FUZZY_SEED=seed
        env=ShopEnv(seed=seed);reported=env.run_episode(generate_composite_pdrs()[0].get_action)
        cost=independent(env);saved=data['baseline_ttc_repeats'][0][0][0][0]
        assert np.isclose(cost,reported,rtol=0,atol=1e-7)
        assert np.isclose(cost,saved,rtol=0,atol=1e-7),(family,cost,saved)
        rows.append(dict(family=family,method='R1',seed=seed,cost=cost,saved_cost=saved,jobs=len(env.jobs)))
    (STAGE/'independent_cost_replay.json').write_text(json.dumps(dict(status='passed',
        scope='8 deterministic schedules; independent sum of final weighted job tardiness; not an exhaustive simulator proof',checks=rows),indent=2),encoding='utf8')
    print('Passed: 8 deterministic test replays, independent per-job TTC matches saved values')
if __name__=='__main__':main()
