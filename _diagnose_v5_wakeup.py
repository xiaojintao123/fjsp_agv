"""Paired old-model execution crossover, keeping all legacy observation settings."""
from pathlib import Path
import argparse,json,os,sys
p=argparse.ArgumentParser();p.add_argument('--engine',choices=['v2','v5_without_restart','v5_restart','v5_correct_flag'],required=True);args=p.parse_args()
ROOT=Path(__file__).resolve().parent;STAGE=ROOT/'experiments/paper_definition_audit_20261028'
OUT=STAGE/'gap_analysis_20261029'
SOURCE=(ROOT/'experiments/paper_followup_20261028/nominal_source' if args.engine=='v2' else STAGE/'source_v5')
os.environ['MAPPO_STRICT']='1';os.chdir(SOURCE);sys.path.insert(0,str(SOURCE))
import numpy as np
import torch,config,train_mappo as tm,agent.state_action as sa
from env.shop_env import ShopEnv as Base
from _eval_kit import load_agents

class Env(Base):
    last=None
    def reset(self):
        r=super().reset()
        if args.engine=='v5_correct_flag':
            for a in self.agvs:a.reserve_without_wait=False
        Env.last=self
        return r

    def _restart_idle_agvs(self):
        if args.engine not in ('v2','v5_without_restart'):super()._restart_idle_agvs()

torch.set_num_threads(1)
agents=load_agents(str(ROOT/'experiments/corrected_20261028/seed_50/best'))[0]
tm.ShopEnv=Env;sa.set_norm_training(False);sa.set_ablations(())
config.apply_disturbance(jnew=100,ddth=1.5,utilization=.9,breakdown=False,rework=False,transport=False)
config.MAPPO_FUZZY_AMP=.1;config.MAPPO_FUZZY_PROB=.1
config.FUZZY_SCOPE='leg';config.CR_REMAINING_MODE='total';config.EATP_INDEX_MODE='pickup_prefix';config.TRANSPORT_FORECAST_MODE='actual_remaining'
rows=[]
for seed in (62001,62002,62003):
    r=tm.collect_episode(agents['task'],agents['machine'],agents['agv'],seed=seed,training=False,collect=False)
    assert r[-1]['done'];env=Env.last
    rows.append(dict(seed=seed,ttc=r[0],makespan=env.current_time,agv_wait=env.agv_wait_total,done=True,
        machine_utilization=float(np.mean([m.utilization(env.current_time) for m in env.machines]))))
result=dict(engine=args.engine,model='unchanged v2 seed50 best',scope='3 paired fixed instances; legacy observations and per-leg fuzzy settings unchanged',rows=rows,mean_ttc=float(np.mean([r['ttc'] for r in rows])))
(OUT/f'wakeup_{args.engine}.json').write_text(json.dumps(result,indent=2),encoding='utf8')
print(json.dumps(result),flush=True)
