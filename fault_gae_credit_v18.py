"""One unpublished local GAE setting varies; the frozen paper learner stays intact."""
from pathlib import Path
import fault_full_budget_v14 as base

ROOT=base.ROOT
STAGE=ROOT/'experiments/fault_gae_credit_20261110'
CELLS=dict(g095=.95,g099=.99,g100=1.)
tm,sa,config,np,torch=base.tm,base.sa,base.config,base.np,base.torch
ex,configure,ProblemCycle=base.ex,base.configure,base.ProblemCycle
read,atomic,sha=base.read,base.atomic,base.sha
legacy=base.legacy
initial_signatures=base.initial_signatures
verify_checkpoint_bundle=base.verify_checkpoint_bundle
checked_episode=base.checked_episode
evaluate=base.evaluate

def verify():
    base.verify()
    assert sha(STAGE/'plan.json')==read(STAGE/'plan_lock.json')['sha256']
    plan=read(STAGE/'plan.json')
    for rel,value in plan['locked_inputs'].items():assert sha(ROOT/rel)==value,rel
    for name,value in read(STAGE/'implementation_hashes.json').items():
        assert sha(ROOT/name)==value,name
        assert sha(STAGE/'source'/name)==value,name

def prepare(cell,agents=None):
    assert cell in CELLS
    contract=base.prepare('A',agents)
    lam=CELLS[cell];config.GAE_LAMBDA=lam;tm.GAE_LAMBDA=lam
    config.OPT_PROFILE='fault_gae_credit_v18_'+cell;config.IMPLEMENTATION_REVISION='fault_gae_credit_v18'
    if agents:
        for a in agents.values():a.gae_lambda=lam
        assert all(a.gae_lambda==lam and a.gamma==.99 and a.actor.log_std is None for a in agents.values())
    contract.update(OPT_PROFILE=config.OPT_PROFILE,IMPLEMENTATION_REVISION=config.IMPLEMENTATION_REVISION,
        GAE_CELL=cell,GAE_LAMBDA=lam,GAE_LAMBDA_BY_ROLE={r:lam for r in ex.ROLES},
        PLAN_SHA256=sha(STAGE/'plan.json'),WRAPPER_MANIFEST_SHA256=sha(STAGE/'implementation_hashes.json'),
        RUN_PURPOSE='registered short local GAE sensitivity screen, not full reproduction or a confirmed semantic repair')
    return contract

def train(cell,seed,total=300,every=100,start=200,out=None,stop_after=None,cases=None,seeds=None):
    import train_fault_full_budget_v14 as driver
    import sys
    driver.w=sys.modules[__name__]
    return driver.train(cell,seed,total=total,validation_every=every,selection_start=start,
        stop_after=stop_after,out=out,validation_cases=cases,validation_seeds=seeds,scope='short_GAE_credit_screen')

def load_model(path,cell):
    prepare(cell)
    agents=base.load_model(path,'A')
    cal=read(Path(path)/'caliber.json');assert cal['GAE_CELL']==cell and cal['GAE_LAMBDA']==CELLS[cell]
    prepare(cell,agents);return agents

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--cell',choices=list(CELLS),required=True)
    p.add_argument('--seed',type=int,choices=[87,88,89],required=True);a=p.parse_args()
    assert read(STAGE/'preflight_gate.json')['status']=='passed'
    train(a.cell,a.seed)
