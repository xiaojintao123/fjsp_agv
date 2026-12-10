"""Paired fresh training of literal/pickup-prefix EATP; no old source edits."""
from pathlib import Path
from collections import Counter
import copy
import sys

import fault_full_budget_v14 as base

ROOT=base.ROOT
STAGE=ROOT/'experiments/eatp_short_training_20261111'
CELLS=('literal','pickup_prefix')
tm,sa,config,np,torch=base.tm,base.sa,base.config,base.np,base.torch
ex,ProblemCycle=base.ex,base.ProblemCycle
read,atomic,sha=base.read,base.atomic,base.sha
legacy=base.legacy
initial_signatures=base.initial_signatures
verify_checkpoint_bundle=base.verify_checkpoint_bundle
torch.set_num_threads(1)
ACTIVE='literal'
IN_EPISODE=False
SELECTED_TASK=None
COUNTS=Counter()
ORIGINAL_EATP=sa._job_eatp
ORIGINAL_NORM=sa.RunningNorm.__call__


def verify():
    base.verify()
    plan=read(STAGE/'plan.json')
    assert sha(STAGE/'plan.json')==read(STAGE/'plan_lock.json')['sha256']
    for name,digest in plan['implementation_sha256'].items():
        assert sha(ROOT/name)==digest==sha(STAGE/'source'/name),name
    for name,digest in plan['locked_inputs'].items():assert sha(ROOT/name)==digest,name


def eatp(env,job,task=None):
    assert task is not None
    if job.completed:return 0.
    if ACTIVE=='literal':return ORIGINAL_EATP(env,job,task)
    assert ACTIVE=='pickup_prefix'
    i=int(task['op_idx'])
    return env.remaining_processing(job,i)+env.remaining_delivery(job,i)


sa._job_eatp=eatp
for name in ('build_task_state','build_machine_state','build_agv_state','task_candidate_features'):
    assert getattr(sa,name).__globals__['_job_eatp'] is eatp


def restore_metadata():
    config.EATP_INDEX_MODE='literal_eq6' if ACTIVE=='literal' else 'pickup_prefix'
    config.OPT_PROFILE='eatp_short_v24_'+ACTIVE
    config.IMPLEMENTATION_REVISION='eatp_short_v24'


def configure(family,case):
    base.configure(family,case)
    restore_metadata()


def prepare(cell,agents=None):
    global ACTIVE
    assert cell in CELLS
    ACTIVE=cell
    contract=base.prepare('A',agents)
    restore_metadata()
    if agents:
        assert all(a.gae_lambda==.95 and a.gamma==.99 and a.actor.log_std is None and float(a.actor.std_value)==1. for a in agents.values())
    contract.update(OPT_PROFILE=config.OPT_PROFILE,IMPLEMENTATION_REVISION=config.IMPLEMENTATION_REVISION,
                    EATP_SEMANTIC=cell,EATP_INDEX_MODE=config.EATP_INDEX_MODE,
                    EATP_ALL_STATE_CHANNELS_SYNCHRONIZED=True,
                    EATP_AUTHOR_INTERPRETATION_CONFIRMED=False,
                    PLAN_SHA256=sha(STAGE/'plan.json'),
                    WRAPPER_MANIFEST_SHA256=sha(STAGE/'implementation_hashes.json'),
                    RUN_PURPOSE='fresh paired short semantic interpretation study; not a confirmed paper correction')
    return contract


def normalization(self,x):
    if IN_EPISODE:
        role=next((r for r,n in sa._NORMS.items() if n is self),None)
        if role in ('task','machine','agv'):
            COUNTS[role+'_calls']+=1
            if COUNTS[role+'_calls']<=2 or COUNTS[role+'_calls']%100==0:
                env=base.legacy.prior.old.CheckedEnv.last
                if role=='task':
                    es=np.asarray([eatp(env,t['job'],t) for t in env.task_pool] or [0.],dtype=np.float64)
                    want=np.asarray([es.mean(),es.std(),es.min(),es.max()],dtype=np.float32)
                    got=np.asarray(x,dtype=np.float32)[19:23]
                else:
                    assert SELECTED_TASK is not None
                    want=np.asarray([eatp(env,SELECTED_TASK['job'],SELECTED_TASK)],dtype=np.float32)
                    got=np.asarray(x,dtype=np.float32)[[-2 if role=='machine' else -3]]
                np.testing.assert_allclose(got,want,rtol=0,atol=2e-5)
                COUNTS[role+'_checks']+=1
    return ORIGINAL_NORM(self,x)


sa.RunningNorm.__call__=normalization


def trace(self,state,feats,deterministic=False,mask=None,critic_state=None):
    global SELECTED_TASK
    result=base.light_trace(self,state,feats,deterministic,mask,critic_state)
    if IN_EPISODE and self.name=='task':
        env=base.legacy.prior.old.CheckedEnv.last
        SELECTED_TASK=env.task_pool[result[1]]
        es=np.asarray([eatp(env,t['job'],t) for t in env.task_pool],dtype=np.float64)
        seat=np.full(len(es),1/len(es)) if np.ptp(es)<1e-6 else (es.max()-es)/np.ptp(es)
        np.testing.assert_allclose(np.asarray(feats)[:,5],seat,rtol=0,atol=2e-6)
        COUNTS['SEAT_checks']+=1
    return result


base.legacy.prior.traced_act=trace


def checked_episode(agents,case,seed,training=False,collect=False):
    global IN_EPISODE,SELECTED_TASK,COUNTS
    IN_EPISODE=True;SELECTED_TASK=None;COUNTS=Counter()
    try:
        result=base.checked_episode(agents,case,seed,training=training,collect=collect)
        assert COUNTS['SEAT_checks']==result[1]
        assert all(COUNTS[r+'_checks']>0 for r in ex.ROLES)
        result[-1]['EATP_channel_checks']=dict(COUNTS)
        result[-1]['EATP_semantic']=ACTIVE
        return result
    finally:
        IN_EPISODE=False
        # Nested frozen configuration restores literal flags; the process-local
        # selector controls execution, and saved metadata must name that selector.
        restore_metadata()


def evaluate(agents,seeds,cases=None,callback=None):
    rows=[]
    for ci,case in enumerate(cases or read(STAGE/'plan.json')['cases']):
        for seed in seeds:
            r=checked_episode(agents,case,seed)
            rows.append(dict(case_index=ci,case=case,seed=seed,ttc=r[0],done=r[-1]['done'],
                             independent_ttc=r[-1]['independent_ttc'],
                             workload_fingerprint=r[-1]['workload_fingerprint'],
                             EATP_semantic=ACTIVE,EATP_channel_checks=r[-1]['EATP_channel_checks']))
            if callback:callback(len(rows))
    return dict(mean_ttc=float(np.mean([r['ttc'] for r in rows])),rows=rows)


def train(cell,seed,total=300,every=100,start=200,out=None,stop_after=None,cases=None,seeds=None):
    import train_fault_full_budget_v14 as driver
    previous=driver.w
    driver.w=sys.modules[__name__]
    try:
        return driver.train(cell,seed,total=total,validation_every=every,selection_start=start,
                            out=out,stop_after=stop_after,validation_cases=cases,validation_seeds=seeds,
                            scope='short_consistent_EATP_semantics_v24')
    finally:driver.w=previous


def load_model(path,cell):
    prepare(cell)
    agents=base.load_model(path,'A')
    cal=read(Path(path)/'caliber.json')
    assert cal['EATP_SEMANTIC']==cell and cal['EATP_INDEX_MODE']==('literal_eq6' if cell=='literal' else 'pickup_prefix')
    assert cal['EATP_ALL_STATE_CHANNELS_SYNCHRONIZED']
    prepare(cell,agents)
    return agents


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--cell',choices=CELLS,required=True)
    p.add_argument('--seed',type=int,choices=[90,91,92],required=True);a=p.parse_args()
    verify();assert read(STAGE/'preflight_gate.json')['status']=='passed'
    train(a.cell,a.seed)
