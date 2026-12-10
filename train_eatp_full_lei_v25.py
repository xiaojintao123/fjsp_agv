"""Keep the frozen Lei learner; change only the declared EATP interpretation."""
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import argparse
import copy

import eatp_full_common_v25 as c
import train_paired_lei_v16 as prior

ROOT,STAGE=c.ROOT,c.STAGE
tm,sa,torch,np,config,ex=prior.tm,prior.sa,prior.torch,prior.np,prior.config,prior.ex
torch.set_num_threads(1)
ORIGINAL_CONFIGURE=prior.configure
ORIGINAL_EPISODE=prior.episode
ORIGINAL_SAVE=prior.save_model
ORIGINAL_DEFINITION=copy.deepcopy(prior.w.DEFINITION)
ORIGINAL_ACT=prior.w.LeiAgent.act
ORIGINAL_NORM=sa.RunningNorm.__call__
ACTIVE='literal'
IN_EPISODE=False
SELECTED_TASK=None
COUNTS=Counter()


def metadata():
    config.EATP_INDEX_MODE='literal_eq6' if ACTIVE=='literal' else 'pickup_prefix'
    config.OPT_PROFILE='eatp_full_v25_Lei_'+ACTIVE
    config.IMPLEMENTATION_REVISION='eatp_full_v25'


def configure(family,case):ORIGINAL_CONFIGURE(family,case);metadata()
prior.configure=configure


def prepare(cell):
    global ACTIVE
    assert cell in c.CELLS;ACTIVE=cell
    metadata()
    # This dictionary is provenance only; the frozen action/encoder/release
    # implementation remains unchanged. It binds the runtime to its semantic.
    prior.w.DEFINITION=dict(ORIGINAL_DEFINITION,EATP_SEMANTIC=cell,
        EATP_ALL_STATE_CHANNELS_SYNCHRONIZED=True,EATP_AUTHOR_INTERPRETATION_CONFIRMED=False,
        SEMANTIC_WRAPPER_SHA256=c.sha(__file__))
    prior.c=SimpleNamespace(ROOT=ROOT,STAGE=STAGE,read=c.read,sha=c.sha,atomic=c.atomic,
                            append=c.append,choose=c.choose,verify=c.verify,verify_bundle=c.verify_bundle)


def expected(env,job,task):
    if job.completed:return 0.
    i=int(task['op_idx']);stop=min(i+1,len(job.operations)+1) if ACTIVE=='literal' else i
    return env.remaining_processing(job,stop)+env.remaining_delivery(job,stop)


def normalization(self,x):
    if IN_EPISODE:
        role=next((r for r,n in sa._NORMS.items() if n is self),None)
        if role in ('task','machine','agv','high'):
            COUNTS[role+'_calls']+=1
            if COUNTS[role+'_calls']<=2 or COUNTS[role+'_calls']%100==0:
                env=prior.w.d.TraceEnv.last
                if role in ('task','high'):
                    es=np.asarray([expected(env,t['job'],t) for t in env.task_pool] or [0.],dtype=np.float64)
                    want=np.asarray([es.mean(),es.std(),es.min(),es.max()],dtype=np.float32)
                    got=np.asarray(x,dtype=np.float32)[19:23]
                else:
                    assert SELECTED_TASK is not None
                    want=np.asarray([expected(env,SELECTED_TASK['job'],SELECTED_TASK)],dtype=np.float32)
                    got=np.asarray(x,dtype=np.float32)[[-2 if role=='machine' else -3]]
                np.testing.assert_allclose(got,want,rtol=0,atol=2e-5)
                COUNTS[role+'_checks']+=1
    return ORIGINAL_NORM(self,x)
sa.RunningNorm.__call__=normalization


def act(self,state,feats,deterministic=False,mask=None,critic_state=None):
    global SELECTED_TASK
    out=ORIGINAL_ACT(self,state,feats,deterministic,mask,critic_state)
    if IN_EPISODE and self.name=='task':
        env=prior.w.d.TraceEnv.last;SELECTED_TASK=env.task_pool[out[1]]
        es=np.asarray([expected(env,t['job'],t) for t in env.task_pool],dtype=np.float64)
        seat=np.full(len(es),1/len(es)) if np.ptp(es)<1e-6 else (es.max()-es)/np.ptp(es)
        np.testing.assert_allclose(np.asarray(feats)[:,5],seat,rtol=0,atol=2e-6)
        COUNTS['SEAT_checks']+=1
    return out
prior.w.LeiAgent.act=act


def episode(agents,case,seed,training=False,collect=False):
    global IN_EPISODE,SELECTED_TASK,COUNTS
    IN_EPISODE=True;SELECTED_TASK=None;COUNTS=Counter()
    try:
        out=ORIGINAL_EPISODE(agents,case,seed,training=training,collect=collect)
        assert COUNTS['SEAT_checks']==out[1]
        assert all(COUNTS[r+'_checks']>0 for r in ('task','machine','agv','high'))
        out[-1].update(EATP_semantic=ACTIVE,EATP_channel_checks=dict(COUNTS))
        return out
    finally:IN_EPISODE=False;metadata()
prior.episode=episode


def save_model(agents,dims,dest,ep,score,record):
    metadata()
    record=dict(record,EATP_SEMANTIC=ACTIVE,EATP_ALL_STATE_CHANNELS_SYNCHRONIZED=True,
                EATP_AUTHOR_INTERPRETATION_CONFIRMED=False,SEMANTIC_WRAPPER_SHA256=c.sha(__file__))
    return ORIGINAL_SAVE(agents,dims,dest,ep,score,record)
prior.save_model=save_model


def train(cell,seed,total=2000,every=100,start=1500,out=None,stop_after=None,cases=None,seeds=None):
    prepare(cell)
    return prior.train(seed,total=total,every=every,start=start,out=out or STAGE/'training/Lei'/cell,
                       stop_after=stop_after,cases=cases,seeds=seeds)


def load_model(path,cell):
    prepare(cell)
    import evaluate_drl_comparison_v8 as loader
    _,agents,record=loader.load_ppo('Lei',path)
    assert record['EATP_SEMANTIC']==cell
    metadata();return agents


def preflight():
    c.verify();opts=dict(seed=88072,total=8,every=4,start=4,
        cases=[dict(jnew=100,Ag=.025),dict(jnew=100,Ag=.05)],seeds=[88073,88074])
    paths={};initial=None
    from check_paired_lei_v16 import equal,tensor_hash
    for cell in c.CELLS:
        path=train(cell,out=STAGE/'preflight/Lei/continuous'/cell,**opts);paths[cell]=path
        state=torch.load(path/'runtime_latest.pth',map_location='cpu',weights_only=False)
        assert state['episode']==8 and state['updates']>0
        if initial is None:initial=state['initial_signatures']
        else:assert initial==state['initial_signatures']
        for role,parts in state['agents'].items():
            for part in ('actor','critic'):
                changed=tensor_hash(parts[part])!=state['initial_signatures'][f'{role}_{part}']
                assert changed if role!='agv' else not changed
    train('pickup_prefix',out=STAGE/'preflight/Lei/resumed',stop_after=4,**opts)
    resumed=train('pickup_prefix',out=STAGE/'preflight/Lei/resumed',**opts)
    a=torch.load(paths['pickup_prefix']/'runtime_latest.pth',map_location='cpu',weights_only=False)
    b=torch.load(resumed/'runtime_latest.pth',map_location='cpu',weights_only=False)
    for key in ('record','dims','episode','updates','initial_signatures','norm','agents','buffers',
                'validation_records','torch_rng','numpy_rng','python_rng'):equal(a[key],b[key])
    assert a['cycle']['rng'].getstate()==b['cycle']['rng'].getstate()
    # Reuse the already audited immutable v16 literal fixture instead of rerunning it.
    old_path=ROOT/'experiments/paired_lei_20261108/preflight/continuous/seed_88072/runtime_latest.pth'
    old=torch.load(old_path,map_location='cpu',weights_only=False)
    new=torch.load(paths['literal']/'runtime_latest.pth',map_location='cpu',weights_only=False)
    for key in ('dims','episode','updates','initial_signatures','norm','agents','buffers','torch_rng','numpy_rng','python_rng'):equal(new[key],old[key])
    assert new['cycle']['rng'].getstate()==old['cycle']['rng'].getstate()
    ref=c.read(paths['pickup_prefix']/'selection.json')['refs']['selected']
    agents=load_model(paths['pickup_prefix']/ref['path'],'pickup_prefix')
    sample=episode(agents,dict(jnew=100,Ag=.05),88625,training=True,collect=True);checks=0
    for role,buffer in zip(ex.ROLES,sample[2:6]):
        if role=='agv':continue
        for i in range(0,len(buffer),max(1,len(buffer)//25)):
            if not buffer.policy_masks[i]:continue
            with torch.no_grad():
                raw,_=agents[role].actor(torch.as_tensor(buffer.states[i])[None])
                f,m=agents[role]._feats_tensor(buffer.cands[i],buffer.cand_masks[i])
                lp=torch.distributions.Categorical(logits=prior.w.logits(role,raw,f,m,1.)).log_prob(torch.tensor([buffer.act_idx[i]])).item()
            np.testing.assert_allclose(lp,buffer.log_probs[i],rtol=0,atol=1e-5);checks+=1
    c.atomic(STAGE/'preflight_Lei.json',dict(status='passed',new_training_episodes=24,validation_schedules=24,
        cached_literal_training_prefix_bitwise_equal=True,paired_initialization_verified=True,
        resume_bitwise_equal=True,learned_actors_and_critics_updated=True,fixed_AGV_unchanged=True,
        EATP_all_four_state_channels_verified=True,categorical_density_checks=checks,extra_sampling_schedules=1))
    print('v25 Lei semantic preflight passed',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['preflight','train'])
    p.add_argument('--cell',choices=c.CELLS);p.add_argument('--seed',type=int,choices=[90,91,92]);a=p.parse_args()
    if a.mode=='preflight':preflight()
    else:
        assert c.read(STAGE/'preflight_gate.json')['status']=='passed'
        train(a.cell,a.seed)
