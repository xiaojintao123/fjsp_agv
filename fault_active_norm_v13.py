"""Conditional short screen: machine RMS statistics only on active machine actions.

Uses the unchanged v11 recoverable driver and fixed v10 networks/decoder/reward.
This is a labelled local normalization-population choice, not author source.
"""
from pathlib import Path
import argparse
import copy
import json
import math
import statistics as st
import sys
import fault_factorial_v11 as prior
import fault_norm_agv_v12 as parent

ROOT=parent.ROOT
STAGE=parent.STAGE/'training_flow_screen'
tm,sa,config,np,torch=prior.tm,prior.sa,prior.config,prior.np,prior.torch
ex,configure,ProblemCycle=prior.ex,prior.configure,prior.ProblemCycle
read,atomic,sha=prior.read,prior.atomic,prior.sha
verify_checkpoint_bundle=prior.verify_checkpoint_bundle
validation_cases=prior.validation_cases
MASK_ACTIVE=True
ORIGINAL_MACHINE=tm.build_machine_state
AUDIT_TOTALS=dict(active=0,inactive=0,skipped_updates=0)


def verify():prior.verify();parent.verify()


def prepare(variant,agents=None):
    global MASK_ACTIVE
    assert variant in ('control','fix')
    MASK_ACTIVE=variant=='fix'
    contract=prior.prepare('tie_only',agents)
    config.OPT_PROFILE='active_machine_rms_v13_'+variant
    config.IMPLEMENTATION_REVISION='active_machine_rms_v13'
    contract.update(VARIANT=variant,OPT_PROFILE=config.OPT_PROFILE,
        IMPLEMENTATION_REVISION=config.IMPLEMENTATION_REVISION,MACHINE_NORM_ACTIVE_ONLY=MASK_ACTIVE,
        PLAN_SHA256=sha(parent.STAGE/'plan.json'),WRAPPER_MANIFEST_SHA256=sha(parent.STAGE/'implementation_hashes.json'),
        RUN_PURPOSE='conditional short normalization-flow validation; same checkpoint carries its own statistics')
    return contract


def checked_episode(agents,family,case,seed,training=False,collect=False):
    calls=dict(active=0,inactive=0,skipped_updates=0)
    before=sa._NORMS['machine'].count
    def masked_machine(env,task,gs=None):
        norm=sa._NORMS['machine'];flag=norm.training;count=norm.count
        active=task['type']=='to_machine'
        if training:calls['active' if active else 'inactive']+=1
        if MASK_ACTIVE and not active:norm.training=False
        try:result=ORIGINAL_MACHINE(env,task,gs)
        finally:norm.training=flag
        if flag:
            expected=1 if active or not MASK_ACTIVE else 0
            assert norm.count-count==expected
            if not active and MASK_ACTIVE:calls['skipped_updates']+=1
        return result
    old=tm.build_machine_state;tm.build_machine_state=masked_machine
    try:result=prior.checked_episode(agents,family,case,seed,training=training,collect=collect)
    finally:tm.build_machine_state=old
    if training:
        expected=calls['active']+(0 if MASK_ACTIVE else calls['inactive'])
        assert sa._NORMS['machine'].count-before==expected
        for key,value in calls.items():AUDIT_TOTALS[key]+=value
        result[-1]['normalization_population']=calls
    return result


def evaluate(agents,seeds):
    rows=[]
    for index,case in enumerate(validation_cases('breakdown')):
        for seed in seeds:
            r=checked_episode(agents,'breakdown',case,seed)
            rows.append(dict(case_index=index,case=case,seed=seed,ttc=r[0],done=r[-1]['done'],
                independent_ttc=r[-1]['independent_ttc'],original_instance_preserved=True))
    return dict(mean_ttc=float(np.mean([r['ttc'] for r in rows])),rows=rows)


def driver_train(variant,seed,episodes=2000,stop_after=128,out=None):
    import train_fault_factorial_v11 as driver
    driver.w=sys.modules[__name__]
    return driver.train('breakdown',variant,seed,episodes=episodes,validation_every=64,
                        stop_after=stop_after,out=out or STAGE/'training')


def checkpoint(variant,seed):
    if variant=='control' and seed in (81,82):
        return prior.STAGE/'training/tie_only/breakdown'/f'seed_{seed}/best'
    return STAGE/('replication' if seed==83 else 'training')/variant/'breakdown'/f'seed_{seed}/best'


def load_model(path,variant):
    agents=prior.load_model(path,'tie_only')
    cal=read(Path(path)/'caliber.json')
    assert cal.get('MACHINE_NORM_ACTIVE_ONLY',False)==(variant=='fix')
    return agents


def preflight():
    from check_fault_factorial_v11 import equal
    assert read(parent.STAGE/'diagnosis.json')['active_only_rms_screen_supported']
    continuous=driver_train('fix',88020,episodes=8,stop_after=None,out=STAGE/'preflight/continuous')
    first=torch.load(continuous/'runtime_previous.pth',map_location='cpu',weights_only=False)
    last=torch.load(continuous/'runtime_latest.pth',map_location='cpu',weights_only=False)
    assert first['episode']==0 and last['episode']==8 and last['updates']>0
    for role in ex.ROLES:
        for part in ('actor','critic'):
            assert any(not torch.equal(v,first['agents'][role][part][k]) for k,v in last['agents'][role][part].items())
    assert last['norm']['machine']['count']<last['norm']['task']['count']
    driver_train('fix',88020,episodes=8,stop_after=4,out=STAGE/'preflight/resumed')
    resumed=driver_train('fix',88020,episodes=8,stop_after=None,out=STAGE/'preflight/resumed')
    b=torch.load(resumed/'runtime_latest.pth',map_location='cpu',weights_only=False)
    for key in ('record','dims','episode','updates','best','best_ep','norm','buffers','agents','torch_rng','numpy_rng','python_rng'):
        equal(last[key],b[key])
    assert last['cycle']['rng'].getstate()==b['cycle']['rng'].getstate()
    agents=load_model(continuous/'best','fix');prepare('fix',agents)
    r=checked_episode(agents,'breakdown',dict(jnew=100,Ag=.05),88021,training=True,collect=True)
    assert r[-1]['normalization_population']['skipped_updates']>0
    checks=0
    for role,buffer in zip(ex.ROLES,r[2:5]):
        for i in range(0,len(buffer),max(1,len(buffer)//24)):
            if not buffer.policy_masks[i]:continue
            with torch.no_grad():
                mean,std=agents[role].actor(torch.as_tensor(buffer.states[i])[None]);assert bool(torch.all(std==1))
                raw=torch.as_tensor(buffer.actions[i])[None]
                lp=torch.distributions.Normal(mean,std).log_prob(raw).sum(-1).item()
                np.testing.assert_allclose(lp,buffer.log_probs[i],rtol=0,atol=1e-5)
                f,m=agents[role]._feats_tensor(buffer.cands[i],buffer.cand_masks[i])
                assert int(tm.select_candidate_indices(role,raw,f,m,agents[role].logit_scale).item())==buffer.act_idx[i]
            checks+=1
    verify();atomic(STAGE/'preflight_gate.json',dict(status='passed',training_episodes=16,
        continuous8_vs_4plus4_bitwise_equal=True,all_networks_updated=True,
        active_only_machine_count_verified=True,sampling_reconstruction_checks=checks,
        extra_sampling_schedules=1,formal_retraining_allowed=False))


def screen():
    values={variant:{} for variant in ('control','fix')}
    for variant in values:
        for seed in (81,82):
            folder=checkpoint(variant,seed).parent;p=read(folder/'progress.json')
            assert p['episode']==128
            history=[json.loads(s) for s in (folder/'history.jsonl').read_text(encoding='utf8').splitlines()]
            assert [r['episode'] for r in history]==list(range(1,129)) and all(r['done'] for r in history)
            values[variant][str(seed)]=p['best_validation_ttc']
    original=read(parent.base.STAGE/'selection.json')['values']['baseline']['breakdown']
    means={v:st.mean(x.values()) for v,x in values.items()}
    total_change=(means['fix']/st.mean(original.values())-1)*100
    incremental=(means['fix']/means['control']-1)*100
    seed_changes={s:(values['fix'][s]/values['control'][s]-1)*100 for s in ('81','82')}
    passed=total_change<=-5 and incremental<0 and max(seed_changes.values())<=5
    locked={}
    if passed:
        for v in values:
            for seed in (81,82):
                path=checkpoint(v,seed)
                locked[f'{v}/{seed}']=dict(path=str(path),manifest_sha256=sha(path/'checkpoint_manifest.json'))
    result=dict(status='complete',screen_passed=passed,values=values,means=means,
        original_baseline_change_pct=total_change,incremental_change_pct=incremental,seed_changes_pct=seed_changes,
        locked_checkpoints=locked,plan_sha256=sha(parent.STAGE/'plan.json'),formal_retraining_started=False)
    path=STAGE/'selection.json'
    if path.exists():assert read(path)==result
    else:atomic(path,result)


def confirm(variant,seed):
    path=checkpoint(variant,seed);lock=read(STAGE/'confirmation_lock.json')['checkpoints'][f'{variant}/{seed}']
    assert sha(path/'checkpoint_manifest.json')==lock['manifest_sha256']
    prepare(variant);agents=load_model(path,variant)
    result=evaluate(agents,list(range(67000,67005)))
    verify();atomic(STAGE/'confirmation'/f'{variant}_{seed}.json',dict(status='complete',**result,
        checkpoint=lock,training_seed=seed,variant=variant,training_episodes_added=0))


def report():
    selection=read(STAGE/'selection.json');confirmed=False;fresh={}
    if selection['screen_passed']:
        data={v:{} for v in ('control','fix')}
        for v in data:
            for seed in (81,82,83):
                result=read(STAGE/'confirmation'/f'{v}_{seed}.json')
                assert len(result['rows'])==30 and all(r['done'] for r in result['rows'])
                data[v][str(seed)]=result['mean_ttc']
        effects={s:(data['fix'][s]/data['control'][s]-1)*100 for s in ('81','82','83')}
        pct=(st.mean(data['fix'].values())/st.mean(data['control'].values())-1)*100
        confirmed=pct<0 and max(effects.values())<=5 and effects['83']<0
        fresh=dict(values=data,change_pct=pct,seed_changes_pct=effects)
    atomic(STAGE/'optimization_gate.json',dict(status='complete',screen=selection,
        fresh_confirmation=fresh,improvement_confirmed=confirmed,formal_retraining_started=False,
        formal_retraining_ready=False,next_step='cross-family regression and full-budget matched comparison' if confirmed
        else 'do not extend training blindly; the registered short-screen or confirmation gate was not met'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['preflight','train','screen','confirm','report'])
    p.add_argument('--variant',choices=['control','fix'],default='fix');p.add_argument('--seed',type=int,default=81)
    p.add_argument('--phase',choices=['screen','replication'],default='screen');a=p.parse_args();verify()
    assert read(parent.STAGE/'diagnosis.json')['active_only_rms_screen_supported']
    STAGE.mkdir(parents=True,exist_ok=True)
    if a.mode=='preflight':preflight()
    elif a.mode=='train':
        assert read(STAGE/'preflight_gate.json')['status']=='passed'
        if a.phase=='screen':assert a.seed in (81,82) and a.variant=='fix'
        else:assert a.seed==83 and read(STAGE/'selection.json')['screen_passed']
        path=driver_train(a.variant,a.seed,out=STAGE/('replication' if a.phase=='replication' else 'training'))
        atomic(path/'population_audit.json',dict(status='complete',observed_training_segment_counts=AUDIT_TOTALS,
            final_normalizer_counts={r:n.count for r,n in sa._NORMS.items()},active_only=a.variant=='fix'))
    elif a.mode=='screen':screen()
    elif a.mode=='confirm':confirm(a.variant,a.seed)
    else:report()
