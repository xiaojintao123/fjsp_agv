"""Extend exact v24 main-model trajectories; only budget metadata is migrated."""
from pathlib import Path
import argparse
import json
import shutil
import sys
import time
from types import SimpleNamespace

import eatp_full_common_v25 as c
import eatp_short_v24 as old

ROOT,STAGE=c.ROOT,c.STAGE
tm,sa,config,np,torch=old.tm,old.sa,old.config,old.np,old.torch
ex,ProblemCycle,legacy=old.ex,old.ProblemCycle,old.legacy
read,atomic,sha=c.read,c.atomic,c.sha
verify_checkpoint_bundle=c.verify_bundle
initial_signatures=old.initial_signatures
ACTIVE='literal'


def verify():c.verify();old.verify()


def metadata():
    config.EATP_INDEX_MODE='literal_eq6' if ACTIVE=='literal' else 'pickup_prefix'
    config.OPT_PROFILE='eatp_full_v25_main_'+ACTIVE
    config.IMPLEMENTATION_REVISION='eatp_full_v25'


def prepare(cell,agents=None):
    global ACTIVE
    ACTIVE=cell
    contract=old.prepare(cell,agents);metadata()
    contract.update(OPT_PROFILE=config.OPT_PROFILE,IMPLEMENTATION_REVISION=config.IMPLEMENTATION_REVISION,
        PLAN_SHA256=sha(STAGE/'plan.json'),WRAPPER_MANIFEST_SHA256=sha(STAGE/'implementation_hashes.json'),
        RUN_PURPOSE='full matched EATP semantic study; original public definition retained',
        CONTINUATION_POLICY='preserve all numerical state; extend existing 2000-horizon trajectories')
    return contract


def configure(family,case):old.configure(family,case);metadata()


def checked_episode(agents,case,seed,training=False,collect=False):
    try:return old.checked_episode(agents,case,seed,training=training,collect=collect)
    finally:metadata()


def evaluate(agents,seeds,cases=None,callback=None):
    try:return old.evaluate(agents,seeds,cases,callback)
    finally:metadata()


def record(cell,seed,total,every,start,cases,seeds):
    import train_fault_full_budget_v14 as driver
    contract=prepare(cell)
    return dict(**contract,SEED=seed,EPISODES=total,LEARNING_RATE_HORIZON=2000,FAMILY='breakdown',
        RUN_SCOPE='full_consistent_EATP_v25',RECOVERY_DRIVER_SHA256=sha(Path(driver.__file__)),
        VALIDATION_EVERY=every,VALIDATION_SEEDS=seeds,VALIDATION_CASES=cases,PRIMARY_SELECTION_START=start,
        CHECKPOINT_SELECTION='minimum fixed-validation TTC in pre-registered late interval; earlier episode breaks exact ties',
        PROBLEM_REFRESH='after_MUC_update',ROLE_SEED_SCHEME='seed+104729*(role_index+1); rollout seed+1000000',
        ACTION_DIST='gaussian',POPART_ENABLED=True,W_ADJ_VALUES=dict(config.W_ADJ_VALUES))


def migrate(source,dest,cell,seed,total,every,start,cases,seeds):
    verify();source=Path(source);dest=Path(dest)
    assert source.resolve().is_relative_to(ROOT.resolve()) and dest.resolve().is_relative_to(STAGE.resolve())
    wanted=record(cell,seed,total,every,start,cases,seeds)
    source_hash=sha(source/'runtime_latest.pth')
    if dest.exists():
        receipt=read(dest/'continuation.json')
        assert receipt['source_runtime_sha256']==source_hash
        assert read(dest/'protocol.json')==wanted
        return dest
    state=torch.load(source/'runtime_latest.pth',map_location='cpu',weights_only=False)
    assert state['record']['LEARNING_RATE_HORIZON']==2000 and state['record']['SEED']==seed
    assert state['record']['EATP_SEMANTIC']==cell and state['episode']<total
    before=dict(state);before_record=state['record']
    dest.parent.mkdir(parents=True,exist_ok=True)
    temp=dest.parent/f'.continuation_{cell}_{seed}_{time.time_ns()}'
    assert temp.resolve().is_relative_to(STAGE.resolve())
    temp.mkdir()
    skip={'runtime_latest.pth','runtime_previous.pth','protocol.json','progress.json','selection.json','curve.json','population_audit.json'}
    for entry in source.iterdir():
        if entry.name in skip or entry.name.startswith('runtime_next_'):continue
        assert entry.resolve().is_relative_to(source.resolve())
        if entry.is_dir():shutil.copytree(entry,temp/entry.name)
        else:shutil.copy2(entry,temp/entry.name)
    state['record']=wanted
    torch.save(state,temp/'runtime_latest.pth');shutil.copy2(temp/'runtime_latest.pth',temp/'runtime_previous.pth')
    restored=torch.load(temp/'runtime_latest.pth',map_location='cpu',weights_only=False)
    from check_fault_factorial_v11 import equal
    for key in before:
        if key in ('record','cycle'):continue
        equal(before[key],restored[key])
    assert before['cycle']['rng'].getstate()==restored['cycle']['rng'].getstate()
    assert before_record!=restored['record'] and restored['record']==wanted
    for ref in state['validation_records']:
        verify_checkpoint_bundle(temp/ref['path'])
        assert sha(temp/ref['path']/'checkpoint_manifest.json')==ref['manifest_sha256']
    atomic(temp/'protocol.json',wanted)
    atomic(temp/'continuation.json',dict(status='committed',source=str(source),source_runtime_sha256=source_hash,
           source_episode=state['episode'],target_budget=total,source_record=before_record,
           numerical_state_bitwise_unchanged=True,optimizer_buffers_normalizers_and_RNG_preserved=True))
    atomic(temp/'progress.json',dict(status='queued',episode=state['episode'],committed_episode=state['episode'],total=total))
    # A directory rename publishes the prepared continuation atomically. Both
    # resolved paths are explicitly restricted to the new experiment directory.
    assert temp.resolve().is_relative_to(STAGE.resolve()) and dest.resolve().is_relative_to(STAGE.resolve())
    temp.rename(dest)
    assert sha(source/'runtime_latest.pth')==source_hash
    return dest


def train(cell,seed,total=2000,every=100,start=1500,out=None,stop_after=None,cases=None,seeds=None):
    import train_fault_full_budget_v14 as driver
    p=c.verify();cases=cases or p['cases'];seeds=seeds or p['validation_seeds']
    previous=driver.w;driver.w=sys.modules[__name__]
    try:return driver.train(cell,seed,total=total,validation_every=every,selection_start=start,
                           out=out or STAGE/'training/main',stop_after=stop_after,
                           validation_cases=cases,validation_seeds=seeds,scope='full_consistent_EATP_v25')
    finally:driver.w=previous


def load_model(path,cell):
    agents=old.load_model(path,cell);prepare(cell,agents);return agents


def initialize_continuations():
    p=c.verify()
    for seed in p['training_seeds']:
        for cell in c.CELLS:
            source=Path(p['main_continuations'][f'{cell}/{seed}']['path'])
            assert sha(source/'runtime_latest.pth')==p['main_continuations'][f'{cell}/{seed}']['runtime_sha256']
            migrate(source,c.folder('main',cell,seed),cell,seed,2000,100,1500,p['cases'],p['validation_seeds'])
    atomic(STAGE/'main_continuation_gate.json',dict(status='passed',models=6,preserved_episodes=1800,
           numerical_state_unchanged=True,source_data_unmodified=True))


def preflight():
    c.verify();paths={}
    opts=dict(seed=88110,total=12,every=4,start=8,
              cases=[dict(jnew=100,Ag=.025),dict(jnew=100,Ag=.05)],seeds=[88521,88522])
    from check_fault_factorial_v11 import equal
    keys=('dims','episode','updates','initial_signatures','norm','agents','buffers','torch_rng','numpy_rng','python_rng','normalization_audit')
    for cell in c.CELLS:
        # Existing v24 eight-episode fixtures use exactly the same 2000-episode
        # LR horizon and fixed validation instances. Their files stay untouched.
        source=old.STAGE/'preflight/continuous'/cell/'seed_88110'
        target=STAGE/'preflight/main/migrated'/cell/'seed_88110'
        migrate(source,target,cell,88110,12,4,8,opts['cases'],opts['seeds'])
        path=train(cell,out=STAGE/'preflight/main/migrated',**opts);paths[cell]=path
        import train_fault_full_budget_v14 as driver
        reference_api=SimpleNamespace(**vars(old));reference_api.STAGE=STAGE
        previous=driver.w;driver.w=reference_api
        try:
            reference=driver.train(cell,88110,total=12,validation_every=4,selection_start=8,
                out=STAGE/'preflight/main/uninterrupted',validation_cases=opts['cases'],validation_seeds=opts['seeds'],
                scope='short_consistent_EATP_semantics_v24')
        finally:driver.w=previous
        a=torch.load(path/'runtime_latest.pth',map_location='cpu',weights_only=False)
        b=torch.load(reference/'runtime_latest.pth',map_location='cpu',weights_only=False)
        for key in keys:equal(a[key],b[key])
        assert a['cycle']['rng'].getstate()==b['cycle']['rng'].getstate()
        ha=[json.loads(s) for s in (path/'history.jsonl').read_text(encoding='utf8').splitlines()]
        hb=[json.loads(s) for s in (reference/'history.jsonl').read_text(encoding='utf8').splitlines()]
        equal(ha,hb)
        assert a['episode']==12 and a['updates']>0
    atomic(STAGE/'preflight_main.json',dict(status='passed',new_training_episodes=32,validation_schedules=32,
           prior_fixture_episodes_reused=16,metadata_only_migration_verified=True,
           continuation_matches_uninterrupted_bitwise=True,source_v24_preserved=True))
    print('v25 main continuation preflight passed',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['preflight','initialize','train'])
    p.add_argument('--cell',choices=c.CELLS);p.add_argument('--seed',type=int,choices=[90,91,92]);a=p.parse_args()
    if a.mode=='preflight':preflight()
    elif a.mode=='initialize':initialize_continuations()
    else:
        assert c.read(STAGE/'preflight_gate.json')['status']=='passed'
        train(a.cell,a.seed)
