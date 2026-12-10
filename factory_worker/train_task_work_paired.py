"""Execute the frozen180-episode study, with episode-boundary recovery.

Registration remains immutable. Execution code is separately frozen/admitted.
The tiny harness is a separate two-episode technical fixture, not study data.
"""
import argparse
from contextlib import contextmanager
from copy import deepcopy
import gzip
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from time import perf_counter, sleep
import traceback

from .atomic_io import atomic_json
from .paired_common import digest, fingerprint, save_checkpoint, replace_text, run_lock
from .prepare_task_work_paired import verify, validation_key, physical_fingerprint
from .delivery_learning import episode, update_joint
from .masked_delivery import sample_masked, cache_summary
from .task_work_cache import sample_task_work
from .task_work_update import update_task_work
from .task_work_optimizer import (restore_legacy_adam, load_task_work_checkpoint,
                                 make_task_work_checkpoint, optimizer_by_name)
from .runner import torch_runtime


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def directory(root, arm, seed): return Path(root)/'models'/arm/f'seed_{seed}'
def canonical(directory, ep): return directory/('step0.pt' if ep == 0 else f'checkpoint_{ep:03d}.pt')
def case_path(root, split, c): return Path(root)/'datasets'/split/f"case_{c['scenario']}_{c['data_seed']}.json"


@contextmanager
def preserve_rng():
    torch = torch_runtime(); state = random.getstate()
    try:
        with torch.random.fork_rng(devices=[]): yield
    finally: random.setstate(state)


def load_model(payload, arm, restore_rng=False):
    torch = torch_runtime()
    if arm == 'task_work':
        model, opt = load_task_work_checkpoint(payload, restore_rng=restore_rng)
    else:
        if payload.get('schema') != 'legacy_order_20_12_22_v1': raise ValueError('Baseline schema mismatch')
        from .policy import WorkerCooperativePolicy
        with torch.random.fork_rng(devices=[]): model = WorkerCooperativePolicy(20,12,22)
        model.load_state_dict(payload['state_dict']); opt = restore_legacy_adam(model, payload)
        if restore_rng:
            torch.set_rng_state(payload['torch_rng']); random.setstate(payload['python_rng'])
    return model, opt


def boundary(model, optimizer, arm, pair, ep, row=None):
    torch = torch_runtime()
    if arm == 'task_work':
        payload = make_task_work_checkpoint(model, optimizer, source=pair, kind='training_boundary', adapter_training_episodes=ep)
    else:
        view = optimizer_by_name(model, optimizer)
        payload = {'schema':'legacy_order_20_12_22_v1','state_dict':deepcopy(model.state_dict()),
                   'optimizer':deepcopy(optimizer.state_dict()),'optimizer_param_names':[g['param_names'] for g in view['groups']],
                   'torch_rng':torch.get_rng_state().clone(),'python_rng':random.getstate(),'source':pair}
    payload.update(arm=arm,episode=ep,rng_seed=pair['training_seed'],row=row)
    return payload


def sample_for(arm):
    return sample_task_work if arm == 'task_work' else lambda m,e,deterministic=False: sample_masked(m,e,deterministic,'guided_gate')


def pick_validation(d, p):
    records = [read(f) for f in d.glob('validation_*.json')]
    if not records or any(v['episode'] not in p['validation']['episodes'] for v in records): raise ValueError('Invalid validation records')
    chosen = min(records, key=lambda r:(tuple(r['key']),r['episode']))
    selection = {k:chosen[k] for k in ('arm','rng_seed','episode','key','checkpoint','checkpoint_sha256')}
    atomic_json(d/'selection.json',selection)
    return selection


def validate(root, p, pair, arm, ep, checkpoint, status):
    torch = torch_runtime(); d = checkpoint.parent; marker = d/f'validation_{ep:03d}.json'
    if not marker.exists():
        status('validation',episode=ep,current_decisions=0)
        results=[]
        with preserve_rng():
            model,_ = load_model(torch.load(checkpoint,map_location='cpu',weights_only=False),arm);model.eval()
            for c in p['cases']['validation']:
                case=read(case_path(root,'validation',c))
                _,_,r,_=episode(case,model,deterministic=True,sampler=sample_for(arm));results.append({**c,**r})
        atomic_json(marker,{'arm':arm,'rng_seed':pair['training_seed'],'episode':ep,'checkpoint':str(checkpoint),
            'checkpoint_sha256':digest(checkpoint),'key':list(validation_key(results)),'results':results})
    saved=read(marker)
    if saved['checkpoint_sha256']!=digest(checkpoint) or len(saved['results'])!=len(p['cases']['validation']):
        raise ValueError('Validation checkpoint/coverage changed')
    pick_validation(d,p)


def recover(root,p,pair,arm):
    """Immutable episode checkpoints are commits; JSON rows/last are views."""
    torch=torch_runtime();d=directory(root,arm,pair['training_seed']);d.mkdir(parents=True,exist_ok=True)
    if not (d/'step0.pt').exists():
        if list(d.glob('checkpoint_*.pt')) or (d/'last.pt').exists():raise ValueError('Missing immutable step0')
        initial=Path(root)/'initial'/f"pair_{pair['training_seed']}"/f'{arm}.pt'
        payload=torch.load(initial,map_location='cpu',weights_only=False)
        model,opt=load_model(payload,arm,restore_rng=True)
        save_checkpoint(d/'step0.pt',boundary(model,opt,arm,pair,0))
    paths=sorted(d.glob('checkpoint_*.pt'));eps=[int(f.stem.split('_')[-1]) for f in paths]
    if eps!=list(range(1,max(eps,default=0)+1)) or max(eps,default=0)>p['episodes_per_model']:
        raise ValueError('Episode checkpoint history is incomplete')
    for ep,path in zip(eps,paths):
        if not (d/f'episode_{ep:03d}.json').exists():
            payload=torch.load(path,map_location='cpu',weights_only=False)
            if payload['episode']!=ep or payload['row'] is None:raise ValueError('Committed episode row missing')
            atomic_json(d/f'episode_{ep:03d}.json',payload['row'])
    done=max(eps,default=0);path=canonical(d,done);payload=torch.load(path,map_location='cpu',weights_only=False)
    if payload.get('arm')!=arm or payload.get('rng_seed')!=pair['training_seed']:raise ValueError('Resume identity mismatch')
    model,opt=load_model(payload,arm,restore_rng=True)
    save_checkpoint(d/'last.pt',payload)
    return d,model,opt,done


def train_one(root,p,pair,arm):
    torch=torch_runtime();root=Path(root);seed=pair['training_seed']
    status_path=root/'worker_status'/f'{arm}_{seed}.json';status_path.parent.mkdir(exist_ok=True)
    def status(phase,**kw):
        atomic_json(status_path,{'phase':phase,'version':arm,'training_seed':seed,**kw})
    try:
        d,model,opt,done=recover(root,p,pair,arm)
        for ep in p['validation']['episodes']:
            if ep<=done:validate(root,p,pair,arm,ep,canonical(d,ep),status)
        for ep in range(done+1,p['episodes_per_model']+1):
            c=p['cases']['train'][ep-1];case=read(case_path(root,'train',c))
            status('training_rollout',episode=ep,current_decisions=0,data_seed=c['data_seed'])
            before={n:v.detach().clone() for n,v in model.state_dict().items()};start=perf_counter();model.train()
            ds,rewards,r,_=episode(case,model,collect=True,sampler=sample_for(arm),
                progress=lambda n,t,delivered:status('training_rollout',episode=ep,current_decisions=n,effective_minutes=t,delivered=delivered))
            summary=cache_summary(ds)
            if summary['forbidden_executed'] or summary['voluntary_waits']:raise ValueError('Guidance/support execution error')
            status('ppo_update',episode=ep,current_decisions=len(ds))
            cfg=p['PPO'];fn=update_task_work if arm=='task_work' else update_joint
            stats=fn(model,opt,ds,rewards,epochs=cfg['epochs'],minibatch=cfg['minibatch'])
            if arm=='task_work':stats['probability_replay_error']=stats['joint_probability_replay_error']
            delta={role:float(torch.cat([(v-before[n]).flatten() for n,v in model.state_dict().items() if n.startswith(role)]).norm())
                   for role in ('task_actor','worker_actor','critic')}
            if arm=='task_work':
                work_norm=float(model.task_actor.work_weight.detach().norm());work_step=float(opt.state[model.task_actor.work_weight]['step'])
            else:work_norm=0.;work_step=0.
            row={**c,**r,**stats,'version':arm,'rng_seed':seed,'training_seed':seed,'episode':ep,
                 'cache':summary,'role_parameter_delta_norms':delta,'work_column_norm':work_norm,'work_column_Adam_step':work_step,
                 'elapsed_seconds':perf_counter()-start}
            payload=boundary(model,opt,arm,pair,ep,row)
            committed=canonical(d,ep)
            if committed.exists():raise ValueError('Refusing to overwrite an immutable episode commit')
            save_checkpoint(committed,payload)
            atomic_json(d/f'episode_{ep:03d}.json',row);save_checkpoint(d/'last.pt',payload)
            print(json.dumps({'arm':arm,'seed':seed,'episode':ep,'TTC':r['delivery']['weighted_tardiness_minutes'],'replay':stats['probability_replay_error']}),flush=True)
            if ep in p['validation']['episodes']:validate(root,p,pair,arm,ep,committed,status)
        status('training_complete',episode=p['episodes_per_model'],completed=p['episodes_per_model'])
    except Exception as exc:
        status('failed',error=str(exc));(d/'failure.txt' if 'd' in locals() else root/f'failure_{arm}_{seed}.txt').write_text(traceback.format_exc(),encoding='utf-8');raise


def refresh_curves(root):
    root=Path(root)
    train=[read(f) for f in sorted(root.glob('models/*/seed_*/episode_*.json'))]
    validation=[]
    for f in sorted(root.glob('models/*/seed_*/validation_*.json')):
        v=read(f);validation.extend({'arm':v['arm'],'rng_seed':v['rng_seed'],'episode':v['episode'],**r} for r in v['results'])
    replace_text(root/'training.jsonl',''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in train))
    replace_text(root/'validation.jsonl',''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in validation))
    return train,validation


def lock_selections(root,p):
    root=Path(root);selections=[];locked=(root/'selection_lock.json').exists()
    for pair in p['pairs']:
        for arm in p['arms']:
            d=directory(root,arm,pair['training_seed'])
            if len(list(d.glob('episode_*.json')))!=p['episodes_per_model'] or not canonical(d,p['episodes_per_model']).exists():
                raise ValueError('Test locked: every training arm must finish its budget first')
            records=[read(f) for f in d.glob('validation_*.json')]
            if {r['episode'] for r in records}!=set(p['validation']['episodes']):raise ValueError('Test locked: validation incomplete')
            for r in records:
                if tuple(r['key'])!=validation_key(r['results']):raise ValueError('Validation key/result mismatch')
            best=min(records,key=lambda r:(tuple(r['key']),r['episode']))
            chosen={k:best[k] for k in ('arm','rng_seed','episode','key','checkpoint','checkpoint_sha256')}
            if locked:
                if not (d/'selection.json').exists() or read(d/'selection.json')!=chosen:raise ValueError('Locked selection no longer matches validation')
            elif not (d/'selection.json').exists() or read(d/'selection.json')!=chosen:atomic_json(d/'selection.json',chosen)
            if digest(chosen['checkpoint'])!=chosen['checkpoint_sha256']:raise ValueError('Selected checkpoint changed')
            selections.append({**chosen,'selection_file':str(d/'selection.json'),'selection_sha256':digest(d/'selection.json'),
                               'last_checkpoint':str(canonical(d,p['episodes_per_model'])),'last_sha256':digest(canonical(d,p['episodes_per_model']))})
    lock={'protocol_sha256':digest(root/'protocol.json'),'selections':selections,'training_episodes':p['total_training_episodes']}
    path=root/'selection_lock.json'
    if path.exists() and read(path)!=lock:raise ValueError('Frozen validation selections changed')
    if not path.exists():atomic_json(path,lock);(root/'selection_lock.sha256').write_text(digest(path),encoding='utf-8')
    if digest(path)!=(root/'selection_lock.sha256').read_text().strip():raise ValueError('Selection lock changed')
    return lock


def generate_tests(root,p):
    root=Path(root);lock_selections(root,p)
    if (root/'test_dataset_manifest.json').exists():
        for r in read(root/'test_dataset_manifest.json'):
            if digest(r['path'])!=r['sha256']:raise ValueError('Held-out case changed')
        return
    from .delivery_stress_data import make_profile,make_case
    directory=root/'datasets'/'test';directory.mkdir(exist_ok=True)
    witnesses=root/'witnesses'/'test';witnesses.mkdir(parents=True,exist_ok=True)
    seen={r['physical_sha256'] for r in read(root/'dataset_manifest.json')};manifest=[]
    bundle=read(p['base_bundle'])
    for profile in p['profiles']['test']:
        witness=make_profile(bundle,profile)
        with gzip.open(witnesses/f"profile_{profile['profile_seed']}.jsonl.gz",'wt',encoding='utf-8',compresslevel=3) as f:
            for r in witness['records']:f.write(json.dumps(r,ensure_ascii=False)+'\n')
        for c in [c for c in p['cases']['test'] if c['profile_seed']==profile['profile_seed']]:
            case,_=make_case(bundle,witness,c['scenario'],c['slack_minutes'],c['data_seed'])
            case['assumptions']['efficiency']='S0/S2 homogeneous duration_factor1.0, synthetic profiles'
            h=physical_fingerprint(case)
            if h in seen:raise ValueError('Held-out physical instance duplicates a prepared split; no resampling allowed')
            seen.add(h);path=case_path(root,'test',c);atomic_json(path,case)
            manifest.append({**c,'path':str(path),'sha256':digest(path),'physical_sha256':h})
    if len(manifest)!=len(p['cases']['test']):raise ValueError('Held-out coverage incomplete')
    atomic_json(root/'test_dataset_manifest.json',manifest)


def test_models(root,p,pair,arm):
    root=Path(root);torch=torch_runtime();lock=lock_selections(root,p)
    chosen=next(v for v in lock['selections'] if v['arm']==arm and v['rng_seed']==pair['training_seed'])
    d=directory(root,arm,pair['training_seed']);labels=[('step0',canonical(d,0)),('selected',Path(chosen['checkpoint'])),('last',canonical(d,p['episodes_per_model']))]
    for label,path in labels:
        payload=torch.load(path,map_location='cpu',weights_only=False);model,_=load_model(payload,arm);model.eval()
        for c in p['cases']['test']:
            atomic_json(root/'worker_status'/f'test_{arm}_{pair["training_seed"]}.json',{'phase':'independent_test','version':arm,'training_seed':pair['training_seed'],'label':label,'data_seed':c['data_seed']})
            uid=f"d{c['data_seed']}_{arm}_s{pair['training_seed']}_e{payload['episode']}"
            physical=root/'test_evaluations'/f'{uid}.json'
            if not physical.exists():
                _,_,r,_=episode(read(case_path(root,'test',c)),model,deterministic=True,sampler=sample_for(arm));atomic_json(physical,r)
            r=read(physical)
            atomic_json(root/'test_labels'/f"d{c['data_seed']}_{arm}_s{pair['training_seed']}_{label}.json",
                {**c,**r,'method':arm,'rng_seed':pair['training_seed'],'checkpoint_kind':label,'fine_tune_episode':payload['episode'],'evaluation_id':uid})


def test_rules(root,p):
    root=Path(root);lock_selections(root,p)
    for c in p['cases']['test']:
        for rule in p['independent_test']['rules']:
            uid=f"d{c['data_seed']}_rule_{rule}";target=root/'test_labels'/f'{uid}.json'
            if target.exists():continue
            _,_,r,_=episode(read(case_path(root,'test',c)),rule=rule)
            atomic_json(target,{**c,**r,'method':rule,'checkpoint_kind':'rule','evaluation_id':uid})


def verify_execution(root,require_ready=False):
    root=Path(root);p=verify(root)
    for name,wanted in read(root/'execution'/'source_manifest.json').items():
        if digest(root/'execution'/'source'/'factory_worker'/name)!=wanted:raise ValueError('Execution source changed: '+name)
    for name,wanted in read(root/'initial_manifest.json').items():
        if digest(root/name)!=wanted:raise ValueError('Initial paired checkpoint changed')
    for r in read(root/'dataset_manifest.json'):
        if digest(r['path'])!=r['sha256']:raise ValueError('Training/validation case changed')
    if require_ready:
        ready=read(root/'execution_ready.json')
        if not ready['passed'] or ready['protocol_sha256']!=digest(root/'protocol.json') or ready['execution_manifest_sha256']!=digest(root/'execution'/'source_manifest.json'):
            raise ValueError('Execution admission is missing or bound to another protocol/source')
        if not p.get('technical_fixture') and ready['preflight_sha256']!=digest(root/'execution'/'preflight'/'summary.json'):
            raise ValueError('Execution preflight record changed')
    return p


def freeze_execution(root):
    root=Path(root).resolve();verify(root)
    dest=root/'execution'
    if dest.exists():raise ValueError('Execution package exists; preserve it and use an explicit new version for changes')
    shutil.copytree(root/'source',dest/'source')
    for name in ('train_task_work_paired.py','task_work_dashboard.py','analyze_task_work_paired.py'):
        shutil.copy2(Path(__file__).parent/name,dest/'source'/'factory_worker'/name)
    atomic_json(dest/'source_manifest.json',{f.name:digest(f) for f in sorted((dest/'source'/'factory_worker').glob('*.py'))})
    launch=(root/'source'/'launch.py').read_text(encoding='utf-8').replace('factory_worker.prepare_task_work_paired','factory_worker.train_task_work_paired')
    (dest/'source'/'launch.py').write_text(launch,encoding='utf-8')
    print(json.dumps({'execution_package':str(dest),'training_started':False}))


def preflight_execution(root):
    """Two disposable tiny episodes test commit recovery and test isolation."""
    root=Path(root).resolve();p=verify_execution(root);torch=torch_runtime()
    out=root/'execution'/'preflight';out.mkdir()
    tiny=out/'tiny';tiny.mkdir()
    shutil.copytree(root/'source',tiny/'source');shutil.copy2(root/'source_manifest.json',tiny/'source_manifest.json')
    shutil.copytree(root/'execution'/'source',tiny/'execution'/'source')
    shutil.copy2(root/'execution'/'source_manifest.json',tiny/'execution'/'source_manifest.json')
    q=deepcopy(p);pair=deepcopy(p['pairs'][0]);pair['training_seed']=999
    q.update(technical_fixture=True,title='Two tiny technical episodes only',pairs=[pair],training_seeds=[999],
             episodes_per_model=1,models=2,total_training_episodes=2)
    q['validation']['episodes']=[0,1]
    q['independent_test'].update(cases=1,primary_q1=1,load_generalisation_q2=0,maximum_logical_results=9)
    from .test_order_environment import source,order
    instance=source()
    for op in instance['operations']:
        if op['id']=='T':op['id']='GX165'
    for edge in instance['edges']:
        if edge['child']=='T':edge['child']='GX165'
    bundle={'instance':instance,'orders':[{'quantity':1}],'source':{'technical_fixture':True},'assumptions':{}}
    atomic_json(tiny/'base_bundle.json',bundle);q['base_bundle']=str(tiny/'base_bundle.json')
    profile={'profile_seed':90003,'normal_order_quantity':1,'urgent_arrival_day':2,'urgent_release_minutes':5.}
    q['profiles']={'train':[],'validation':[],'test':[profile]}
    q['cases']={'train':[{'data_seed':900001,'scenario':'S0','profile_seed':90001,'normal_order_quantity':1,'slack_minutes':60}],
                'validation':[{'data_seed':900002,'scenario':'S0','profile_seed':90002,'normal_order_quantity':1,'slack_minutes':60}],
                'test':[{**profile,'data_seed':900003,'scenario':'S2','slack_minutes':60}]}
    atomic_json(tiny/'protocol.json',q);(tiny/'protocol.sha256').write_text(digest(tiny/'protocol.json'),encoding='utf-8')
    (tiny/'worker_status').mkdir();(tiny/'initial'/'pair_999').mkdir(parents=True)
    for arm in p['arms']:
        payload=torch.load(root/'initial'/f"pair_{p['pairs'][0]['training_seed']}"/f'{arm}.pt',map_location='cpu',weights_only=False)
        payload['source']=pair
        with torch.random.fork_rng(devices=[]):torch.manual_seed(999);payload['torch_rng']=torch.get_rng_state().clone()
        payload['python_rng']=random.Random(999).getstate()
        save_checkpoint(tiny/'initial'/'pair_999'/f'{arm}.pt',payload)
    atomic_json(tiny/'initial_manifest.json',{str(f.relative_to(tiny)).replace('\\','/'):digest(f) for f in (tiny/'initial').glob('*/*.pt')})
    orders=[order('N01'),order('N02'),order('U01',5)]
    orders[0].update(urgent=True,expedite_request_minutes=2)
    orders[2].update(urgent=True,expedite_request_minutes=5,new_urgent=True)
    manifest=[]
    for split in ('train','validation'):
        (tiny/'datasets'/split).mkdir(parents=True)
        c=q['cases'][split][0];path=case_path(tiny,split,c)
        case={**c,'synthetic':True,'instance':instance,'orders':orders};atomic_json(path,case)
        manifest.append({**c,'split':split,'path':str(path),'sha256':digest(path),'physical_sha256':physical_fingerprint(case)})
    atomic_json(tiny/'dataset_manifest.json',manifest)
    atomic_json(tiny/'execution_ready.json',{'passed':True,'technical_fixture':True,
        'protocol_sha256':digest(tiny/'protocol.json'),'execution_manifest_sha256':digest(tiny/'execution'/'source_manifest.json')})
    try:generate_tests(tiny,q)
    except ValueError:pass
    else:raise ValueError('Independent test opened before training/selection lock')
    if (tiny/'datasets'/'test').exists():raise ValueError('Premature held-out directory created')
    train_one(tiny,q,pair,'base_guided')
    d=directory(tiny,'base_guided',999);committed=canonical(d,1);before=digest(committed)
    # Interruptions after the durable model commit may lose both derived views.
    for f in (d/'episode_001.json',d/'validation_001.json',d/'last.pt'):
        f.replace(f.with_name(f.name+'.recovery_fixture_backup'))
    train_one(tiny,q,pair,'base_guided')
    if digest(committed)!=before or len(list(d.glob('episode_*.json')))!=1 or not (d/'validation_001.json').exists():
        raise ValueError('Pending validation/row recovery repeated or changed an update')
    run(tiny,resume=True,monitor=False)
    completed=read(tiny/'complete.json')
    if completed['training_episodes']!=2 or completed['validation_results']!=4 or completed['test_results']!=9:
        raise ValueError('Tiny full-driver coverage mismatch')
    try:run(tiny,resume=True,monitor=False)
    except ValueError:pass
    else:raise ValueError('Completed study admitted duplicate training')
    summary={'passed':True,'technical_tiny_episodes':2,'formal_training_episodes':0,
        'early_test_generation_rejected':True,'committed_episode_row_and_pending_validation_recovered':True,
        'no_duplicate_update':True,'complete_run_rejected':True,'tiny_completion':completed,
        'main_test_still_not_generated':not (root/'datasets'/'test').exists()}
    if not summary['main_test_still_not_generated']:raise ValueError('Main held-out test unexpectedly present')
    atomic_json(out/'summary.json',summary)
    atomic_json(root/'execution_ready.json',{'passed':True,'protocol_sha256':digest(root/'protocol.json'),
        'execution_manifest_sha256':digest(root/'execution'/'source_manifest.json'),'preflight_sha256':digest(out/'summary.json'),
        'formal_training_episodes':0,'training_not_started_by_preflight':True})
    print(json.dumps(summary),flush=True)


def run(root,resume=False,monitor=True):
    root=Path(root).resolve();p=verify_execution(root,True)
    if (root/'complete.json').exists():raise ValueError('Study complete; duplicate training rejected')
    if list(root.glob('models/*/seed_*/*.pt')) and not resume:raise ValueError('Existing state requires --resume')
    for d in ('worker_status','test_evaluations','test_labels','logs'):(root/d).mkdir(exist_ok=True)
    server=thread=None
    with run_lock(root):
        if monitor:
            from .task_work_dashboard import start_dashboard
            server,thread,url=start_dashboard(root,p['total_training_episodes']);atomic_json(root/'dashboard.json',{'url':url,'pid':os.getpid()})
        def status(phase,**kwargs):
            train,_=refresh_curves(root)
            workers=[read(f) for f in (root/'worker_status').glob('*.json')]
            atomic_json(root/'status.json',{'phase':phase,'training_started':True,'completed_episodes':len(train),'completed_training_episodes':len(train),
                'total_training_episodes':p['total_training_episodes'],'workers':workers,'completed_test_results':len(list((root/'test_labels').glob('*.json'))),
                'total_test_results':p['independent_test']['maximum_logical_results'],'message':kwargs.pop('message','按已登记预算执行；验证选模后才开放独立测试'),**kwargs})
        def pool(stage):
            jobs=[];flags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0
            launcher=root/'execution'/'source'/'launch.py'
            specs=[(a,x['training_seed']) for x in p['pairs'] for a in p['arms']]
            commands=[('worker' if stage=='training' else 'test-worker',a,s) for a,s in specs]
            if stage=='independent_test':commands.append(('test-rules',None,None))
            for command,arm,seed in commands:
                args=[sys.executable,'-X','utf8',str(launcher),command,str(root)]
                if arm is not None:args+=['--arm',arm,'--seed',str(seed)]
                name=f'{command}_{arm}_{seed}';out=(root/'logs'/f'{name}.stdout.log').open('a',encoding='utf-8');err=(root/'logs'/f'{name}.stderr.log').open('a',encoding='utf-8')
                proc=subprocess.Popen(args,cwd=str(root),stdout=out,stderr=err,creationflags=flags);jobs.append((proc,out,err,name))
            atomic_json(root/f'{stage}_processes.json',[{'pid':x[0].pid,'name':x[3]} for x in jobs])
            try:
                while any(x[0].poll() is None for x in jobs):
                    failed=[x for x in jobs if x[0].poll() not in (None,0)]
                    if failed:raise RuntimeError('Worker failed: '+','.join(x[3] for x in failed))
                    status(stage);sleep(3)
                if any(x[0].returncode!=0 for x in jobs):raise RuntimeError('Worker failed at completion')
            finally:
                for proc,out,err,name in jobs:
                    if proc.poll() is None:proc.terminate();proc.wait()
                    out.close();err.close()
        try:
            status('initializing')
            if not (root/'selection_lock.json').exists():pool('training')
            lock_selections(root,p)
            status('generating_locked_test');generate_tests(root,p);pool('independent_test')
            train,val=refresh_curves(root);tests=[read(f) for f in sorted((root/'test_labels').glob('*.json'))]
            expected_val=p['models']*len(p['validation']['episodes'])*len(p['cases']['validation'])
            if len(train)!=p['total_training_episodes'] or len(val)!=expected_val or len(tests)!=p['independent_test']['maximum_logical_results']:
                raise ValueError('Final coverage mismatch')
            if not all(r['resource_valid'] for r in train+val+tests):raise ValueError('Resource audit failed')
            replace_text(root/'test.jsonl',''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in tests))
            from .analyze_task_work_paired import analyze
            analyze(root,p,tests)
            atomic_json(root/'complete.json',{'training_episodes':len(train),'validation_results':len(val),'test_results':len(tests),'budget_respected':True,'no_automatic_extra_training':True})
            status('complete',message='已登记训练、验证和独立测试全部完成；结果按门槛报告，不追加回合')
        except Exception as exc:
            (root/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8');status('failed',error=str(exc));raise
    if thread is not None:thread.join()


def main():
    q=argparse.ArgumentParser();sub=q.add_subparsers(dest='command',required=True)
    for name in ('freeze','preflight'):
        a=sub.add_parser(name);a.add_argument('root')
    for name in ('worker','test-worker'):
        a=sub.add_parser(name);a.add_argument('root');a.add_argument('--arm',required=True);a.add_argument('--seed',type=int,required=True)
    a=sub.add_parser('test-rules');a.add_argument('root')
    a=sub.add_parser('run');a.add_argument('root');a.add_argument('--resume',action='store_true');a.add_argument('--no-monitor',action='store_true')
    a=q.parse_args()
    if a.command=='freeze':freeze_execution(a.root)
    elif a.command=='preflight':preflight_execution(a.root)
    elif a.command=='run':run(a.root,a.resume,not a.no_monitor)
    else:
        p=verify_execution(a.root,True)
        if a.command=='test-rules':test_rules(a.root,p)
        else:
            pair=next(x for x in p['pairs'] if x['training_seed']==a.seed)
            if a.arm not in p['arms']:raise ValueError('Unregistered arm')
            if a.command=='worker':train_one(a.root,p,pair,a.arm)
            else:test_models(a.root,p,pair,a.arm)


if __name__=='__main__':main()
