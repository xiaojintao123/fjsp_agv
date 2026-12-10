"""Frozen six-model paired fine-tuning, with step0 and resumable validation."""
import argparse
from datetime import datetime,timezone,timedelta
import json
import os
from pathlib import Path
import random
import shutil
from time import perf_counter
import traceback

from .atomic_io import atomic_json
from .delivery_learning import episode,update_joint
from .order_data import load_or_build_case
from .paired_common import digest,verify_registration,load_initial,save_checkpoint,run_lock
from .runner import torch_runtime


def validation_key(results):
    return tuple(sum(r['delivery'][k] for r in results) for k in
                 ('deadline_violation_count','weighted_tardiness_minutes','expedite_response_minutes'))+(sum(r['makespan_minutes'] for r in results),)


def case_path(root,split,entry):return Path(root)/'datasets'/split/f"case_{entry['scenario']}_{entry['data_seed']}.json"


def refresh_curves(root):
    root=Path(root)
    training=[json.loads(p.read_text(encoding='utf-8')) for p in sorted(root.glob('models/*/seed_*/episode_*.json'))]
    validation=[]
    for path in sorted(root.glob('models/*/seed_*/validation_*.json')):
        v=json.loads(path.read_text(encoding='utf-8'))
        validation.extend({'version':v['version'],'rng_seed':v['rng_seed'],'episode':v['episode'],**r} for r in v['results'])
    # JSON files are the atomic canonical records. Curves can always be rebuilt.
    for name,rows in [('training.jsonl',training),('validation.jsonl',validation)]:
        from .paired_common import replace_text
        replace_text(root/name,''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    return training,validation


def choose_checkpoint(directory):
    records=[json.loads(p.read_text(encoding='utf-8')) for p in directory.glob('validation_*.json')]
    best=min(records,key=lambda v:(tuple(v['key']),v['episode']))
    selection={k:best[k] for k in ('version','rng_seed','episode','checkpoint','key')}
    selection['selected_step0']=selection['episode']==0
    atomic_json(directory/'selection.json',selection)
    return selection


def validate(root,protocol,pair,version,ep,checkpoint,status):
    torch=torch_runtime()
    from .policy import WorkerCooperativePolicy
    from .masked_delivery import sampler_for
    directory=checkpoint.parent;marker=directory/f'validation_{ep:03d}.json'
    if not marker.exists():
        status('validation',version=version,training_seed=pair['rng_seed'],episode=ep)
        with torch.random.fork_rng(devices=[]):
            model=WorkerCooperativePolicy(20,12,22)
            model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['state_dict']);model.eval()
            results=[]
            for entry in protocol['validation_cases']:
                case=json.loads(case_path(root,'validation',entry).read_text(encoding='utf-8'))
                _,_,r,_=episode(case,model,deterministic=True,sampler=sampler_for(version));results.append(r)
        atomic_json(marker,{'version':version,'rng_seed':pair['rng_seed'],'episode':ep,'checkpoint':str(checkpoint),
                            'key':list(validation_key(results)),'results':results})
    choose_checkpoint(directory);refresh_curves(root)


def train_one(root,protocol,pair,version,status):
    root=Path(root);torch=torch_runtime()
    from .masked_delivery import sampler_for,cache_summary
    directory=root/'models'/version/f"seed_{pair['rng_seed']}";directory.mkdir(parents=True,exist_ok=True)
    model,optimizer=load_initial(pair,protocol)
    def checkpoint(ep,row=None):
        return {'state_dict':model.state_dict(),'optimizer':optimizer.state_dict(),'torch_rng':torch.get_rng_state(),
                'python_rng':random.getstate(),'episode':ep,'rng_seed':pair['rng_seed'],'version':version,
                'warm_start_seed':pair['warm_start_seed'],'warm_start_episode':pair['warm_start_episode'],
                'dims':[20,12,22],'row':row}
    if not (directory/'step0.pt').exists():
        if (directory/'last.pt').exists():raise ValueError('Missing immutable step0 checkpoint')
        save_checkpoint(directory/'step0.pt',checkpoint(0))
        shutil.copy2(directory/'step0.pt',directory/'last.pt')
    saved=torch.load(directory/'last.pt',map_location='cpu',weights_only=False)
    if saved['version']!=version or saved['rng_seed']!=pair['rng_seed']:raise ValueError('Mismatched resume checkpoint')
    model.load_state_dict(saved['state_dict']);optimizer.load_state_dict(saved['optimizer'])
    torch.set_rng_state(saved['torch_rng']);random.setstate(saved['python_rng'])
    done=saved['episode']
    if done and not (directory/f'episode_{done:03d}.json').exists():atomic_json(directory/f'episode_{done:03d}.json',saved['row'])
    # Never skip validation when an interruption happened after an update but
    # before that update's validation marker was committed.
    for ep in [0]+[e for e in range(1,done+1) if e%protocol['validation_interval']==0 or e==protocol['episodes_per_model']]:
        path=directory/'step0.pt' if ep==0 else directory/f'checkpoint_{ep:03d}.pt'
        if not path.exists():
            if ep!=done:raise ValueError('Missing historical validation checkpoint')
            shutil.copy2(directory/'last.pt',path)
        validate(root,protocol,pair,version,ep,path,status)
    for ep in range(done+1,protocol['episodes_per_model']+1):
        entry=protocol['train_cases'][ep-1]
        case=json.loads(case_path(root,'train',entry).read_text(encoding='utf-8'))
        status('training_rollout',version=version,training_seed=pair['rng_seed'],episode=ep,current_decisions=0)
        initial={k:v.detach().clone() for k,v in model.state_dict().items()};begin=perf_counter();model.train()
        def progress(n,t,delivered):status('training_rollout',version=version,training_seed=pair['rng_seed'],episode=ep,current_decisions=n,current_effective_minutes=t,delivered=delivered)
        decisions,rewards,result,env=episode(case,model,collect=True,sampler=sampler_for(version),progress=progress)
        cache=cache_summary(decisions)
        if cache['forbidden_executed'] or (version=='guided_gate' and cache['voluntary_waits']):raise RuntimeError('Action-mask execution contract failed')
        status('ppo_update',version=version,training_seed=pair['rng_seed'],episode=ep)
        stats=update_joint(model,optimizer,decisions,rewards,epochs=protocol['ppo_epochs'],minibatch=protocol['minibatch'])
        changed={role:any(not torch.equal(initial[k],v) for k,v in model.state_dict().items() if k.startswith(role)) for role in ('task_actor','worker_actor','critic')}
        row={'version':version,'rng_seed':pair['rng_seed'],'training_seed':pair['rng_seed'],'episode':ep,
             'warm_start_seed':pair['warm_start_seed'],'warm_start_episode':pair['warm_start_episode'],
             **result,**stats,'cache':cache,'role_parameters_changed':changed,'elapsed_seconds':perf_counter()-begin}
        # A singleton support has no task-choice gradient; record effective
        # choices instead of treating a legitimately masked head as broken.
        save_checkpoint(directory/'last.pt',checkpoint(ep,row))
        atomic_json(directory/f'episode_{ep:03d}.json',row);refresh_curves(root)
        print(json.dumps({'version':version,'seed':pair['rng_seed'],'episode':ep,'on_time':result['delivery']['on_time_rate'],
                          'replay_error':stats['probability_replay_error'],'resource_valid':result['resource_valid']},ensure_ascii=False),flush=True)
        if ep%protocol['validation_interval']==0 or ep==protocol['episodes_per_model']:
            path=directory/f'checkpoint_{ep:03d}.pt';shutil.copy2(directory/'last.pt',path)
            validate(root,protocol,pair,version,ep,path,status)
    return directory


def independent_tests(root,protocol,status):
    root=Path(root);torch=torch_runtime()
    from .policy import WorkerCooperativePolicy
    from .masked_delivery import sampler_for
    evaluations=root/'test_evaluations';labels=root/'test_labels';evaluations.mkdir(exist_ok=True);labels.mkdir(exist_ok=True)
    bundle=json.loads(Path(protocol['base_bundle']).read_text(encoding='utf-8'));manifest=[]
    for entry in protocol['test_cases']:
        status('independent_test',data_seed=entry['data_seed'],version=None,training_seed=None)
        case=load_or_build_case(bundle,root/'datasets'/'test',entry['data_seed'],entry['scenario'])
        path=case_path(root,'test',entry);manifest.append({**entry,'path':str(path),'sha256':digest(path)})
        for rule in protocol['test_baselines']:
            uid=f"d{entry['data_seed']}_rule_{rule}";target=evaluations/f'{uid}.json'
            if target.exists():r=json.loads(target.read_text(encoding='utf-8'))
            else:
                _,_,r,_=episode(case,rule=rule);atomic_json(target,r)
            atomic_json(labels/f'{uid}.json',{'method':rule,'evaluation_id':uid,**r})
        for pair in protocol['pairs']:
            for version in protocol['versions']:
                directory=root/'models'/version/f"seed_{pair['rng_seed']}"
                selected=json.loads((directory/'selection.json').read_text(encoding='utf-8'))
                for label,path in [('step0',directory/'step0.pt'),('selected',Path(selected['checkpoint'])),('last',directory/'last.pt')]:
                    ckpt=torch.load(path,map_location='cpu',weights_only=False)
                    uid=f"d{entry['data_seed']}_{version}_s{pair['rng_seed']}_e{ckpt['episode']}";target=evaluations/f'{uid}.json'
                    if target.exists():r=json.loads(target.read_text(encoding='utf-8'))
                    else:
                        model=WorkerCooperativePolicy(20,12,22);model.load_state_dict(ckpt['state_dict']);model.eval()
                        _,_,r,_=episode(case,model,deterministic=True,sampler=sampler_for(version));atomic_json(target,r)
                    logical=f"d{entry['data_seed']}_{version}_s{pair['rng_seed']}_{label}"
                    atomic_json(labels/f'{logical}.json',{'method':version,'rng_seed':pair['rng_seed'],'checkpoint_kind':label,
                                                        'fine_tune_episode':ckpt['episode'],'evaluation_id':uid,**r})
    atomic_json(root/'test_case_manifest.json',manifest)
    rows=[json.loads(p.read_text(encoding='utf-8')) for p in sorted(labels.glob('*.json'))]
    from .paired_common import replace_text
    replace_text(root/'test.jsonl',''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    return rows,len(list(evaluations.glob('*.json')))


def run(root,resume=False,monitor=True):
    root=Path(root).resolve();protocol=verify_registration(root,ready=True)
    if (root/'complete.json').exists():raise ValueError('Paired pilot already complete')
    if list(root.glob('models/*/seed_*/last.pt')) and not resume:raise ValueError('Existing checkpoints require --resume')
    if any(protocol[k]!=v for k,v in [('gamma',1.),('gae_lambda',.95),('clip',.2),('entropy_coefficient',.01)]):raise ValueError('Protocol differs from implemented PPO settings')
    torch_runtime();started=perf_counter();thread=None
    with run_lock(root):
        state={'phase':'initializing','completed_episodes':0,'total_episodes':protocol['total_episodes'],
               'training_started':True,'pid':os.getpid(),'message':'配对短训启动；先评估step0，保留全部结果'}
        def status(phase,**kwargs):
            state.update(phase=phase,**kwargs);state['completed_episodes']=len(list(root.glob('models/*/seed_*/episode_*.json')))
            state['updated_at']=datetime.now(timezone(timedelta(hours=8))).isoformat();atomic_json(root/'status.json',state)
        if monitor:
            from .paired_dashboard import start_dashboard
            server,thread,url=start_dashboard(root,protocol['total_episodes']);atomic_json(root/'dashboard.json',{'url':url,'pid':os.getpid()})
            state['dashboard_url']=url;print(json.dumps({'dashboard':url,'pid':os.getpid()}),flush=True)
        try:
            status('initializing')
            for pair in protocol['pairs']:
                for version in protocol['versions']:train_one(root,protocol,pair,version,status)
            training,validation=refresh_curves(root)
            if len(training)!=protocol['total_episodes']:raise RuntimeError('Training-budget coverage mismatch')
            test,unique=independent_tests(root,protocol,status)
            expected=len(protocol['test_cases'])*(len(protocol['test_baselines'])+len(protocol['pairs'])*len(protocol['versions'])*3)
            if len(test)!=expected or not all(r['resource_valid'] for r in training+validation+test):raise RuntimeError('Final coverage/resource check failed')
            atomic_json(root/'complete.json',{'training_episodes':len(training),'validation_results':len(validation),'logical_test_results':len(test),
                        'unique_test_schedules':unique,'elapsed_seconds':perf_counter()-started,'step0_separate':True,
                        'scope':'Warm-started paired synthetic pilot; no automatic superiority claim'})
            status('complete',message='配对短训、固定验证和独立测试完成；请比较step0、选模和末回合')
        except Exception as exc:
            (root/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8');status('failed',error=str(exc),message='训练停止，检查点和失败现场已保留');raise
    if thread is not None:thread.join()


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare-data','preflight','run']);p.add_argument('--run-dir',required=True);p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if a.command=='run':run(a.run_dir,a.resume)
    else:
        from .preflight_paired_delivery import prepare_data,preflight
        try:(prepare_data if a.command=='prepare-data' else preflight)(Path(a.run_dir))
        except Exception as exc:
            root=Path(a.run_dir);(root/'preparation_failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
            atomic_json(root/'status.json',{'phase':'preparation_failed_not_started','training_started':False,'completed_episodes':0,'error':str(exc)})
            raise


if __name__=='__main__':main()
