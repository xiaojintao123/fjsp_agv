"""Prepare shared cases, verify real rollouts/replay, and admit no training yet."""
from dataclasses import asdict
import json
from pathlib import Path
import shutil

from .atomic_io import atomic_json
from .paired_common import digest,fingerprint,verify_registration,load_initial,save_checkpoint
from .order_data import load_or_build_case
from .delivery_learning import episode,update_joint
from .runner import torch_runtime


def prepare_data(root):
    root=Path(root).resolve();protocol=verify_registration(root)
    bundle=json.loads(Path(protocol['base_bundle']).read_text(encoding='utf-8'));manifest=[]
    for split,key in [('train','train_cases'),('validation','validation_cases')]:
        for c in protocol[key]:
            atomic_json(root/'status.json',{'phase':'preparing_data','training_started':False,'completed_episodes':0,
                        'prepared_cases':len(manifest),'total_cases':34,'data_seed':c['data_seed'],'scenario':c['scenario']})
            case=load_or_build_case(bundle,root/'datasets'/split,c['data_seed'],c['scenario'])
            if not case['feasible_witness']['resource_audit']['valid'] or case['feasible_witness']['score']['deadline_violation_count']:
                raise RuntimeError('Prepared case lacks an audited feasible witness')
            path=root/'datasets'/split/f"case_{c['scenario']}_{c['data_seed']}.json"
            manifest.append({**c,'split':split,'path':str(path),'sha256':digest(path)})
            print(json.dumps({'prepared':len(manifest),'data_seed':c['data_seed'],'scenario':c['scenario']}),flush=True)
    atomic_json(root/'dataset_manifest.json',manifest)
    atomic_json(root/'status.json',{'phase':'data_prepared_not_started','training_started':False,'completed_episodes':0,'prepared_cases':len(manifest)})


def tiny_harness(root,protocol):
    """Two disposable tiny episodes exercise the actual driver and recovery."""
    from .train_paired_delivery import train_one,run,case_path
    from .test_order_environment import source,order
    tiny=root/'preflight'/'tiny_driver';tiny.mkdir(parents=True,exist_ok=True)
    shutil.copytree(root/'source',tiny/'source')
    shutil.copy2(root/'source_manifest.json',tiny/'source_manifest.json')
    p=dict(protocol);pair=dict(protocol['pairs'][0]);pair['rng_seed']=999
    p.update(pairs=[pair],episodes_per_model=1,total_models=2,total_episodes=2,validation_interval=1,evaluation_steps=[0,1],
             train_cases=[{'data_seed':900001,'scenario':'S0'}],validation_cases=[{'data_seed':900002,'scenario':'S0'}],
             test_cases=[{'data_seed':900003,'scenario':'S0'}],scope='Technical driver fixture only; not part of180 study episodes')
    instance=source()
    for op in instance['operations']:
        if op['id']=='T':op['id']='GX165'
    for edge in instance['edges']:
        if edge['child']=='T':edge['child']='GX165'
    orders=[order('N01'),order('N02'),order('U01',5)]
    orders[0].update(urgent=True,expedite_request_minutes=2)
    orders[2].update(urgent=True,expedite_request_minutes=5,new_urgent=True)
    manifest=[]
    for split,key in [('train','train_cases'),('validation','validation_cases'),('test','test_cases')]:
        c=p[key][0];path=case_path(tiny,split,c);path.parent.mkdir(parents=True,exist_ok=True)
        atomic_json(path,{'data_seed':c['data_seed'],'scenario':'S0','synthetic':True,'instance':instance,'orders':orders})
        manifest.append({**c,'split':split,'path':str(path),'sha256':digest(path)})
    atomic_json(tiny/'protocol.json',p);(tiny/'protocol.sha256').write_text(digest(tiny/'protocol.json'))
    atomic_json(tiny/'dataset_manifest.json',manifest)
    atomic_json(tiny/'ready.json',{'passed':True,'technical_fixture_only':True,'file_hashes':{'protocol.json':digest(tiny/'protocol.json')}})
    quiet=lambda *args,**kwargs:None
    directory=train_one(tiny,p,pair,'original',quiet)
    before=digest(directory/'last.pt');marker=directory/'validation_001.json'
    archived=marker.with_suffix('.json.backup');marker.replace(archived)
    train_one(tiny,p,pair,'original',quiet)
    if digest(directory/'last.pt')!=before or not marker.exists():raise RuntimeError('Pending validation resume altered trained state')
    if len(list(directory.glob('episode_*.json')))!=1:raise RuntimeError('Resume duplicated an episode')
    run(tiny,resume=True,monitor=False)
    done=json.loads((tiny/'complete.json').read_text(encoding='utf-8'))
    if done['training_episodes']!=2 or done['validation_results']!=4 or done['logical_test_results']!=9:raise RuntimeError('Tiny driver coverage mismatch')
    try:run(tiny,resume=True,monitor=False)
    except ValueError:pass
    else:raise RuntimeError('Completed run admitted duplicate training')
    return {'disposable_tiny_episodes':2,'pending_validation_recovered_without_update':True,
            'no_duplicate_episode':True,'complete_run_rejected':True,'completion':done}


def preflight(root):
    root=Path(root).resolve();protocol=verify_registration(root)
    if not (root/'dataset_manifest.json').exists():raise ValueError('Prepare shared data first')
    torch=torch_runtime()
    from .masked_delivery import sampler_for,cache_summary
    from .diagnose_delivery import rollout,compare_original
    from .guided_delivery import choose_guided
    out=root/'preflight';out.mkdir(exist_ok=True)
    audit=[];parity=[];smoke=[]
    for i,pair in enumerate(protocol['pairs']):
        atomic_json(root/'status.json',{'phase':'preflight','training_started':False,'completed_episodes':0,'message':f"检查配对seed{pair['rng_seed']}初始状态与轨迹"})
        a,oa=load_initial(pair,protocol);b,ob=load_initial(pair,protocol)
        wa=fingerprint(a.state_dict());wb=fingerprint(b.state_dict());o_a=fingerprint(oa.state_dict());o_b=fingerprint(ob.state_dict())
        if wa!=wb or o_a!=o_b:raise RuntimeError('Pair has unequal initial model or optimizer')
        audit.append({'rng_seed':pair['rng_seed'],'weights_sha256':wa,'optimizer_sha256':o_a,'same_initial_state':True})
        old_seed=(15000,15001,15003)[i];scenario=('S0','S1','S3')[i]
        evidence=Path(protocol['evidence']).parent
        case=json.loads((evidence/'datasets'/f'case_{scenario}_{old_seed}.json').read_text(encoding='utf-8'))
        for version in protocol['versions']:
            model,_=load_initial(pair,protocol)
            _,_,r,env=episode(case,model,deterministic=True,sampler=sampler_for(version))
            if version=='original':_,_,ref,original=episode(case,model,deterministic=True)
            else:ref,trace,original=rollout(case,model,'GWP',selector=choose_guided)
            compare_original(r,ref)
            if env.records!=original.records:raise RuntimeError(f"Deterministic trajectory mismatch: seed{pair['rng_seed']}, {version}, case{old_seed}")
            parity.append({'rng_seed':pair['rng_seed'],'version':version,'data_seed':old_seed,'full_schedule_equal':True})
            atomic_json(out/'deterministic_parity.json',parity)
    # Real-sized sampling and gradient checks use disposable copies and training
    # data, never the new validation or held-out test cases.
    first=protocol['train_cases'][0]
    case=json.loads((root/'datasets'/'train'/f"case_{first['scenario']}_{first['data_seed']}.json").read_text(encoding='utf-8'))
    untouched,untouched_opt=load_initial(protocol['pairs'][0],protocol)
    untouched_hash=(fingerprint(untouched.state_dict()),fingerprint(untouched_opt.state_dict()))
    for version in protocol['versions']:
        model,opt=load_initial(protocol['pairs'][0],protocol);torch.manual_seed(639)
        before={k:v.detach().clone() for k,v in model.state_dict().items()}
        ds,rs,result,env=episode(case,model,collect=True,sampler=sampler_for(version))
        stats=update_joint(model,opt,ds,rs,epochs=protocol['ppo_epochs'],minibatch=protocol['minibatch'])
        changes={role:any(not torch.equal(before[k],v) for k,v in model.state_dict().items() if k.startswith(role)) for role in ('task_actor','worker_actor','critic')}
        info=cache_summary(ds)
        if not all(changes.values()) or info['forbidden_executed'] or (version=='guided_gate' and info['voluntary_waits']):raise RuntimeError('Sampling/update preflight failed')
        (out/f'{version}_cached_decisions.jsonl').write_text(''.join(json.dumps(asdict(d),ensure_ascii=False)+'\n' for d in ds),encoding='utf-8')
        smoke.append({'version':version,'resource_valid':result['resource_valid'],'cache':info,'replay':stats,'roles_changed':changes,
                      'on_time_rate_not_a_performance_claim':result['delivery']['on_time_rate']})
        if (fingerprint(untouched.state_dict()),fingerprint(untouched_opt.state_dict()))!=untouched_hash:raise RuntimeError('Initialization copies alias each other')
    harness=tiny_harness(root,protocol)
    manifest=json.loads((root/'dataset_manifest.json').read_text(encoding='utf-8'))
    for c in manifest:
        if digest(c['path'])!=c['sha256']:raise RuntimeError('Prepared data changed during preflight')
    result={'passed':True,'official_study_training_episodes':0,'formal_source_checkpoints_unchanged':True,
            'initialization':audit,'deterministic_parity':parity,'real_size_disposable_smoke_updates':smoke,'technical_driver':harness,
            'prepared_train_cases':30,'prepared_validation_cases':4,'heldout_test_not_generated':not (root/'datasets'/'test').exists()}
    atomic_json(root/'preflight.json',result)
    files=('protocol.json','source_manifest.json','dataset_manifest.json','preflight.json')
    atomic_json(root/'ready.json',{'passed':True,'official_training_started':False,'file_hashes':{p:digest(root/p) for p in files}})
    verify_registration(root,ready=True)
    atomic_json(root/'status.json',{'phase':'ready_not_started','training_started':False,'completed_episodes':0,
                'total_episodes':protocol['total_episodes'],'message':'动作掩码、概率回放、热启动、续跑和小算例全流程检查通过；正式配对短训未启动'})
    print(json.dumps({'ready':True,'official_episodes':0,'smoke_versions':smoke,'tiny_harness':harness},ensure_ascii=False),flush=True)
