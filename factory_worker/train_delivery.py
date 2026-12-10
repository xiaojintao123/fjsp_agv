"""Checkpointed stage-1 joint training; local dashboard remains available at end."""
from datetime import datetime,timezone,timedelta
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import argparse
import json
import os
import random
import shutil
import traceback

from .factory_instance import build_bundle
from .order_data import load_or_build_case
from .delivery_learning import episode,update_joint
from .runner import torch_runtime
from .delivery_dashboard import serve
from .atomic_io import atomic_json


def append_json(path,value):
    with Path(path).open('a',encoding='utf-8') as f:f.write(json.dumps(value,ensure_ascii=False)+'\n')


def validation_key(results):
    return (sum(r['delivery']['deadline_violation_count'] for r in results),
            sum(r['delivery']['weighted_tardiness_minutes'] for r in results),
            sum(r['delivery']['expedite_response_minutes'] for r in results),
            sum(r['makespan_minutes'] for r in results))


def run(root,resume=False):
    root=Path(root);protocol=json.loads((root/'protocol.json').read_text(encoding='utf-8'))
    if (root/'complete.json').exists():raise ValueError('Run already complete; do not append training')
    if list(root.glob('seed_*/last.pt')) and not resume:raise ValueError('Checkpoints exist; resume explicitly')
    for source,expected in protocol['source_hashes'].items():
        if sha256(Path(source).read_bytes()).hexdigest()!=expected:raise ValueError('Input workbook changed since registration')
    state={'title':protocol['title'],'phase':'初始化','pid':os.getpid(),'completed_episodes':0,'training_seed':None,
           'current_decisions':0,'message':'准备订单级联合训练；不以历史Makespan结果代替交付结果'}
    def status(**kwargs):
        state.update(kwargs);state['updated_at']=datetime.now(timezone(timedelta(hours=8))).isoformat()
        atomic_json(root/'status.json',state)
    server,thread,url=serve(root)
    atomic_json(root/'dashboard.json',{'url':url,'pid':os.getpid()});status(dashboard_url=url)
    print(json.dumps({'dashboard':url,'pid':os.getpid()},ensure_ascii=False),flush=True)
    started=perf_counter()
    try:
        torch=torch_runtime()
        from .policy import WorkerCooperativePolicy
        bundle,calendar,data=build_bundle(protocol['workbook'])
        atomic_json(root/'base_bundle.json',bundle)
        # Recover a compact curve from per-episode records after interrupted runs.
        existing=[]
        for p in sorted(root.glob('seed_*/episode_*.json')):
            existing.append(json.loads(p.read_text(encoding='utf-8')))
        (root/'training.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in existing),encoding='utf-8')
        state['completed_episodes']=len(existing)
        for seed in protocol['training_seeds']:
            seed_dir=root/f'seed_{seed}';seed_dir.mkdir(exist_ok=True)
            torch.manual_seed(seed);random.seed(seed)
            model=WorkerCooperativePolicy(20,12,22)
            optimizer=torch.optim.Adam(model.parameters(),lr=protocol['learning_rate'])
            first_episode=1
            if (seed_dir/'last.pt').exists():
                checkpoint=torch.load(seed_dir/'last.pt',map_location='cpu',weights_only=False)
                model.load_state_dict(checkpoint['state_dict']);optimizer.load_state_dict(checkpoint['optimizer'])
                torch.set_rng_state(checkpoint['torch_rng']);random.setstate(checkpoint['python_rng'])
                first_episode=checkpoint['episode']+1
                if not (seed_dir/f"episode_{checkpoint['episode']:03d}.json").exists():
                    atomic_json(seed_dir/f"episode_{checkpoint['episode']:03d}.json",checkpoint['row'])
                    append_json(root/'training.jsonl',checkpoint['row']);state['completed_episodes']+=1
            best=None
            if (seed_dir/'selection.json').exists():best=json.loads((seed_dir/'selection.json').read_text(encoding='utf-8'))
            for ep in range(first_episode,protocol['episodes_per_seed']+1):
                data_seed=protocol['training_data_seeds'][ep-1]
                scenario=protocol['training_scenarios'][(ep-1)%len(protocol['training_scenarios'])]
                status(phase='生成场景',training_seed=seed,episode=ep,current_decisions=0,
                       message=f'构造数据seed {data_seed}，检查参考排程是否满足订单交期')
                case=load_or_build_case(bundle,root/'datasets'/'train',data_seed,scenario)
                status(phase='训练采样',message=f'seed {seed}，第{ep}/{protocol["episodes_per_seed"]}回合：任务与工人共同决策')
                def progress(steps,t,delivered):
                    status(current_decisions=steps,current_effective_minutes=t,
                           message=f'第{ep}回合：已决策{steps}步、实际交付{delivered}件')
                initial={k:v.detach().clone() for k,v in model.state_dict().items()}
                begin=perf_counter()
                decisions,rewards,result,env=episode(case,model,collect=True,progress=progress)
                status(phase='PPO更新',message=f'回合{ep}资源检查通过，更新两个actor和共享critic')
                stats=update_joint(model,optimizer,decisions,rewards,epochs=protocol['ppo_epochs'],minibatch=protocol['minibatch'])
                changed={role:any(not torch.equal(initial[k],v) for k,v in model.state_dict().items() if k.startswith(role))
                         for role in ('task_actor','worker_actor','critic')}
                if not all(changed.values()):raise RuntimeError(f'Inactive learning role: {changed}')
                row={'training_seed':seed,'episode':ep,**result,**stats,'role_parameters_changed':changed,
                     'elapsed_seconds':perf_counter()-begin}
                checkpoint={'state_dict':model.state_dict(),'optimizer':optimizer.state_dict(),'torch_rng':torch.get_rng_state(),
                            'python_rng':random.getstate(),'episode':ep,'training_seed':seed,'dims':[20,12,22],'row':row}
                temp=seed_dir/'last.tmp';torch.save(checkpoint,temp);temp.replace(seed_dir/'last.pt')
                atomic_json(seed_dir/f'episode_{ep:03d}.json',row);append_json(root/'training.jsonl',row)
                state['completed_episodes']+=1
                status(phase='回合完成',current_decisions=len(decisions),latest_on_time_rate=result['delivery']['on_time_rate'],
                       latest_deadline_violations=result['delivery']['deadline_violation_count'],
                       message=f'已完成{state["completed_episodes"]}/{len(protocol["training_seeds"])*protocol["episodes_per_seed"]}回合，检查点已保存')
                print(json.dumps({k:row[k] for k in ('training_seed','episode','return','resource_valid','elapsed_seconds')}|
                                 {'on_time_rate':result['delivery']['on_time_rate'],'role_parameters_changed':changed},ensure_ascii=False),flush=True)
                if ep%protocol['validation_interval']==0 or ep==protocol['episodes_per_seed']:
                    status(phase='固定验证',message=f'seed {seed} 回合{ep}，按交期、拖期、加急响应顺序评估')
                    results=[]
                    model.eval()
                    for i,vs in enumerate(protocol['validation_data_seeds']):
                        validation=load_or_build_case(bundle,root/'datasets'/'validation',vs,protocol['validation_scenarios'][i])
                        _,_,r,_=episode(validation,model,deterministic=True)
                        results.append(r);append_json(root/'validation.jsonl',{'training_seed':seed,'episode':ep,**r})
                    model.train();key=validation_key(results)
                    checkpoint_path=seed_dir/f'episode_{ep:03d}.pt';shutil.copy2(seed_dir/'last.pt',checkpoint_path)
                    if best is None or tuple(key)<tuple(best['validation_key']):
                        best={'training_seed':seed,'episode':ep,'checkpoint':str(checkpoint_path),
                              'validation_key':list(key),'all_validation_promises_met':key[0]==0}
                        atomic_json(seed_dir/'selection.json',best)
            # Last and selected results will both be reported, even if they are equal.
        status(phase='独立测试',training_seed=None,message='训练预算完成，评估未参与选模的场景及规则基线')
        evaluation_cache={};logical=0
        for i,ts in enumerate(protocol['test_data_seeds']):
            test=load_or_build_case(bundle,root/'datasets'/'test',ts,protocol['test_scenarios'][i])
            for rule in protocol['baselines']:
                _,_,r,_=episode(test,rule=rule)
                uid=f'{ts}/{rule}';evaluation_cache[uid]=r
                append_json(root/'test.jsonl',{'method':rule,'evaluation_id':uid,**r});logical+=1
            for seed in protocol['training_seeds']:
                seed_dir=root/f'seed_{seed}';selected=json.loads((seed_dir/'selection.json').read_text(encoding='utf-8'))
                for label,path in [('selected',Path(selected['checkpoint'])),('last',seed_dir/'last.pt')]:
                    ckpt=torch.load(path,map_location='cpu',weights_only=False)
                    uid=f'{ts}/joint/{seed}/{ckpt["episode"]}'
                    if uid not in evaluation_cache:
                        model=WorkerCooperativePolicy(20,12,22);model.load_state_dict(ckpt['state_dict']);model.eval()
                        _,_,r,_=episode(test,model,deterministic=True);evaluation_cache[uid]=r
                    append_json(root/'test.jsonl',{'method':'joint_ppo','training_seed':seed,'checkpoint_kind':label,
                                'evaluation_id':uid,**evaluation_cache[uid]});logical+=1
        atomic_json(root/'complete.json',{'training_episodes':state['completed_episodes'],
                    'labelled_test_results':logical,'unique_test_schedules':len(evaluation_cache),
                    'elapsed_seconds':perf_counter()-started,'scope':'Stage-1 synthetic order-aware joint training; no industrial performance claim'})
        status(phase='完成',message='训练、验证与独立测试完成；请按实际交期和加急结果判断效果')
    except Exception as exc:
        error=traceback.format_exc();(root/'failure.txt').write_text(error,encoding='utf-8')
        status(phase='失败',error=str(exc),message='训练已停止；原始日志与最近检查点保留')
        print(error,flush=True)
    # Keep the read-only local monitor available without claiming training is active.
    thread.join()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-dir',required=True);parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();run(args.run_dir,args.resume)


if __name__=='__main__':main()
