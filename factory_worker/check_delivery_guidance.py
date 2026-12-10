"""Registered unseen-instance guidance check and targeted worker interventions."""
import argparse
from datetime import datetime,timezone,timedelta
import json
from pathlib import Path
import shutil
import traceback

from .atomic_io import atomic_json
from .diagnose_delivery import digest,read_jsonl,rollout,compare_original
from .guided_delivery import choose_guided,worker_intervention
from .order_data import load_or_build_case
from .delivery_learning import episode
from .runner import torch_runtime

MODES=['PPP','PWP','GPP','GWP','EWP','EWF']
SCOPES=['original','all','order:N01','order:N02','order:U01']+[f'team:{i:03d}' for i in range(1,7)]


def prepare(source_run,old_diagnostic,root):
    source_run=Path(source_run).resolve();old_diagnostic=Path(old_diagnostic).resolve();root=Path(root).resolve()
    if root.exists():raise ValueError('Use a new run directory')
    old_plan=json.loads((source_run/'protocol.json').read_text(encoding='utf-8'))
    forbidden=set(old_plan['training_data_seeds']+old_plan['validation_data_seeds']+old_plan['test_data_seeds'])
    cases=[{'data_seed':15000+i,'scenario':('S0','S1','S2','S3')[i%4]} for i in range(8)]
    if forbidden & {c['data_seed'] for c in cases}:raise ValueError('New cases overlap existing splits')
    models=[json.loads((source_run/f'seed_{s}'/'selection.json').read_text(encoding='utf-8')) for s in old_plan['training_seeds']]
    for m in models:m['sha256']=digest(m['checkpoint'])
    worker_cases=[]
    for split,seed in [('validation',13000),('test',14002)]:
        path=source_run/'datasets'/split/f'case_S3_{seed}.json'
        refs={mode:str(old_diagnostic/'results'/f's621_d{seed}_{mode}.json') for mode in ('EWP','EWF')}
        worker_cases.append({'path':str(path),'data_seed':seed,'sha256':digest(path),'references':refs,
                             'reference_hashes':{k:digest(v) for k,v in refs.items()}})
    root.mkdir(parents=True)
    shutil.copytree(source_run/'source'/'factory_worker',root/'source'/'factory_worker')
    for name in ('diagnose_delivery.py','guided_delivery.py','check_delivery_guidance.py'):
        shutil.copy2(Path(__file__).parent/name,root/'source'/'factory_worker'/name)
    manifest={p.name:digest(p) for p in sorted((root/'source'/'factory_worker').glob('*.py'))}
    atomic_json(root/'source_manifest.json',manifest)
    bundle=source_run/'base_bundle.json'
    plan={'registered_at':datetime.now(timezone(timedelta(hours=8))).isoformat(),'source_run':str(source_run),
          'previous_diagnostic':str(old_diagnostic),'models':models,'base_bundle':str(bundle),'base_bundle_sha256':digest(bundle),
          'fresh_cases':cases,'modes':MODES,'worker_cases':worker_cases,'worker_scopes':SCOPES,
          'logical_fresh_results':144,'logical_worker_results':22,'logical_total':166,'training_updates':0,
          'candidate':'GWP: among feasible tasks restrict to earliest promised-due order(s); frozen task actor ranks inside; no voluntary WAIT; original conditional worker',
          'separation':'PWP gate only, GPP order guidance only with original WAIT gate, GWP combined; EWP hard EDD task/family, EWF full EDD/fastest reference',
          'gate':'When resource-feasible tasks exist, voluntary WAIT is closed; when none exist, unchanged event-driven advance handles physical waiting',
          'no_leakage':'Eligibility is computed from currently available task IDs and their visible order promises only',
          'data':'Eight unseen constructed instances, two each S0/S1/S2/S3; original common route and quantity1/order. Not eight independent empirical batches.',
          'acceptance_before_considering_short_training':{
            'integrity':'All resource audits, replay anchors, frozen model/input hashes pass',
            'paired_nonregression':'GWP has no lexicographic loss to PPP on any of the 24 model-case pairs',
            'across_training_seeds':'GWP strictly improves aggregate lexicographic delivery cost vs PPP for each of the three seeds',
            'incremental_guidance':'Vs PWP, GWP aggregate cost never worsens for any seed and strictly improves at least two seeds',
            'ranking':'Late-order count, total tardiness, urgent response, makespan; minute comparison tolerance1e-7',
            'limit':'Passing is evidence to design a paired pilot, not proof of superiority over EDD or of a hard deadline guarantee'},
          'worker_diagnosis':'Fixed EDD/no-voluntary-WAIT; replace fastest crews for all, each order or each required team; other choices react normally. Team/order effects overlap and are not additive.',
          'replays':'Original/all-fast worker controls reproduce old EWP/EWF including schedule hashes; fresh PPP first case per model checks complete original episode trace',
          'retention':'Retain every instance/seed and failed run; no training in this stage; report all controls not just the best'}
    atomic_json(root/'plan.json',plan)
    atomic_json(root/'status.json',{'phase':'prepared','completed':0,'total':166})
    launch="import sys\nfrom pathlib import Path\nsys.path.insert(0,str(Path(__file__).resolve().parent))\nsys.path.insert(1,"+repr(str(source_run.parent.parent/'_pylib'))+")\nfrom factory_worker.check_delivery_guidance import main\nmain()\n"
    (root/'source'/'launch.py').write_text(launch,encoding='utf-8')
    print(json.dumps({'run_dir':str(root),'logical_results':166,'training_updates':0}))


def run(root):
    root=Path(root);plan=json.loads((root/'plan.json').read_text(encoding='utf-8'))
    if (root/'complete.json').exists():raise ValueError('Already complete')
    torch=torch_runtime()
    from .policy import WorkerCooperativePolicy
    root.joinpath('results').mkdir(exist_ok=True);root.joinpath('traces').mkdir(exist_ok=True)
    completed=0;cache={}
    def status(phase,**kwargs):atomic_json(root/'status.json',{'phase':phase,'completed':completed,'total':plan['logical_total'],**kwargs})
    def load_model(spec):
        if digest(spec['checkpoint'])!=spec['sha256']:raise ValueError('Checkpoint changed')
        model=WorkerCooperativePolicy(20,12,22)
        model.load_state_dict(torch.load(spec['checkpoint'],map_location='cpu',weights_only=False)['state_dict']);model.eval()
        for p in model.parameters():p.requires_grad_(False)
        return model
    def save_result(uid,result,trace):
        atomic_json(root/'results'/f'{uid}.json',result)
        if trace is not None:(root/'traces'/f"{result['evaluation_id']}.jsonl").write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in trace),encoding='utf-8')
    try:
        spec=next(m for m in plan['models'] if m['training_seed']==621);model=load_model(spec)
        for c in plan['worker_cases']:
            if digest(c['path'])!=c['sha256']:raise ValueError('Worker diagnostic case changed')
            case=json.loads(Path(c['path']).read_text(encoding='utf-8'))
            for scope in plan['worker_scopes']:
                status('worker_intervention',data_seed=c['data_seed'],scope=scope)
                uid=f"worker_d{c['data_seed']}_{scope.replace(':','_')}";target=root/'results'/f'{uid}.json'
                if target.exists():r=json.loads(target.read_text(encoding='utf-8'))
                else:
                    r,trace,env=rollout(case,model,'EWP',selector=worker_intervention(scope))
                    if scope in ('original','all'):
                        mode='EWP' if scope=='original' else 'EWF'
                        if digest(c['references'][mode])!=c['reference_hashes'][mode]:raise ValueError('Old diagnostic changed')
                        old=json.loads(Path(c['references'][mode]).read_text(encoding='utf-8'));compare_original(r,old)
                        if r['schedule_sha256']!=old['schedule_sha256']:raise RuntimeError('Worker control schedule not reproduced')
                        r['original_control_reproduced']=True
                    r.update(stage='worker',scope=scope,training_seed=621,evaluation_id=uid)
                    save_result(uid,r,trace)
                    (root/'traces'/f'{uid}_schedule.jsonl').write_text(''.join(json.dumps(s,ensure_ascii=False)+'\n' for s in env.records),encoding='utf-8')
                completed+=1;print(json.dumps({'done':completed,'stage':'worker','data':c['data_seed'],'scope':scope,'ttc':r['delivery']['weighted_tardiness_minutes']}),flush=True)
        if digest(plan['base_bundle'])!=plan['base_bundle_sha256']:raise ValueError('Base template model changed')
        bundle=json.loads(Path(plan['base_bundle']).read_text(encoding='utf-8'))
        cases=[]
        for c in plan['fresh_cases']:
            status('generating_fresh_case',data_seed=c['data_seed'],scenario=c['scenario'])
            case=load_or_build_case(bundle,root/'datasets',c['data_seed'],c['scenario'])
            path=root/'datasets'/f"case_{c['scenario']}_{c['data_seed']}.json"
            cases.append({**c,'path':str(path),'sha256':digest(path)})
        atomic_json(root/'case_manifest.json',cases)
        for spec in plan['models']:
            model=load_model(spec);weights={k:v.detach().clone() for k,v in model.state_dict().items()};seed=spec['training_seed']
            for i,c in enumerate(cases):
                case=json.loads(Path(c['path']).read_text(encoding='utf-8'))
                for mode in plan['modes']:
                    uid=f"fresh_s{seed}_d{c['data_seed']}_{mode}";eval_id=f"fresh_d{c['data_seed']}_{mode}"+('' if mode=='EWF' else f'_s{seed}')
                    target=root/'results'/f'{uid}.json';status('fresh_rollout',training_seed=seed,data_seed=c['data_seed'],mode=mode)
                    if target.exists():r=json.loads(target.read_text(encoding='utf-8'))
                    elif eval_id in cache:
                        r={**cache[eval_id],'training_seed':seed,'checkpoint_episode':spec['episode'],'reused_schedule':True}
                        save_result(uid,r,None)
                    else:
                        r,trace,env=rollout(case,model,mode,selector=choose_guided)
                        if mode=='PPP' and i==0:
                            _,_,old,old_env=episode(case,model,deterministic=True);compare_original(r,old)
                            if env.records!=old_env.records:raise RuntimeError('Fresh original trace mismatch')
                            r['fresh_original_trace_reproduced']=True
                        r.update(stage='fresh',training_seed=seed,checkpoint_episode=spec['episode'],evaluation_id=eval_id,reused_schedule=False)
                        save_result(uid,r,trace)
                    cache[eval_id]=r;completed+=1
                    print(json.dumps({'done':completed,'stage':'fresh','seed':seed,'data':c['data_seed'],'mode':mode,
                                      'on_time':r['delivery']['on_time_rate'],'ttc':r['delivery']['weighted_tardiness_minutes']}),flush=True)
            if any(not torch.equal(weights[k],v) for k,v in model.state_dict().items()):raise RuntimeError('Model parameters changed')
        for spec in plan['models']:
            if digest(spec['checkpoint'])!=spec['sha256']:raise RuntimeError('Saved model changed')
        data=[json.loads(p.read_text(encoding='utf-8')) for p in sorted((root/'results').glob('*.json'))]
        (root/'results.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in data),encoding='utf-8')
        atomic_json(root/'complete.json',{'logical_results':len(data),'unique_rollouts':len({r['evaluation_id'] for r in data}),
                    'all_resource_valid':all(r['resource_valid'] for r in data),'training_updates':0,
                    'worker_control_replays':sum(r.get('original_control_reproduced',False) for r in data),
                    'fresh_original_trace_replays':sum(r.get('fresh_original_trace_reproduced',False) for r in data),
                    'model_hashes_unchanged':True})
        status('complete')
    except Exception:
        (root/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8');status('failed');raise


def main():
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare');p.add_argument('source_run');p.add_argument('old_diagnostic');p.add_argument('run_dir')
    p=sub.add_parser('run');p.add_argument('run_dir');args=parser.parse_args()
    if args.command=='prepare':prepare(args.source_run,args.old_diagnostic,args.run_dir)
    else:run(args.run_dir)


if __name__=='__main__':main()
