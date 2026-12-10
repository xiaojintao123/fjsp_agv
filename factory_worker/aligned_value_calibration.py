"""Policy-aligned on-policy shadow-value calibration. No actor optimizer steps."""
import argparse
from copy import deepcopy
import gzip
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
from time import sleep
import traceback

from .atomic_io import atomic_json
from .paired_common import digest,fingerprint,save_checkpoint
from .runner import torch_runtime


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))


def gzwrite(path,rows):
    with gzip.open(path,'wt',encoding='utf-8',compresslevel=3) as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')


def gzread(path):
    with gzip.open(path,'rt',encoding='utf-8') as f:return [json.loads(s) for s in f]


def verify(root):
    root=Path(root)
    if digest(root/'plan.json')!=(root/'plan.sha256').read_text().strip():raise ValueError('Calibration plan changed')
    p=read(root/'plan.json')
    for path,want in p['protected_files'].items():
        if digest(path)!=want:raise ValueError('Protected input changed: '+path)
    for name,want in read(root/'source_manifest.json').items():
        if digest(root/'source'/'factory_worker'/name)!=want:raise ValueError('Frozen calibration source changed: '+name)
    return p


def prepare(previous,root):
    from .segment_sequence_counterfactual import verify as previous_verify
    from .aligned_value_features import extra_names
    from .prepare_task_work_paired import physical_fingerprint
    previous,root=Path(previous).resolve(),Path(root).resolve();old=previous_verify(previous)
    if not read(previous/'complete.json')['models_and_optimizers_unchanged']:raise ValueError('Previous audit incomplete')
    if root.exists():raise ValueError('Use a new calibration directory')
    training=read(Path(old['parent_training'])/'protocol.json');bundle=read(training['base_bundle'])
    teams=sorted({k for op in bundle['instance']['operations'] for k in op['crews']})
    old_cases=[];used={0}
    for path in old['protected_files']:
        pp=Path(path)
        if pp.suffix=='.json' and pp.name.startswith('case_'):
            case=read(pp)
            if 'instance' in case and 'orders' in case:
                old_cases.append({'path':path,'physical_sha256':physical_fingerprint(case)})
                used.add(int(next(o['release_minutes'] for o in case['orders'] if o['id']=='U01')%case['instance']['day_minutes']))
    jitters=random.Random(251125).sample([j for j in range(1,240) if j not in used],12)
    profiles={};cases={};offset=0
    for split,seeds,first in [('train',range(61000,61006),91000),('validation',range(62000,62002),92000),('test',range(63000,63004),93000)]:
        profiles[split]=[];cases[split]=[]
        for i,seed in enumerate(seeds):
            day=2 if i%2==0 else 4;jitter=jitters[offset];offset+=1
            profile={'profile_seed':seed,'normal_order_quantity':1,'urgent_arrival_day':day,'release_jitter_minutes':jitter,
                     'urgent_release_minutes':day*bundle['instance']['day_minutes']+jitter}
            profiles[split].append(profile)
            for scenario in ('S2','S0'):
                cases[split].append({**profile,'scenario':scenario,'slack_minutes':float((i//2)%2)*60.,'data_seed':first+len(cases[split])})
    protected=dict(old['protected_files']);protected[training['base_bundle']]=digest(training['base_bundle'])
    for n in ('plan.json','source_manifest.json','complete.json','completion_audit.json','analysis.json','next_step_decision.json','report_manifest.json'):
        path=previous/n;protected[str(path)]=digest(path)
    p={'title':'策略对齐的4/8步价值校准：冻结actor的离线影子价值实验','date':'2026-11-25','previous':str(previous),
       'parent_training':old['parent_training'],'windows':old['windows'],'base_bundle':training['base_bundle'],
       'policy':'Each seed interval AFTER task head plus BEFORE worker head, both sampled with original masked Categorical distributions. No mixed segment controller, no greedy tail, no actor updates.',
       'heads_frozen':True,'profiles':profiles,'cases':cases,'old_cases_for_collision_check':old_cases,'teams':teams,'extra_feature_names':extra_names(teams),
       'features':'Base22 unchanged. Resource shadow adds18released-order features and3per-team observable load/free-worker/known-next-day-absence features. Unreleased orders give zero rows; no event queue, profile/caseID, hidden future release or final outcome inputs.',
       'variants':['global_aligned','resource_aligned'],'shadow_initialization':'Both deep-copy the same AFTER frozen critic per seed; resource first-layer extra columns zero. Fresh separate Adam, actor/worker/oldcritics and their Adam states never updated.',
       'native_stride':25,'native_rollouts':72,'native_counts':{'train':36,'validation':12,'test':24},
       'target':'Remaining gamma1 Monte Carlo sum of future incremental delivery rewards under EXACT sampled AFTER-task/BEFORE-worker policy. Not final episode return pasted at every state.',
       'fit':{'epochs':100,'checkpoints':[0,20,40,60,80,100],'learning_rate':.0003,'minibatch':128,'gradient_clip':1.,
              'loss':'MSE full remaining MC return, no target clipping','selection':'Lowest validation MSE, earliest epoch on tie; report selected AND epoch100. All snapshots from one profile stay in its split.',
              'extra_scaling':'Train-only mean/std, minimumstd1e-6, no clipping. Base22 not standardized, so zero columns reproduce original critic.',
              'fit_seed':25112500},
       'test_gate':'Generate test cases and MC targets only after all6shadow selections are hash-locked. No outcome resampling or post-test tuning.',
       'sequence_test':{'entry_index':500,'horizons':[4,8],'paired_repeats':3,'suffix_rollouts':288,
             'prefix':'Use each fresh test case native sampled rollout snapshot at500. Same snapshot across branches.',
             'intervention':'Sample BEFORE or AFTER task head forLdecisions, fixed BEFORE worker. Then return to the calibrated AFTER-task/BEFORE-worker sampled continuation.',
             'randomness':'Independent registered sequence and tail RNG streams; common sequence RNG and common tail RNG across paired task heads within each repetition.',
             'prediction':'Observed Lreward sum plus shadowV at post-sequence state, evaluated BEFORE observing tail. Compare paired Qdifferences with actual suffix-return differences;3repeats quantify policy sampling noise.',
             'estimators':['frozen_after','global_selected','resource_selected','global_last','resource_last']},
       'gates':{'point_value':'resource selected test native RMSE no worse in each seed and better in>=2seeds, pooled reduction>=5%versus global selected',
                'sequence':'resource selected paired sequence-contrast RMSE no worse per seed/horizon, pooled reduction>=5%versus global selected',
                'information':'At least6state/horizon paired means exceed max(1e-6,2paired_SE); otherwise sequence gate inconclusive, never pass from near-zero contrast only',
                'sign':'On informative means, resource sign accuracy >=global, no increased opposite signs',
                'actor_training':'Never automatically launch actor training. Value calibration is not TTC improvement proof.'},
       'limitations':'Same-template synthetic q1cases,4test profiles,3warm-start policies,3paired RNGrepetitions. MCtargets are noisy finite samples, not exact expected values. Random calibrated policy differs from previous deterministic mixed-controller diagnostics.',
       'actor_training_episodes':0,'actor_optimizer_steps':0,'shadow_value_fitting_authorized':True,'protected_files':protected}
    root.mkdir(parents=True);shutil.copytree(previous/'source'/'factory_worker',root/'source'/'factory_worker')
    for name in ('aligned_value_calibration.py','aligned_value_features.py'):shutil.copy2(Path(__file__).parent/name,root/'source'/'factory_worker'/name)
    atomic_json(root/'plan.json',p);(root/'plan.sha256').write_text(digest(root/'plan.json'),encoding='utf-8')
    atomic_json(root/'source_manifest.json',{f.name:digest(f) for f in sorted((root/'source'/'factory_worker').glob('*.py'))})
    launch=('import sys\nfrom pathlib import Path\nsys.path.insert(0,str(Path(__file__).resolve().parent))\nsys.path.insert(1,'+
            repr(str(Path(training['project_root'])/'_pylib'))+')\nfrom factory_worker.aligned_value_calibration import main\nif __name__=="__main__":main()\n')
    (root/'source'/'launch.py').write_text(launch,encoding='utf-8')
    for d in ('datasets','witnesses','native','snapshots','shadow_values','sequence','worker_status'):(root/d).mkdir()
    atomic_json(root/'status.json',{'phase':'registered','actor_training_episodes':0,'shadow_models':6})
    print(json.dumps({'root':str(root),'native_rollouts':72,'sequence_suffixes':288,'shadow_models':6,'actor_updates':0}))


def case_path(root,split,c):return root/'datasets'/split/f"case_{c['scenario']}_{c['data_seed']}.json"


def generate(root,split):
    from .delivery_stress_data import make_profile,make_case
    from .prepare_task_work_paired import physical_fingerprint
    root=Path(root);p=verify(root)
    if split=='test':lock_models(root)
    path=root/f'dataset_{split}_manifest.json'
    if path.exists():
        for r in read(path):
            if digest(r['path'])!=r['sha256']:raise ValueError('Generated case changed')
        return
    seen={r['physical_sha256'] for r in p['old_cases_for_collision_check']}
    for other in root.glob('dataset_*_manifest.json'):seen.update(r['physical_sha256'] for r in read(other))
    (root/'datasets'/split).mkdir(exist_ok=True);(root/'witnesses'/split).mkdir(exist_ok=True);bundle=read(p['base_bundle']);manifest=[]
    for profile in p['profiles'][split]:
        witness=make_profile(bundle,profile);gzwrite(root/'witnesses'/split/f"p{profile['profile_seed']}.jsonl.gz",witness['records'])
        for c in [c for c in p['cases'][split] if c['profile_seed']==profile['profile_seed']]:
            case,_=make_case(bundle,witness,c['scenario'],c['slack_minutes'],c['data_seed'])
            case['assumptions']['efficiency']='S0/S2 duration_factor1.0; constructed calibration profiles'
            h=physical_fingerprint(case)
            if h in seen:raise ValueError('Physical case collision; do not redraw')
            seen.add(h);target=case_path(root,split,c);atomic_json(target,case);manifest.append({**c,'path':str(target),'sha256':digest(target),'physical_sha256':h})
    atomic_json(path,manifest)


def native(root,p,seed,split,c,original,policies):
    import torch
    from .order_environment import OrderDeliveryEnv,audit_order_schedule
    from .task_work_cache import sample_task_work
    from .task_first_divergence import execute,potential
    from .aligned_value_features import features,future_blindness_check
    uid=f"s{seed}_d{c['data_seed']}";target=root/'native'/f'{uid}.json';snapshot=root/'snapshots'/f'{uid}.pt'
    if target.exists():return read(target)
    rng=2511250000+seed*100000+c['data_seed'];torch.manual_seed(rng);random.seed(rng)
    case=read(case_path(root,split,c));env=OrderDeliveryEnv(case['instance'],case['orders']);rewards=[];snapshots=[];previous=0.;steps=0;maxerr=0.;blind=None
    while not env.done:
        env.advance()
        if env.done:break
        if steps==0:blind=future_blindness_check(env,p['teams'])
        if split=='test' and steps==p['sequence_test']['entry_index']:
            save_checkpoint(snapshot,{'env':deepcopy(env),'torch_rng':torch.get_rng_state(),'python_rng':random.getstate(),
                                     'prefix_return':previous,'index':steps,'actor_seed':rng,'case':case})
        d=sample_task_work(policies[1],env,False)
        if steps%p['native_stride']==0:
            g,e=features(env,p['teams'])
            if g!=d.global_state:raise RuntimeError('Value/global actor state differs')
            with torch.no_grad():
                lp,_,_=policies[1].evaluate(d);err=abs(float(lp)-d.old_log_probability);maxerr=max(maxerr,err)
                if err>3e-6:raise RuntimeError('Sampled policy probability replay mismatch')
                v=float(original[1].critic(torch.tensor(g)).squeeze())
            snapshots.append({'index':steps,'time':env.t,'g':g,'e':e,'prefix_return':previous,'frozen_after':v})
        execute(env,d);current,score=potential(env,case);rewards.append(current-previous);previous=current;steps+=1
        if steps>50000:raise RuntimeError('Dispatch limit')
    audit=audit_order_schedule(env)
    if not audit['valid']:raise RuntimeError(audit['errors'])
    final,score=potential(env,case)
    if not score['all_registered_orders_complete'] or abs(sum(rewards)-final)>1e-6:raise RuntimeError('MCreward completeness mismatch')
    for s in snapshots:s['target']=final-s['prefix_return']
    r={**c,'seed':seed,'split':split,'actor_rng_seed':rng,'decisions':steps,'return':final,'delivery':score,'resource_valid':True,
       'schedule_sha256':fingerprint(env.records),'max_probability_replay_error':maxerr,'feature_future_blindness':blind,
       'snapshot_sha256':digest(snapshot) if split=='test' else None,'actor_optimizer_steps':0}
    gzwrite(root/'native'/f'{uid}_values.jsonl.gz',snapshots);gzwrite(root/'native'/f'{uid}_schedule.jsonl.gz',env.records);atomic_json(target,r)
    return r


def fit_values(root,p,seed,original):
    import torch
    from .aligned_value_features import make_shadow
    data={split:[r for c in p['cases'][split] for r in gzread(root/'native'/f"s{seed}_d{c['data_seed']}_values.jsonl.gz")] for split in ('train','validation')}
    def tensors(rows):return torch.tensor([r['g'] for r in rows]),torch.tensor([r['e'] for r in rows]),torch.tensor([r['target'] for r in rows])
    tg,te,ty=tensors(data['train']);vg,ve,vy=tensors(data['validation']);mean=te.mean(0);scale=te.std(0,unbiased=False).clamp_min(1e-6)
    cfg=p['fit'];directory=root/'shadow_values'/f's{seed}';directory.mkdir(exist_ok=True)
    atomic_json(directory/'extra_scaling.json',{'mean':mean.tolist(),'scale':scale.tolist(),'fit_split':'train_only'})
    for variant in p['variants']:
        out=directory/variant;out.mkdir(exist_ok=True)
        if (out/'selection.json').exists():continue
        torch.manual_seed(cfg['fit_seed']+seed);nextra=0 if variant=='global_aligned' else te.shape[1]
        model=make_shadow(original[1].critic,nextra);opt=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate']);curve=[];steps=0
        def inputs(extra):return (extra-mean)/scale if nextra else extra[:,:0]
        with torch.no_grad():
            neutral=float((model(vg,inputs(ve))-original[1].critic(vg).squeeze(-1)).abs().max())
        if neutral>1e-6:raise RuntimeError('Shadow initialization changes frozen critic function')
        atomic_json(out/'initialization_check.json',{'max_original_prediction_error':neutral,'extra_columns_zero':True,'actor_updates':0})
        for ep in range(cfg['epochs']+1):
            if ep:
                model.train()
                for ix in torch.randperm(len(ty)).split(cfg['minibatch']):
                    loss=(model(tg[ix],inputs(te[ix]))-ty[ix]).square().mean()
                    if not bool(torch.isfinite(loss)):raise RuntimeError('Nonfinite shadow loss')
                    opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip']);opt.step();steps+=1
            if ep in cfg['checkpoints']:
                model.eval()
                with torch.no_grad():train=float((model(tg,inputs(te))-ty).square().mean());val=float((model(vg,inputs(ve))-vy).square().mean())
                path=out/f'epoch_{ep:03d}.pt';payload={'kind':'shadow_value_only_not_actor_checkpoint','state_dict':deepcopy(model.state_dict()),
                           'variant':variant,'nextra':nextra,'epoch':ep,'extra_mean':mean,'extra_scale':scale,'seed':seed,'optimizer_steps':steps}
                if path.exists():
                    if fingerprint(torch.load(path,map_location='cpu',weights_only=False)['state_dict'])!=fingerprint(model.state_dict()):raise RuntimeError('Refusing to overwrite a different shadow checkpoint')
                else:save_checkpoint(path,payload)
                curve.append({'epoch':ep,'train_MSE':train,'validation_MSE':val,'checkpoint':str(path),'sha256':digest(path),'shadow_optimizer_steps':steps})
                atomic_json(out/'curve.json',curve)
        selected=min(curve,key=lambda r:(r['validation_MSE'],r['epoch']));atomic_json(out/'selection.json',selected)


def lock_models(root):
    root=Path(root);p=verify(root);selections=[]
    for w in p['windows']:
        for variant in p['variants']:
            d=root/'shadow_values'/f"s{w['seed']}"/variant;sel=read(d/'selection.json');curve=read(d/'curve.json')
            if len(curve)!=len(p['fit']['checkpoints']) or sel!=min(curve,key=lambda r:(r['validation_MSE'],r['epoch'])):raise ValueError('Shadow selection differs')
            if digest(sel['checkpoint'])!=sel['sha256']:raise ValueError('Selected shadow changed')
            if digest(curve[-1]['checkpoint'])!=curve[-1]['sha256']:raise ValueError('Final shadow changed')
            selections.append({'seed':w['seed'],'variant':variant,**sel,'last':curve[-1]})
    lock={'plan_sha256':digest(root/'plan.json'),'selections':selections,'actor_optimizer_steps':0}
    target=root/'value_selection_lock.json'
    if target.exists() and read(target)!=lock:raise ValueError('Frozen shadow selection changed')
    if not target.exists():atomic_json(target,lock);(root/'value_selection_lock.sha256').write_text(digest(target),encoding='utf-8')
    if digest(target)!=(root/'value_selection_lock.sha256').read_text().strip():raise ValueError('Shadow selection lock hash changed')
    return lock


def load_estimators(root,p,seed,original):
    import torch
    from .aligned_value_features import make_shadow
    lock=lock_models(root);estimators={}
    for s in lock['selections']:
        if s['seed']!=seed:continue
        for label,path in [('selected',s['checkpoint']),('last',s['last']['checkpoint'])]:
            v=torch.load(path,map_location='cpu',weights_only=False);m=make_shadow(original[1].critic,v['nextra']);m.load_state_dict(v['state_dict']);m.eval()
            key=('global' if s['variant']=='global_aligned' else 'resource')+'_'+label
            estimators[key]=(m,v['extra_mean'],v['extra_scale'],v['nextra'])
    return estimators


def predict(g,e,estimators,original):
    import torch
    g=torch.tensor(g);e=torch.tensor(e);out={}
    with torch.no_grad():
        out['frozen_after']=float(original[1].critic(g).squeeze())
        for name,(m,mean,scale,n) in estimators.items():out[name]=float(m(g,(e-mean)/scale if n else e[:0]))
    return out


def sequence_eval(root,p,seed,c,original,policies,estimators):
    import torch
    from .task_work_cache import sample_task_work
    from .task_first_divergence import execute,potential
    from .order_environment import audit_order_schedule
    from .aligned_value_features import features
    uid=f"s{seed}_d{c['data_seed']}";meta=read(root/'native'/f'{uid}.json');sp=root/'snapshots'/f'{uid}.pt'
    if digest(sp)!=meta['snapshot_sha256']:raise ValueError('Native entry snapshot changed')
    snapshot=torch.load(sp,map_location='cpu',weights_only=False)
    # Original RNGcontinuation reproduces native sampled policy, not a greedy substitute.
    check_path=root/'sequence'/f'{uid}_native_check.json'
    if not check_path.exists():
        env=deepcopy(snapshot['env']);torch.set_rng_state(snapshot['torch_rng']);random.setstate(snapshot['python_rng'])
        while not env.done:
            env.advance()
            if env.done:break
            execute(env,sample_task_work(policies[1],env,False))
        final,score=potential(env,snapshot['case'])
        if fingerprint(env.records)!=meta['schedule_sha256'] or final!=meta['return'] or score!=meta['delivery']:raise RuntimeError('On-policy RNGcontinuation not reproduced')
        atomic_json(check_path,{'native_schedule_hash_reproduced':True,'seed':seed,'data_seed':c['data_seed']})
    for h in p['sequence_test']['horizons']:
        for rep in range(p['sequence_test']['paired_repeats']):
            base=251125000000+seed*10000000+c['data_seed']*100+h*10+rep;seq_seed=base;tail_seed=base+9000000000
            for choice in (0,1):
                name=f'{uid}_h{h}_r{rep}_c{choice}';target=root/'sequence'/f'{name}.json'
                if target.exists():continue
                env=deepcopy(snapshot['env']);torch.manual_seed(seq_seed);start=snapshot['index'];previous=snapshot['prefix_return'];maxerr=0.
                for i in range(h):
                    env.advance();d=sample_task_work(policies[choice],env,False)
                    with torch.no_grad():lp,_,_=policies[choice].evaluate(d);maxerr=max(maxerr,abs(float(lp)-d.old_log_probability))
                    execute(env,d)
                env.advance();after,score=potential(env,snapshot['case']);block=after-previous;g,e=features(env,p['teams']);post_time=env.t;values=predict(g,e,estimators,original)
                predictions={k:block+v for k,v in values.items()}
                torch.manual_seed(tail_seed)
                while not env.done:
                    env.advance()
                    if env.done:break
                    execute(env,sample_task_work(policies[1],env,False))
                audit=audit_order_schedule(env);final,score=potential(env,snapshot['case'])
                if not audit['valid'] or not score['all_registered_orders_complete'] or maxerr>3e-6:raise RuntimeError('Sequence resource/replay failure')
                atomic_json(target,{'seed':seed,**c,'horizon':h,'repeat':rep,'choice':choice,'sequence_rng':seq_seed,'tail_rng':tail_seed,
                    'block_reward':block,'remaining_MC':final-after,'entry_Q_MC':final-previous,'predicted_Q':predictions,
                    'post_g':g,'post_extra':e,'post_time':post_time,
                    'final_return':final,'delivery':score,'schedule_sha256':fingerprint(env.records),'resource_valid':True,
                    'max_probability_replay_error':maxerr,'actor_optimizer_steps':0})


def run_worker(root,seed,stage):
    from .task_segment_switch import load_models,model_hash
    root=Path(root);p=verify(root);torch_runtime();original,opts,policies,stable=load_models(p,seed)
    try:
        if stage=='fit':
            for split in ('train','validation'):
                for c in p['cases'][split]:
                    atomic_json(root/'worker_status'/f'{seed}.json',{'phase':'native_MC','split':split,'data_seed':c['data_seed']})
                    native(root,p,seed,split,c,original,policies)
            atomic_json(root/'worker_status'/f'{seed}.json',{'phase':'shadow_value_fit'})
            fit_values(root,p,seed,original)
        else:
            estimators=load_estimators(root,p,seed,original)
            for c in p['cases']['test']:
                atomic_json(root/'worker_status'/f'{seed}.json',{'phase':'native_test','data_seed':c['data_seed']})
                native(root,p,seed,'test',c,original,policies)
                rows=gzread(root/'native'/f"s{seed}_d{c['data_seed']}_values.jsonl.gz")
                evaluations=[{**r,'predictions':predict(r['g'],r['e'],estimators,original)} for r in rows]
                gzwrite(root/'native'/f"s{seed}_d{c['data_seed']}_test_predictions.jsonl.gz",evaluations)
                atomic_json(root/'worker_status'/f'{seed}.json',{'phase':'paired_sequence_test','data_seed':c['data_seed']})
                sequence_eval(root,p,seed,c,original,policies,estimators)
        if model_hash(original,opts,policies)!=stable:raise RuntimeError('Calibration mutated actors/originalcritics/Adam')
        verify(root);atomic_json(root/'worker_status'/f'{seed}.json',{'phase':stage+'_complete','frozen_models_and_Adam_unchanged':True,'actor_optimizer_steps':0})
    except Exception:
        (root/f'failure_{seed}_{stage}.txt').write_text(traceback.format_exc(),encoding='utf-8');raise


def launch_stage(root,stage):
    p=verify(root);jobs=[]
    for w in p['windows']:
        seed=w['seed'];out=open(root/f'{stage}_{seed}.log','a',encoding='utf-8');err=open(root/f'{stage}_{seed}.err','a',encoding='utf-8')
        proc=subprocess.Popen([sys.executable,'-X','utf8',str(root/'source'/'launch.py'),'worker',str(root),'--seed',str(seed),'--stage',stage],stdout=out,stderr=err);jobs.append((proc,out,err))
    while any(proc.poll() is None for proc,_,_ in jobs):
        atomic_json(root/'status.json',{'phase':stage,'native_rollouts_completed':len(list((root/'native').glob('*.json'))),
                    'sequence_suffixes_completed':len([f for f in (root/'sequence').glob('*.json') if '_native_check' not in f.name]),
                    'sequence_suffixes_total':288,'actor_optimizer_steps':0});sleep(3)
    for proc,out,err in jobs:
        out.close();err.close()
        if proc.returncode:raise RuntimeError('Value calibration worker failed; inspect retained logs')


def run(root):
    root=Path(root).resolve();p=verify(root)
    for split in ('train','validation'):generate(root,split)
    launch_stage(root,'fit');lock_models(root);generate(root,'test');launch_stage(root,'test')
    verify(root);lock_models(root)
    native_rows=[read(f) for f in (root/'native').glob('*.json')]
    seq=[read(f) for f in (root/'sequence').glob('*.json') if '_native_check' not in f.name]
    if len(native_rows)!=72 or len(seq)!=288:raise RuntimeError('Registered calibration coverage incomplete')
    for w in p['windows']:
        if not read(root/'worker_status'/f"{w['seed']}.json")['frozen_models_and_Adam_unchanged']:raise RuntimeError('Actor freeze check missing')
    receipt={'native_policy_rollouts':72,'paired_sequence_suffixes':288,'sequence_paired_comparisons':144,
             'native_rng_schedule_reproductions':len(list((root/'sequence').glob('*_native_check.json'))),'shadow_value_models':6,
             'all_resources_valid':all(r['resource_valid'] for r in native_rows+seq),
             'future_blindness_checks_passed':all(r['feature_future_blindness']['features_identical'] for r in native_rows),
             'max_actor_probability_replay_error':max(r['max_probability_replay_error'] for r in native_rows+seq),
             'actors_originalcritics_and_Adam_unchanged':True,'protected_files_unchanged':True,'actor_training_episodes':0,'actor_optimizer_steps':0}
    atomic_json(root/'complete.json',receipt);atomic_json(root/'status.json',{'phase':'complete',**receipt});print(json.dumps(receipt),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','run','worker']);p.add_argument('root');p.add_argument('--previous');p.add_argument('--seed',type=int);p.add_argument('--stage',choices=['fit','test']);a=p.parse_args()
    if a.command=='prepare':prepare(a.previous,a.root)
    elif a.command=='worker':run_worker(a.root,a.seed,a.stage)
    else:run(a.root)


if __name__=='__main__':main()
