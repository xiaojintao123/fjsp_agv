"""Register six warm-started paired pilots; preparing never launches training."""
from datetime import datetime,timezone,timedelta
import argparse
import json
from pathlib import Path
import shutil
from .atomic_io import atomic_json
from .paired_common import digest


def prepare(source_run,evidence,root):
    source_run=Path(source_run).resolve();evidence=Path(evidence).resolve();root=Path(root).resolve()
    if root.exists():raise ValueError('Use a new paired-pilot directory')
    old=json.loads((source_run/'protocol.json').read_text(encoding='utf-8'))
    checked=json.loads((evidence/'analysis.json').read_text(encoding='utf-8'))
    if not checked['gates']['all_behavior_gates_pass']:raise ValueError('Fresh candidate gate not passed')
    root.mkdir(parents=True);(root/'initial').mkdir();(root/'inputs').mkdir()
    pairs=[]
    for rng,warm in zip((630,631,632),(620,621,622)):
        selection=json.loads((source_run/f'seed_{warm}'/'selection.json').read_text(encoding='utf-8'))
        target=root/'initial'/f'pair_{rng}.pt';shutil.copy2(selection['checkpoint'],target)
        pairs.append({'rng_seed':rng,'warm_start_seed':warm,'warm_start_episode':selection['episode'],
                      'source_checkpoint':selection['checkpoint'],'initial_checkpoint':str(target),'checkpoint_sha256':digest(target)})
    bundle=root/'inputs'/'base_bundle.json';shutil.copy2(source_run/'base_bundle.json',bundle)
    package=root/'source'/'factory_worker';package.mkdir(parents=True)
    for p in sorted(Path(__file__).parent.glob('*.py')):shutil.copy2(p,package/p.name)
    manifest={p.name:digest(p) for p in sorted(package.glob('*.py'))}
    atomic_json(root/'source_manifest.json',manifest)
    scenario=('S0','S1','S2','S3')
    protocol={'title':old['title'],'stage':'2: warm-started original/guided_gate paired pilot',
       'registered_at':datetime.now(timezone(timedelta(hours=8))).isoformat(),
       'pairs':pairs,'versions':['original','guided_gate'],'episodes_per_model':30,'total_models':6,'total_episodes':180,
       'train_cases':[{'data_seed':16000+i,'scenario':scenario[i%4]} for i in range(30)],
       'validation_cases':[{'data_seed':17000+i,'scenario':scenario[i]} for i in range(4)],
       'test_cases':[{'data_seed':18000+i,'scenario':scenario[i%4]} for i in range(8)],
       'validation_interval':5,'evaluation_steps':[0,5,10,15,20,25,30],
       'report_labels':['step0','selected','last'],'test_baselines':['normal_first','edd','rush_first'],
       'learning_rate':old['learning_rate'],'ppo_epochs':4,'minibatch':128,'gamma':1.,'gae_lambda':.95,
       'clip':.2,'entropy_coefficient':.01,'network_dims':[20,12,22],
       'objective':old['objective'],'reward':old['reward'],
       'initialization':'Both versions of each pair share exactly the same warm weights, inherited optimizer state and initial RNG seed; trajectories may consume RNG differently',
       'candidate':'Mask to feasible earliest-due order(s), keep learned within-order task choice and conditional crew; no voluntary WAIT while feasible tasks exist',
       'original':'Unchanged original action support including eligible voluntary WAIT',
       'cache':'Full task snapshot plus executed legal mask; actual-task crew snapshot; replay task, crew and joint log probabilities separately without resampling',
       'selection':'Fixed validation lexicographic late-order count, TTC, urgent response, makespan; include step0; earliest checkpoint wins an exact tie',
       'learning_claim':'Report step0 and last, even if selection retains step0; inference guidance gains are not reported as PPO learning gains',
       'scope':'Six warm-started fine-tunes, not six independent from-scratch replications; common-route synthetic one-unit orders, no AGV/energy/full21-unit claim',
       'retention':'All models, all instances, complete curves, selected and last and step0 retained; failed checks not silently omitted',
       'base_bundle':str(bundle),'base_bundle_sha256':digest(bundle),
       'source_run':str(source_run),'evidence':str(evidence/'analysis.json'),'evidence_sha256':digest(evidence/'analysis.json'),
       'workbook_hashes':old['source_hashes'],'project_root':str(Path(__file__).resolve().parents[1]),
       'training_started_at_registration':False}
    seeds=[{c['data_seed'] for c in protocol[k]} for k in ('train_cases','validation_cases','test_cases')]
    if any(seeds[i]&seeds[j] for i in range(3) for j in range(i)):raise ValueError('Overlapping splits')
    atomic_json(root/'protocol.json',protocol);(root/'protocol.sha256').write_text(digest(root/'protocol.json'))
    atomic_json(root/'status.json',{'phase':'registered_not_started','completed_episodes':0,'total_episodes':180,'training_started':False})
    launcher="import sys\nfrom pathlib import Path\nsys.path.insert(0,str(Path(__file__).resolve().parent))\nsys.path.insert(1,"+repr(str(Path(__file__).resolve().parents[1]/'_pylib'))+")\nfrom factory_worker.train_paired_delivery import main\nmain()\n"
    (root/'source'/'launch.py').write_text(launcher,encoding='utf-8')
    return {'run_dir':str(root),'total_models':6,'total_episodes':180,'training_started':False}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source_run');p.add_argument('evidence');p.add_argument('run_dir');a=p.parse_args()
    print(json.dumps(prepare(a.source_run,a.evidence,a.run_dir),ensure_ascii=False))
