"""Freeze source, data hashes and the stage-1 protocol before launching training."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
from hashlib import sha256
import json
import shutil


def prepare(root):
    project=Path(__file__).resolve().parents[1];root=Path(root).resolve()
    root.mkdir(parents=True,exist_ok=True)
    if (root/'protocol.json').exists():raise ValueError('Registered run exists; use its frozen launcher or a new directory')
    workbook=Path(r'C:\Users\15971\Desktop\模板.xlsx');case=Path(r'C:\Users\15971\Desktop\排产基本信息案例(1).xlsx')
    protocol={
      'title':'基于多智能体强化学习的单厂房多资源约束协同调度方法研究',
      'stage':'1: order-labelled, dynamic-urgent, joint task-worker training',
      'registered_at':datetime.now(timezone(timedelta(hours=8))).isoformat(),
      'source_hashes':{str(p):sha256(p.read_bytes()).hexdigest() for p in (workbook,case)},
      'workbook':str(workbook),'case_workbook':str(case),'synthetic_extensions':True,
      'training_seeds':[620,621,622],'episodes_per_seed':30,
      'training_data_seeds':list(range(12000,12030)),'training_scenarios':['S1','S3'],
      'validation_interval':5,'validation_data_seeds':[13000,13001],'validation_scenarios':['S3','S1'],
      'test_data_seeds':[14000,14001,14002,14003],'test_scenarios':['S0','S1','S3','S3'],
      'baselines':['normal_first','edd','rush_first'],
      'learning_rate':3e-4,'ppo_epochs':4,'minibatch':128,'gamma':1.0,'gae_lambda':.95,
      'clip':.2,'entropy_coefficient':.01,'hidden':[64,64],'network_dims':[20,12,22],
      'objective':'Protect all promises first; among on-time schedules shorten response to existing expedites and dynamic urgent arrivals',
      'reward':'R=-2*late_order_count-(total_tardiness+urgent_response)/(8*horizon); dense differences telescope; <=8 equal-weight orders',
      'reward_bound':'Every fully on-time plan has R>=-1; a late plan has R<=-2. This aligns the objective but does not guarantee PPO feasibility.',
      'selection':'Fixed validation set, lexicographic late count, total tardiness, urgent response, makespan; selected and episode30 both tested',
      'data':'All 165 operations per final unit, template integer quantity multipliers; two initial 1-unit orders and one newly released urgent unit',
      'due_generation':'Normal-only feasible reference plus registered 0.25/0.5/1 workday slack; new urgent promise from normal-first witness plus one workday',
      'urgent_generation':'Existing N01 expedite at 15% or 30% of normal-reference makespan; new urgent arrives at 20%,40%,60%; hidden until announcement',
      'route':'Explicit per-order-unit identity; normalized non-consuming progress links; GX165 guarded by all route sinks; this is a declared simulation route, not measured BOM',
      'shared_constraints':'Equipment, family daily output, family parallel/external caps, worker mutual exclusion/absence, actual stock and original zero-output breakpoint releases',
      'not_active':['AGV transportation','geography','energy','variant routes','original aggregate full-operation dates as hard per-order promises'],
      'safety':'Resource violations abort and are retained; deadline violations are reported without silently moving normal due dates',
      'resume':'Per-episode checkpoint includes optimizer and RNG; use the frozen launcher with --resume',
      'project_root':str(project)}
    text=json.dumps(protocol,ensure_ascii=False,indent=2)
    (root/'protocol.json').write_text(text,encoding='utf-8')
    (root/'protocol.sha256').write_text(sha256(text.encode()).hexdigest(),encoding='utf-8')
    package=root/'source'/'factory_worker';package.mkdir(parents=True,exist_ok=True)
    manifest={}
    for path in sorted((project/'factory_worker').glob('*.py')):
        shutil.copy2(path,package/path.name);manifest[path.name]=sha256(path.read_bytes()).hexdigest()
    (root/'source_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    launcher=root/'source'/'launch.py'
    launcher.write_text('import sys\nfrom pathlib import Path\nsys.path.insert(0,str(Path(__file__).resolve().parent))\n'
                        f'sys.path.insert(1,{str(project/"_pylib")!r})\n'
                        'from factory_worker.train_delivery import main\nmain()\n',encoding='utf-8')
    return {'run_dir':str(root),'launcher':str(launcher),'training_episodes':90}


if __name__=='__main__':
    import sys
    print(json.dumps(prepare(sys.argv[1]),ensure_ascii=False))
