"""One-worker, recoverable queue for the pre-registered six-model fault trial."""
from pathlib import Path
import argparse
import ctypes
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/fault_full_budget_20261105'
PLAN_REPORT=ROOT.parent/'output/故障完整预算A-B配对方案-v14-2026-11-05.md'
FILES=['fault_full_budget_v14.py','train_fault_full_budget_v14.py','check_fault_full_budget_v14.py',
       'report_fault_full_budget_v14.py','run_fault_full_budget_v14.py','fault_full_budget_live_v14.py']


def read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    with temp.open('w',encoding='utf8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.flush();os.fsync(stream.fileno())
    for attempt in range(100):
        try:os.replace(temp,path);return
        except PermissionError:
            if attempt==99:raise
            time.sleep(.03)


def setup():
    STAGE.mkdir(parents=True,exist_ok=True)
    if (STAGE/'plan.json').exists():verify();return
    assert not (STAGE/'training').exists() and not (STAGE/'evaluation').exists()
    hashes={name:sha(ROOT/name) for name in FILES}
    plan=dict(version=14,registered_at=time.time(),scope='full_budget_fault_trial',
        arms=dict(A='frozen v11 tie_only backbone; original machine RMS population',
                  B='same as A; machine RMS updates only on active machine allocations'),
        only_ab_difference='machine state RMS update population; inactive final-delivery states still returned',
        training_seeds=[84,85,86],training_order=[[arm,seed] for seed in (84,85,86) for arm in ('A','B')],
        episodes_per_model=2000,total_models=6,total_training_episodes=12000,worker_concurrency=1,
        fresh_initialization=True,initial_role_seed='seed+104729*(role_index+1); rollout torch seed+1000000',
        validation_every=100,validation_seeds=list(range(68000,68005)),
        cases=[dict(jnew=j,Ag=ag) for j in (100,150,200) for ag in (.025,.05)],
        primary_selection=dict(rule='minimum mean fixed-validation TTC',start_episode=1500,end_episode=2000,
            tie_break='earliest episode for exact equality',
            provenance='local pre-registered late interval; paper discloses convergence-stage selection but no numeric interval'),
        secondary_selection='best across all validation points retained as curve information only',
        mandatory_final_checkpoint=2000,evaluation_seeds=list(range(69000,69020)),
        evaluation_instances_per_case=20,evaluation_labels=['selected','final'],
        evaluation_lock='all six models and both checkpoint labels locked before any fresh evaluation',
        reserved_final_test_seeds=list(range(99001,99021)),reserved_final_test_used=False,
        uncertainty='crossed paired bootstrap of 3 training seeds and 20 common instance-seed clusters; 6 cases fixed; 20000 draws, seed2026110514; exploratory',
        report_metrics=['mean TTC','paired wins/losses/ties','per-training-seed effects','all six cases',
                        'crossed paired uncertainty','episode2000 as well as late-selected model'],
        retention='all six models, all seeds, every episode and validation point retained; no performance pruning',
        technical_stop_only=['failed simulator/statistics invariants','nonfinite updates','source mismatch','resource/process failure'],
        public_settings=dict(action_dims=[5,3,3],hidden=[128,64,64],sigma=1,MS=1,WTS=5,AS=5,
            task_only_sigmoid=True,memory_size=6400,batch_size=512,update_epochs=8,gamma=.99,
            ppo_clip=.2,entropy=.01,critic_noise=10,alpha_idle=10,
            learning_rate=[5e-5,2.5e-5,1e-5],learning_rate_horizon=2000,
            states_reward_simulator='frozen source_v10; no new changes'),
        common_local_choices=['machine ReLU','machine orthogonal initialization and head gain .01',
            'machine Adam epsilon1e-5','active-machine advantage normalization',
            'learned PDR exact-maximum tie resolution at actual decoder scale6',
            'machine mean L2 cap disabled','problem refreshed after MUC update',
            'buffer update after complete episode when task buffer reaches6400'],
        preflight=dict(training_episodes=32,validation_schedules=24,extra_sampling_schedules=2,
            excludes_main_budget=True,seed=88020,instance_seeds=[88050,88051,88052],
            required=['frozen legacy prefix equivalence','exact resume equivalence','paired initialization',
                      'all networks updated','RMS population','likelihood and candidate reconstruction']),
        implementation_sha256=hashes,source_snapshot='source',archive_unchanged=True,
        power_request='temporary ES_CONTINUOUS|ES_SYSTEM_REQUIRED while queue active; cleared on completion/failure')
    atomic(STAGE/'implementation_hashes.json',hashes)
    source=STAGE/'source';source.mkdir(exist_ok=True)
    for name in FILES:
        target=source/name
        if target.exists():assert sha(target)==hashes[name]
        else:shutil.copy2(ROOT/name,target)
    atomic(STAGE/'plan.json',plan);atomic(STAGE/'plan_lock.json',dict(sha256=sha(STAGE/'plan.json')))
    PLAN_REPORT.parent.mkdir(parents=True,exist_ok=True)
    PLAN_REPORT.write_text('''# 故障完整预算 A/B 配对方案（v14）

按固定顺序 A84 → B84 → A85 → B85 → A86 → B86 从头训练，每模型2000回合，共6模型、12000回合。仅运行一个训练进程，全部种子及负结果保留，不按效果提前停止。

A：冻结的 v11 tie_only 主方法；B：在 A 上仅将机器状态 RMS 的统计更新限制为有效机器分配。B 是明确记录的本地归一化定义，不宣称作者代码或已证实修正。MS=1、sigma=1、状态、奖励、网络及其他训练设置一致；共同的未披露实现选择随 plan.json 保存。

每100回合在68000–68004固定实例、6种故障工况验证（每次30条），保存每回合训练记录、完整验证曲线、更新指标、模型与归一化绑定的不可变检查点。主选模规则在看新数据前固定：1500、1600、…、2000回合中验证平均TTC最小者；精确并列取更早回合。1500–2000是本地后期区间，论文未公开数值边界。另保留全程验证最优点作为曲线信息，并强制报告第2000回合结果。

六模型的主选模与第2000回合检查点全部锁定后，统一在69000–69019新实例覆盖 Jnew=100/150/200 × Ag=0.025/0.05 全部6工况，每模型每口径120条。相同检查点复用确定性评估，不重复计算。验证实例与新评估实例分离，保留原99001–99020最终测试集。

报告TTC、360个配对的胜/负/平、每个训练seed及每个工况结果，并对3个训练seed与20个共享实例seed簇做交叉配对bootstrap（20000次）。区间标注为探索性，不将360对当成360次独立训练，不以胜过Lei或论文数值为通过条件。

正式训练前完成32回合技术预检（单独计数）：连续与断点恢复逐位一致、新入口与原入口2000回合学习率前缀一致、A/B初始化一致、各网络更新、RMS人口与概率/候选重建。技术故障会保留日志并停止队列；重启恢复完整网络、优化器、归一化、缓冲与随机状态。旧实验文件保持冻结。

队列运行时临时请求系统防自动休眠，结束或失败后释放；不更改永久电源方案，手动睡眠仍可能中断。此任务是故障场景的完整预算A/B验证，不代表四类场景全部论文实验已重跑。
''',encoding='utf8')
    verify()


def verify():
    assert sha(STAGE/'plan.json')==read(STAGE/'plan_lock.json')['sha256']
    hashes=read(STAGE/'implementation_hashes.json')
    assert read(STAGE/'plan.json')['implementation_sha256']==hashes
    for name,expected in hashes.items():
        assert sha(ROOT/name)==expected,name
        assert sha(STAGE/'source'/name)==expected,name


class WakeGuard:
    def __enter__(self):
        self.fn=None;self.active=False;self.error=None
        try:
            self.fn=ctypes.WinDLL('kernel32',use_last_error=True).SetThreadExecutionState
            self.fn.argtypes=[ctypes.c_uint32];self.fn.restype=ctypes.c_uint32
            self.active=bool(self.fn(0x80000001))
            if not self.active:self.error=f'Win32 error {ctypes.get_last_error()}'
        except Exception as error:self.error=str(error)
        atomic(STAGE/'power_guard.json',dict(status='active' if self.active else 'unavailable',
            pid=os.getpid(),updated=time.time(),error=self.error,flags='ES_CONTINUOUS|ES_SYSTEM_REQUIRED'))
        return self

    def __exit__(self,*args):
        result=bool(self.fn(0x80000000)) if self.active else False
        atomic(STAGE/'power_guard.json',dict(status='released' if result else 'inactive',
            pid=os.getpid(),updated=time.time(),was_active=self.active,error=self.error))


def pid_active(pid):
    if os.name=='nt':
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.OpenProcess.argtypes=[ctypes.c_uint32,ctypes.c_int,ctypes.c_uint32]
        kernel.OpenProcess.restype=ctypes.c_void_p
        kernel.GetExitCodeProcess.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_uint32)]
        kernel.CloseHandle.argtypes=[ctypes.c_void_p]
        handle=kernel.OpenProcess(0x1000,False,int(pid))
        if not handle:return False
        try:
            code=ctypes.c_uint32();return bool(kernel.GetExitCodeProcess(handle,ctypes.byref(code))) and code.value==259
        finally:kernel.CloseHandle(handle)
    try:os.kill(pid,0);return True
    except ProcessLookupError:return False


def lock_evaluation():
    verify();models={}
    for seed in (84,85,86):
        for arm in ('A','B'):
            folder=STAGE/'training'/arm/f'seed_{seed}';selection=read(folder/'selection.json')
            assert selection['status']=='complete' and selection['committed_episode']==2000
            for label in ('selected','final'):
                ref=selection['refs'][label];assert ref is not None
                path=folder/ref['path'];assert path.resolve().is_relative_to(folder.resolve())
                assert sha(path/'checkpoint_manifest.json')==ref['manifest_sha256']
                manifest=read(path/'checkpoint_manifest.json')
                for name,expected in manifest['files'].items():assert sha(path/name)==expected
                models[f'{arm}/{seed}/{label}']=dict(model_path=str(path),manifest_sha256=ref['manifest_sha256'])
    lock=dict(plan_sha256=sha(STAGE/'plan.json'),models=models)
    target=STAGE/'evaluation_lock.json'
    if target.exists():assert read(target)==lock
    else:atomic(target,lock)


def audit_training():
    verify()
    for seed in (84,85,86):
        for arm in ('A','B'):
            folder=STAGE/'training'/arm/f'seed_{seed}'
            rows=[json.loads(line) for line in (folder/'history.jsonl').read_text(encoding='utf8').splitlines()]
            assert [r['episode'] for r in rows]==list(range(1,2001))
            assert all(r['done'] and math.isfinite(r['ttc']) for r in rows)
            vals=[json.loads(line) for line in (folder/'validation.jsonl').read_text(encoding='utf8').splitlines()]
            assert [r['episode'] for r in vals]==list(range(100,2001,100))
            assert all(len(r['rows'])==30 and all(x['done'] for x in r['rows']) for r in vals)
        assert read(STAGE/'training/A'/f'seed_{seed}/initial_parameters.json')['signatures']==read(STAGE/'training/B'/f'seed_{seed}/initial_parameters.json')['signatures']


def run():
    setup();owner_path=STAGE/'controller_owner.json'
    if owner_path.exists():
        old=read(owner_path)
        assert not pid_active(old['pid']),f'Controller already running: {old["pid"]}'
    previous=read(STAGE/'pipeline_status.json') if (STAGE/'pipeline_status.json').exists() else {}
    child=previous.get('child_pid')
    assert not child or not pid_active(child),'Previous worker still active; refusing duplicate worker'
    atomic(owner_path,dict(pid=os.getpid(),started=time.time()))
    state=dict(status='running',stage='starting',controller_pid=os.getpid(),started=time.time(),updated=time.time(),
        total_models=6,total_training_episodes=12000,worker_concurrency=1,plan_sha256=sha(STAGE/'plan.json'))
    def publish(**kwargs):state.update(kwargs,updated=time.time());atomic(STAGE/'pipeline_status.json',state)
    def job(name,args,receipt,valid,stage):
        verify()
        if receipt.exists() and valid(read(receipt)):
            publish(stage=stage,job=name,job_status='reused_committed',child_pid=None);return
        logs=STAGE/'logs';logs.mkdir(exist_ok=True);stamp=time.time_ns()
        stdout=logs/f'{name}_{stamp}.out.log';stderr=logs/f'{name}_{stamp}.err.log'
        env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONUTF8='1')
        with stdout.open('wb') as out,stderr.open('wb') as err:
            process=subprocess.Popen([sys.executable,'-u',*args],cwd=ROOT,env=env,stdout=out,stderr=err,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            publish(stage=stage,job=name,job_status='running',child_pid=process.pid,
                job_started=time.time(),stdout=str(stdout),stderr=str(stderr))
            while process.poll() is None:
                publish();time.sleep(2)
            code=process.returncode
        publish(child_pid=None,job_exit_code=code)
        assert code==0,f'{name} exited {code}; see {stderr}'
        assert receipt.exists() and valid(read(receipt)),f'{name} did not commit its expected result'
        verify();publish(job_status='complete')
    try:
        with WakeGuard():
            job('preflight',['check_fault_full_budget_v14.py'],STAGE/'preflight_gate.json',
                lambda r:r.get('status')=='passed' and r.get('full_budget_trial_allowed') and r.get('plan_sha256')==sha(STAGE/'plan.json'),'preflight')
            for seed in (84,85,86):
                for arm in ('A','B'):
                    job(f'train_{arm}_{seed}',['train_fault_full_budget_v14.py','--arm',arm,'--seed',str(seed)],
                        STAGE/'training'/arm/f'seed_{seed}/progress.json',
                        lambda r:r.get('status')=='complete' and r.get('committed_episode')==2000,'training')
            audit_training();lock_evaluation()
            for seed in (84,85,86):
                for arm in ('A','B'):
                    for label in ('selected','final'):
                        job(f'eval_{arm}_{seed}_{label}',['report_fault_full_budget_v14.py','evaluate','--arm',arm,
                            '--seed',str(seed),'--checkpoint',label],STAGE/'evaluation'/label/arm/f'seed_{seed}/results.json',
                            lambda r:r.get('status')=='complete' and len(r.get('rows',[]))==120,'evaluation')
            job('report',['report_fault_full_budget_v14.py','report'],STAGE/'results.json',
                lambda r:r.get('status')=='complete' and r.get('training_episodes')==12000,'report')
            audit_training();publish(status='complete',stage='complete',job_status='complete',child_pid=None,
                completed_models=6,completed_training_episodes=12000,all_seeds_reported=True,
                finished=time.time(),reserved_final_test_used=False)
    except BaseException as error:
        publish(status='failed',job_status='failed',error=str(error),finished=time.time());raise
    finally:
        atomic(owner_path,dict(pid=os.getpid(),finished=time.time(),status=state['status']))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['setup','run'],default='run',nargs='?');a=p.parse_args()
    setup() if a.mode=='setup' else run()
