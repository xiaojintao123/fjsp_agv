"""Registered serial fault decomposition, bounded screening and conditional confirmation."""
from pathlib import Path
import argparse
import ctypes
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
STAGE = ROOT / 'experiments/fault_factorial_20261103'
OLD = ROOT / 'experiments/reference_optimization_20261103'
FILES = ['fault_factorial_v11.py', 'train_fault_factorial_v11.py', 'check_fault_factorial_v11.py',
         'analyze_fault_factorial_v11.py', 'run_fault_factorial_v11.py', 'fault_factorial_live_v11.py']
ENV = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', PYTHONIOENCODING='utf-8')


def read(p): return json.loads(p.read_text(encoding='utf8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def atomic(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    for attempt in range(100):
        try: os.replace(temp, path); return
        except PermissionError:
            if attempt == 99: raise
            time.sleep(.03)


def alive(pid):
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel.OpenProcess(0x100000, False, pid)
    if not handle: return False
    try: return kernel.WaitForSingleObject(ctypes.c_void_p(handle), 0) == 258
    finally: kernel.CloseHandle(handle)


def setup():
    assert read(OLD / 'completion_audit_status.json')['status'] == 'complete'
    locked = {}
    for profile in ('baseline', 'reference_relu', 'reference_explore'):
        for seed in (81, 82):
            for checkpoint in ('best', 'checkpoints/ep_64', 'checkpoints/ep_128'):
                path = OLD / 'pilot' / profile / 'breakdown' / f'seed_{seed}' / checkpoint
                locked[path.relative_to(ROOT).as_posix()] = sha(path / 'checkpoint_manifest.json')
    plan = dict(purpose='fault 2x2 learning decomposition; no formal full retraining in this pipeline',
        factors=dict(A='machine mean L2 cap 1; sigma stays 1 in sampling and PPO reconstruction',
                     B='exact maximum ties broken by learned PDR score, then original order'),
        common_backbone=dict(machine_activation='relu', machine_orthogonal=True, machine_adam_eps=1e-5,
                             machine_active_advantage_normalization=True),
        cells=dict(control=dict(A=0,B=0,reuse='reference_relu'), cap_only=dict(A=1,B=0,reuse=None),
                   tie_only=dict(A=0,B=1,reuse=None), both=dict(A=1,B=1,reuse='reference_explore')),
        original_algorithm_baseline='v10 baseline, outside the four-cell factorial',
        family='breakdown', cases=[dict(jnew=j, Ag=a) for a in (.025,.05) for j in (100,150,200)],
        training_seeds=[81,82], additional_replication_seed=83, episodes_per_model=128,
        learning_rate_schedule_horizon=2000, validation_episodes=[64,128],
        screen_validation_seeds=list(range(61000,61005)), fresh_validation_seeds=list(range(66000,66005)),
        reserved_final_test_seeds=list(range(99001,99021)),
        fixed_weight_mechanism=dict(training_cells=['control','both'], inference_ties=['off','on'],
                                    schedules=240, training_episodes=0),
        new_screen_models=4, new_screen_training_episodes=512, reused_factorial_models=4,
        preflight_training_episodes=24,
        checkpoint_selection='each model best fixed validation at 64 or 128; also report common-128 factorial effects',
        screen_rule='fault mean TTC reduces at least 5% versus original same-budget baseline; no paired training seed worsens over 5%; rank by mean TTC change then cell name',
        confirmation_rule='lock selected cell before new validation; train selected cell and baseline on seed83; then evaluate all three training seeds on 66000..66004; overall reduction at least 5%, no seed worsens over 5%, extra seed83 must improve',
        full_training_rule='fault confirmation alone does not replace full-budget all-family regression and matched final comparisons; no automatic 2000-episode training',
        fixed_paper_settings=dict(hidden=[128,64,64], sigma=1, adjustments=[5,1,5], alpha=10, gamma=.99,
                                  memory=6400, minibatch=512, reuse=8),
        concurrency=1, unchanged=['simulator','job generation','release and waiting rules','arrivals','due dates',
                                  'TTC objective','reward','failure handling','task/AGV architecture','baselines'],
        source='frozen v10 source, unchanged; only new wrapper contracts for factorial cells',
        locked_input_checkpoints=locked, formal_retraining_started=False, final_test_used=False)
    path = STAGE / 'plan.json'
    if path.exists(): assert read(path) == plan, 'Registered plan is immutable'
    else: atomic(path, plan)
    hashes = {name: sha(ROOT / name) for name in FILES}
    if (STAGE / 'implementation_hashes.json').exists():
        assert read(STAGE / 'implementation_hashes.json') == hashes, 'Implementation changed after registration'
    else: atomic(STAGE / 'implementation_hashes.json', hashes)
    atomic(STAGE / 'plan_lock.json', dict(sha256=sha(path)))
    snapshot = STAGE / 'source'; snapshot.mkdir(exist_ok=True)
    for name in FILES:
        target = snapshot / name
        if target.exists(): assert target.read_bytes() == (ROOT / name).read_bytes()
        else: target.write_bytes((ROOT / name).read_bytes())
    report = ROOT.parent / 'output/故障场景探索约束与并列处理拆分方案-v11-2026-11-03.md'
    if not report.exists():
        report.write_text('# 故障场景贡献拆分方案（v11）\n\n'
            '固定v10参考ReLU共同设置，进行2×2设计：00两者都关、10只加均值L2约束1、01只改最高优先级并列处理、11两者同时使用。'
            '复用已有00/11的seed81/82四个模型，只补训10/01四个模型，各128回合，共512回合。原算法基准在四格外单独比较。\n\n'
            '先在固定网络下只切换并列规则：2种已训格×2训练种子×2解码规则×6故障工况×5实例=240次评估，不训练。'
            '随后完成采样/有效下标/网络更新及8连续对比4+4恢复预检，再补齐学习四格。'
            '所有方案保留同样的2000回合学习率日程前128回合、6400/512/8、固定sigma=1和5/1/5；仿真、奖励、基线不改。\n\n'
            '训练seed81/82；固定验证61000–61004，64/128回合选最佳；同时报告统一128回合结果和两因子交互。'
            '晋级要求故障TTC均值相对原算法同预算基准降低至少5%，任一配对训练seed不得恶化超过5%。'
            '通过后锁定候选，再补训候选/基准seed83，用66000–66004新实例统一确认；总体改善至少5%、无seed恶化超过5%，且seed83改善。'
            '未通过则保留负结果并停止，不追加回合。\n\n'
            '本流水线不自动启动2000回合正式重训；故障确认通过后仍需其他场景回归。最终测试99001–99020不参与筛选。'
            '所有输入检查点、源代码及登记方案SHA256已冻结。当前内存较紧，单进程顺序执行。'
            '实时面板显示预检、固定网络评估、补齐训练和确认阶段，错误会明确显示。\n', encoding='utf8')


def queue(name, jobs):
    path = STAGE / f'queue_{name}.json'
    if path.exists():
        state = read(path)
        assert [(j['label'],j['args']) for j in state['jobs']] == [(j['label'],j['args']) for j in jobs]
        jobs = state['jobs']
    else:
        state = dict(stage=name, jobs=jobs, status='running', started=time.time())
    atomic(STAGE / 'pipeline_status.json', dict(status='running', phase=name,
        formal_retraining_started=False, updated=time.time()))
    for job in jobs:
        receipt = STAGE / job['receipt']
        if job.get('status') == 'complete':
            assert receipt.exists() and read(receipt)['status'] in ('complete','passed')
            continue
        if job.get('status') == 'running' and alive(job['pid']):
            raise RuntimeError('Existing worker is still running; refusing duplicate dispatch')
        if receipt.exists() and read(receipt).get('status') in ('complete','passed'):
            job.update(status='complete', recovered_completion=True); atomic(path,state); continue
        attempt = len(job.get('attempts',[])) + 1
        logfile = STAGE / 'logs' / f'{name}_{job["label"]}_attempt_{attempt}.log'
        logfile.parent.mkdir(exist_ok=True)
        with logfile.open('w',encoding='utf8') as log:
            process = subprocess.Popen([sys.executable,'-u',*job['args']],cwd=ROOT,env=ENV,
                stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            job.update(status='running',pid=process.pid,started=time.time(),log=str(logfile.relative_to(STAGE)))
            while process.poll() is None:
                state.update(status='running',updated=time.time()); atomic(path,state); time.sleep(2)
            code = process.returncode
        job.setdefault('attempts',[]).append(dict(exit_code=code,log=job['log'],ended=time.time()))
        job.update(status='complete' if code==0 else 'failed',exit_code=code,ended=time.time())
        atomic(path,state)
        if code:
            state.update(status='failed'); atomic(path,state)
            raise RuntimeError(f'{name}/{job["label"]} failed; see {job["log"]}')
        assert receipt.exists() and read(receipt)['status'] in ('complete','passed')
        print(f'{name} {job["label"]} complete',flush=True)
    state.update(status='complete',updated=time.time()); atomic(path,state)


def job(label, args, receipt): return dict(label=label,args=args,receipt=receipt,status='queued')


def main():
    setup()
    owner = STAGE / 'coordinator.json'
    if owner.exists():
        previous = read(owner)['pid']
        assert previous == os.getpid() or not alive(previous), 'Coordinator is already alive'
    atomic(owner,dict(pid=os.getpid(),started=time.time(),concurrency=1))
    queue('unit',[job('contracts',['check_fault_factorial_v11.py','unit'],'unit_validation.json')])
    jobs = []
    for cell in ('control','both'):
        for seed in (81,82):
            for ties in ('off','on'):
                label=f'{cell}_seed_{seed}_ties_{ties}'
                jobs.append(job(label,['check_fault_factorial_v11.py','evaluate','--cell',cell,'--seed',str(seed),
                    '--stage','mechanism','--ties',ties],f'mechanism/{label}/results.json'))
    queue('mechanism',jobs)
    subprocess.run([sys.executable,'analyze_fault_factorial_v11.py','mechanism'],cwd=ROOT,env=ENV,check=True)
    queue('preflight',[job('updates_density_recovery',['check_fault_factorial_v11.py','preflight'],'preflight_gate.json')])
    jobs = [job(f'{cell}_{seed}',['train_fault_factorial_v11.py','--cell',cell,'--seed',str(seed)],
                f'training/{cell}/breakdown/seed_{seed}/progress.json')
            for seed in (81,82) for cell in ('cap_only','tie_only')]
    queue('screening',jobs)
    subprocess.run([sys.executable,'analyze_fault_factorial_v11.py','screen'],cwd=ROOT,env=ENV,check=True)
    selection=read(STAGE/'selection.json')
    if selection['screen_passed']:
        selected=selection['selected_cell']
        queue('replication',[job(f'{cell}_83',['train_fault_factorial_v11.py','--cell',cell,'--seed','83','--phase','replication'],
            f'replication/{cell}/breakdown/seed_83/progress.json') for cell in ('baseline',selected)])
        locks=dict(selection['locked_checkpoints'])
        for cell in ('baseline',selected):
            folder=STAGE/'replication'/cell/'breakdown/seed_83/best'
            locks[f'{cell}/83']=dict(path=str(folder),manifest_sha256=sha(folder/'checkpoint_manifest.json'))
        lock=dict(checkpoints=locks,plan_sha256=sha(STAGE/'plan.json'),selected_cell=selected)
        path=STAGE/'confirmation_lock.json'
        if path.exists(): assert read(path)==lock
        else: atomic(path,lock)
        jobs=[]
        for seed in (81,82,83):
            for cell in ('baseline',selected):
                label=f'{cell}_seed_{seed}_ties_saved'
                jobs.append(job(label,['check_fault_factorial_v11.py','evaluate','--cell',cell,'--seed',str(seed),
                    '--stage','confirmation','--ties','saved','--phase','replication' if seed==83 else 'screening'],
                    f'confirmation/{label}/results.json'))
        queue('confirmation',jobs)
    subprocess.run([sys.executable,'analyze_fault_factorial_v11.py','report'],cwd=ROOT,env=ENV,check=True)
    gate=read(STAGE/'optimization_gate.json')
    atomic(STAGE/'pipeline_status.json',dict(status='complete',phase='complete',
        fault_screen_passed=selection['screen_passed'],fault_improvement_confirmed=gate['fault_improvement_confirmed'],
        formal_retraining_started=False,reserved_final_test_evaluated=False,updated=time.time()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--setup-only',action='store_true');a=p.parse_args()
    if a.setup_only: setup()
    else:
        try: main()
        except Exception as error:
            atomic(STAGE/'pipeline_status.json',dict(status='failed',error=str(error),
                formal_retraining_started=False,updated=time.time()))
            traceback.print_exc(); raise
