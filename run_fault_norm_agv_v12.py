"""8 frozen-policy arms -> evidence-gated normalization-flow short validation."""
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

ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/fault_norm_agv_20261104'
V8=ROOT/'experiments/paper_state_fix_20261030'
V10=ROOT/'experiments/reference_optimization_20261103'
V11=ROOT/'experiments/fault_factorial_20261103'
FILES=['fault_norm_agv_v12.py','check_fault_norm_agv_v12.py','evaluate_fault_norm_agv_v12.py',
       'fault_active_norm_v13.py','report_fault_norm_agv_v12.py','run_fault_norm_agv_v12.py','fault_norm_agv_live_v12.py']
ENV=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONIOENCODING='utf-8')


def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def atomic(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    for attempt in range(100):
        try:os.replace(tmp,path);return
        except PermissionError:
            if attempt==99:raise
            time.sleep(.03)


def alive(pid):
    k=ctypes.WinDLL('kernel32',use_last_error=True)
    k.OpenProcess.restype=ctypes.c_void_p;k.OpenProcess.argtypes=[ctypes.c_uint32,ctypes.c_int,ctypes.c_uint32]
    k.CloseHandle.argtypes=[ctypes.c_void_p]
    handle=k.OpenProcess(0x100000,False,pid)
    if not handle:return False
    try:return k.WaitForSingleObject(ctypes.c_void_p(handle),0)==258
    finally:k.CloseHandle(handle)


def setup():
    inputs={}
    def lock(path):inputs[path.relative_to(ROOT).as_posix()]=sha(path)
    for path in (V8/'results/breakdown/seed_50/best').iterdir():
        if path.is_file():lock(path)
    for rel in ('state_norm.pth','caliber.json'):lock(V8/'results/breakdown/seed_50/checkpoints/ep_2000'/rel)
    lock(V8/'results/breakdown/seed_50/progress.json');lock(V10/'selection.json')
    for seed in (81,82):
        folder=V11/'training/tie_only/breakdown'/f'seed_{seed}'
        for path in (folder/'best').iterdir():
            if path.is_file():lock(path)
        for name in ('progress.json','history.jsonl','validation.jsonl'):lock(folder/name)
    arms={f't{t}_m{m}_{a}':dict(task_norm=t,machine_norm=m,agv=a)
          for a in ('learned','scta') for t in ('best','late') for m in ('best','late')}
    plan=dict(purpose='fixed-network fault normalization/AGV diagnosis followed only by evidence-supported local flow screening',
        fixed_model=dict(training_seed=50,checkpoint='v8 best episode 100',roles=['task','machine','agv']),
        normalization_snapshots=dict(best=100,late=2000),agv_normalizer_always='best',arms=arms,
        cases=[dict(jnew=j,Ag=a) for a in (.025,.05) for j in (100,150,200)],
        validation_seeds=list(range(61000,61005)),primary_schedules=240,preflight_physical_schedules=4,
        primary_training_episodes=0,concurrency=1,normalizer_probe_stride=20,
        job_time_partition=['processing','repair_wait','machine_queue','logistics_wait','loaded_transport'],
        repair_wait_definition='queued at failed assigned machine or unable to proceed because every machine of current required type is failed; processing/loaded movement takes precedence',
        logistics_wait_definition='ready job awaiting dispatch, vehicle service, empty pickup travel or other pre-pickup logistics; excludes actual processing and loaded movement',
        accounting_rules=['partition each job residence time','integrate weighted overdue exposure by state to reconstruct TTC',
            'separate job minutes from vehicle/machine minutes','verify machine idle against reward counter',
            'reconcile AGV material waiting with completed, cancelled and still-active waits'],
        tie_policy_primary='first',retained_candidate='v11 tie_only, cap=0, learned-PDR exact ties',
        fixed_settings=dict(sigma=1,adjustments=[5,1,5],reward='unchanged paper reward',state='unchanged SF definitions'),
        training_flow_candidate=dict(name='active-only machine RMS statistics',local_definition=True,
            support_rule='source fixture confirms inactive RMS updates, observed inactive machine states exist, and same-state best/late machine statistics change an executed candidate in the registered probes',
            backbone='v11 tie_only; no mean cap; otherwise identical parameters, seed initialization and training schedule',
            new_screen_models=2,screen_training_seeds=[81,82],episodes_per_model=128,learning_rate_horizon=2000,
            validation_episodes=[64,128],reused_controls='v11 tie_only seed81/82',preflight_training_episodes=16,
            screen_rule='at least 5% reduction versus original v10 same-budget baseline; also improves tie_only mean, with no paired seed over 5% worse than tie_only',
            conditional_replication_seed=83,conditional_replication_models=2,
            fresh_validation_seeds=list(range(67000,67005)),
            confirmation_rule='lock checkpoints before new instances; mean improves over tie_only controls, no seed worsens over 5%, extra training seed83 improves'),
        mixed_snapshot_promotion_allowed=False,formal_retraining_started=False,automatic_formal_retraining=False,
        reserved_final_test_seeds=list(range(99001,99021)),final_test_used=False,
        locked_inputs=inputs)
    path=STAGE/'plan.json'
    if path.exists():assert read(path)==plan,'Registered plan changed'
    else:atomic(path,plan)
    manifest={f:sha(ROOT/f) for f in FILES}
    if (STAGE/'implementation_hashes.json').exists():assert read(STAGE/'implementation_hashes.json')==manifest
    else:atomic(STAGE/'implementation_hashes.json',manifest)
    atomic(STAGE/'plan_lock.json',dict(sha256=sha(path)))
    source=STAGE/'source';source.mkdir(exist_ok=True)
    for f in FILES:
        if (source/f).exists():assert (source/f).read_bytes()==(ROOT/f).read_bytes()
        else:(source/f).write_bytes((ROOT/f).read_bytes())
    report=ROOT.parent/'output/故障归一化与AGV八组对照方案-v12-2026-11-04.md'
    if not report.exists():
        report.write_text('# 故障归一化与AGV八组对照方案\n\n'
            '固定原故障主模型seed50最佳（第100回合）的三个网络。任务统计100/2000 × 机器统计100/2000 × 原AGV/SCTA，AGV自身统计固定100，共8组。'
            '保留原并列定义first，MS=1、sigma=1、状态和奖励；v11仅并列处理作为后续候选，不混入主诊断的额外因子。'
            '6工况×5固定验证实例61000–61004，共240次完整排程，先做4次原环境/仪表环境逐工件完工时间重放。\n\n'
            '按事件积分区分工件加工、维修阻塞、机器排队、等待物流、载货运输；资源层独立记录AGV等料、空/载货运输、可用机器空闲、维修与中断损失。'
            '逐工件时间分项还原完工周期，逾期加权时间分项还原TTC；资源时间单独守恒，不将并发资源等待相加冒充工件延迟。'
            '轻/重故障分组报告全部结果，每20个有效任务/机器动作以相同原始状态和候选探测两份统计是否改变选择。\n\n'
            '混合统计仅作诊断。只有源代码夹具确认非活动机器观测更新RMS、实际存在非活动观测且同状态机器选择受统计影响，才进入局部流程候选：'
            '只对有效机器动作更新RMS。先通过实际网络更新、采样密度和8连续对4+4恢复预检，再新训两个128回合模型seed81/82，复用v11仅并列处理作为控制。'
            '统计人口的变更明确标为本地实现选择，不称作者代码或已证明的性能原因；不变更状态特征、奖励、机器故障处理、网络或其他训练参数。\n\n'
            '短程晋级要求相对原算法同预算基准总体改善至少5%，同时改善仅并列处理均值，任一seed相对仅并列处理不恶化超过5%。'
            '通过后锁定方案，补训候选/控制seed83，并用67000–67004新实例确认。5%是本项目筛选标准，并非论文要求。'
            '本流水线不自动启动2000回合正式重训；仍需其余场景回归与同预算独立比较。最终测试99001–99020不参与选择。'
            '源文件及输入模型/统计/控制结果均冻结SHA256；单进程执行，所有完成排程可恢复。\n',encoding='utf8')


def job(label,args,receipt):return dict(label=label,args=args,receipt=receipt,status='queued')


def queue(name,jobs):
    path=STAGE/f'queue_{name}.json'
    if path.exists():
        state=read(path)
        assert [(j['label'],j['args']) for j in state['jobs']]==[(j['label'],j['args']) for j in jobs]
        jobs=state['jobs']
    else:state=dict(stage=name,jobs=jobs,status='running',started=time.time())
    atomic(STAGE/'pipeline_status.json',dict(status='running',phase=name,formal_retraining_started=False,updated=time.time()))
    for item in jobs:
        receipt=STAGE/item['receipt']
        if item.get('status')=='complete':assert receipt.exists();continue
        if item.get('status')=='running' and alive(item['pid']):raise RuntimeError('Previous worker is still alive; do not duplicate it')
        if receipt.exists() and read(receipt).get('status') in ('complete','passed'):
            item.update(status='complete',recovered_completion=True);atomic(path,state);continue
        attempt=len(item.get('attempts',[]))+1
        logpath=STAGE/'logs'/f'{name}_{item["label"]}_{attempt}.log';logpath.parent.mkdir(exist_ok=True)
        with logpath.open('w',encoding='utf8') as log:
            proc=subprocess.Popen([sys.executable,'-u',*item['args']],cwd=ROOT,env=ENV,stdout=log,stderr=subprocess.STDOUT,
                                  creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            item.update(status='running',pid=proc.pid,started=time.time(),log=str(logpath.relative_to(STAGE)))
            while proc.poll() is None:
                state.update(status='running',updated=time.time());atomic(path,state);time.sleep(2)
            code=proc.returncode
        item.setdefault('attempts',[]).append(dict(exit_code=code,log=item['log'],ended=time.time()))
        item.update(status='complete' if code==0 else 'failed',exit_code=code,ended=time.time());atomic(path,state)
        if code:
            state['status']='failed';atomic(path,state);raise RuntimeError(f'{name}/{item["label"]} failed; see {item["log"]}')
        assert receipt.exists() and read(receipt)['status'] in ('complete','passed')
        print(f'{name} {item["label"]} complete',flush=True)
    state.update(status='complete',updated=time.time());atomic(path,state)


def call(args):subprocess.run([sys.executable,*args],cwd=ROOT,env=ENV,check=True)


def main():
    setup();owner=STAGE/'coordinator.json'
    if owner.exists():assert not alive(read(owner)['pid']),'Coordinator already running'
    atomic(owner,dict(pid=os.getpid(),started=time.time(),concurrency=1))
    queue('preflight',[job('time_norm_parity',['check_fault_norm_agv_v12.py'],'preflight_gate.json')])
    plan=read(STAGE/'plan.json')
    queue('diagnosis',[job(arm,['evaluate_fault_norm_agv_v12.py','--arm',arm],f'evaluation/{arm}/results.json') for arm in plan['arms']])
    call(['report_fault_norm_agv_v12.py'])
    supported=read(STAGE/'diagnosis.json')['active_only_rms_screen_supported'];flow=STAGE/'training_flow_screen'
    if supported:
        queue('flow_preflight',[job('masked_statistics_density_recovery',['fault_active_norm_v13.py','preflight'],
                                    'training_flow_screen/preflight_gate.json')])
        queue('flow_training',[job(f'fix_{seed}',['fault_active_norm_v13.py','train','--seed',str(seed)],
            f'training_flow_screen/training/fix/breakdown/seed_{seed}/progress.json') for seed in (81,82)])
        call(['fault_active_norm_v13.py','screen'])
        selection=read(flow/'selection.json')
        if selection['screen_passed']:
            queue('flow_replication',[job(f'{v}_83',['fault_active_norm_v13.py','train','--variant',v,'--seed','83','--phase','replication'],
                f'training_flow_screen/replication/{v}/breakdown/seed_83/progress.json') for v in ('control','fix')])
            locks=dict(selection['locked_checkpoints'])
            for v in ('control','fix'):
                path=flow/'replication'/v/'breakdown/seed_83/best'
                locks[f'{v}/83']=dict(path=str(path),manifest_sha256=sha(path/'checkpoint_manifest.json'))
            payload=dict(checkpoints=locks,plan_sha256=sha(STAGE/'plan.json'))
            if (flow/'confirmation_lock.json').exists():assert read(flow/'confirmation_lock.json')==payload
            else:atomic(flow/'confirmation_lock.json',payload)
            queue('flow_confirmation',[job(f'{v}_{seed}',['fault_active_norm_v13.py','confirm','--variant',v,'--seed',str(seed)],
                f'training_flow_screen/confirmation/{v}_{seed}.json') for seed in (81,82,83) for v in ('control','fix')])
        call(['fault_active_norm_v13.py','report'])
        call(['report_fault_norm_agv_v12.py'])
    # A final independent byte audit also protects the last training worker.
    for name,value in read(STAGE/'implementation_hashes.json').items():assert sha(ROOT/name)==value
    for rel,value in plan['locked_inputs'].items():assert sha(ROOT/rel)==value
    atomic(STAGE/'pipeline_status.json',dict(status='complete',phase='complete',diagnostic_schedules=240,
        normalization_flow_screen_run=supported,
        flow_improvement_confirmed=read(flow/'optimization_gate.json')['improvement_confirmed'] if supported else False,
        formal_retraining_started=False,reserved_final_test_evaluated=False,updated=time.time()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--setup-only',action='store_true');a=p.parse_args()
    if a.setup_only:setup()
    else:
        try:main()
        except Exception as error:
            atomic(STAGE/'pipeline_status.json',dict(status='failed',error=str(error),formal_retraining_started=False,updated=time.time()))
            traceback.print_exc();raise
