"""Finite three-arm auxiliary scale-input study; scheduling policies frozen."""
from pathlib import Path
import argparse
import shutil
import subprocess
import sys
import time
import observable_baseline_v45 as prior

ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/baseline_scale_ablation_20261121'
OLD_STAGE=prior.STAGE
REPORT=ROOT.parent/'output/辅助基线尺度输入单因素对照-v46-2026-11-21.md'
ARMS=('full_replay','scale_precise','scale_zero')
FAMILIES=('per_source','leave_seed_out')
SEEDS=(410,411,412)
read,sha,atomic=prior.read,prior.sha,prior.atomic


def verify():
    p=read(STAGE/'plan.json');assert sha(STAGE/'plan.json')==read(STAGE/'plan_lock.json')['sha256']
    for n,h in p['sources'].items():assert sha(ROOT/n)==h==sha(STAGE/'source'/n),n
    for n,h in p['protected'].items():assert sha(n)==h,n
    return p


def register():
    assert not STAGE.exists()
    prior.verify()
    audit=ROOT/'experiments/baseline_bias_audit_20261121/audit.json';assert read(audit)['status']=='complete_retrospective'
    protected=dict(read(OLD_STAGE/'plan.json')['protected'])
    for n in ('observable_baseline_v45.py','baseline_fit_v45.py','baseline_worker_v45.py','stage_credit_worker_v43.py','joint_machine_policy_v41.py'):
        protected[str(ROOT/n)]=sha(ROOT/n)
    protected[str(OLD_STAGE/'completion_manifest.json')]=sha(OLD_STAGE/'completion_manifest.json')
    protected[str(audit)]=sha(audit)
    for path,h in read(OLD_STAGE/'completion_manifest.json')['files'].items():
        if path.startswith('heads') or path.startswith('data') or path in ('head_selection_lock.json','plan.json'):
            protected[str(OLD_STAGE/path)]=h
    sources=['scale_baseline_v46.py','scale_fit_v46.py','scale_worker_v46.py','scale_analyze_v46.py','live_scale_v46.py']
    jobs=[]
    for s in SEEDS:
        for ci,case in enumerate(prior.CASES):
            for i in (0,1):
                split='test' if i==ci%2 else 'test_secondary'
                jobs.append(dict(seed=s,case_index=ci,case=case,split=split,index=i,
                    instance_seed=461000+ci*100+i,policy_seed=460000000+s*100000+ci*100+i,
                    path=str(STAGE/'data'/f'seed_{s}'/f'case_{ci}_{split}_{i}.pth')))
    p=dict(version=46,client_date='2026-11-21',question='prediction bias then isolated auxiliary scale contribution',
        context='v45 retrospective audit: large learned-offset error, negligible ordinary-vs-weighted target mismatch at focus roots; float32 phantom variance in constant log scale',
        source_policy='same v41 categorical attention candidate, AGV residual off; explicit improvement research, not author replica',
        arms=list(ARMS),families=list(FAMILIES),seeds=list(SEEDS),cases=prior.CASES,jobs=jobs,
        treatment=dict(full_replay='exact original v45 auxiliary fit and last-input statistics',
            scale_precise='recompute only last log-PopArt column mean/std in float64; other input coordinates and targets bitwise unchanged',
            scale_zero='set only normalized last log-PopArt coordinate to0, all other inputs and target units unchanged'),
        primary_contrasts=['scale_precise vs full_replay: last-column statistics only',
            'scale_zero vs scale_precise: scale availability after precision correction'],
        paired_control='same original initial weights, Adam, permutation generator, data,30 epochs,7 validation checkpoints; replay must match all6 original heads/curves exactly',
        positive_control='per_source constant scale => precise and zero input identical, so all3 paired head trajectories/checkpoints must be bitwise equal',
        auxiliary_heads=18,epochs=30,validation_every=5,batch_size=512,learning_rate=.001,
        fit_seed='original450045+1000*family_index+source_seed; permutation450145+1000*family_index+source_seed',
        fit_data='only original v45 train12 unique instances and validation6 unique instances; no original/new test fitting or calibration',
        selection='minimum equal-instance validation MSE at0,5,..30, earliest exact tie; report selected and epoch30 for every arm',
        chronology='all18 heads and selections locked before new test collection; all18 root predictions locked before new continuations',
        inputs='same pre-machine observable cache as v45; no selected machine/currentAGV/futurefaults/outcomes/IDs; changes confined to auxiliary last coordinate',
        tests='12 new unique physical instances,2 per six cases,each used by3 frozen source policies=36 schedules',
        roots='one uniform reservoir root per source/case from instance_index=case_index%2;18 roots,chosen before outcomes; second instance contributes prospective prediction metrics',
        future_streams_per_machine=8,future_seed='46000000+source_seed*100000+case_index*1000+stream',
        root_budgets='all feasible machines for all18 locked roots,8 streams each; exact physical count locked before continuations; no outcome-based sample expansion',
        bridge='every original-RNG suffix exact actions/rewards/values,final outcome and ending RNG/norm;18 bridges',
        predictive_gate=dict(max_equal_instance_MSE_ratio_to_native=.9,min_improving_seeds=2,max_seed_ratio=1.05),
        variance_gate=dict(max_pooled_ratio=.8,min_improving_seeds=2,max_seed_ratio=1.05,min_improving_cases=4),
        effect_gate='each contrast descriptive support requires prospective MSE ratio<=.95,>=2 seed groups improve,worst<=1.05, and variance ratio<=.9,>=2 improve,worst<=1.05; report each family independently',
        admission='each candidate must separately pass original absolute predictive+variance gates in both families; no automatic PPO training even on pass',
        uncertainty='8 future-policy streams, frozen exogenous root;12 unique test instances with6 root instances shared across3 policies; paired shared-case bootstrap2000,not training-seed population CI',
        frozen_advantage_coordinates='same historical v44 raw mean/std and frozen behavior PopArt units; explicit diagnostic,not newly updated PPO normalization',
        scheduling_PPO_optimizer_steps=0,formal_models_replaced=False,
        stopping='all18 auxiliary heads,all36 fixed schedules,all18 bridges and all8 future streams retained; technical failure stops dependent work;no model/reward/MS/sigma/PPO changes',
        execution='maximum2 isolated physical workers; no automations or external publishing',
        sources={n:sha(ROOT/n) for n in sources},protected=protected)
    STAGE.mkdir();
    for sub in ('source','heads','logs','roots','data','continuations','progress','research'):(STAGE/sub).mkdir()
    for n in sources:shutil.copy2(ROOT/n,STAGE/'source'/n)
    atomic(STAGE/'plan.json',p);atomic(STAGE/'plan_lock.json',dict(sha256=sha(STAGE/'plan.json')))
    text='''# v46 辅助头尺度对照

先完成回顾性偏差审计，再固定三组：原实现精确重放、仅修正最后log PopArt列的float64统计、仅屏蔽该列。其他输入坐标、标签尺度、损失、网络、初始化、样本顺序、30epoch和选模规则不变。原实现必须逐轮复现原v45六个头；同策略的尺度列为常数，因此修正统计与屏蔽两组必须逐轮相同，作为正对照。

只用原训练/验证实例拟合并先锁定18个辅助头，然后采集12个全新物理测试实例（每工况2个）×3源策略，共36次冻结排程。每源策略/工况按事前固定的实例索引选一个reservoir根，共18根；锁定预测后每台机器8条新未来策略流。测试标签不进入拟合、标准化、选模或输入。旧测试仅属已暴露诊断，不能再用于确认效果。

保留所有selected与第30轮结果。分别评价两个预定对照，不根据新测试另选结构、seed、预算。原v45预测与梯度方差绝对门槛保持；任何候选须两个家族都通过。即使通过，本轮也不自动启动PPO。主模型、原critic、原优化器、状态、奖励、MS=1、sigma=1和Lei均不变。
'''
    (STAGE/'research/protocol.md').write_text(text,encoding='utf8')
    (STAGE/'research/research-log.md').write_text('# Log\n\nFixed three-arm auxiliary-only scale experiment before all new fits/tests.\n',encoding='utf8')
    (STAGE/'research/research-state.yaml').write_text('phase: preregistered\nPPO_training_started: false\n',encoding='utf8')
    (ROOT.parent/'output/辅助基线尺度对照方案-v46-2026-11-21.md').write_text(text,encoding='utf8')
    subprocess.run(['git','init','-q',str(STAGE)],check=True)
    subprocess.run(['git','-C',str(STAGE),'add','source','plan.json','plan_lock.json','research'],check=True)
    subprocess.run(['git','-C',str(STAGE),'-c','user.name=Codex','-c','user.email=codex@local','commit','-qm','research(protocol): isolate scale precision from scale input'],check=True)
    print(sha(STAGE/'plan.json'),flush=True)


def parallel(command,phase):
    active=[];pending=list(SEEDS)
    try:
        while pending or active:
            while pending and len(active)<2:
                s=pending.pop(0);out=(STAGE/'logs'/f'{command}_{s}.out').open('a',encoding='utf8');err=(STAGE/'logs'/f'{command}_{s}.err').open('a',encoding='utf8')
                proc=subprocess.Popen([sys.executable,'-X','utf8','scale_worker_v46.py',command,'--seed',str(s)],cwd=ROOT,stdout=out,stderr=err)
                active.append((s,proc,out,err))
            for entry in list(active):
                s,proc,out,err=entry
                if proc.poll() is not None:
                    active.remove(entry);out.close();err.close();assert proc.returncode==0,(command,s,proc.returncode)
            atomic(STAGE/'queue.json',dict(status='running',phase=phase,active=[dict(seed=s,pid=p.pid) for s,p,_,_ in active],
                schedules=len(list((STAGE/'data').glob('*/*.json'))),continuations=len(list((STAGE/'continuations').glob('*/m*_r*.json.gz'))),PPO_optimizer_steps=0))
            if pending or active:time.sleep(2)
    finally:
        for _,p,o,e in active:
            if p.poll() is None:p.terminate()
            p.wait();o.close();e.close()


def run():
    verify()
    try:
        atomic(STAGE/'queue.json',dict(status='running',phase='auxiliary_only_paired_fit',PPO_optimizer_steps=0))
        subprocess.run([sys.executable,'-X','utf8','scale_fit_v46.py','fit'],cwd=ROOT,check=True)
        parallel('collect','new_instance_collection')
        subprocess.run([sys.executable,'-X','utf8','scale_fit_v46.py','predict'],cwd=ROOT,check=True)
        parallel('branches','unseen_root_variance')
        subprocess.run([sys.executable,'-X','utf8','scale_analyze_v46.py'],cwd=ROOT,check=True)
        verify()
        atomic(STAGE/'queue.json',dict(status='complete',phase='independently_verified_complete',schedules=36,
            continuations=read(STAGE/'prediction_lock.json')['continuation_budget'],PPO_optimizer_steps=0,report=str(REPORT)))
    except BaseException as exc:
        atomic(STAGE/'queue.json',dict(status='failed',error=repr(exc),PPO_optimizer_steps=0));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['register','run']);a=p.parse_args()
    register() if a.command=='register' else run()
