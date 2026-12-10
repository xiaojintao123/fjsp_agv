"""Frozen original Gaussian decoder diagnostic, bounded and preregistered."""
from pathlib import Path
import argparse
import json
import subprocess
import sys
import time

import factorial_mechanism_v47 as prior

ROOT=prior.ROOT
STAGE=ROOT/'experiments/formal_gaussian_marginal_20261121'
REPORT=ROOT.parent/'output/正式Gaussian训练与推理解码核查-v48-2026-11-21.md'
read,sha,atomic=prior.read,prior.sha,prior.atomic
SEEDS=(90,91,92)
EPOCHS=(300,2000)
INSTANCES=(150101,150102)
CASES=prior.CASES
OLD=ROOT/'experiments/long_training_diagnosis_20261116'

PROTOCOL='''# v48 原正式Gaussian版：平均权重、候选概率众数与机器采样

v47的候选版分母/裁剪干预未通过TTC门槛，正式版MS跨界则明显恶化。本轮只检查原v25正式Gaussian版的训练采样与推理解码差别，不重新打开v41/v42带残差候选的失败路线。模型为pickup_prefix三个来源90/91/92的固定第300和2000回合；不选最佳模型。

先做保存状态/合成预检，随后六条原生回归排程：每个checkpoint在原验证83000、jnew150/Ag.025复现v26对应全部早或全部晚端点的TTC、reward和工作负载指纹。六条全部通过才打开新实例150101/150102、六工况。所有模型/配置文件与源文件预先锁定hash；三个actor/critic、Adam、PopArt、noise和RMS均冻结。0新训练、0优化器步。

主对照mean是原来的decode(mu)。mode512先对512个固定标准高斯向量的mu+z逐个执行原机器硬MinMax、MS1和加权PDR并列选择器，再统计被选机器的频率，选频率众数。它是原Gaussian被解码后的选择概率的有限积分估计，不是softmax(PDR分数)、平均权重、平均logit，也不是多次排程挑最好。256个固定独立向量及其负向量构成同一噪声表，所有模型/状态共用；不消耗全局或环境RNG。众数并列时优先保留原mean选择，否则按候选顺序取第一个最高频。单可选机器为delta。积分次数与噪声表不按TTC调整。

两时期全部模型各跑mean/mode512，共3来源×2时期×6工况×2新实例×2解码=144次。第2000回合另跑机器Gaussian随机采样，两条预先固定独立动作流，共72次；每次机器调用都从单独Torch Generator抽三维N(0,I)，不消耗环境或全局RNG。任务/AGV仍用原确定性推理；故这不是全角色随机训练策略的完整评估。新实例推理216次，加六条回归共222次。全部结果保留，不按随机流选择成绩。

预检核对原Gaussian类型、sigma1、MS1、task_only sigmoid、完整mask!=0归一化与mask>0执行；原mean输出/选择/value与原act逐项相同。固定噪声表向量化选择须与512次逐点选择精确一致；失效/故障/强制候选、概率归一化、众数并列规则和无RNG副作用均检查。每次真实mean调用也与原选择器核对。

每排程记录全部角色的输入hash、执行下标、原始输出；机器另存mean、特征、mask、512频率及影子选择。每个配对mean/mode检查首次分歧之前所有输入和动作一致，首次差异只能是同输入下的机器选择；本次明确保存首次分歧位置。统计各来源、工况、实例、2/2和3/3等结构的分歧与TTC。影子分歧是自身访问状态的统计，不能当作TTC因果贡献率。

数值敏感性预先另用4096个独立固定高斯点，只在每个模型mean轨迹各候选结构的首/中/末状态重算众数与概率，报告512和4096的分歧；不据此增加积分点或重新跑排程。全程不宣称该重算是精确积分或选机价值标签。

主指标是mode512终点2000相对mean的TTC，早300到晚2000的学习差中之差单独报告。实用门槛：终点均值改善至少3%、至少两个来源改善、最差来源退化不超过2%；声称改善学习还须总体DID<0且至少两个来源DID<0。随机采样按两流全体均值和每流分别报告，不能挑最好；仅当全体改善至少3%、至少两个来源改善、最差来源不超过2%退化、两条流各自总体均改善，才支持进一步推理候选验证。该门槛不证明作者实现错误或长期重训收益，不自动训练/替换模型。

最多两个隔离worker，逐排程原子保存，可恢复。固定实例为明确的新增诊断集合；36配对不是36独立训练seed。原始v25/v47模型与结果不变。本轮只回答原正式版机器解码假设，不改sigma、MS、裁剪、奖励、候选特征或Lei。
'''


def dest(seed,epoch):return STAGE/'results'/f'seed_{seed}'/f'ep_{epoch}'


def register():
    prior.verify();assert read(prior.STAGE/'completion_review.json')['status']=='verified_complete'
    assert not STAGE.exists()
    def ints(x):
        if isinstance(x,dict):return set().union(*(ints(v) for v in x.values())) if x else set()
        if isinstance(x,list):return set().union(*(ints(v) for v in x)) if x else set()
        return {x} if isinstance(x,int) and not isinstance(x,bool) else set()
    for path in (ROOT/'experiments').glob('*/plan.json'):
        assert not set(INSTANCES)&ints(read(path)),str(path)
    import numpy as np
    STAGE.mkdir();(STAGE/'source').mkdir()
    names=['formal_marginal_v48.py','run_formal_marginal_v48.py','analyze_formal_marginal_v48.py','review_formal_marginal_v48.py']
    for name in names:(STAGE/'source'/name).write_bytes((ROOT/name).read_bytes())
    rng=np.random.default_rng(480512);half=rng.standard_normal((256,3)).astype(np.float32)
    bank=np.concatenate([half,-half])
    audit=np.random.default_rng(484096).standard_normal((4096,3)).astype(np.float32)
    atomic(STAGE/'noise_banks.json',dict(z512=bank.tolist(),z4096=audit.tolist(),seeds=[480512,484096]))
    refs={str(prior.STAGE/'completion_review.json'):sha(prior.STAGE/'completion_review.json')};models={}
    base=ROOT/'experiments/eatp_full_matched_20261112/training/main/pickup_prefix'
    for seed in SEEDS:
        snap=OLD/'diagnosis/main/pickup_prefix'/f'seed_{seed}'/'snapshots.json';refs[str(snap)]=sha(snap)
        for epoch in EPOCHS:
            path=base/f'seed_{seed}'/'checkpoints'/f'ep_{epoch}';assert path.is_dir()
            regression=OLD/'diagnosis/main/pickup_prefix'/f'seed_{seed}'/f'mask_{0 if epoch==300 else 7}_case_2.json'
            refs[str(regression)]=sha(regression)
            for p in path.iterdir():
                if p.is_file():refs[str(p)]=sha(p)
            models[f'{seed}/{epoch}']=dict(path=str(path),regression=str(regression))
    plan=dict(client_date='2026-11-21',protocol=PROTOCOL,seeds=list(SEEDS),epochs=list(EPOCHS),instances=list(INSTANCES),cases=CASES,
        models=models,new_training_episodes=0,optimizer_steps=0,physical_schedules=222,new_instance_schedules=216,
        regression_schedules=6,source_inputs=refs,noise_banks_sha256=sha(STAGE/'noise_banks.json'),
        source_sha256={n:sha(ROOT/n) for n in names},max_workers=2,formal_models_replaced=False)
    atomic(STAGE/'plan.json',plan);atomic(STAGE/'plan_lock.json',dict(sha256=sha(STAGE/'plan.json')))
    (STAGE/'research').mkdir()
    for n,t in {'protocol.md':PROTOCOL,'findings.md':'Pending frozen original-Gaussian decoder results.\n',
        'research-log.md':'Locked checkpoint epochs, banks, instances and all222 schedules before outcomes.\n',
        'research-state.yaml':'phase: preregistered\nnew_training_episodes: 0\n'}.items():(STAGE/'research'/n).write_text(t,encoding='utf8')
    (ROOT.parent/'output/正式Gaussian解码核查方案-v48-2026-11-21.md').write_text(PROTOCOL,encoding='utf8')
    subprocess.run(['git','init','--quiet',str(STAGE)],check=True)
    subprocess.run(['git','-C',str(STAGE),'config','core.autocrlf','false'],check=True)
    subprocess.run(['git','-C',str(STAGE),'add','plan.json','plan_lock.json','source','noise_banks.json','research'],check=True)
    subprocess.run(['git','-C',str(STAGE),'commit','--quiet','-m','research(protocol): original Gaussian mean mode and machine-sampling diagnostic'],check=True)
    print('registered',sha(STAGE/'plan.json'),flush=True)


def verify():
    plan=read(STAGE/'plan.json');assert sha(STAGE/'plan.json')==read(STAGE/'plan_lock.json')['sha256']
    assert sha(STAGE/'noise_banks.json')==plan['noise_banks_sha256']
    for n,d in plan['source_sha256'].items():assert sha(ROOT/n)==sha(STAGE/'source'/n)==d,n
    for p,d in plan['source_inputs'].items():assert sha(p)==d,p
    return plan


def pool(jobs,phase):
    active=[];pending=list(jobs);logs=STAGE/'logs';logs.mkdir(exist_ok=True)
    try:
        while pending or active:
            while pending and len(active)<2:
                args,key,receipt=pending.pop(0)
                if receipt.exists():continue
                out=(logs/(key+'.out')).open('a',encoding='utf8');err=(logs/(key+'.err')).open('a',encoding='utf8')
                p=subprocess.Popen([sys.executable,'-X','utf8','run_formal_marginal_v48.py',*args],cwd=ROOT,stdout=out,stderr=err)
                active.append((key,receipt,p,out,err))
            for row in list(active):
                key,receipt,p,out,err=row
                if p.poll() is not None:
                    out.close();err.close();active.remove(row)
                    assert p.returncode==0,(key,p.returncode)
                    assert receipt.exists(),str(receipt)
            atomic(STAGE/'queue.json',dict(status='running',phase=phase,remaining=len(pending),active=[dict(job=k,pid=p.pid) for k,_,p,_,_ in active]))
            if pending or active:time.sleep(3)
    except Exception:
        for _,_,p,_,_ in active:
            if p.poll() is None:p.terminate()
        for _,_,p,out,err in active:p.wait();out.close();err.close()
        raise


def run():
    verify()
    subprocess.run([sys.executable,'-X','utf8','run_formal_marginal_v48.py','check'],cwd=ROOT,check=True)
    jobs=[(['regress','--seed',str(s),'--epoch',str(e)],f'regression_{s}_{e}',dest(s,e)/'regression.json') for s in SEEDS for e in EPOCHS]
    pool(jobs,'six_native_regression_schedules')
    assert all(read(dest(s,e)/'regression.json')['status']=='passed' for s in SEEDS for e in EPOCHS)
    atomic(STAGE/'regression_gate.json',dict(status='passed',schedules=6,extra_training=0))
    jobs=[(['evaluate','--seed',str(s),'--epoch',str(e)],f'evaluate_{s}_{e}',dest(s,e)/'complete.json') for s in SEEDS for e in EPOCHS]
    pool(jobs,'frozen_new_instance_evaluation')
    subprocess.run([sys.executable,'-X','utf8','analyze_formal_marginal_v48.py'],cwd=ROOT,check=True)
    subprocess.run([sys.executable,'-X','utf8','review_formal_marginal_v48.py'],cwd=ROOT,check=True)
    verify();assert read(STAGE/'completion_review.json')['status']=='verified_complete'


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['register','verify','run'])
    args=parser.parse_args();globals()[args.command]()
