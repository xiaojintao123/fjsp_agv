"""Fresh-world confirmation of the v48 machine-sampling result."""
import argparse
import subprocess
import sys
import time
from pathlib import Path
import formal_marginal_v48 as prior

ROOT=prior.ROOT
STAGE=ROOT/'experiments/formal_sampling_confirmation_20261122'
REPORT=ROOT.parent/'output/正式机器采样收益独立确认-v49-2026-11-22.md'
read,sha,atomic=prior.read,prior.sha,prior.atomic
SEEDS=(90,91,92)
INSTANCES=(151101,151102,151103)
ARMS=('mean','gaussian','zero_gaussian','uniform')
CASES=prior.CASES
PAPER=Path('C:/Users/15971/Desktop/Li 等 - 2025 - Real-Time Scheduling for Flexible Job Shop With AGVs Using Multiagent Reinforcement Learning and Eff.pdf')

PROTOCOL='''# v49 正式版机器采样收益：新实例确认与机制对照

v48冻结正式模型仅机器恢复Gaussian采样，两个实例、两条流平均TTC改善5.46%，三个来源均改善并通过预定门槛；mode512未通过。本轮在全新实例151101/151102/151103确认该收益，不追加或改动训练，也不继续已失败的众数解码路线。

原论文IV-F末段（印刷页2127，PDF第8页）明确写训练高斯采样、应用直接用actor输出作PDR权重；原mean推理符合公开定义。Gaussian推理是本地改进候选，不能称作者版复现错误已修复。本轮用zero/uniform控制检验现有机器均值的作用。

主方法固定原v25 pickup_prefix来源90/91/92第2000回合，原均值解码mean与三种机器侧推理干预：gaussian使用学得mu+z，zero_gaussian使用z（只在推理中取消机器Gaussian均值，不修改网络参数），uniform在mask>0的可行机器中均匀抽取。三种随机臂各三条预先固定的动作流，全体保留，不选择最好流。task/AGV沿原确定性推理；MS1、sigma1、原硬MinMax/PDR并列规则和候选特征保持，uniform是明确不使用PDR排序的随机路由控制。

Gaussian与zero_gaussian每次机器调用均抽三维z~N(0,I)，各用独立Torch Generator，按实例、工况和流编号预先指定种子；两臂使用相同序列种子，轨迹分歧后不声称仍为相同物理状态噪声配对。uniform使用单独预定的Generator与torch.randint；全局/环境随机数不被这些动作生成器消耗。强制候选仍执行该唯一机器，Gaussian臂仍抽z，以保留原训练每次调用的采样定义。

每来源18个工况实例组合，mean18次、三随机臂各54次，三个来源主方法540次。另冻结原匹配Lei三个来源的第2000回合，在同一3实例×6工况各18次，共54次，保留其原层次策略与固定SCTA，不更改定义或重新选模。此为固定末期模型的同实例参考，不改写原v25按selected口径的正式排名，Lei本地未公开细节说明仍保留。

预检先做纯函数采样/可行性、mu取消、原Gaussian解码一致和无全局RNG副作用检查；再做主方法3条与Lei3条原83000/jnew150/Ag.025历史回归。6条全部通过后才打开新实例。594条新实例排程加6条回归共600次推理。全部模型、代码、RMS和源输入hash预先锁定，0新训练、0优化器步。

主确认门槛：gaussian相对mean的总体TTC至少下降3%，至少2/3来源改善、最差来源退化<=2%；三条流各自总体改善；至少2/3新实例改善、最差实例退化<=2%。与zero_gaussian和uniform分别比较，用同样的总体3%、至少2/3来源改善与最差来源<=2%退化门槛，检验是否有学得机器均值的额外价值，不能只因随机化优于mean就宣称训练权重有效。所有工况、来源、实例、动作流结果完整报告。

每条排程保存TTC、完整reward、独立物理完工TTC与工作负载指纹，机器逐决策保存mu、实际权重/z、mask、候选、动作与状态供独立重算。主方法所有网络/Adam/PopArt/noise/RMS逐条签名一致；Lei同样核对全状态签名。每条排程后保存并恢复全局RNG，机器采样器本身使用隔离Generator。实例指纹须在所有臂、来源与Lei间配对；不因结果补流、换实例或更换模型。

最多两个隔离worker，逐排程原子保存与尝试记录，可恢复；独立复核全部600条尝试、原生回归、随机臂实际选机及汇总/门槛、源文件和模型hash。新实例不等于新训练seed，小样本不能保证总体收益。通过也仅形成推理候选证据，不自动替换模型或进行2000回合重训。
'''


def dest(method,arm,seed):return STAGE/'results'/method/arm/f'seed_{seed}'


def register():
    prior.verify();assert read(prior.STAGE/'completion_review.json')['status']=='verified_complete'
    assert read(prior.STAGE/'summary.json')['sampling']['passes']
    assert not STAGE.exists()
    def ints(x):
        if isinstance(x,dict):return set().union(*(ints(v) for v in x.values())) if x else set()
        if isinstance(x,list):return set().union(*(ints(v) for v in x)) if x else set()
        return {x} if isinstance(x,int) and not isinstance(x,bool) else set()
    for p in (ROOT/'experiments').glob('*/plan.json'):assert not set(INSTANCES)&ints(read(p)),str(p)
    names=['formal_sampling_confirmation_v49.py','run_formal_sampling_confirmation_v49.py','analyze_formal_sampling_confirmation_v49.py','review_formal_sampling_confirmation_v49.py']
    (STAGE/'source').mkdir(parents=True)
    for n in names:(STAGE/'source'/n).write_bytes((ROOT/n).read_bytes())
    refs={str(prior.STAGE/'completion_review.json'):sha(prior.STAGE/'completion_review.json'),str(ROOT/'run_formal_marginal_v48.py'):sha(ROOT/'run_formal_marginal_v48.py'),str(PAPER):sha(PAPER)}
    models={};base=ROOT/'experiments/eatp_full_matched_20261112/training'
    for method in ['main','Lei']:
        for seed in SEEDS:
            path=base/method/'pickup_prefix'/f'seed_{seed}'/'checkpoints/ep_2000';assert path.is_dir()
            regression=prior.OLD/'diagnosis'/method/'pickup_prefix'/f'seed_{seed}'/'mask_7_case_2.json';assert regression.exists()
            refs[str(regression)]=sha(regression)
            for p in path.iterdir():
                if p.is_file():refs[str(p)]=sha(p)
            models[f'{method}/{seed}']=dict(path=str(path),regression=str(regression))
    plan=dict(client_date='2026-11-22',protocol=PROTOCOL,seeds=list(SEEDS),instances=list(INSTANCES),cases=CASES,
        arms=list(ARMS),streams=[1,2,3],models=models,source_inputs=refs,source_sha256={n:sha(ROOT/n) for n in names},
        new_instance_schedules=594,regression_schedules=6,physical_schedules=600,new_training_episodes=0,optimizer_steps=0,max_workers=2,formal_models_replaced=False)
    atomic(STAGE/'plan.json',plan);atomic(STAGE/'plan_lock.json',dict(sha256=sha(STAGE/'plan.json')))
    (STAGE/'research').mkdir()
    for n,t in {'protocol.md':PROTOCOL,'findings.md':'Pending independent fresh-world sampling confirmation.\n',
        'research-log.md':'Locked all600 schedules,three new worlds,three streams and zero/uniform/Lei controls before results.\n',
        'research-state.yaml':'phase: preregistered\nnew_training_episodes: 0\n'}.items():(STAGE/'research'/n).write_text(t,encoding='utf8')
    (ROOT.parent/'output/正式机器采样独立确认方案-v49-2026-11-22.md').write_text(PROTOCOL,encoding='utf8')
    subprocess.run(['git','init','--quiet',str(STAGE)],check=True)
    subprocess.run(['git','-C',str(STAGE),'config','core.autocrlf','false'],check=True)
    subprocess.run(['git','-C',str(STAGE),'add','plan.json','plan_lock.json','source','research'],check=True)
    subprocess.run(['git','-C',str(STAGE),'commit','--quiet','-m','research(protocol): fresh-world Gaussian routing confirmation and controls'],check=True)
    print('registered',sha(STAGE/'plan.json'),flush=True)


def verify():
    p=read(STAGE/'plan.json');assert sha(STAGE/'plan.json')==read(STAGE/'plan_lock.json')['sha256']
    for n,d in p['source_sha256'].items():assert sha(ROOT/n)==sha(STAGE/'source'/n)==d,n
    for n,d in p['source_inputs'].items():assert sha(n)==d,n
    return p


def pool(jobs,phase):
    pending=list(jobs);active=[];logs=STAGE/'logs';logs.mkdir(exist_ok=True)
    try:
        while pending or active:
            while pending and len(active)<2:
                args,key,receipt=pending.pop(0)
                if receipt.exists():continue
                out=(logs/(key+'.out')).open('a',encoding='utf8');err=(logs/(key+'.err')).open('a',encoding='utf8')
                p=subprocess.Popen([sys.executable,'-X','utf8','run_formal_sampling_confirmation_v49.py',*args],cwd=ROOT,stdout=out,stderr=err)
                active.append((key,receipt,p,out,err))
            for row in list(active):
                key,receipt,p,out,err=row
                if p.poll() is not None:
                    active.remove(row);out.close();err.close()
                    assert p.returncode==0,(key,p.returncode)
                    assert receipt.exists(),str(receipt)
            atomic(STAGE/'queue.json',dict(status='running',phase=phase,remaining=len(pending),active=[dict(job=k,pid=p.pid) for k,_,p,_,_ in active]))
            if pending or active:time.sleep(3)
    except Exception:
        for _,_,p,_,_ in active:
            if p.poll() is None:p.terminate()
        for _,_,p,o,e in active:p.wait();o.close();e.close()
        raise


def run():
    verify();subprocess.run([sys.executable,'-X','utf8','run_formal_sampling_confirmation_v49.py','check'],cwd=ROOT,check=True)
    regs=[(['regress','--method',m,'--arm','mean' if m=='main' else 'native','--seed',str(s)],f'regress_{m}_{s}',dest(m,'mean' if m=='main' else 'native',s)/'regression.json') for m in ['main','Lei'] for s in SEEDS]
    pool(regs,'native_main_and_Lei_regression')
    atomic(STAGE/'regression_gate.json',dict(status='passed',schedules=6))
    jobs=[(['evaluate','--method','main','--arm',a,'--seed',str(s)],f'main_{a}_{s}',dest('main',a,s)/'complete.json') for s in SEEDS for a in ARMS]
    jobs += [(['evaluate','--method','Lei','--arm','native','--seed',str(s)],f'Lei_{s}',dest('Lei','native',s)/'complete.json') for s in SEEDS]
    pool(jobs,'locked_new_world_confirmation')
    subprocess.run([sys.executable,'-X','utf8','analyze_formal_sampling_confirmation_v49.py'],cwd=ROOT,check=True)
    subprocess.run([sys.executable,'-X','utf8','review_formal_sampling_confirmation_v49.py'],cwd=ROOT,check=True)
    verify();assert read(STAGE/'completion_review.json')['status']=='verified_complete'


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['register','verify','run']);a=p.parse_args();globals()[a.command]()
