"""Bounded on-policy 2x2 denominator/clipping experiment and formal MS probe."""
from pathlib import Path
import argparse
import json
import subprocess
import sys
import time

import mechanism_audit_v46 as prior

ROOT=prior.ROOT
STAGE=ROOT/'experiments/denominator_clipping_factorial_20261121'
read,sha,atomic=prior.read,prior.sha,prior.atomic
SEEDS=(410,411,412)
ARMS=('hard_shared','hard_block','floor_shared','floor_block')
EPISODES=20
CASES=[dict(jnew=j,Ag=a) for j in (100,150,200) for a in (.025,.05)]
TRAIN_INSTANCES=tuple(range(148001,148021))
TEST_INSTANCES=(148101,148102)
FORMAL_INSTANCES=(149101,149102)
REPORT=ROOT.parent/'output/归一化分母与裁剪因果对照-v47-2026-11-21.md'


def folder(arm,seed):return STAGE/'training'/arm/f'seed_{seed}'


PROTOCOL='''# 归一化分母与裁剪的隔离因果对照 v47

从v46的机制证据推进到新增排程。候选版仅比较两个因素：机器PDR加权和的分母使用原硬Min-Max，或max(range+1e-12,0.01)；机器actor使用原共享范数1裁剪，或rule.net与其余残差参数各范数1裁剪。四组hard_shared、hard_block、floor_shared、floor_block。只改变机器聚合的分母，不改候选属性的逐列归一化、其他角色、MS1、TS5、AS5、sigma1、gamma.99/lambda.95、PopArt、MUC6400/512/8或环境。v45预测器不接入。

三个来源410/411/412，各从v43历史post-MUC的相同actor/critic/Adam/PopArt/noise/RMS起点复制四份。原历史待更新缓存已由该MUC消费，四组均从空缓存开始。每份新增20回合，共240个新增训练episode。保留历史动量，学习率按来源原episode+新episode、2000回合horizon；周期noise沿原规则。所有角色正常学习，AGV残差沿既有baseline关闭。

训练世界148001–148020预先固定，每来源每回合的工况为(ep_index+seed%6)%6，四臂完全相同；此固定世界日程是明确的局部诊断协议，不冒称作者训练分布或此前ProblemCycle轨迹。策略随机数从共同实验seed开始并连续运行，训练采样概率须在每轮更新前按实际当前分母重放<=1e-4，禁止拿原硬归一化概率冒充floor行为概率。训练episode预算相同，轨迹长度和MUC更新次数可能不同，全部报告。

只保留并评价固定起点0和终点20，不选最佳模型或seed。四组全部训练完成并锁定checkpoint哈希后才打开两个新测试实例148101/148102，六种故障工况。固定权重、观测RMS及随机数，使用原确定性推理。相同初始模型且同分母的两个裁剪臂共享起点排程缓存；初始分母效应与20回合学习效果分开，不能把初始策略改变叫作学到了改进。预计216条唯一测试排程，288条逻辑结果。

先核验配对起点全部网络、Adam、PopArt、noise及RMS逐位相同。floor取下限0.01依据v46约0.008量级的诊断，固定不搜索；保持range<1e-6时原均匀退化分支。原硬分母分支直接调用原函数。采样、PPO更新和推理必须使用相同四臂定义。保存每回合可恢复状态，所有历史概率、有限性、物理完工、独立TTC与工作负载指纹都检查。

主要因果比较是20回合相对本臂起点的学习变化以及与hard_shared的配对差中之差；同时报告终点TTC、相对基线胜负、每来源/每工况/每实例、分母主效应、裁剪主效应和交互。不凭模型参数步长或score方差认定TTC改善。实用筛选标准预先锁定为：终点平均TTC比hard_shared至少下降3%，至少两个来源改善、最差来源退化不超过2%；若声称改善学习，还须差中之差总体为负且至少两个来源为负。全部阴性与初始效应保留；不因结果追加回合、调floor或换seed。小预算和3个已有来源不足以证明整篇论文复现成功。

正式Gaussian版另外冻结原v25 pickup_prefix seed90/91/92第2000回合模型，只将MS设为0.999/1/1.001，其他定义及PDR并列规则保持。新实例149101/149102、六工况，108次推理排程。MS=1端点单独核验，按机器决策结构报告首次/全部选择变化及TTC。此扰动不是作者版新参数，也不据成绩替换MS1。若1.001不能改善，则不能再把缺少SCTM纠偏当成已确定性能修复。

max2并行任务；全部输出隔离，旧模型/源文件/成绩不变。预检新增0额外episode：四组410首个episode属于20预算，其中可恢复状态与缓存概率检查通过后续跑。只有已授权的有限20回合诊断，不新增自动化或持续任务。
'''


def register():
    prior.verify();assert read(prior.STAGE/'independent_review.json')['status']=='verified_complete'
    assert not (STAGE/'plan.json').exists()
    wanted=set(TRAIN_INSTANCES+TEST_INSTANCES+FORMAL_INSTANCES)
    def ints(v):
        if isinstance(v,dict):return set().union(*(ints(x) for x in v.values())) if v else set()
        if isinstance(v,list):return set().union(*(ints(x) for x in v)) if v else set()
        return {v} if isinstance(v,int) and not isinstance(v,bool) else set()
    for p in (ROOT/'experiments').glob('*/plan.json'):assert not wanted&ints(read(p)),str(p)
    names=['factorial_mechanism_v47.py','run_factorial_mechanism_v47.py','analyze_factorial_mechanism_v47.py']
    (STAGE/'source').mkdir(parents=True)
    for n in names:(STAGE/'source'/n).write_bytes((ROOT/n).read_bytes())
    refs={str(prior.STAGE/'completion_review.json'):sha(prior.STAGE/'completion_review.json')}
    for seed in SEEDS:
        p=prior.old.OLD/'capture'/f'seed_{seed}'/'historical_post_MUC.pth';refs[str(p)]=sha(p)
    formal={}
    base=ROOT/'experiments/eatp_full_matched_20261112/training/main/pickup_prefix'
    for seed in [90,91,92]:
        path=base/f'seed_{seed}'/'checkpoints/ep_2000'
        assert path.is_dir(),path
        formal[str(seed)]=str(path)
        for f in path.iterdir():
            if f.is_file():refs[str(f)]=sha(f)
    p=dict(client_date='2026-11-21',protocol=PROTOCOL,arms=list(ARMS),sources=list(SEEDS),
        episodes_per_model=20,total_new_training_episodes=240,cases=CASES,
        train_instances=list(TRAIN_INSTANCES),test_instances=list(TEST_INSTANCES),formal_instances=list(FORMAL_INSTANCES),
        formal_models=formal,source_inputs=refs,source_sha256={n:sha(ROOT/n) for n in names},
        additional_preflight_episodes=0,formal_models_replaced=False,max_workers=2)
    atomic(STAGE/'plan.json',p);atomic(STAGE/'plan_lock.json',dict(sha256=sha(STAGE/'plan.json')))
    research=STAGE/'research';research.mkdir()
    for name,text in {'protocol.md':PROTOCOL,'research-log.md':'# Log\n\nLocked full2x2 new on-policy trajectories and separate original Gaussian MS boundary probe.\n',
        'findings.md':'# Findings\n\nPending actual scheduling and learning effects; v46 local statistics are not TTC results.\n',
        'research-state.yaml':'phase: preregistered\nformal_models_replaced: false\n'}.items():(research/name).write_text(text,encoding='utf8')
    (ROOT.parent/'output/归一化分母与裁剪因果对照方案-v47-2026-11-21.md').write_text(PROTOCOL,encoding='utf8')
    subprocess.run(['git','init','--quiet',str(STAGE)],check=True)
    subprocess.run(['git','-C',str(STAGE),'add','plan.json','plan_lock.json','source','research'],check=True)
    subprocess.run(['git','-C',str(STAGE),'commit','--quiet','-m','research(protocol): on-policy denominator clipping factorial and formal MS boundary'],check=True)
    print('registered',sha(STAGE/'plan.json'),flush=True)


def verify():
    p=read(STAGE/'plan.json');assert sha(STAGE/'plan.json')==read(STAGE/'plan_lock.json')['sha256']
    for n,d in p['source_sha256'].items():assert sha(ROOT/n)==sha(STAGE/'source'/n)==d,n
    for n,d in p['source_inputs'].items():assert sha(n)==d,n
    return p


def pool(jobs,phase):
    active=[];pending=list(jobs);logs=STAGE/'logs';logs.mkdir(exist_ok=True)
    try:
        while pending or active:
            while pending and len(active)<2:
                args,key,receipt=pending.pop(0)
                if receipt.exists():continue
                out=(logs/(key+'.out')).open('a',encoding='utf8');err=(logs/(key+'.err')).open('a',encoding='utf8')
                process=subprocess.Popen([sys.executable,'-X','utf8','run_factorial_mechanism_v47.py',*args],cwd=ROOT,stdout=out,stderr=err)
                active.append((key,receipt,process,out,err))
            for entry in list(active):
                key,receipt,process,out,err=entry
                if process.poll() is not None:
                    out.close();err.close();active.remove(entry)
                    assert process.returncode==0,(key,process.returncode)
                    assert receipt.exists(),str(receipt)
            atomic(STAGE/'queue.json',dict(status='running',phase=phase,remaining=len(pending),active=[dict(job=k,pid=pr.pid) for k,_,pr,_,_ in active]))
            if pending or active:time.sleep(3)
    except Exception:
        for _,_,pr,_,_ in active:
            if pr.poll() is None:pr.terminate()
        for _,_,pr,out,err in active:pr.wait();out.close();err.close()
        raise


def run():
    verify()
    preflight=[(['train','--arm',a,'--seed','410','--stop-after','1'],f'preflight_{a}_410',folder(a,410)/'preflight.json') for a in ARMS]
    pool(preflight,'first_episode_probability_and_resume_checks')
    signatures=[read(folder(a,410)/'protocol.json')['initial_signature'] for a in ARMS]
    assert all(x==signatures[0] for x in signatures)
    atomic(STAGE/'preflight_gate.json',dict(status='passed',same_initial_numeric_state=True,four_arms_first_episode_included_in20=True,extra_episodes=0))
    training=[(['train','--arm',a,'--seed',str(s)],f'train_{a}_{s}',folder(a,s)/'complete.json') for s in SEEDS for a in ARMS]
    pool(training,'on_policy_factorial_training')
    # Initial signatures are compared before any held-out evaluation is opened.
    locks={}
    for s in SEEDS:
        initial=[read(folder(a,s)/'protocol.json')['initial_signature'] for a in ARMS]
        assert all(v==initial[0] for v in initial)
        for a in ARMS:
            for ep in [0,20]:
                path=folder(a,s)/f'model_{ep}.pth';locks[f'{a}/{s}/{ep}']=dict(path=str(path),sha256=sha(path))
    if not (STAGE/'evaluation_lock.json').exists():atomic(STAGE/'evaluation_lock.json',dict(models=locks,locked_before_test=True))
    else:assert read(STAGE/'evaluation_lock.json')['models']==locks
    for group in [('hard_shared','floor_shared'),('hard_block','floor_block')]:
        evaluation=[(['evaluate','--arm',a,'--seed',str(s)],f'test_{a}_{s}',folder(a,s)/'evaluation.json') for s in SEEDS for a in group]
        pool(evaluation,'locked_factorial_evaluation')
    formal=[(['formal','--seed',str(s)],f'formal_{s}',STAGE/'formal'/f'seed_{s}.json') for s in [90,91,92]]
    pool(formal,'formal_Gaussian_MS_boundary')
    subprocess.run([sys.executable,'-X','utf8','analyze_factorial_mechanism_v47.py'],cwd=ROOT,check=True)
    verify();atomic(STAGE/'queue.json',dict(status='complete',phase='verified_complete',report=str(REPORT)))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['register','run','verify']);args=parser.parse_args()
    globals()[args.command]()
