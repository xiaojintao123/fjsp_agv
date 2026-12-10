"""Frozen-policy, grouped offline validation of an observable machine baseline."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
STAGE = ROOT / 'experiments/learned_conditional_baseline_20261121'
OLD = ROOT / 'experiments/machine_stage_credit_20261120'
V44 = ROOT / 'experiments/conditional_value_precision_20261120'
SEEDS = (410, 411, 412)
SPLITS = dict(train=(145001, 145002, 145003), validation=(145101,),
              test=(145201, 145202, 145203, 145204))
CASES = [dict(jnew=j, Ag=a) for j in (100, 150, 200) for a in (.025, .05)]
REPORT = ROOT.parent / 'output/可观测条件基线离线泛化-v45-2026-11-21.md'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.next')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    os.replace(temp, path)


def job_key(seed, case_index, instance):
    return f's{seed}_c{case_index}_i{instance}'


def jobs():
    return [dict(seed=s, case_index=ci, case=case, instance=i, split=split,
                 key=job_key(s, ci, i))
            for split, instances in SPLITS.items() for s in SEEDS
            for ci, case in enumerate(CASES) for i in instances]


PROTOCOL = '''# 可观测条件价值基线的离线泛化验证 v45

问题是普通条件均值基线能否从机器选择之前的信息学出来，并在未见过的完整实例与训练seed上降低score梯度估计方差。v44的18个根状态及其仿真oracle标签不进入拟合、验证或本轮测试。

冻结v43三个baseline来源策略410/411/412的pre-MUC actor、critic、PopArt、critic噪声与优化器。它们是AGV残差关闭、机器残差保留的改进候选，不能代表作者原版或2000回合正式复现版。每个来源、六种故障工况、八个新实例，共144个完整随机策略episode。每个episode恢复源RMS，随后沿既有训练流程更新观测RMS；网络不更新。一个额外裸运行用于验证特征观察器不改变首条轨迹。

数据划分在任何新回报产生前锁定。train实例145001-145003，validation实例145101，test实例145201-145204。三折leave-one-training-seed-out：拟合和选模只使用另外两个来源seed，最终测试只用留出来源及test实例。另两来源的test轨迹是后续可审计的次级数据，不进入该折选模。测试分为145201/145202和145203/145204两个固定块，不能按结果改块。

每个完整episode独立均匀抽取256个至少有两台可选机器的活动状态；私有采样RNG不参与仿真。不足256时全部保留并等episode加权。每episode再从这批状态独立抽32个score探针。相邻transition绝不随机分到训练和测试。实例和训练seed标识仅用于分组，不能作为输入。

输入白名单：当前缓存的20维机器观测、27维critic可观测状态，四列机器候选特征在可用集合与原归一化集合上的min/max/mean/std，可用/归一化候选数、当时完整机器策略的熵与概率分布统计、机器critic当前raw value。全部在当前机器采样之前计算，候选池汇总对排列不变。禁止所选机器、当前或未来AGV选择、未来故障日历、环境随机状态、最终TTC、未来奖励、oracle最优动作、实例seed、训练seed与episode标识进入输入。

标签是原gamma=.99/lambda=.95的完整episode机器raw GAE；未来结果只用于监督标签。以另一个独立反向递推核验。学习d(x)=E[raw GAE|pre-machine context]。使用v44锁定的每来源原PopArt/活动优势坐标：z=(A_raw-center)/scale，预测c=(d-center)/scale；actor端的候选优势为z-stop_gradient(c)=(A_raw-d)/scale。输出对同一状态所有当前机器相同。拟合归一化只来自训练分组，不读取验证或测试统计。

模型仅比较ridge(lambda=1/100)和64-32-ReLU MLP，MLP Adam lr=.001、weight_decay=.001、batch1024、40epoch、每5epoch验证。固定初始化450000+留出seed。依据完整validation episodes的等episode均方误差选一个预测器，平分时优先ridge。原actor/critic完全不参与辅助模型拟合。常数对照为训练标签均值；native对照是不加新基线。

冻结每折模型和预处理hash后才评价该折test。主要指标为完整机器actor的score乘优势的经验trace方差，按来源分别计算后求和并报告macro比值；同时报告每来源、每工况、两个固定测试块、梯度二阶矩、MSE相对native及常数对照。测试probe全部保留。按完整实例簇作2000次bootstrap仅作描述，四个实例簇与三个已知策略均有限，不作总体覆盖保证。

训练准入门槛预先锁定：总体方差比及三个seed比值的macro均值都<=0.8；两个固定测试块总体方差比均<=0.8；至少两个来源方差比<=0.8，最差来源<=1.05；测试等episode MSE总体相对native<=0.9、相对训练常数<=0.95，且每来源相对native<=1.05。所有正确性、缓存时点、动作无关、坐标转换、源模型未改、分组无泄漏检查通过。全部条件通过才单独锁定等预算单因素配对短训；失败时停止本候选训练准入，保留所有阴性结果，不调门槛、换seed或增加模型搜索。

本轮调度轨迹仅用于离线监督和诊断，没有RL优化器更新；辅助拟合的优化器步数单独报告。方差下降不等于PPO裁剪/熵/Adam更新改善，也不等于TTC下降；没有新的Lei排名或正式模型替换。理论动机为Greensmith等JMLR2004的动作无关control-variate及GAE原论文，实验定义由本协议给定。
'''


def register():
    assert not (STAGE / 'plan.json').exists()
    assert read(V44 / 'training_change_decision.json')['status'] == 'offline_learnability_validation_selected'
    wanted = set(i for v in SPLITS.values() for i in v)
    # Check explicit previously reserved instance namespaces before assigning new ones.
    def integers(v):
        if isinstance(v, dict):
            return set().union(*(integers(x) for x in v.values())) if v else set()
        if isinstance(v, list):
            return set().union(*(integers(x) for x in v)) if v else set()
        return {v} if isinstance(v, int) and not isinstance(v, bool) else set()
    for path in (ROOT / 'experiments').glob('*/plan.json'):
        assert not wanted.intersection(integers(read(path))), str(path)
    refs = {}
    for s in SEEDS:
        for p in [OLD / 'capture' / f'seed_{s}' / 'frozen_policy.pth',
                  V44 / 'descriptors' / f'seed_{s}_state_0' / 'descriptor.json']:
            refs[str(p)] = sha(p)
    refs[str(V44 / 'training_change_decision.json')] = sha(V44 / 'training_change_decision.json')
    names = ['conditional_baseline_v45.py', 'collect_conditional_baseline_v45.py', 'fit_conditional_baseline_v45.py']
    helpers = ['joint_machine_policy_v41.py', 'candidate_policy_v32.py', 'train_candidate_v32.py',
               'train_mappo.py', 'agent/state_action.py']
    source = STAGE / 'source'; source.mkdir(parents=True)
    for n in names:
        (source / n).write_bytes((ROOT / n).read_bytes())
    p = dict(client_date='2026-11-21', purpose='observable-only conditional baseline offline learnability and heldout score variance',
             sources=list(SEEDS), splits={k:list(v) for k,v in SPLITS.items()}, cases=CASES, jobs=jobs(),
             full_offline_episodes=144, additional_bare_control_episodes=1, rows_per_episode=256, score_probes_per_episode=32,
             max_workers=2, protocol=PROTOCOL, source_inputs=refs, source_sha256={n:sha(ROOT/n) for n in names},
             helper_sha256={n:sha(ROOT/n) for n in helpers}, formal_models_replaced=False,
             new_RL_training_episodes=0, RL_optimizer_steps=0, short_training_started=False)
    atomic(STAGE/'plan.json', p)
    atomic(STAGE/'plan_lock.json', dict(sha256=sha(STAGE/'plan.json')))
    research = STAGE/'research'; research.mkdir()
    (research/'protocol.md').write_text(PROTOCOL, encoding='utf8')
    (research/'research-state.yaml').write_text('phase: preregistered\nshort_training_started: false\n', encoding='utf8')
    (research/'research-log.md').write_text('# Log\n\nProtocol locked before new episode labels or predictor fitting.\n', encoding='utf8')
    (research/'findings.md').write_text('# Findings\n\nv44 oracle headroom is not learned generalization. Pending grouped heldout evaluation.\n', encoding='utf8')
    literature=research/'literature'; literature.mkdir()
    (literature/'baseline-and-GAE.md').write_text('Greensmith, Bartlett, Baxter. JMLR 2004. https://www.jmlr.org/papers/v5/greensmith04a.html\nSchulman et al. Generalized Advantage Estimation. https://arxiv.org/abs/1506.02438\nAction-independent detached offsets are control variates of the on-policy score term. GAE labels retain original gamma/lambda; this experiment does not establish PPO or TTC benefits.\n', encoding='utf8')
    (ROOT.parent/'output/可观测条件基线离线泛化方案-v45-2026-11-21.md').write_text(PROTOCOL, encoding='utf8')
    subprocess.run(['git','init','--quiet',str(STAGE)], check=True)
    subprocess.run(['git','-C',str(STAGE),'add','plan.json','plan_lock.json','source','research'], check=True)
    subprocess.run(['git','-C',str(STAGE),'commit','--quiet','-m','research(protocol): grouped observable conditional baseline validation'], check=True)
    print('registered',sha(STAGE/'plan.json'),flush=True)


def verify():
    p=read(STAGE/'plan.json')
    assert sha(STAGE/'plan.json')==read(STAGE/'plan_lock.json')['sha256']
    amendments=read(STAGE/'technical_amendments.json') if (STAGE/'technical_amendments.json').exists() else {}
    effective=amendments.get('effective_sources',{})
    for name,digest in p['source_sha256'].items():
        assert sha(STAGE/'source'/name)==digest,name
        if name in effective:
            replacement=effective[name]
            assert sha(ROOT/name)==sha(STAGE/replacement['path'])==replacement['sha256'],name
        else:
            assert sha(ROOT/name)==digest,name
    for name,digest in p['helper_sha256'].items():
        assert sha(ROOT/name)==digest,name
    for path,digest in p['source_inputs'].items():
        assert sha(path)==digest,path
    return p


def run():
    p=verify(); logs=STAGE/'logs'; logs.mkdir(exist_ok=True)
    active=[]; pending=list(SEEDS)
    try:
        while pending or active:
            while pending and len(active)<2:
                seed=pending.pop(0)
                if (STAGE/'data'/f'seed_{seed}'/'complete.json').exists(): continue
                out=(logs/f'seed_{seed}.out').open('a',encoding='utf8')
                err=(logs/f'seed_{seed}.err').open('a',encoding='utf8')
                proc=subprocess.Popen([sys.executable,'-X','utf8','collect_conditional_baseline_v45.py','--seed',str(seed)],cwd=ROOT,stdout=out,stderr=err)
                active.append((seed,proc,out,err))
            for item in list(active):
                s,proc,out,err=item
                if proc.poll() is not None:
                    out.close();err.close();active.remove(item)
                    assert proc.returncode==0,(s,proc.returncode)
                    assert read(STAGE/'data'/f'seed_{s}'/'complete.json')['status']=='complete'
            n=len(list((STAGE/'data').glob('seed_*/*.npz'))) if (STAGE/'data').exists() else 0
            atomic(STAGE/'queue.json',dict(status='running',phase='offline_trajectory_collection',completed=n,total=144,active=[dict(seed=s,pid=pr.pid) for s,pr,_,_ in active]))
            if pending or active: time.sleep(3)
        subprocess.run([sys.executable,'-X','utf8','fit_conditional_baseline_v45.py'],cwd=ROOT,check=True)
        verify()
        atomic(STAGE/'queue.json',dict(status='complete',phase='offline_validation_complete',completed=144,total=144,report=str(REPORT)))
    except Exception as e:
        for _,pr,_,_ in active:
            if pr.poll() is None: pr.terminate()
        for _,pr,out,err in active: pr.wait();out.close();err.close()
        atomic(STAGE/'queue.json',dict(status='failed',error=repr(e)))
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['register','run','verify'])
    args=parser.parse_args();globals()[args.command]()
