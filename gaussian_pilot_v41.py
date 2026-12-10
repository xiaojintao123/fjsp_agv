"""Contracts and finite controller for the preregistered six-model pilot."""
import argparse
import json
import math
import os
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

import machine_ppo_audit_v40 as previous

ROOT=previous.ROOT
STAGE=ROOT/'experiments/gaussian_machine_pilot_20261120'
read,sha,atomic=previous.read,previous.sha,previous.atomic
ARMS=('baseline','gaussian_joint')
SEEDS=(410,411,412)
VALIDATION=(141001,141002)
TEST=(142001,142002,142003,142004,142005)


def folder(arm,seed):return STAGE/'training'/arm/f'seed_{seed}'


def refs(records):
    eligible=[r for r in records if r['episode'] in (200,300)]
    return dict(selected=min(eligible,key=lambda r:(r['mean_ttc'],r['episode'])) if eligible else None,
        final=next((r for r in records if r['episode']==300),None))


def reserve():
    wanted=set(SEEDS+VALIDATION+TEST);hits=[]
    def walk(value,path=()):
        if isinstance(value,dict):
            for key,item in value.items():walk(item,path+(key,))
        elif isinstance(value,list):
            for item in value:walk(item,path)
        elif isinstance(value,int) and not isinstance(value,bool) and value in wanted:
            if any('seed' in str(k).lower() or 'instance' in str(k).lower() for k in path):hits.append((value,'/'.join(path)))
    for path in (ROOT/'experiments').glob('*/plan.json'):
        if path.parent==STAGE:continue
        walk(read(path))
    assert not hits,hits


def register():
    previous.verify();assert read(previous.STAGE/'completion_review.json')['status']=='verified_complete'
    assert not (STAGE/'plan.json').exists();reserve()
    import joint_machine_policy_v41 as policy
    policy.setup('gaussian_joint',89410)
    names=['gaussian_pilot_v41.py','joint_machine_policy_v41.py','train_gaussian_pilot_v41.py','check_gaussian_pilot_v41.py','live_gaussian_pilot_v41.py']
    (STAGE/'source').mkdir(parents=True)
    for name in names:(STAGE/'source'/name).write_bytes((ROOT/name).read_bytes())
    generated=STAGE/'source/joint_update_generated.py';generated.write_text(policy.GENERATED_UPDATE,encoding='utf8',newline='\n')
    p=dict(client_date='2026-11-20',purpose='bounded equal-budget test of Gaussian machine rule weights with retained attention residual',
        algorithm_status='explicit improved candidate, not exact author implementation',arms=list(ARMS),training_seeds=list(SEEDS),
        initialization='fresh network initialization for each seed; both arms exactly identical actor/critic parameters, optimizer settings, initial RMS and RNG per seed',
        episodes_per_model=300,models=6,total_training_episodes=1800,additional_physical_preflight_episodes=0,
        preflight='synthetic probability/gradient/update invariants before physical training; first8 episodes of each seed410 arm are part of300; checkpoint roundtrip at4 and live on-policy logp checks; require scheduled MUC updates before remaining formal queue',
        policy_baseline='attention categorical choice from deterministic mean machine rule weights',
        policy_candidate='nonforced machine: w~Normal(mu(s),I3), m~Categorical(mixed hardMinMax PDR(w)+residual(query(s))); joint PPO logp=logNormal(w)+logCategorical(m|w,s); cached w detached in conditional term',
        forced='when <=1 feasible machine, no latent weight sampling or Gaussian logp term; conditional probability is delta; inactive machine rows have zero policy mask',
        entropy='same coefficient; conditional categorical entropy evaluated at cached weights; omit constant fixed-sigma Gaussian entropy; this is the declared local regularizer, not a claim of exact marginal joint-entropy gradient',
        inference='deterministic Gaussian mean weights and categorical argmax; no extra inference random sampling',
        common='task attention; AGV residual OFF and native PDR learning on both arms; machine residual ON and trainable; public states/reward, TS5/MS1/AS5, sigma1, gamma.99/lambda.95, native PopArt/MUC6400/minibatch512/8epochs/gradient norm1 unchanged',
        source_scope='same source-defined pickup_prefix EATP semantics and original environment; formal paper replica and local Lei remain unchanged',
        factor_limit='candidate changes the machine sampling distribution and rule learning estimator together; if useful, a later experiment must separate these contributions',
        cases=[dict(jnew=j,Ag=a) for j in (100,150,200) for a in (.025,.05)],
        validation_every=100,validation_seeds=list(VALIDATION),
        selection='each model: minimum six-case/two-instance mean TTC among episodes200 and300, earlier wins exact tie; retain100 validation and full per-episode curve; always report final300',
        test_seeds=list(TEST),test_opening='all6 models completed300 and selected/final checkpoint manifests locked before any test; both arms/allseeds/sixcases/five shared new instances; reuse same checkpoint result if selected==final',
        primary_metric='ratio of pooled mean TTC candidate/baseline minus1, all3 training seeds and all6cases; also report each seed/case, paired win rate and reward',
        gate=dict(min_mean_TTC_reduction_pct=3.,min_improving_training_seeds=2,max_seed_regression_pct=2.,apply_to_both_selected_and_final=True),
        budget_stop='never add episodes or replace seeds based on outcomes; retain all failures; no automatic2000-episode training or Lei comparison',
        source_sha256={n:sha(ROOT/n) for n in names},generated_update_sha256=sha(generated),
        v40_plan_sha256=sha(previous.STAGE/'plan.json'),v40_review_sha256=sha(previous.STAGE/'completion_review.json'))
    atomic(STAGE/'plan.json',p);atomic(STAGE/'plan_lock.json',dict(sha256=sha(STAGE/'plan.json')))
    research=STAGE/'research';research.mkdir()
    text='''# v41 Gaussian机器规则联合策略配对短训\n\n固定两组：baseline为此前验证较稳的注意力候选（AGV残差关闭，机器残差保留），gaussian_joint仅改变机器策略。三个新初始化seed410/411/412，每臂每seed300回合，共6模型1800回合。所有同seed初始actor/critic/优化器设置/RMS/RNG相同。\n\n机器有至少两个可选候选时，先采样三维规则权重w~N(mu,I)，再按硬MinMax规则先验+保留的注意力残差形成带5%均匀混合的分类策略。PPO使用logN(w;mu,I)+logCat(m|w,s)，条件项使用缓存w并detach；query/residual重算。单可行机器不采样无效latent、不加入Gaussian logp；inactive机器policy_mask=0。推理用mu和argmax。熵正则沿用相同系数和条件分类熵，省略固定Gaussian熵常数，不宣称这是完整边缘联合熵的精确梯度。\n\n这同时改变机器采样与学习通道，是一个算法候选的整体比较，不把收益全部归因于梯度。本轮不改task、AGV共同基线、公开状态/奖励/TS5-MS1-AS5/sigma1、GAE-PopArt、MUC6400、batch512、8epochs、LR2000调度和梯度裁剪。保留正式论文复现模型和Lei。\n\n先执行合成分布/梯度/原始更新保真检查。真实工程预检复用seed410两臂各前8回合，全部计入300；第4回合做完整checkpoint roundtrip，每次真实MUC前重算缓存logp。两臂通过实际更新与恢复检查后继续完整队列。无额外环境预检回合，不因结果补seed。失败版本/模型/原始结果全部保留。\n\n每100回合在六故障工况×141001/141002验证。预先只允许200与300按均值TTC选模，完全相等取早者，保留100与完整300条训练曲线，并单独报告第300回合。全部6模型完成并锁定检查点后，才打开142001..142005五新实例，覆盖六工况；selected==final复用同一结果。按每seed、每工况、配对胜率、奖励及总体TTC报告。\n\nselected与final都须平均TTC改善至少3%、至少2/3新训练seed改善、最差seed退化不超过2%，才具备后续完整训练依据。达不到即停止此候选；通过也不自动增加2000回合或削弱Lei。有限控制器按首对预检、三对训练、测试锁、评测、汇总运行并可恢复，网页只读查看。\n'''
    (research/'protocol.md').write_text(text,encoding='utf8')
    (research/'research-state.yaml').write_text('phase: preregistered\ntraining_budget: 1800\n',encoding='utf8')
    (research/'research-log.md').write_text('# Log\n\nLocked complete six-model budget, policy density, entropy definition, all seeds, selection/test gates before pilot outcomes.\n',encoding='utf8')
    (research/'findings.md').write_text('# Findings\n\nPending paired pilot. v40 identified low-cardinality rule learning coverage; no TTC improvement is assumed.\n',encoding='utf8')
    literature=research/'literature';literature.mkdir()
    (literature/'gradient-estimation.md').write_text('''# Theory used for the candidate\n\nSchulman et al., Gradient Estimation Using Stochastic Computation Graphs, arXiv:1506.05254. https://arxiv.org/abs/1506.05254\nScore-function gradients allow stochastic latent weights to receive credit without differentiating a downstream hard decoder. This motivates the augmented machine action(w,m), not a guarantee of scheduling improvement.\n\nSchulman et al., Proximal Policy Optimization Algorithms, arXiv:1707.06347. https://arxiv.org/abs/1707.06347\nThe PPO ratio must use the same joint density at collection and update; changing only decoder noise would be inconsistent.\n''',encoding='utf8')
    subprocess.run(['git','init','--quiet',str(STAGE)],check=True)
    subprocess.run(['git','-C',str(STAGE),'add','plan.json','plan_lock.json','source','research'],check=True)
    subprocess.run(['git','-C',str(STAGE),'commit','--quiet','-m','research(protocol): paired Gaussian-machine joint-policy pilot'],check=True)
    print('registered',sha(STAGE/'plan.json'),flush=True)


def verify():
    previous.verify();p=read(STAGE/'plan.json')
    assert sha(STAGE/'plan.json')==read(STAGE/'plan_lock.json')['sha256']
    assert sha(previous.STAGE/'plan.json')==p['v40_plan_sha256'] and sha(previous.STAGE/'completion_review.json')==p['v40_review_sha256']
    for name,digest in p['source_sha256'].items():assert sha(ROOT/name)==sha(STAGE/'source'/name)==digest,name
    assert sha(STAGE/'source/joint_update_generated.py')==p['generated_update_sha256']
    return p


def test_lock():
    p=verify();models={}
    for seed in SEEDS:
        signatures=[]
        for arm in ARMS:
            dest=folder(arm,seed);status=read(dest/'progress.json');assert status['status']=='complete' and status['episode']==300
            protocol=read(dest/'protocol.json');signatures.append(protocol['initial_signatures'])
            selection=read(dest/'selection.json')['refs'];assert selection['selected'] and selection['final']
            for label,ref in selection.items():
                path=dest/ref['path'];assert sha(path/'checkpoint_manifest.json')==ref['manifest_sha256']
                for name,digest in read(path/'checkpoint_manifest.json')['files'].items():assert sha(path/name)==digest
                models[f'{arm}/{seed}/{label}']=dict(checkpoint=str(path),ref=ref)
        assert signatures[0]==signatures[1],('paired initial network mismatch',seed)
    value=dict(status='locked',models=models,plan_sha256=sha(STAGE/'plan.json'),locked_before_test_outcomes=True)
    path=STAGE/'test_lock.json'
    if path.exists():assert read(path)==value
    else:atomic(path,value)


def summarize():
    p=verify();lock=read(STAGE/'test_lock.json');assert lock['locked_before_test_outcomes']
    comparison={};fingerprints={};files={};allpairs={}
    for label in ('selected','final'):
        pairs=[]
        for seed in SEEDS:
            data={arm:read(folder(arm,seed)/f'test_{label}.json') for arm in ARMS}
            for arm,r in data.items():
                assert r['status']=='complete' and len(r['rows'])==30
                for row in r['rows']:
                    key=(row['case_index'],row['seed']);fingerprints.setdefault(key,set()).add(row['workload_fingerprint'])
                path=folder(arm,seed)/f'test_{label}.json';files[path.relative_to(STAGE).as_posix()]=sha(path)
            for b,a in zip(data['baseline']['rows'],data['gaussian_joint']['rows']):
                assert (b['case_index'],b['seed'],b['workload_fingerprint'])==(a['case_index'],a['seed'],a['workload_fingerprint'])
                pairs.append(dict(training_seed=seed,case_index=b['case_index'],instance=b['seed'],baseline_TTC=b['ttc'],candidate_TTC=a['ttc'],reward_delta=a['reward']-b['reward'],TTC_delta=a['ttc']-b['ttc']))
        def group(rows):
            baseline=st.mean(r['baseline_TTC'] for r in rows);candidate=st.mean(r['candidate_TTC'] for r in rows)
            return dict(pairs=len(rows),baseline_mean_TTC=baseline,candidate_mean_TTC=candidate,
                TTC_change_pct=100*(candidate/baseline-1),wins=sum(r['TTC_delta']<-1e-7 for r in rows),losses=sum(r['TTC_delta']>1e-7 for r in rows),mean_reward_delta=st.mean(r['reward_delta'] for r in rows))
        result=dict(all=group(pairs),by_seed={str(s):group([r for r in pairs if r['training_seed']==s]) for s in SEEDS},by_case={str(i):group([r for r in pairs if r['case_index']==i]) for i in range(6)})
        changes=[r['TTC_change_pct'] for r in result['by_seed'].values()]
        result['gate']=dict(mean_improvement=result['all']['TTC_change_pct']<=-3.,two_seeds=sum(x<0 for x in changes)>=2,worst_seed=max(changes)<=2.)
        result['gate_passed']=all(result['gate'].values());comparison[label]=result;allpairs[label]=pairs
    assert all(len(x)==1 for x in fingerprints.values())
    records=[json.loads(line) for seed in SEEDS for arm in ARMS for line in (folder(arm,seed)/'history.jsonl').read_text(encoding='utf8').splitlines() if line]
    assert len(records)==1800
    value=dict(status='complete',training_episodes=1800,models=6,seeds=list(SEEDS),comparison=comparison,pairs=allpairs,
        complete_workload_fingerprint_match=True,full_training_eligible=all(r['gate_passed'] for r in comparison.values()),formal_models_replaced=False,automatic_extra_training=False)
    atomic(STAGE/'summary.json',value);atomic(STAGE/'result_manifest.json',dict(files=files))
    lines=['# Gaussian机器规则联合策略配对短训（v41）','','全部6个新模型完成300回合，共1800回合；正式复现模型和Lei未修改。两组共同关闭AGV残差，保留机器残差。候选改变机器规则采样与联合概率学习，不是原论文完整实现。','',
        '| 口径 | 原候选TTC | 联合策略TTC | TTC变化 | 胜/负/平 | 门槛 |','|---|---:|---:|---:|---|---|']
    for label,r in comparison.items():
        g=r['all'];lines.append(f'|{label}|{g["baseline_mean_TTC"]:.2f}|{g["candidate_mean_TTC"]:.2f}|{g["TTC_change_pct"]:+.2f}%|{g["wins"]}/{g["losses"]}/{g["pairs"]-g["wins"]-g["losses"]}|{r["gate_passed"]}|')
    lines+=['','## 各训练seed','','| 口径 | seed | TTC变化 | 胜/总 |','|---|---|---:|---:|']
    for label,r in comparison.items():
        for seed,g in r['by_seed'].items():lines.append(f'|{label}|{seed}|{g["TTC_change_pct"]:+.2f}%|{g["wins"]}/{g["pairs"]}|')
    lines+=['','## 六种故障工况','','| 口径 | 工况 | TTC变化 | 胜/总 |','|---|---|---:|---:|']
    for label,r in comparison.items():
        for ci,g in r['by_case'].items():lines.append(f'|{label}|{p["cases"][int(ci)]}|{g["TTC_change_pct"]:+.2f}%|{g["wins"]}/{g["pairs"]}|')
    lines+=['','训练seed独立于v32诊断来源310..312。验证每100回合一次，按200/300最低固定验证TTC选模并保留末300；全部模型锁定后才打开5个新实例，覆盖六工况。90对测试包含3个训练seed×6工况×5实例，不能视作90次独立训练。全部正负结果保留。','',
        '通过门槛仅表示具备下一步完整训练依据，不代表已超过Lei；本控制器不自动追加2000回合。未通过即停止本候选。本轮没有替换正式模型。']
    report=ROOT.parent/'output/Gaussian机器规则配对短训-v41-2026-11-20.md';report.write_text('\n'.join(lines)+'\n',encoding='utf8')
    (STAGE/'research/findings.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    (STAGE/'research/research-state.yaml').write_text('phase: complete\ntraining_episodes: 1800\nautomatic_extra_training: false\n',encoding='utf8')
    atomic(STAGE/'queue.json',dict(status='complete',report=str(report),training_episodes=1800))


def run():
    verify();(STAGE/'logs').mkdir(exist_ok=True)
    if os.name=='nt':__import__('ctypes').windll.kernel32.SetThreadExecutionState(0x80000001)
    def job(name,args):
        with (STAGE/'logs'/f'{name}.out').open('a',encoding='utf8') as out,(STAGE/'logs'/f'{name}.err').open('a',encoding='utf8') as err:
            subprocess.run([sys.executable,'-X','utf8',*args],cwd=ROOT,stdout=out,stderr=err,check=True)
    try:
        if not (STAGE/'preflight/policy_checks.json').exists():job('policy_checks',['check_gaussian_pilot_v41.py'])
        assert read(STAGE/'preflight/policy_checks.json')['status']=='passed'
        if not (STAGE/'preflight/formal_prefix_gate.json').exists():
            atomic(STAGE/'queue.json',dict(status='running',phase='first_pair_formal_prefix'))
            for arm in ARMS:job(f'prefix_{arm}',['train_gaussian_pilot_v41.py','train','--arm',arm,'--seed','410','--stop-after','8'])
            for arm in ARMS:
                receipt=read(folder(arm,410)/'roundtrip_check.json');assert receipt['status']=='passed'
                progress=read(folder(arm,410)/'progress.json');assert progress['episode']>=8 and progress['updates']>0
            atomic(STAGE/'preflight/formal_prefix_gate.json',dict(status='passed',formal_episodes_reused=16,extra_physical_episodes=0,probability_and_roundtrip_checks=True))
        for seed in SEEDS:
            atomic(STAGE/'queue.json',dict(status='running',phase='paired_training',seed=seed))
            jobs=[]
            for arm in ARMS:
                progress=folder(arm,seed)/'progress.json'
                if progress.exists() and read(progress)['status']=='complete':continue
                out=(STAGE/'logs'/f'train_{arm}_{seed}.out').open('a',encoding='utf8');err=(STAGE/'logs'/f'train_{arm}_{seed}.err').open('a',encoding='utf8')
                child=subprocess.Popen([sys.executable,'-X','utf8','train_gaussian_pilot_v41.py','train','--arm',arm,'--seed',str(seed)],cwd=ROOT,stdout=out,stderr=err)
                jobs.append((arm,child,out,err))
            failures=[]
            while any(child.poll() is None for _,child,_,_ in jobs):
                failures=[(arm,child.returncode) for arm,child,_,_ in jobs if child.poll() not in (None,0)]
                if failures:
                    for _,child,_,_ in jobs:
                        if child.poll() is None:child.terminate()
                    break
                time.sleep(3)
            for arm,child,out,err in jobs:
                code=child.wait();out.close();err.close()
                if code and (arm,code) not in failures:failures.append((arm,code))
            assert not failures,failures
        test_lock();atomic(STAGE/'queue.json',dict(status='running',phase='locked_new_instance_test'))
        for seed in SEEDS:
            for arm in ARMS:job(f'test_{arm}_{seed}',['train_gaussian_pilot_v41.py','test','--arm',arm,'--seed',str(seed)])
        summarize();verify()
        subprocess.run(['git','-C',str(STAGE),'add','summary.json','result_manifest.json','test_lock.json','preflight','research'],check=True)
        subprocess.run(['git','-C',str(STAGE),'commit','--quiet','-m','research(results): bounded paired Gaussian machine pilot'],check=True)
    except Exception as e:
        atomic(STAGE/'queue.json',dict(status='failed',error=repr(e)));raise
    finally:
        if os.name=='nt':__import__('ctypes').windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['register','run','summarize']);args=parser.parse_args()
    if args.command=='register':register()
    elif args.command=='run':run()
    else:summarize()
