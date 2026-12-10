"""Preregistered frozen machine factors, fresh confirmation, gated paired pilot.

All previous sources/models/results remain immutable. This is a local method
improvement study, not an assertion of exact author implementation or ranking.
"""
import argparse
import copy
import itertools
import json
import math
import os
import random
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

import role_gap_v34 as prev

ROOT=prev.ROOT
STAGE=ROOT/'experiments/machine_factors_20261119'
read,sha,atomic=prev.read,prev.sha,prev.atomic
VARIANTS=tuple(range(8))
ORDER=(0,1,2,4,3,5,6,7)
ROLES=prev.ROLES


def factors(variant):
    return dict(machine_residual='off' if variant&1 else 'on',machine_RMS='original' if variant&2 else 'attention',machine_tie='learned_pdr' if variant&4 else 'first')


def register():
    assert not (STAGE/'plan.json').exists()
    old=prev.verify(); prior=read(prev.old.STAGE/'plan.json')
    (STAGE/'source').mkdir(parents=True)
    names=['machine_factors_v35.py','run_machine_factors_v35.py','live_machine_factors_v35.py']
    for n in names:(STAGE/'source'/n).write_bytes((ROOT/n).read_bytes())
    fresh=[107011,107012,107013,107014,107015];val=[108011,108012];test=[109011,109012,109013,109014,109015]
    for f in (ROOT/'experiments').glob('*/plan.json'):
        if f.parent==STAGE:continue
        text=f.read_text(encoding='utf8')
        assert not any(str(seed) in text for seed in fresh+val+test),(f,'seed range already registered')
    gate=dict(min_mean_TTC_reduction_pct=5.,min_improving_training_sources=2,max_seed_TTC_increase_pct=2.,
              min_nonworsening_cases=5,max_case_TTC_increase_pct=5.,min_paired_win_rate=.60,mean_full_paper_reward_must_not_decrease=True)
    p=dict(client_date='2026-11-19',purpose='separate machine residual, RMS, exact tie resolution before training',
        training_sources=[310,311,312],cases=old['cases'],development_instances=old['instances'],variants={str(v):factors(v) for v in VARIANTS},variant_order=list(ORDER),
        bit_semantics='1 remove machine residual;2 original same-source machine RMS;4 learned-PDR secondary ordering within exact maxima of actual mixed categorical logits',
        unchanged='attention source actors and critics, task policy, AGV residual off, candidate features, TS5/MS1/AS5, environment, reward; no actor or optimizer updates in frozen phases',
        checkpoints=prior['checkpoints'],old_plan_sha256=sha(prev.STAGE/'plan.json'),old_result_manifest_sha256=sha(prev.STAGE/'result_manifest.json'),
        source_sha256={n:sha(ROOT/n) for n in names},development_rollouts=288,
        selection='among seven nonbaseline variants: minimum equally-weighted mean per-source TTC ratio vs variant0; then fewer changed factors; then numeric variant; keep all results; lock before fresh cases',
        development_gate=gate,confirmation_gate=gate,
        confirmation_instances=fresh,confirmation_arms=['baseline','candidate','original','Lei'],confirmation_rollouts=360,
        confirmation='one candidate locked before any fresh outcome; identical cases/instances/workload fingerprints; fresh mean gate compares candidate vs baseline; original and unchanged local Lei retained only as references',
        pilot=dict(kind='paired 300-episode training starting from same existing checkpoint; three new training RNG streams, not fresh network initializations',
            pairs=[dict(source=s,training_seed=t) for s,t in zip([310,311,312],[350,351,352])],episodes=300,total_episodes=1800,
            arms=['baseline','candidate'],entry='both development and fresh confirmation gates pass',normalization='freeze all saved source RMS on both arms; candidate uses matching original machine RMS only if selected bit2',
            initialization='same source attention actor,critic,optimizer,noise,reward stats per pair; buffers reset equally; new ProblemCycle/new RNG; AGV residual off both',
            horizon=2000,lr_step='source checkpoint episode plus pilot episode; same within pair',validation_every=100,validation_instances=val,
            selection='minimum mean validation TTC among pilot episodes200 and300; earlier wins exact tie; always report final300',test_instances=test,
            test='do not open until all6 models complete and their selections are locked; compare selected and final results separately',
            promotion='same gate for both selected and final300 test comparisons; report all training seeds, failed results, update counts; full from-scratch training needs a subsequent frozen protocol'),
        interpretation=['development instances already exposed: diagnostic only','RMS swap is coordinate intervention, not automatic evidence of a code bug',
            'learned-PDR tie is an explicit local definition, not disclosed author code','strict priorities never changed by tie rule','frozen policy wins do not imply learning improvement',
            'source310 selected episode200 vs original310 episode300; avoid interpreting source-checkpoint differences as training causality',
            'pilot uses existing independent source models and new training random streams; not three fresh network initializations',
            'do not launch longer training or weaken Lei automatically; stop if either gate fails'])
    atomic(STAGE/'plan.json',p);atomic(STAGE/'plan_lock.json',dict(sha256=sha(STAGE/'plan.json')))
    research=STAGE/'research';research.mkdir()
    protocol='''# v35 机器侧8组对照与门控验证\n\n先seed310，再311、312。冻结任务、AGV（残差关闭）及所有网络，只切换机器残差、同源原版归一化、严格并列的选择规则。共8格×3来源seed×6工况×2已打开实例=288次仿真。variant0必须准确复现v34 mask0 TTC/奖励/实例指纹。\n\n并列依据实际执行的混合分类logits精确相等定义；仅在最大优先级集合内按未归一化学习PDR加权值再排序，不改变任何严格优先级。原版和Lei维持原实现。\n\n从全部7个非基准组合中按各seed TTC比值的等权均值选一个；并列优先改动项少的，再按编号。候选锁定之后才打开新实例107011..107015。总体TTC至少改善5%，至少2/3来源seed改善，最差seed不恶化超过2%；至少5/6工况不恶化，最差工况不恶化超过5%；配对胜率至少60%；平均论文奖励不下降。门槛同时用于开发和新实例确认，任一失败不进入续训。确认保留baseline、candidate、原复现版、Lei，共360条。\n\n若通过，350/351/352三个新训练随机序列分别对应来源310/311/312。每对从完全相同的既有注意力检查点开始，保留同样的actor/critic/optimizer/noise和奖励统计，均清空缓冲，固定所有输入归一化，均关闭AGV残差。candidate仅应用已锁定的机器改动。各训练300回合，共1800回合；这不是三个新网络初始化，也不是从头完整训练。MUC和论文超参数保持现有冻结实现，学习率按来源回合+续训回合、2000回合horizon调度。各对验证同一固定实例，每100回合验证，选200/300最低验证TTC，并报告末300。所有6模型完成选模后才打开109011..109015独立测试。selected与final均通过同样门槛才具备下一步从头完整训练的依据；本控制器不自行进入2000回合。\n\n原始结果、负结果、模型、优化器、RMS、源码哈希、计划与候选锁全部保留。有限持续控制器负责顺序运行、门槛判断与断点恢复；不设置外部自动化。\n'''
    (research/'protocol.md').write_text(protocol,encoding='utf8')
    (research/'research-state.yaml').write_text('phase: preregistered\ntraining_started: false\n',encoding='utf8')
    (research/'research-log.md').write_text('# Research log\n\nLocked v35 protocol before new outcomes. All gates/selection/RNG ranges/pilot definition specified prospectively.\n',encoding='utf8')
    (research/'findings.md').write_text('# Findings\n\nPending registered factorial; no new outcomes inspected.\n',encoding='utf8')
    subprocess.run(['git','init','--quiet',str(STAGE)],check=True)
    subprocess.run(['git','-C',str(STAGE),'add','plan.json','plan_lock.json','source','research'],check=True)
    subprocess.run(['git','-C',str(STAGE),'commit','--quiet','-m','research(protocol): machine factorial and gated fresh paired pilot'],check=True)
    print('registered',sha(STAGE/'plan.json'),flush=True)


def verify():
    prev.verify();p=read(STAGE/'plan.json')
    assert sha(STAGE/'plan.json')==read(STAGE/'plan_lock.json')['sha256']
    assert sha(prev.STAGE/'plan.json')==p['old_plan_sha256']
    assert sha(prev.STAGE/'result_manifest.json')==p['old_result_manifest_sha256']
    for n,h in p['source_sha256'].items():assert sha(ROOT/n)==h==sha(STAGE/'source'/n)
    return p


def context(seed):
    import candidate_policy_v32 as policy
    policy.tm.PPOAgent=policy.BASE_AGENT
    return prev.context(seed)


def choose(torch,raw,f,m,scores,tie):
    valid=m>0
    assert bool(valid.any(-1).all())
    if tie=='first':return scores.argmax(-1)
    top=valid&(scores==scores.max(-1,keepdim=True).values)
    secondary=(f[:,:,:3]*raw[:,:3].unsqueeze(1)).sum(-1)
    idx=secondary.masked_fill(~top,-torch.inf).argmax(-1)
    assert bool(top.gather(1,idx[:,None]).all())
    return idx


class Policy:
    """One fixed machine variant; optional all-RMS freeze during pilot training."""
    def __init__(self,model,agents,variant,freeze_norm=False):
        self.model,self.agents,self.variant,self.freeze_norm=model,agents,variant,freeze_norm
        self.stats=dict(machine_calls=0,nonforced=0,exact_tie_decisions=0,tie_choice_changes=0)

    def __enter__(self):
        import candidate_policy_v32 as policy
        self.p=policy;w=self.model;t=w.torch
        self.old_mode=policy.MODE;self.old_agents=dict(policy.AGENTS)
        policy.MODE='attention';policy.AGENTS.update(self.agents)
        self.overrides=[]
        for role in ('agv',)+(('machine',) if self.variant&1 else ()):
            actor=self.agents[role].actor
            self.overrides.append(actor)
            actor.residual=lambda q,f,m:t.zeros(f.shape[:2],device=f.device,dtype=f.dtype)
        self.old_select=w.tm.select_candidate_indices
        self.old_trace=w.old.base.light_trace
        self.old_norm=w.sa.RunningNorm.__call__
        def select(role,raw,f,m,scale=1.):
            if role!='machine':return self.old_select(role,raw,f,m,scale)
            scores=policy.logits(role,raw,f,m,scale)
            return choose(t,raw,f,m,scores,'learned_pdr' if self.variant&4 else 'first')
        def trace(a,state,feats,deterministic=False,mask=None,critic_state=None):
            out=policy.CORE_ACT(a,state,feats,deterministic,mask,critic_state)
            if a.name=='machine':
                f,m=a._feats_tensor(feats,mask);assert bool(m[0,out[1]]>0)
                env=w.legacy.prior.old.CheckedEnv.last;env.machine_choices+=1
                self.stats['machine_calls']+=1
                if deterministic:
                    with t.no_grad():scores=policy.logits('machine',t.as_tensor(out[0])[None],f,m,1.)
                    top=(m>0)&(scores==scores.max(-1,keepdim=True).values)
                    assert int(select('machine',t.as_tensor(out[0])[None],f,m,1.))==out[1]
                    self.stats['nonforced']+=int(int((m>0).sum())>1)
                    self.stats['exact_tie_decisions']+=int(int(top.sum())>1)
                    self.stats['tie_choice_changes']+=int(out[1]!=int(scores.argmax(-1)))
            return out
        def norm(n,x):
            was=n.training;n.training=False
            try:return self.old_norm(n,x)
            finally:n.training=was
        w.tm.select_candidate_indices=select;w.old.base.light_trace=trace
        if self.freeze_norm:w.sa.RunningNorm.__call__=norm
        return self

    def __exit__(self,*args):
        w=self.model
        w.tm.select_candidate_indices=self.old_select;w.old.base.light_trace=self.old_trace
        if self.freeze_norm:w.sa.RunningNorm.__call__=self.old_norm
        for actor in self.overrides:del actor.residual
        self.p.MODE=self.old_mode;self.p.AGENTS.clear();self.p.AGENTS.update(self.old_agents)


def install_norm(model,norms,variant):
    normal=copy.deepcopy(norms['attention'])
    if variant&2:normal['machine']=copy.deepcopy(norms['original']['machine'])
    model.sa.load_state_norm(normal);model.sa.set_norm_training(False)
    return normal


def frozen_episode(model,agents,episode,case,instance,variant):
    from check_candidate_v32 import equal
    norm=copy.deepcopy(model.sa.state_norm_state_dict())
    versions=[(id(v),v._version) for a in agents.values() for mod in (a.actor,a.critic) for v in mod.parameters()]
    rng=prev.driver.rng(model)
    with Policy(model,agents,variant) as pol:
        try:r=episode(agents,case,instance,training=False,collect=False)
        finally:prev.driver.restore_rng(model,rng)
    env=model.legacy.prior.old.CheckedEnv.last;info=r[-1]
    assert info['done'] and abs(r[0]-info['independent_ttc'])<1e-7
    assert abs(info['reward_total']-info['reward_expected'])<1e-4
    equal(norm,model.sa.state_norm_state_dict(),model.torch,model.np)
    assert versions==[(id(v),v._version) for a in agents.values() for mod in (a.actor,a.critic) for v in mod.parameters()]
    return dict(ttc=float(r[0]),reward=float(info['reward_total']),done=True,workload_fingerprint=info['workload_fingerprint'],
        makespan=float(env.current_time),mean_machine_idle=float(env.cum_machine_idle_time/len(env.machines)),agv_wait=float(env.agv_wait_total),drop_wait=float(env.drop_wait_total),
        behavior=pol.stats,frozen_parameters_RMS=True,optimizer_steps=0)


def devpath(seed,ci,inst,v):return STAGE/'development'/f'seed_{seed}'/f'c{ci}_i{inst}_v{v}.json'
def confpath(arm,seed,ci,inst):return STAGE/'confirmation'/arm/f'seed_{seed}'/f'c{ci}_i{inst}.json'


def development(seed,limit=None):
    p=verify();w,aa,norms,ep,refs=context(seed);agents=aa['attention']
    before={a:prev.frozen.parameter_hash(x) for a,x in aa.items()};done=0
    for ci,case in enumerate(p['cases']):
        for inst in p['development_instances']:
            for v in ORDER:
                if limit is not None and done>=limit:return
                path=devpath(seed,ci,inst,v)
                if path.exists():row=read(path);assert row['plan_sha256']==sha(STAGE/'plan.json')
                else:
                    install_norm(w,norms,v);r=frozen_episode(w,agents,ep,case,inst,v)
                    ref=read(prev.resultpath(seed,ci,inst,0));assert r['workload_fingerprint']==ref['workload_fingerprint']
                    if v==0:
                        assert abs(r['ttc']-ref['ttc'])<1e-7 and abs(r['reward']-ref['reward'])<1e-5
                        r['exact_v34_baseline_replay']=True
                    row=dict(r,training_source=seed,case_index=ci,case=case,instance=inst,variant=v,factors=factors(v),plan_sha256=sha(STAGE/'plan.json'))
                    atomic(path,row)
                done+=1
                atomic(STAGE/'progress'/f'development_{seed}.json',dict(status='running',completed=done,total=96,case_index=ci,instance=inst,variant=v,last_TTC=row['ttc']))
                print(f'development seed{seed} c{ci} i{inst} v{v}: TTC={row["ttc"]:.2f} {done}/96',flush=True)
    assert before=={a:prev.frozen.parameter_hash(x) for a,x in aa.items()};verify()
    atomic(STAGE/'progress'/f'development_{seed}.json',dict(status='complete',completed=96,total=96,models_optimizers_unchanged=True,hashes=before))


def comparison(rows_a,rows_b,seed_key='training_source'):
    key=lambda r:(r[seed_key],r['case_index'],r['instance'])
    a={key(r):r for r in rows_a};b={key(r):r for r in rows_b};assert set(a)==set(b)
    for k in a:assert a[k]['workload_fingerprint']==b[k]['workload_fingerprint']
    def pct(aa,bb):return 100*(st.mean(r['ttc'] for r in aa)/st.mean(r['ttc'] for r in bb)-1)
    seeds=sorted({r[seed_key] for r in rows_a});cases=sorted({r['case_index'] for r in rows_a})
    return dict(mean_TTC_candidate=st.mean(r['ttc'] for r in rows_a),mean_TTC_baseline=st.mean(r['ttc'] for r in rows_b),
        TTC_change_pct=pct(rows_a,rows_b),reward_change=st.mean(r['reward'] for r in rows_a)-st.mean(r['reward'] for r in rows_b),
        seed_changes={str(s):pct([r for r in rows_a if r[seed_key]==s],[r for r in rows_b if r[seed_key]==s]) for s in seeds},
        case_changes={str(ci):pct([r for r in rows_a if r['case_index']==ci],[r for r in rows_b if r['case_index']==ci]) for ci in cases},
        paired_wins=sum(a[k]['ttc']<b[k]['ttc'] for k in a),ties=sum(a[k]['ttc']==b[k]['ttc'] for k in a),pairs=len(a))


def gate(cmp,criteria):
    checks=dict(mean_TTC=cmp['TTC_change_pct']<=-criteria['min_mean_TTC_reduction_pct'],
        improving_seeds=sum(v<0 for v in cmp['seed_changes'].values())>=criteria['min_improving_training_sources'],
        worst_seed=max(cmp['seed_changes'].values())<=criteria['max_seed_TTC_increase_pct'],
        nonworsening_cases=sum(v<=0 for v in cmp['case_changes'].values())>=criteria['min_nonworsening_cases'],
        worst_case=max(cmp['case_changes'].values())<=criteria['max_case_TTC_increase_pct'],
        paired_wins=cmp['paired_wins']/cmp['pairs']>=criteria['min_paired_win_rate'],
        paper_reward=cmp['reward_change']>=0)
    return dict(passed=all(checks.values()),checks=checks)


def lock_candidate():
    p=verify();rows=[];files={}
    for s in p['training_sources']:
        assert read(STAGE/'progress'/f'development_{s}.json')['status']=='complete'
        for ci in range(6):
            for inst in p['development_instances']:
                for v in VARIANTS:
                    path=devpath(s,ci,inst,v);r=read(path);assert r['plan_sha256']==sha(STAGE/'plan.json')
                    rows.append(r);files[path.relative_to(STAGE).as_posix()]=sha(path)
    atomic(STAGE/'development_manifest.json',dict(files=files))
    baseline=[r for r in rows if r['variant']==0];comparisons={}
    for v in range(1,8):comparisons[str(v)]=comparison([r for r in rows if r['variant']==v],baseline)
    order=sorted(range(1,8),key=lambda v:(st.mean(comparisons[str(v)]['seed_changes'].values()),v.bit_count(),v))
    v=order[0];g=gate(comparisons[str(v)],p['development_gate'])
    lock=dict(primary_variant=v,factors=factors(v),ranking=order,comparisons=comparisons,development_gate=g,
        locked_before_fresh_instances=True,development_manifest_sha256=sha(STAGE/'development_manifest.json'),plan_sha256=sha(STAGE/'plan.json'))
    target=STAGE/'candidate_lock.json'
    if target.exists():assert read(target)==lock
    else:atomic(target,lock)
    atomic(STAGE/'development_summary.json',dict(status='complete',means={str(v):st.mean(r['ttc'] for r in rows if r['variant']==v) for v in VARIANTS},**lock))
    print('candidate',v,'development_gate',g,flush=True)
    return lock


def confirmation(arm,seed):
    p=verify();lock=read(STAGE/'candidate_lock.json');assert lock['development_gate']['passed'] and lock['locked_before_fresh_instances']
    if arm in ('baseline','candidate'):
        w,aa,norms,ep,refs=context(seed);agents=aa['attention'];v=0 if arm=='baseline' else lock['primary_variant'];install_norm(w,norms,v)
    else:
        w,agents,ep,ref=prev.frozen.load(arm,seed,read(prev.old.STAGE/'plan.json'));v=None
    before=prev.frozen.parameter_hash(agents);n=0
    for ci,case in enumerate(p['cases']):
        for inst in p['confirmation_instances']:
            path=confpath(arm,seed,ci,inst)
            if path.exists():row=read(path);assert row['candidate_lock_sha256']==sha(STAGE/'candidate_lock.json')
            else:
                r=frozen_episode(w,agents,ep,case,inst,v) if v is not None else prev.driver.evaluate(w,agents,ep,[case],[inst])['rows'][0]
                row=dict(r,training_source=seed,case_index=ci,case=case,instance=inst,arm=arm,variant=v,plan_sha256=sha(STAGE/'plan.json'),candidate_lock_sha256=sha(STAGE/'candidate_lock.json'))
                atomic(path,row)
            n+=1;atomic(STAGE/'progress'/f'confirmation_{arm}_{seed}.json',dict(status='running',completed=n,total=30))
            print(f'confirmation {arm} seed{seed} c{ci} i{inst}: TTC={row["ttc"]:.2f}',flush=True)
    assert before==prev.frozen.parameter_hash(agents)
    atomic(STAGE/'progress'/f'confirmation_{arm}_{seed}.json',dict(status='complete',completed=30,total=30,model_optimizer_unchanged=True))


def confirm_gate():
    p=verify();rows={arm:[] for arm in p['confirmation_arms']};files={}
    for arm in rows:
        for seed in p['training_sources']:
            assert read(STAGE/'progress'/f'confirmation_{arm}_{seed}.json')['status']=='complete'
            for ci in range(6):
                for inst in p['confirmation_instances']:
                    f=confpath(arm,seed,ci,inst);rows[arm].append(read(f));files[f.relative_to(STAGE).as_posix()]=sha(f)
    cmp=comparison(rows['candidate'],rows['baseline']);g=gate(cmp,p['confirmation_gate'])
    atomic(STAGE/'confirmation_manifest.json',dict(files=files))
    atomic(STAGE/'confirmation_summary.json',dict(status='complete',comparison=cmp,gate=g,means={a:st.mean(r['ttc'] for r in rr) for a,rr in rows.items()},
        candidate_vs_references={a:comparison(rows['candidate'],rows[a]) for a in ('original','Lei')},training_started=False))
    return g


def pilot_folder(arm,seed):return STAGE/'pilot'/arm/f'seed_{seed}'


def save_runtime(path,w,agents,buffers,cycle,ep,records,updates):
    state=dict(**prev.driver.capture(w,agents),**prev.driver.rng(w),buffers={r:vars(b) for r,b in buffers.items()},cycle=vars(cycle),episode=ep,records=records,updates=updates,plan_sha256=sha(STAGE/'plan.json'))
    tmp=path.with_suffix('.tmp');path.parent.mkdir(parents=True,exist_ok=True)
    with tmp.open('wb') as f:w.torch.save(state,f);f.flush();os.fsync(f.fileno())
    if path.exists():os.replace(path,path.with_name('runtime_previous.pth'))
    os.replace(tmp,path)


def pilot_train(arm,seed):
    p=verify();assert read(STAGE/'confirmation_summary.json')['gate']['passed']
    pair=next(r for r in p['pilot']['pairs'] if r['training_seed']==seed);source=pair['source']
    w,aa,norms,episode,refs=context(source);agents=aa['attention'];v=0 if arm=='baseline' else read(STAGE/'candidate_lock.json')['primary_variant']
    install_norm(w,norms,v);normal=copy.deepcopy(w.sa.state_norm_state_dict())
    initial=prev.frozen.parameter_hash(agents);dest=pilot_folder(arm,seed);dest.mkdir(parents=True,exist_ok=True)
    protocol=dict(arm=arm,seed=seed,source=source,source_checkpoint=refs['attention'],variant=v,normalization='frozen',initial_actor_critic_optimizer_hash=initial,
        total=300,new_network_initialization=False,learning_rate_horizon=2000,plan_sha256=sha(STAGE/'plan.json'))
    if (dest/'protocol.json').exists():assert read(dest/'protocol.json')==protocol
    else:atomic(dest/'protocol.json',protocol)
    w.torch.manual_seed(seed);w.np.random.seed(seed);random.seed(seed)
    cycle=w.ProblemCycle('breakdown',seed);w.configure('breakdown',cycle.case)
    buffers={r:w.tm.RolloutBuffer() for r in ROLES};start=updates=0;records=[]
    runtime=dest/'runtime_latest.pth'
    if runtime.exists():
        saved=w.torch.load(runtime,map_location='cpu',weights_only=False);assert saved['plan_sha256']==sha(STAGE/'plan.json')
        prev.driver.restore(w,agents,saved);prev.driver.restore_rng(w,saved)
        for r,b in buffers.items():b.__dict__.update(saved['buffers'][r])
        cycle.__dict__.clear();cycle.__dict__.update(saved['cycle']);start=saved['episode'];records=saved['records'];updates=saved['updates']
        for name in ('history.jsonl','validation.jsonl','updates.jsonl'):
            path=dest/name
            if path.exists():
                existing=[json.loads(x) for x in path.read_text(encoding='utf8').splitlines() if x.strip()]
                tail=[r for r in existing if r['episode']>start]
                if tail:atomic(dest/f'uncommitted_{name}_{time.time_ns()}.json',tail)
                path.write_text(''.join(json.dumps(r)+'\n' for r in existing if r['episode']<=start),encoding='utf8')
    else:save_runtime(runtime,w,agents,buffers,cycle,0,records,0)
    from check_candidate_v32 import equal
    def append(name,row):
        with (dest/name).open('a',encoding='utf8') as f:f.write(json.dumps(row,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
    with Policy(w,agents,v,freeze_norm=True):
        for i in range(start,300):
            w.prepare('pickup_prefix');w.tm.prepare_training_episode(agents,refs['attention']['episode']+i,2000)
            problem=dict(index=cycle.index,seed=cycle.problem_seed,case=cycle.case.copy())
            r=episode(agents,cycle.case,cycle.problem_seed,training=True,collect=True)
            assert r[-1]['done']
            for role,b in zip(ROLES,r[2:2+len(ROLES)]):buffers[role].extend(b)
            if len(buffers['task'])>=w.config.MEMORY_SIZE:
                metrics={}
                for role,a in agents.items():
                    metrics[role]=a.update(buffers[role]);buffers[role].clear()
                    assert all(math.isfinite(x) for x in metrics[role].values() if isinstance(x,(int,float)))
                    assert all(bool(w.torch.isfinite(x).all()) for x in list(a.actor.parameters())+list(a.critic.parameters()))
                updates+=1;cycle.after_update();append('updates.jsonl',dict(episode=i+1,update=updates,metrics=metrics))
            equal(normal,w.sa.state_norm_state_dict(),w.torch,w.np)
            append('history.jsonl',dict(episode=i+1,ttc=r[0],reward=r[-1]['reward_total'],problem=problem,updates=updates,lr=agents['task'].opt_actor.param_groups[0]['lr']))
            if (i+1)%100==0:
                score=prev.driver.evaluate(w,agents,episode,p['cases'],p['pilot']['validation_instances'])
                ref=prev.driver.bundle(w,agents,dest,i+1,score['mean_ttc'],protocol);records.append(ref)
                append('validation.jsonl',dict(episode=i+1,**score,checkpoint=ref))
            if (i+1)%10==0 or i+1==300:
                save_runtime(runtime,w,agents,buffers,cycle,i+1,records,updates)
            atomic(dest/'progress.json',dict(status='complete' if i+1==300 else 'running',episode=i+1,total=300,updates=updates,arm=arm,source=source,seed=seed,last_TTC=r[0]))
            print(f'pilot {arm} seed{seed} source{source} episode{i+1}/300 TTC={r[0]:.2f}',flush=True)
    eligible=[r for r in records if r['episode']>=200];selected=min(eligible,key=lambda r:(r['mean_ttc'],r['episode']))
    final=next(r for r in records if r['episode']==300)
    atomic(dest/'selection.json',dict(status='complete',selected=selected,final=final,source=source,seed=seed,variant=v,updates=updates,plan_sha256=sha(STAGE/'plan.json')))


def pilot_test(arm,seed):
    p=verify()
    for pair in p['pilot']['pairs']:
        for a in ('baseline','candidate'):assert read(pilot_folder(a,pair['training_seed'])/'selection.json')['status']=='complete'
    dest=pilot_folder(arm,seed);sel=read(dest/'selection.json');source=sel['source'];v=sel['variant']
    w,aa,norms,episode,refs=context(source);agents=aa['attention']
    for label in ('selected','final'):
        target=dest/f'test_{label}.json'
        if target.exists():continue
        cp=dest/sel[label]['path']
        assert sha(cp/'checkpoint_manifest.json')==sel[label]['manifest_sha256']
        for n,h in read(cp/'checkpoint_manifest.json')['files'].items():assert sha(cp/n)==h
        state=w.torch.load(cp/'model.pth',map_location='cpu',weights_only=False);prev.driver.restore(w,agents,state)
        with Policy(w,agents,v,freeze_norm=True):score=prev.driver.evaluate(w,agents,episode,p['cases'],p['pilot']['test_instances'])
        rows=[dict(r,training_source=source,pilot_seed=seed,instance=r['seed']) for r in score['rows']]
        atomic(target,dict(status='complete',label=label,arm=arm,seed=seed,source=source,checkpoint=sel[label],rows=rows,mean_ttc=score['mean_ttc']))


def pilot_report():
    p=verify();summary={}
    for label in ('selected','final'):
        rows={a:[] for a in ('baseline','candidate')}
        for a in rows:
            for pair in p['pilot']['pairs']:rows[a]+=read(pilot_folder(a,pair['training_seed'])/f'test_{label}.json')['rows']
        cmp=comparison(rows['candidate'],rows['baseline']);summary[label]=dict(comparison=cmp,gate=gate(cmp,p['confirmation_gate']))
    summary.update(status='complete',eligible_for_full_from_scratch_protocol=all(summary[k]['gate']['passed'] for k in ('selected','final')),episodes=1800,new_network_initializations=0,formal_models_replaced=False)
    atomic(STAGE/'pilot_summary.json',summary);return summary


def report(status):
    p=verify();dev=read(STAGE/'development_summary.json') if (STAGE/'development_summary.json').exists() else None
    cf=read(STAGE/'confirmation_summary.json') if (STAGE/'confirmation_summary.json').exists() else None
    pilot=read(STAGE/'pilot_summary.json') if (STAGE/'pilot_summary.json').exists() else None
    result=dict(status=status,development=dev,confirmation=cf,pilot=pilot,all_results_retained=True,formal_models_replaced=False)
    atomic(STAGE/'summary.json',result)
    lines=['# 机器残差、归一化与并列处理拆分（v35）','',f'状态：{status}。原复现版、原模型和Lei保持独立；本轮是明确的本地改进诊断。','']
    if dev:
        lines+=['| variant | 机器残差 | RMS | 并列规则 | 平均TTC |','|---|---|---|---|---:|']
        for v in VARIANTS:
            f=factors(v);lines.append(f'|{v}|{f["machine_residual"]}|{f["machine_RMS"]}|{f["machine_tie"]}|{dev["means"][str(v)]:.2f}|')
        lines+=['',f'候选在新实例打开前锁定为variant {dev["primary_variant"]}。开发门槛：{dev["development_gate"]}。']
    if cf:lines+=['','新实例确认：','',json.dumps(cf,ensure_ascii=False,indent=2)]
    if pilot:lines+=['','配对300回合训练结果：','',json.dumps(pilot,ensure_ascii=False,indent=2)]
    lines+=['','只有开发与新实例门槛同时通过才启动续训。续训从现有三个源检查点成对开始，使用三个新训练随机序列，固定归一化；不是三个新网络初始化。全部检查点、曲线、selected和final结果保留。未自行启动从头2000回合训练。']
    text='\n'.join(lines)+'\n';output=ROOT.parent/'output/机器侧八组拆分与门控验证-v35-2026-11-19.md';output.write_text(text,encoding='utf8')
    (STAGE/'research/findings.md').write_text(text,encoding='utf8')
    (STAGE/'research/research-state.yaml').write_text(f'phase: {status}\nsummary: ../summary.json\n',encoding='utf8')
    return output


def unit():
    p=verify();w,aa,norms,episode,refs=context(310);t=w.torch
    raw=t.tensor([[1.,2.,3.]]);f=t.tensor([[[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,9.,0.],[9.,9.,9.,0.]]]);m=t.tensor([[1.,1.,1.,0.]])
    strict=t.tensor([[3.,2.,1.,-1e9]]);tied=t.tensor([[3.,3.,1.,-1e9]])
    assert int(choose(t,raw,f,m,strict,'learned_pdr'))==0
    assert int(choose(t,raw,f,m,tied,'first'))==0
    assert int(choose(t,raw,f,m,tied,'learned_pdr'))==1
    assert gate(dict(TTC_change_pct=-6.,seed_changes={'a':-6.,'b':-5.,'c':0.},case_changes={str(i):-1. for i in range(6)},paired_wins=24,pairs=36,reward_change=1.),p['development_gate'])['passed']
    assert not gate(dict(TTC_change_pct=-10.,seed_changes={'a':-30.,'b':3.,'c':3.},case_changes={str(i):-1. for i in range(6)},paired_wins=24,pairs=36,reward_change=1.),p['development_gate'])['passed']
    atomic(STAGE/'unit_gate.json',dict(status='passed',strict_priority_preserved=True,invalid_candidates_excluded=True,exact_tie_secondary_only=True,seed310_dominance_rejected=True,plan_sha256=sha(STAGE/'plan.json')))
    print('v35 semantic unit gates passed',flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('command',choices=['register','unit','development','lock','confirmation','confirmation_gate','pilot_train','pilot_test','pilot_report']);a.add_argument('--seed',type=int);a.add_argument('--arm');a.add_argument('--limit',type=int);args=a.parse_args()
    if args.command=='register':register()
    elif args.command=='unit':unit()
    elif args.command=='development':development(args.seed,args.limit)
    elif args.command=='lock':lock_candidate()
    elif args.command=='confirmation':confirmation(args.arm,args.seed)
    elif args.command=='confirmation_gate':confirm_gate()
    elif args.command=='pilot_train':pilot_train(args.arm,args.seed)
    elif args.command=='pilot_test':pilot_test(args.arm,args.seed)
    elif args.command=='pilot_report':pilot_report()
