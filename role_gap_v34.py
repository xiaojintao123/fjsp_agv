"""Frozen role-package factorial and common-state scoring audit; no training."""
import argparse
import copy
import hashlib
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path
from types import MethodType

import agv_common_v33 as old
import agv_factorial_v33 as frozen
import train_candidate_v32 as driver

ROOT = old.ROOT
STAGE = ROOT / 'experiments/remaining_role_gap_20261119'
ROLES = ('task', 'machine', 'agv')
MASKS = (0, 7, 1, 2, 3, 4, 5, 6)
read, sha, atomic = old.read, old.sha, old.atomic


def register():
    assert not (STAGE / 'plan.json').exists()
    p = old.verify()
    STAGE.mkdir(parents=True, exist_ok=True)
    source = STAGE / 'source'
    source.mkdir()
    source.joinpath(Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    plan = dict(client_date='2026-11-19', purpose='locate remaining task/machine/AGV gap after AGV residual removal',
        training_seeds=[310, 311, 312], cases=p['cases'], instances=[97011, 97012],
        masks=list(MASKS), roles=list(ROLES), mask_semantics='bit 0 task / bit 1 machine / bit 2 AGV: 1 original role package, 0 attention role package; attention AGV residual always zero',
        role_package='actor, critic, native saved role normalization, optimizer retained read-only; critics do not select actions',
        checkpoint_refs={k:v for k,v in p['checkpoints'].items() if not k.startswith('Lei/')},
        old_plan_sha256=sha(old.STAGE/'plan.json'), old_confirmation_manifest_sha256=sha(old.STAGE/'confirmation_manifest.json'),
        source_sha256={Path(__file__).name:sha(__file__)},
        total_rollouts=288, ordering='seed310 first; then311,312; case order0..5, instance order97011,97012; masks0..7',
        endpoints='mask0 exact v33 zero and mask7 exact v33 original TTC/reward/workload; no result accepted if endpoint gate fails',
        samples=dict(origins=[0,7], nonforced_reservoir_per_role=16, private_seed_formula='3400000+seed*1000+case*100+instance-97000+mask*100000'),
        shadow_modes=['attention/native RMS', 'attention/no residual/native RMS', 'attention/original RMS', 'attention/no residual/original RMS', 'original/native RMS', 'original/attention RMS'],
        metrics=['TTC','full reward','makespan','mean machine idle','AGV wait','drop wait','per-job tardiness','first divergent dispatch','role Shapley attribution','common-state ranking and adjustment deficit'],
        limits=['previously exposed instances: diagnostic only, not independent confirmation', 'role swaps include normalization; offline common-state swaps separate coordinates without claiming rollout causality', 'hybrid actor packages can be out of training distribution', '3 existing pilot seeds; attention310 selected episode200 versus original310 episode300; budget/selection confound retained', 'no parameter changes or training or automatic short-training trigger', 'Shapley values describe these deterministic execution interventions, not learning causality'],
        new_training_episodes=0, optimizer_steps=0)
    atomic(STAGE/'plan.json', plan)
    atomic(STAGE/'plan_lock.json', dict(sha256=sha(STAGE/'plan.json')))
    research=STAGE/'research'; research.mkdir()
    (research/'protocol.md').write_text('''# v34 冻结策略包归因诊断\n\n先检查 seed310，再完整报告311、312。沿用 v33 已打开的97011、97012，各覆盖六种故障工况。每个锚点按任务、机器、AGV是否换成原版构成8格，共288次仿真。候选AGV残差始终关闭，其他公开设置不变。策略包携带自身RMS，防止无意坐标错配。\n\n假设H1：剩余差距主要来自任务策略包；H2：来自机器策略包；H3：仍有AGV规则权重影响；H4：不能由单个角色解释，存在联合交互。全部8格记录TTC、奖励、空闲和等待，计算各角色的Shapley归因及交互项，允许负贡献。\n\nmask0必须准确复现v33关闭残差结果，mask7必须准确复现原版，TTC误差不超过1e-7，奖励1e-5，实例指纹一致。模型、优化器、RMS在运行前后保持不变，原模型不覆盖。\n\n在两端轨迹使用独立随机源固定抽取每角色16个非强制决策，保存原始状态和候选。相同状态离线比较双方原生RMS、交换RMS及候选残差关闭，区分坐标、规则权重、残差的排序作用。此部分不使用结果挑状态。\n\n本轮属于开发诊断，不能宣称在独立测试超越Lei。mask0的seed310候选来自第200回合、原版来自第300回合，保留并明确报告选模差异。暂不训练、不改参数、不设置新的性能取胜门槛。持续控制器顺序执行、有状态断点恢复；本轮范围有限，不设外部自动化。\n''',encoding='utf-8')
    (research/'research-state.yaml').write_text('phase: preregistered\ntraining_started: false\nprogress_source: ../queue.json\n',encoding='utf-8')
    (research/'research-log.md').write_text('# Decision log\n\n2026-11-19: Locked factorial and common-state protocol before new rollouts. v33 observed data are reused only as diagnostic anchors.\n',encoding='utf-8')
    (research/'findings.md').write_text('# Findings\n\nPending the preregistered 288-rollout diagnostic. No new training.\n',encoding='utf-8')
    subprocess.run(['git','init','--quiet',str(STAGE)],check=True)
    subprocess.run(['git','-C',str(STAGE),'add','plan.json','plan_lock.json','source','research'],check=True)
    subprocess.run(['git','-C',str(STAGE),'commit','--quiet','-m','research(protocol): frozen remaining role gap after AGV residual removal'],check=True)
    print('Registered v34',sha(STAGE/'plan.json'),flush=True)


def verify():
    old.verify()
    p=read(STAGE/'plan.json')
    assert sha(STAGE/'plan.json')==read(STAGE/'plan_lock.json')['sha256']
    assert sha(old.STAGE/'plan.json')==p['old_plan_sha256']
    assert sha(old.STAGE/'confirmation_manifest.json')==p['old_confirmation_manifest_sha256']
    for name,h in p['source_sha256'].items():assert sha(ROOT/name)==h==sha(STAGE/'source'/name)
    return p


def context(seed):
    # Original must be constructed first: installing attention mutates class globals.
    p=old.verify(); agents={}; norms={}; refs={}; model=episode=None
    for arm in ('original','attention'):
        model,aa,episode,ref=frozen.load(arm,seed,p)
        agents[arm]=aa; norms[arm]=copy.deepcopy(model.sa.state_norm_state_dict()); refs[arm]=ref
    assert all(a.action_dist=='gaussian' for a in agents['original'].values())
    assert all(a.action_dist=='categorical' for a in agents['attention'].values())
    model.sa.set_norm_training(False)
    return model,agents,norms,episode,refs


def resultpath(seed,ci,instance,mask):
    return STAGE/'results'/f'seed_{seed}'/f'c{ci}_i{instance}_m{mask}.json'


def episode_one(model,all_agents,norms,episode,seed,ci,instance,mask,case):
    import candidate_policy_v32 as policy
    from check_candidate_v32 import equal
    np,torch,sa=model.np,model.torch,model.sa
    owners={role:'original' if mask&(1<<i) else 'attention' for i,role in enumerate(ROLES)}
    agents={r:all_agents[owners[r]][r] for r in ROLES}
    normal={r:copy.deepcopy(norms[owners[r]][r]) for r in ROLES}
    sa.load_state_norm(normal); sa.set_norm_training(False)
    versions=[(id(v),v._version) for aa in all_agents.values() for a in aa.values() for mod in (a.actor,a.critic) for v in mod.parameters()]
    prior_trace=model.old.base.light_trace
    prior_norm=sa.RunningNorm.__call__
    cls=model.legacy.prior.old.CheckedEnv; prior_step=cls.step; own_step=cls.__dict__.get('step')
    prior_mode=policy.MODE; prior_registry=dict(policy.AGENTS)
    prior_acts=[]
    # Native Gaussian agents predate the process-local traced class wrapper.
    # Route both families through the existing EATP trace, which delegates to
    # light_trace below and still performs every public-state consistency gate.
    for aa in all_agents.values():
        for a in aa.values():
            prior_acts.append((a,'act' in a.__dict__,a.__dict__.get('act')))
            a.act=MethodType(model.old.trace,a)
    agv=all_agents['attention']['agv']; agv.actor.residual=lambda q,f,m:torch.zeros(f.shape[:2],device=f.device,dtype=f.dtype)
    raw_seen={}; samples={r:[] for r in ROLES}; stats={r:dict(calls=0,nonforced=0,chosen_adjustment_sum=0.,adjustment_deficit_sum=0.,max_adjustment_choices=0,raw_l2_sum=0.,clipped_fraction_sum=0.) for r in ROLES}
    private={r:random.Random(3400000+seed*1000+ci*100+instance-97000+mask*100000+i*10000000) for i,r in enumerate(ROLES)}
    actions=[]
    def capture_norm(self,x):
        out=prior_norm(self,x)
        role=next((r for r,n in sa._NORMS.items() if n is self),None)
        if role in ROLES:raw_seen[role]=(np.asarray(x,dtype=np.float32).copy(),out.copy())
        return out
    def trace(a,state,feats,deterministic=False,mask=None,critic_state=None):
        assert deterministic
        role=a.name; policy.MODE=owners[role];policy.AGENTS[role]=a
        out=policy.CORE_ACT(a,state,feats,True,mask,critic_state)
        f=np.asarray(feats,dtype=np.float32);m=np.ones(len(f),dtype=np.float32) if mask is None else np.asarray(mask,dtype=np.float32)
        valid=m>0; choice=int(out[1]);assert valid[choice]
        d=stats[role]; d['calls']+=1;d['raw_l2_sum']+=float(np.linalg.norm(out[0])); d['clipped_fraction_sum']+=float(np.mean(np.abs(state)>=7.99999))
        if role=='machine':cls.last.machine_choices+=1
        if int(valid.sum())>1:
            d['nonforced']+=1
            adjustment=f[:,-1]; deficit=float(adjustment[valid].max()-adjustment[choice])
            d['chosen_adjustment_sum']+=float(adjustment[choice]);d['adjustment_deficit_sum']+=deficit;d['max_adjustment_choices']+=int(deficit<1e-6)
            if mask_value in (0,7):
                pool=samples[role];slot=len(pool) if len(pool)<16 else private[role].randrange(d['nonforced'])
                if slot<16:
                    raw,normalized=raw_seen[role];np.testing.assert_array_equal(np.asarray(state),normalized)
                    row=dict(role=role,origin_mask=mask_value,decision_call=d['calls'],raw_state=raw.tolist(),normalized_state=normalized.tolist(),features=f.tolist(),mask=m.tolist(),choice=choice,actor_output=np.asarray(out[0]).tolist(),time=float(cls.last.current_time))
                    if slot==len(pool):pool.append(row)
                    else:pool[slot]=row
        return out
    mask_value=mask
    def step(env,action=None):
        if action is not None:
            ti,mid,aid=action;t=env.task_pool[ti]
            actions.append([float(env.current_time),int(t['job'].job_id),int(t['op_idx']),t['type'],mid,int(aid)])
        return prior_step(env,action)
    model.old.base.light_trace=trace;sa.RunningNorm.__call__=capture_norm;cls.step=step
    saved_rng=driver.rng(model)
    started=time.time()
    try:
        r=episode(agents,case,instance,training=False,collect=False)
        env=cls.last; info=r[-1]
        assert info['done'] and abs(r[0]-info['independent_ttc'])<1e-7
        assert len(actions)==r[1]
        equal(normal,sa.state_norm_state_dict(),torch,np)
        assert versions==[(id(v),v._version) for aa in all_agents.values() for a in aa.values() for mod in (a.actor,a.critic) for v in mod.parameters()]
        jobs=[[j.job_id,float(j.completion_time),float(j.due_date),float(j.weight),float(j.weight*max(0,j.completion_time-j.due_date))] for j in env.jobs]
        assert abs(sum(j[-1] for j in jobs)-r[0])<1e-7
        idle=float(env.cum_machine_idle_time/len(env.machines))
        assert abs(info['reward_total']-info['reward_expected'])<1e-4
        result=dict(status='complete',training_seed=seed,case_index=ci,case=case,instance=instance,mask=mask,owners=owners,ttc=float(r[0]),reward=float(info['reward_total']),done=True,decisions=int(r[1]),makespan=float(env.current_time),mean_machine_idle=idle,idle_penalty=float(model.tm.ALPHA_IDLE*idle),agv_wait=float(env.agv_wait_total),drop_wait=float(env.drop_wait_total),breakdowns=int(env.n_breakdowns),repairs=int(env.n_repairs),workload_fingerprint=info['workload_fingerprint'],role_stats=stats,actions=actions,jobs=jobs,samples=samples,wall_seconds=time.time()-started,frozen_parameters_and_RMS=True,optimizer_steps=0,plan_sha256=sha(STAGE/'plan.json'))
        if mask in (0,7):
            arm='zero' if mask==0 else 'original'; ref=read(old.confirmpath(arm,seed,ci,instance))
            assert abs(ref['ttc']-result['ttc'])<1e-7,(arm,seed,ci,instance,ref['ttc'],result['ttc'])
            assert abs(ref['reward']-result['reward'])<1e-5
            assert ref['workload_fingerprint']==result['workload_fingerprint']
            result['v33_exact_replay']=True
        return result
    finally:
        driver.restore_rng(model,saved_rng)
        model.old.base.light_trace=prior_trace;sa.RunningNorm.__call__=prior_norm
        if own_step is None:del cls.step
        else:cls.step=own_step
        del agv.actor.residual
        policy.MODE=prior_mode;policy.AGENTS.clear();policy.AGENTS.update(prior_registry)
        for a,had,previous in prior_acts:
            if had:a.act=previous
            else:del a.act


def worker(seed,limit=None):
    p=verify();model,aa,norms,episode,refs=context(seed)
    before={a:frozen.parameter_hash(v) for a,v in aa.items()}
    completed=0
    for ci,case in enumerate(p['cases']):
        for instance in p['instances']:
            for mask in MASKS:
                if limit is not None and completed>=limit:return
                path=resultpath(seed,ci,instance,mask)
                if path.exists():
                    row=read(path);assert row['plan_sha256']==sha(STAGE/'plan.json')
                else:
                    row=episode_one(model,aa,norms,episode,seed,ci,instance,mask,case)
                    atomic(path,row)
                completed+=1
                atomic(STAGE/'progress'/f'seed_{seed}.json',dict(status='running',completed=completed,total=96,case_index=ci,instance=instance,mask=mask,last_ttc=row['ttc']))
                print(f'seed{seed} c{ci} i{instance} m{mask}: TTC={row["ttc"]:.2f} ({completed}/96)',flush=True)
    assert before=={a:frozen.parameter_hash(v) for a,v in aa.items()}
    verify()
    atomic(STAGE/'progress'/f'seed_{seed}.json',dict(status='complete',completed=completed,total=96,model_optimizer_hash=before,all_model_optimizer_values_unchanged=True))


def run():
    p=verify()
    (STAGE/'logs').mkdir(exist_ok=True)
    atomic(STAGE/'queue.json',dict(status='running',phase='role_factorial',total=288,training_started=False))
    (STAGE/'research/research-state.yaml').write_text('phase: role_factorial\ntraining_started: false\nprogress_source: ../queue.json\n',encoding='utf-8')
    try:
        for seed in p['training_seeds']:
            progress=STAGE/'progress'/f'seed_{seed}.json'
            if progress.exists() and read(progress)['status']=='complete':continue
            atomic(STAGE/'queue.json',dict(status='running',current_seed=seed,phase='role_factorial',total=288,training_started=False))
            with (STAGE/'logs'/f'seed_{seed}.out').open('a',encoding='utf-8') as out,(STAGE/'logs'/f'seed_{seed}.err').open('a',encoding='utf-8') as err:
                subprocess.run([sys.executable,'-X','utf8',str(Path(__file__).resolve()),'worker','--seed',str(seed)],cwd=ROOT,stdout=out,stderr=err,check=True)
        atomic(STAGE/'queue.json',dict(status='factorial_complete',total=288,training_started=False))
        analyze()
    except Exception as e:
        atomic(STAGE/'queue.json',dict(status='failed',error=repr(e),training_started=False));raise


def first_divergence(a,b):
    for i,(x,y) in enumerate(zip(a,b)):
        if x!=y:
            kind='task' if x[1:4]!=y[1:4] else 'machine' if x[4]!=y[4] else 'agv' if x[5]!=y[5] else 'time'
            return dict(index=i,kind=kind,baseline=x,intervention=y)
    return None if len(a)==len(b) else dict(index=min(len(a),len(b)),kind='trajectory_length')


def shadows(seed,rows):
    import candidate_policy_v32 as policy
    model,aa,norms,episode,refs=context(seed)
    torch,np,sa=model.torch,model.np,model.sa
    before={a:frozen.parameter_hash(v) for a,v in aa.items()}
    outputs=[]
    for row in rows:
        if row['mask'] not in (0,7):continue
        for role in ROLES:
            for snap in row['samples'][role]:
                f,m=aa['attention'][role]._feats_tensor(snap['features'],snap['mask']);valid=m[0]>0
                k=sa.CAND_PDR_K[role]; modes={}
                for actor_owner,norm_owner,nores in [('attention','attention',False),('attention','attention',True),('attention','original',False),('attention','original',True),('original','original',False),('original','attention',False)]:
                    a=aa[actor_owner][role]
                    n=sa.RunningNorm(len(snap['raw_state']));n.load_state_dict(norms[norm_owner][role])
                    state=n(np.asarray(snap['raw_state'],dtype=np.float32))
                    native=(actor_owner==norm_owner==row['owners'][role] and not nores)
                    if native:np.testing.assert_array_equal(state,np.asarray(snap['normalized_state'],dtype=np.float32))
                    with torch.no_grad():
                        raw,_=a.actor(torch.as_tensor(state)[None])
                        prior=policy.ORIGINAL_LOGITS(role,raw[:,:k],f,m,1.)
                        residual=torch.zeros_like(prior)
                        if actor_owner=='attention' and role!='agv' and not nores:residual=a.actor.residual(raw[:,k:],f,m)
                        scores=(prior+residual).masked_fill(m<=0,model.tm.MASKNEG)
                        if actor_owner=='attention':
                            lp=scores.log_softmax(-1)
                            lu=-(m>0).sum(-1,keepdim=True).to(scores.dtype).log()
                            scores=torch.logaddexp(lp+math.log(.95),lu+math.log(.05)).masked_fill(m<=0,model.tm.MASKNEG)
                        choice=int(scores.argmax(-1).item())
                        if native:
                            assert choice==snap['choice'],(seed,role,row['mask'],choice,snap['choice'])
                            np.testing.assert_array_equal(raw[0].numpy(),np.asarray(snap['actor_output'],dtype=np.float32))
                        adj=f[0,:,-1];deficit=float(adj[valid].max()-adj[choice])
                        span=lambda x:float(x[0,valid].max()-x[0,valid].min())
                        key=actor_owner+'/'+norm_owner+('/nores' if nores else '/native')
                        modes[key]=dict(choice=choice,adjustment_deficit=deficit,prior_span=span(prior),residual_span=span(residual),clip_fraction=float(np.mean(np.abs(state)>=7.99999)))
                outputs.append(dict(seed=seed,case_index=row['case_index'],instance=row['instance'],origin_mask=row['mask'],role=role,decision_call=snap['decision_call'],time=snap['time'],modes=modes))
    assert before=={a:frozen.parameter_hash(v) for a,v in aa.items()}
    atomic(STAGE/'shadows'/f'seed_{seed}.json',dict(status='complete',samples=len(outputs),rows=outputs,model_optimizer_unchanged=True,new_training_episodes=0))
    return outputs


def analyze():
    import statistics as st
    p=verify();allrows=[];allshadows=[];paths={}
    for seed in p['training_seeds']:
        rr=[]
        for ci,case in enumerate(p['cases']):
            for instance in p['instances']:
                for mask in range(8):
                    path=resultpath(seed,ci,instance,mask);row=read(path)
                    assert row['plan_sha256']==sha(STAGE/'plan.json') and row['done']
                    if mask in (0,7):assert row['v33_exact_replay']
                    rr.append(row);paths[path.relative_to(STAGE).as_posix()]=sha(path)
        progress=read(STAGE/'progress'/f'seed_{seed}.json')
        assert progress['status']=='complete' and progress['all_model_optimizer_values_unchanged']
        allrows.extend(rr)
        allshadows.extend(shadows(seed,rr))
    anchors=[]
    for seed in p['training_seeds']:
        for ci,case in enumerate(p['cases']):
            for instance in p['instances']:
                rr={r['mask']:r for r in allrows if r['training_seed']==seed and r['case_index']==ci and r['instance']==instance}
                assert len({r['workload_fingerprint'] for r in rr.values()})==1
                values={m:r['ttc'] for m,r in rr.items()}
                phi={}
                for i,role in enumerate(ROLES):
                    bit=1<<i;v=0.
                    for m in range(8):
                        if m&bit:continue
                        size=m.bit_count();weight=math.factorial(size)*math.factorial(2-size)/6
                        v+=weight*(values[m]-values[m|bit])
                    phi[role]=v
                assert abs(sum(phi.values())-(values[0]-values[7]))<1e-7
                interactions={}
                for m in (3,5,6,7):
                    interactions[str(m)]=sum((-1)**(m.bit_count()-sub.bit_count())*values[sub] for sub in range(8) if sub&m==sub)
                anchors.append(dict(seed=seed,case_index=ci,instance=instance,ttc_by_mask=values,benefit_shapley=phi,ttc_interactions=interactions,first_divergences={str(m):first_divergence(rr[0]['actions'],rr[m]['actions']) for m in (1,2,4,7)}))
    def aggregate(rr,an):
        means={str(m):st.mean(r['ttc'] for r in rr if r['mask']==m) for m in range(8)}
        return dict(mean_ttc=means,zero_vs_original_pct=100*(means['0']/means['7']-1),
            benefit_shapley={r:st.mean(a['benefit_shapley'][r] for a in an) for r in ROLES},
            single_swap_change_pct={r:100*(means[str(1<<i)]/means['0']-1) for i,r in enumerate(ROLES)},
            single_swap_wins={r:sum(a['ttc_by_mask'][1<<i]<a['ttc_by_mask'][0] for a in an) for i,r in enumerate(ROLES)},
            pair_count=len(an), metrics={str(m):{k:st.mean(r[k] for r in rr if r['mask']==m) for k in ('reward','makespan','mean_machine_idle','agv_wait','drop_wait')} for m in range(8)})
    summary=dict(status='complete',rollouts=len(allrows),anchors=len(anchors),source_seeds=p['training_seeds'],instances=p['instances'],scope='previously exposed diagnostic instances; not independent performance test',new_training_episodes=0,optimizer_steps=0,overall=aggregate(allrows,anchors),by_seed={},by_case={},shadow_summary={},model_replaced=False)
    for seed in p['training_seeds']:
        summary['by_seed'][str(seed)]=aggregate([r for r in allrows if r['training_seed']==seed],[a for a in anchors if a['seed']==seed])
    for ci in range(6):summary['by_case'][str(ci)]=aggregate([r for r in allrows if r['case_index']==ci],[a for a in anchors if a['case_index']==ci])
    for seed in p['training_seeds']:
        for role in ROLES:
            ss=[r for r in allshadows if r['seed']==seed and r['role']==role]
            key=f'{seed}/{role}';a='attention/attention/native';o='original/original/native'
            summary['shadow_summary'][key]=dict(samples=len(ss),attention_original_choice_difference=st.mean(s['modes'][a]['choice']!=s['modes'][o]['choice'] for s in ss),
                attention_RMS_swap_choice_change=st.mean(s['modes'][a]['choice']!=s['modes']['attention/original/native']['choice'] for s in ss),
                attention_residual_removal_choice_change=st.mean(s['modes'][a]['choice']!=s['modes']['attention/attention/nores']['choice'] for s in ss),
                original_RMS_swap_choice_change=st.mean(s['modes'][o]['choice']!=s['modes']['original/attention/native']['choice'] for s in ss),
                mean_attention_adjustment_deficit=st.mean(s['modes'][a]['adjustment_deficit'] for s in ss),mean_original_adjustment_deficit=st.mean(s['modes'][o]['adjustment_deficit'] for s in ss),
                attention_residual_larger_than_prior_rate=st.mean(s['modes'][a]['residual_span']>s['modes'][a]['prior_span'] for s in ss))
    atomic(STAGE/'result_manifest.json',dict(files=paths))
    atomic(STAGE/'attributions.json',dict(anchors=anchors))
    atomic(STAGE/'summary.json',summary)
    lines=['# 关闭AGV残差后的角色差距诊断（v34）','',f'完成{len(allrows)}次固定模型仿真；3个来源seed、6种故障工况、2个已打开实例、8种角色组合。不是新训练或独立确认。','', 'mask位：1任务、2机器、4AGV；置位表示换用原版策略及自己的归一化。候选AGV残差始终关闭。','', '| 原版角色 | 平均TTC |','|---|---:|']
    for m in range(8):lines.append('|'+(','.join(r for i,r in enumerate(ROLES) if m&(1<<i)) or '无：关闭AGV残差候选')+f'|{summary["overall"]["mean_ttc"][str(m)]:.2f}|')
    lines+=['','## 按来源seed归因','','| seed | 候选比原版TTC | 只换任务变化 | 只换机器变化 | 只换AGV变化 |','|---|---:|---:|---:|---:|']
    for seed,d in summary['by_seed'].items():lines.append(f'|{seed}|{d["zero_vs_original_pct"]:+.2f}%|{d["single_swap_change_pct"]["task"]:+.2f}%|{d["single_swap_change_pct"]["machine"]:+.2f}%|{d["single_swap_change_pct"]["agv"]:+.2f}%|')
    lines+=['','## Shapley归因（TTC绝对量）','','正值表示换成原版该角色对缩小候选到原版的差距有帮助，负值表示候选该角色在这些混合路径中平均更有利。三项之和等于候选TTC减原版TTC，不等于训练因果。','','| seed | 任务 | 机器 | AGV |','|---|---:|---:|---:|']
    for seed,d in summary['by_seed'].items():lines.append(f'|{seed}|'+ '|'.join(f'{d["benefit_shapley"][r]:+.2f}' for r in ROLES)+'|')
    lines+=['','## 同状态排序审计','','| seed/角色 | 样本 | 双方选择不同 | 候选换RMS改变选择 | 候选关闭角色残差改变选择 |','|---|---:|---:|---:|---:|']
    for key,d in summary['shadow_summary'].items():lines.append(f'|{key}|{d["samples"]}|{d["attention_original_choice_difference"]:.1%}|{d["attention_RMS_swap_choice_change"]:.1%}|{d["attention_residual_removal_choice_change"]:.1%}|')
    lines+=['','## 有效范围','','两端TTC、奖励、实例指纹均准确重放v33；全部模型、优化器、RMS保持不变。每个角色策略包先配套其自身归一化；离线交换RMS只用于排序敏感性。单一角色替换的收益不能直接当作训练修复收益。任务、机器、AGV的交互项与首处分歧均完整保存。','', '候选seed310选中第200回合，原版第300回合；311均第300回合；312候选第300回合、原版第200回合。选择/预算差异保留，不把差距直接归因于算法本身。3个已有短训来源seed，不代表正式2000回合模型。','', '未追加训练、未替换正式模型、未修改Lei。']
    report='\n'.join(lines)+'\n'
    output=ROOT.parent/'output/关闭残差后任务机器差距诊断-v34-2026-11-19.md';output.write_text(report,encoding='utf-8')
    (STAGE/'research/findings.md').write_text(report,encoding='utf-8')
    (STAGE/'research/research-state.yaml').write_text('phase: complete\ntraining_started: false\nsummary: ../summary.json\n',encoding='utf-8')
    with (STAGE/'research/research-log.md').open('a',encoding='utf-8') as f:f.write('\nCompleted all288 frozen rollouts, exact endpoint gates and common-state replay. No new training. All results retained.\n')
    atomic(STAGE/'queue.json',dict(status='complete',completed=288,total=288,training_started=False,report=str(output)))
    print(json.dumps({'status':'complete','overall':summary['overall']['mean_ttc'],'by_seed':{k:v['single_swap_change_pct'] for k,v in summary['by_seed'].items()}},ensure_ascii=False),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['register','worker','run','analyze']);ap.add_argument('--seed',type=int);ap.add_argument('--limit',type=int);a=ap.parse_args()
    if a.command=='register':register()
    elif a.command=='worker':worker(a.seed,a.limit)
    elif a.command=='run':run()
    else:analyze()
