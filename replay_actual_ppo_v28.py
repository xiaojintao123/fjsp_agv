"""Replay recorded training windows with non-mutating observation hooks.

Optimizer steps occur only on reconstructed copies of historical state. No new
training budget, production model edits, selection changes or new test instances.
Every completed replay must match the original numeric runtime exactly.
"""
from pathlib import Path
import argparse
import copy
import gc
import itertools
import json
import math
import os
import random
import statistics as st
import subprocess
import sys
import time

import audit_policy_credit_v27 as prior

ROOT=prior.ROOT
STAGE=ROOT/'experiments/actual_ppo_replay_20261117'
REPORT=ROOT.parent/'output/真实PPO更新重放与优化依据-v28-2026-11-17.md'
ROLES=('task','machine','agv')


def read(p):return prior.read(p)
def write(p,v):prior.write(p,v)
def sha(p):return prior.prior.c.sha(p)
def lines(p):return prior.lines(p)
def append(p,row):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a',encoding='utf8') as f:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')


def setup():
    prior.verify();assert read(prior.STAGE/'independent_review_20261117.json')['status']=='passed'
    inputs={};windows=[]
    for cell in ('pickup_prefix','literal'):
        for seed in (90,91,92):
            for phase,end,base in [('early',300,'experiments/eatp_short_training_20261111/training'),
                                   ('late',2000,'experiments/eatp_full_matched_20261112/training/main')]:
                folder=ROOT/base/cell/f'seed_{seed}'
                history=lines(folder/'history.jsonl')
                start_updates=next(x['updates'] for x in history if x['episode']==end-10)
                end_updates=next(x['updates'] for x in history if x['episode']==end)
                windows.append(dict(cell=cell,seed=seed,phase=phase,start_episode=end-10,end_episode=end,
                    source=str(folder),expected_update_cycles=end_updates-start_updates))
                for name in ('runtime_previous.pth','runtime_latest.pth','history.jsonl','updates.jsonl','validation.jsonl'):
                    p=folder/name;inputs[p.relative_to(ROOT).as_posix()]=sha(p)
    fixture=ROOT/'experiments/eatp_short_training_20261111/preflight/continuous/literal/seed_88110'
    for name in ('runtime_previous.pth','runtime_latest.pth','history.jsonl','updates.jsonl','validation.jsonl'):
        p=fixture/name;assert p.exists();inputs[p.relative_to(ROOT).as_posix()]=sha(p)
    p=dict(purpose='observe actual original PPO minibatch/Adam steps by exact historical replay on isolated copies',
        post_hoc=True,windows=windows,preflight=dict(cell='literal',seed=88110,phase='preflight',start_episode=4,end_episode=8,source=str(fixture)),
        replayed_recorded_training_episodes=120,replayed_recorded_validation_schedules=360,
        preflight_recorded_episode_replays=4,preflight_recorded_validations=4,
        new_training_episodes=0,original_optimizer_steps=0,
        copied_optimizer_steps='original recorded updates are executed on copies; counts are reported separately, not called zero',
        every_replay_gate='exact actors, critics, optimizer states, PopArt, noise, RMS, pending buffers, cycle and all RNG; all history/update metrics and validation rows',
        observer='wrap copied actor optimizer.step and original clip_grad_norm_; no reseeding, optimizer change or source modification',
        sample_positions_per_minibatch=32,sampling='deterministic evenly spaced positions, no RNG consumption',
        record=['actual preclip gradient norm','actual PPO clipping and KL proxy','actual parameter changes',
            'exact pre/post mean radial and tangential changes','pre/post decoded candidate choices',
            'original sampled-choice replay','joint task/AGV GAE and returns','observed EWT and idle reward terms'],
        reward_parts_limit='pending transitions already in start snapshot lack per-term records; mark unknown, never impute',
        caveats=['ten-episode windows only, not every historical update from1to2000',
            'same-minibatch decoded changes are diagnostic, not causal TTC gains',
            'no performance-based pruning or optimizer/architecture/public hyperparameter change',
            'EATP interpretations and local Lei definitions are still not author-confirmed'],
        all_original_sources_models_results_unchanged=True,worker_concurrency=1,script_sha256=sha(__file__),locked_inputs=inputs)
    if (STAGE/'plan.json').exists():assert read(STAGE/'plan.json')==p
    else:
        STAGE.mkdir(parents=True);write(STAGE/'plan.json',p);write(STAGE/'plan_lock.json',dict(sha256=sha(STAGE/'plan.json')))
        (STAGE/'source').mkdir();(STAGE/'source'/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    return p


def verify():
    prior.verify();p=read(STAGE/'plan.json')
    assert sha(STAGE/'plan.json')==read(STAGE/'plan_lock.json')['sha256']
    assert sha(__file__)==p['script_sha256']==sha(STAGE/'source'/Path(__file__).name)
    for name,h in p['locked_inputs'].items():assert sha(ROOT/name)==h,name
    return p


def corr(a,b,np):return float(np.corrcoef(a,b)[0,1]) if len(a)>1 and np.std(a)>0 and np.std(b)>0 else None


class Observer:
    def __init__(self,w,agents,dest,plan,start_pending):
        self.w=w;self.agents=agents;self.dest=dest;self.plan=plan
        self.np,self.torch=w.np,w.torch
        self.episode=0;self.update_id=0;self.role=None;self.context={};self.before_clip={};self.metrics=[];self.joint=[]
        self.pending_parts=[None]*start_pending;self.training=False;self.episode_parts=[]
        self.original_clip=w.torch.nn.utils.clip_grad_norm_;self.original_reward=w.tm.compute_reward
        self.original_steps={};self.parameter_ids={r:tuple(id(p) for p in a.actor.parameters()) for r,a in agents.items()}

    def install(self):
        observer=self
        def clip(parameters,*args,**kwargs):
            pp=list(parameters);value=observer.original_clip(pp,*args,**kwargs)
            role=observer.role
            if role is not None and tuple(id(p) for p in pp)==observer.parameter_ids[role]:observer.before_clip[role]=float(value)
            return value
        self.w.torch.nn.utils.clip_grad_norm_=clip
        def reward(env,ewt,idle):
            result=observer.original_reward(env,ewt,idle)
            if observer.training:
                reduction=float(ewt-result[1]);penalty=float(observer.w.tm.ALPHA_IDLE)*(result[2]-idle)/len(env.machines)
                assert abs(result[0]-(reduction-penalty))<=1e-7
                observer.episode_parts.append(dict(ewt_reduction=reduction,idle_penalty=penalty,reward=float(result[0])))
            return result
        self.w.tm.compute_reward=reward
        for role,a in self.agents.items():
            original=a.opt_actor.step;self.original_steps[role]=original
            def step(*args,_role=role,_agent=a,_original=original,**kwargs):
                frame=sys._getframe(1)
                assert frame.f_code is self.w.tm.PPOAgent.update.__code__ and frame.f_locals['self'] is _agent
                return observer.actor_step(_role,_agent,_original,frame.f_locals,args,kwargs)
            a.opt_actor.step=step

    def uninstall(self):
        self.w.torch.nn.utils.clip_grad_norm_=self.original_clip;self.w.tm.compute_reward=self.original_reward
        for role,a in self.agents.items():a.opt_actor.step=self.original_steps[role]

    def begin(self,role,buffer,episode,update_id):
        self.role=role;self.episode=episode;self.update_id=update_id
        assert len(buffer)==len(self.pending_parts)
        self.context[role]=dict(steps=0,buffer=buffer)

    def actor_step(self,role,agent,original,l,args,kwargs):
        np,torch=self.np,self.torch;ctx=self.context[role]
        assert self.role==role
        before=l['mean'].detach().clone();std=l['std'].detach()
        assert bool(torch.all(std==1)) and agent.actor.log_std is None
        pm=l['pm'].detach();active=pm>0;indices=l['mb'].detach();count=len(indices)
        if not ctx['steps']:
            lp_error=float((l['log_probs'].detach()-l['mb_old_lp'].detach())[active].abs().max()) if active.any() else 0.
            assert lp_error<=1e-4,(role,lp_error)
            b=ctx['buffer'];raw_adv,returns=self.w.tm.compute_gae(np.asarray(b.rewards),np.asarray(b.values),b.dones,agent.gamma,agent.gae_lambda)
            ctx.update(advantages=raw_adv,normalized_advantages=l['adv_t'].detach().numpy().copy(),returns=returns,
                rewards=np.asarray(b.rewards).copy(),dones=np.asarray(b.dones).copy(),behavior_logprob_error=lp_error)
        probes=np.unique(np.linspace(0,count-1,min(count,self.plan['sample_positions_per_minibatch']),dtype=int))
        # The probe positions follow the actual recorded random minibatch. No
        # random generator is sampled or reseeded by the observer.
        fdim=self.w.sa.CAND_FEAT_DIM[role];b=ctx['buffer']
        maxn=max(len(b.cands[int(indices[int(j)])]) for j in probes)
        ff=np.zeros((len(probes),maxn,fdim),dtype=np.float32);mm=np.zeros((len(probes),maxn),dtype=np.float32)
        real_active=np.zeros(len(probes),dtype=bool);stored=[]
        for k,j in enumerate(probes):
            i=int(indices[int(j)]);cand=b.cands[i];n=len(cand);ff[k,:n]=cand
            mm[k,:n]=1. if b.cand_masks[i] is None else b.cand_masks[i]
            real_active[k]=bool(b.policy_masks[i]);stored.append(b.act_idx[i])
        feats=torch.as_tensor(ff);masks=torch.as_tensor(mm);probe=torch.as_tensor(probes,dtype=torch.long)
        with torch.no_grad():
            native_before=self.w.tm.select_candidate_indices(role,before[probe],feats,masks,agent.logit_scale)
            actual=self.w.tm.select_candidate_indices(role,l['actions'][indices[probe]],feats,masks,agent.logit_scale)
            np.testing.assert_array_equal(actual.numpy()[real_active],np.asarray(stored)[real_active])
        pp=list(agent.actor.parameters());old=[p.detach().clone() for p in pp]
        ratio=l['ratio'].detach();adv=l['mb_adv'].detach();logratio=l['log_probs'].detach()-l['mb_old_lp'].detach()
        clip_count=int((((ratio<1-agent.clip_eps)|(ratio>1+agent.clip_eps))&active).sum())
        kl=float(((ratio-1)-logratio)[active].sum()) if active.any() else 0.
        result=original(*args,**kwargs)
        with torch.no_grad():
            after,_=agent.actor(l['mb_states']);after=after.detach()
            native_after=self.w.tm.select_candidate_indices(role,after[probe],feats,masks,agent.logit_scale)
            delta=after-before;norm=before.norm(dim=-1).clamp_min(1e-12);unit=before/norm[:,None]
            radial=(delta*unit).sum(-1)
            energy=float(delta[active].double().square().sum());rad_energy=float(radial[active].double().square().sum())
            param_sq=sum(float((p.detach()-o).double().square().sum()) for p,o in zip(pp,old))
            nonforced=real_active&((mm>0).sum(-1)>1)
            changed=(native_after.numpy()!=native_before.numpy())&nonforced
            raw_advs=adv[active]
            row=dict(episode=self.episode,update=self.update_id,role=role,epoch=int(l['_']),minibatch_offset=int(l['start']),
                batch_rows=count,active_rows=int(active.sum()),preclip_gradient_norm=self.before_clip[role],
                parameter_gradient_clipped=self.before_clip[role]>1.,PPO_ratio_clipped_rows=clip_count,
                approximate_KL_sum=kl,actor_loss=float(l['actor_loss'].detach()),critic_loss=float(l['critic_loss'].detach()),
                advantage_mean=float(raw_advs.mean()) if len(raw_advs) else None,parameter_step_l2=math.sqrt(param_sq),
                output_delta_energy=energy,output_radial_energy=rad_energy,output_radial_change_sum=float(radial[active].sum()),
                output_outward_rows=int(((radial>0)&active).sum()),mean_norm_before_sum=float(norm[active].sum()),
                mean_norm_after_sum=float(after.norm(dim=-1)[active].sum()),
                nonforced_probes=int(nonforced.sum()),mean_choice_changed_probes=int(changed.sum()),
                sampled_choice_replay_verified=True,learning_rate=float(agent.opt_actor.param_groups[0]['lr']))
        self.metrics.append(row);ctx['steps']+=1
        append(self.dest/'minibatches.jsonl',row)
        return result

    def finish(self,role):
        self.role=None
        if role=='agv':
            np=self.np;task=self.context['task'];agv=self.context['agv'];machine=self.context['machine']
            for key in ('rewards','dones','returns'):np.testing.assert_array_equal(task[key],agv[key]);np.testing.assert_array_equal(task[key],machine[key])
            known=[x for x in self.pending_parts if x is not None]
            row=dict(episode=self.episode,update=self.update_id,rows=len(task['advantages']),
                task_AGV_advantage_correlation=corr(task['advantages'],agv['advantages'],np),
                task_AGV_normalized_advantage_sign_disagreement=float(np.mean((task['normalized_advantages']>0)!=(agv['normalized_advantages']>0))),
                shared_rewards_dones_returns_exact=True,known_reward_terms=len(known),unknown_reward_terms=len(self.pending_parts)-len(known),
                observed_EWT_reduction_sum=sum(x['ewt_reduction'] for x in known),observed_idle_penalty_sum=sum(x['idle_penalty'] for x in known),
                observed_idle_absolute_share=sum(abs(x['idle_penalty']) for x in known)/max(1e-12,sum(abs(x['idle_penalty'])+abs(x['ewt_reduction']) for x in known)),
                actor_steps={r:self.context[r]['steps'] for r in ROLES})
            self.joint.append(row);append(self.dest/'joint_updates.jsonl',row)
            self.context.clear();self.pending_parts=[]


def replay(spec,preflight=False):
    plan=verify();cell,seed,phase=spec['cell'],spec['seed'],spec['phase']
    dest=STAGE/('preflight' if preflight else 'replays')/cell/f'seed_{seed}'/phase
    if (dest/'results.json').exists():
        assert read(dest/'results.json')['numeric_replay_bitwise_equal'];return
    dest.mkdir(parents=True,exist_ok=True)
    # Preserve any previous failed attempt in-place; never silently splice traces.
    for name in ('minibatches.jsonl','joint_updates.jsonl','replayed_history.jsonl'):
        file=dest/name
        if file.exists():file.rename(dest/f'{name}.attempt_{time.time_ns()}')
    import train_eatp_full_main_v25 as full
    w=full.old if phase in ('early','preflight') else full
    torch,np,sa,tm=w.torch,w.np,w.sa,w.tm;torch.set_num_threads(1)
    from check_fault_factorial_v11 import equal
    source=Path(spec['source'])
    saved=torch.load(source/'runtime_previous.pth',map_location='cpu',weights_only=False)
    expected=torch.load(source/'runtime_latest.pth',map_location='cpu',weights_only=False)
    assert saved['episode']==spec['start_episode'] and expected['episode']==spec['end_episode']
    w.prepare(cell);w.configure('breakdown',saved['cycle']['case']);sa._NORMS.clear()
    dims=sa.get_state_dims();assert dims==saved['dims']
    agents={r:tm.PPOAgent(dims[r],sa.CAND_W_DIM[r],name=r) for r in ROLES}
    for role,a in agents.items():
        s=saved['agents'][role]
        for name in ('actor','critic','opt_actor','opt_critic'):getattr(a,name).load_state_dict(s[name])
        a.noise=s['noise'].copy();a.popart.rms.__dict__.update(copy.deepcopy(s['popart']));a.rew_rms.__dict__.update(copy.deepcopy(s['rew_rms']))
    buffers={r:tm.RolloutBuffer() for r in ROLES}
    for role in ROLES:buffers[role].__dict__.update(copy.deepcopy(saved['buffers'][role]))
    sa.load_state_norm(saved['norm'],expected_dims=dims)
    w.legacy.AUDIT_TOTALS.clear();w.legacy.AUDIT_TOTALS.update(saved['normalization_audit'])
    cycle=w.ProblemCycle('breakdown',seed);cycle.__dict__.clear();cycle.__dict__.update(copy.deepcopy(saved['cycle']))
    observer=Observer(w,agents,dest,plan,len(buffers['task']));observer.install()
    torch.set_rng_state(saved['torch_rng']);np.random.set_state(saved['numpy_rng']);random.setstate(saved['python_rng'])
    history={r['episode']:r for r in lines(source/'history.jsonl')}
    old_updates={r['episode']:r for r in lines(source/'updates.jsonl')};updates=saved['updates'];validation=None
    def publish(**kw):write(dest/'progress.json',dict(status='running',cell=cell,seed=seed,phase=phase,**kw))
    try:
        for ep in range(saved['episode'],expected['episode']):
            publish(episode=ep+1,replayed=ep-saved['episode'],total=expected['episode']-saved['episode'],stage='episode')
            w.prepare(cell,agents);tm.prepare_training_episode(agents,ep,2000)
            problem=dict(index=cycle.index,seed=cycle.problem_seed,case=dict(cycle.case))
            observer.episode=ep+1;observer.episode_parts=[];observer.training=True
            try:r=w.checked_episode(agents,cycle.case,cycle.problem_seed,training=True,collect=True)
            finally:observer.training=False
            assert len(observer.episode_parts)==len(r[2])
            observer.pending_parts.extend(observer.episode_parts)
            for role,buf in zip(ROLES,r[2:5]):buffers[role].extend(buf)
            if len(buffers['task'])>=w.config.MEMORY_SIZE:
                metrics={}
                for role,a in agents.items():
                    observer.begin(role,buffers[role],ep+1,updates+1)
                    metrics[role]=a.update(buffers[role]);observer.finish(role);buffers[role].clear()
                updates+=1;cycle.after_update()
                equal(dict(episode=ep+1,update=updates,metrics=metrics),old_updates[ep+1])
            row=dict(episode=ep+1,ttc=r[0],done=r[-1]['done'],decisions=r[1],updates=updates,problem=problem,
                lr=agents['task'].opt_actor.param_groups[0]['lr'],normalization_population=r[-1]['normalization_population'],
                machine_choices=r[-1]['machine_choices'],machine_ties=r[-1]['machine_ties'],tie_choices_changed=r[-1]['tie_choices_changed'])
            equal(row,history[ep+1]);append(dest/'replayed_history.jsonl',row)
            print(cell,seed,phase,'replayed',ep+1,'updates',updates,flush=True)
        record=saved['record'];end=expected['episode']
        publish(episode=end,stage='validation',validation_completed=0,validation_total=len(record['VALIDATION_CASES'])*len(record['VALIDATION_SEEDS']))
        validation=w.evaluate(agents,record['VALIDATION_SEEDS'],record['VALIDATION_CASES'],
            callback=lambda n:publish(episode=end,stage='validation',validation_completed=n,validation_total=len(record['VALIDATION_CASES'])*len(record['VALIDATION_SEEDS'])))
        old_val=next(r for r in lines(source/'validation.jsonl') if r['episode']==end)
        equal(validation['mean_ttc'],old_val['mean_ttc']);equal(validation['rows'],old_val['rows'])
        actual=dict(dims=dims,episode=end,updates=updates,norm=sa.state_norm_state_dict(),buffers={r:vars(b) for r,b in buffers.items()},
            normalization_audit=dict(w.legacy.AUDIT_TOTALS),torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate(),
            agents={r:dict(actor=a.actor.state_dict(),critic=a.critic.state_dict(),opt_actor=a.opt_actor.state_dict(),opt_critic=a.opt_critic.state_dict(),
                noise=a.noise,popart=vars(a.popart.rms),rew_rms=vars(a.rew_rms)) for r,a in agents.items()})
        for key in actual:equal(actual[key],expected[key])
        equal({k:v for k,v in vars(cycle).items() if k!='rng'},{k:v for k,v in expected['cycle'].items() if k!='rng'})
        assert cycle.rng.getstate()==expected['cycle']['rng'].getstate()
        observer.uninstall();verify()
        summaries=[]
        for role in ROLES:
            rr=[r for r in observer.metrics if r['role']==role];n=sum(r['active_rows'] for r in rr);energy=sum(r['output_delta_energy'] for r in rr);probes=sum(r['nonforced_probes'] for r in rr)
            summaries.append(dict(role=role,actual_copied_actor_steps=len(rr),active_minibatch_rows=n,
                gradient_clip_step_fraction=st.mean(r['parameter_gradient_clipped'] for r in rr),
                PPO_ratio_clipped_fraction=sum(r['PPO_ratio_clipped_rows'] for r in rr)/n,
                approximate_KL_mean=sum(r['approximate_KL_sum'] for r in rr)/n,
                actual_output_radial_energy_share=sum(r['output_radial_energy'] for r in rr)/energy if energy else None,
                outward_state_fraction=sum(r['output_outward_rows'] for r in rr)/n,
                output_norm_change_per_active_row=(sum(r['mean_norm_after_sum'] for r in rr)-sum(r['mean_norm_before_sum'] for r in rr))/n,
                nonforced_probes=probes,decoded_mean_choice_change_fraction=sum(r['mean_choice_changed_probes'] for r in rr)/probes if probes else None))
        result=dict(status='complete',numeric_replay_bitwise_equal=True,cell=cell,seed=seed,phase=phase,start_episode=saved['episode'],end_episode=end,
            recorded_training_episodes_replayed=end-saved['episode'],new_training_episodes=0,original_optimizer_steps=0,
            copied_update_cycles=updates-saved['updates'],copied_actor_optimizer_steps=len(observer.metrics),
            recorded_validation_schedules_replayed=len(validation['rows']),actor_minibatch_summaries=summaries,
            joint_update_records=observer.joint,all_history_and_update_metrics_exact=True,validation_exact=True,
            source_previous_sha256=sha(source/'runtime_previous.pth'),source_final_sha256=sha(source/'runtime_latest.pth'),
            scope='actual historical update observation on reconstructed copies; no optimized model or new superiority claim')
        write(dest/'results.json',result);write(dest/'progress.json',dict(status='complete',episode=end,phase=phase,cell=cell,seed=seed))
    except BaseException as error:
        observer.uninstall();write(dest/'progress.json',dict(status='failed',cell=cell,seed=seed,phase=phase,error=str(error)));raise


def report():
    p=verify();rr=[read(STAGE/'replays'/s['cell']/f'seed_{s["seed"]}'/s['phase']/'results.json') for s in p['windows']]
    assert all(r['numeric_replay_bitwise_equal'] for r in rr)
    assert sum(r['recorded_training_episodes_replayed'] for r in rr)==120 and sum(r['recorded_validation_schedules_replayed'] for r in rr)==360
    result=dict(status='complete',windows=rr,numeric_replay_windows=12,recorded_training_episodes_replayed=120,
        recorded_validation_schedules_replayed=360,new_training_episodes=0,original_optimizer_steps=0,
        copied_actor_optimizer_steps=sum(r['copied_actor_optimizer_steps'] for r in rr),all_original_artifacts_preserved=True)
    write(STAGE/'results.json',result)
    text=['# 真实PPO更新重放（v28）','','在副本中重放已发生的训练片段；没有新增训练预算，没有覆盖原模型或改变排名。不是零优化器计算：副本执行原有更新，其数量单独记录，原模型优化器步数为0。',
        '', '12个窗口：两种EATP语义×三个seed×早期291–300/末期1991–2000。重放120个已记录训练回合、360个已有验证排程，预检另重放4个训练回合和4个验证排程。每个窗口都要求actor、critic、优化器矩、PopArt、噪声、RMS、缓冲区、问题循环和全部RNG与原终点逐位相同，同时重放原历史和更新指标。',
        '', '|语义/seed/时期/角色|实际副本actor步数|梯度裁剪比例|PPO ratio越界比例|实际输出径向能量占比|探测候选选择变化|', '|---|---:|---:|---:|---:|---:|']
    for r in rr:
        for s in r['actor_minibatch_summaries']:
            text.append(f'|{r["cell"]}/{r["seed"]}/{r["phase"]}/{s["role"]}|{s["actual_copied_actor_steps"]}|{s["gradient_clip_step_fraction"]:.2%}|{s["PPO_ratio_clipped_fraction"]:.2%}|{s["actual_output_radial_energy_share"]:.2%}|{s["decoded_mean_choice_change_fraction"]:.2%}|')
    text+=['','径向能量包含增幅和缩幅。选择变化仅在实际小批量中固定抽取的位置上观察，不能直接当作TTC收益；重复复用的训练样本不是独立统计样本。完整每步、每次更新的联合优势及已观察奖励分项在实验目录保存。起始缓存已有的奖励分项未保存，明确标为未知，不进行填补。',
        '', '本报告提供真实更新证据；没有根据这些诊断自动改变σ、MS、奖励、模型结构或比较算法，也没有据此宣布优化成功。']
    REPORT.write_text('\n'.join(text)+'\n',encoding='utf8')
    write(STAGE/'completion_audit.json',dict(status='passed',windows=12,numeric_endpoints_exact=True,report=str(REPORT),sha256=sha(REPORT)))


def run():
    p=setup();logs=STAGE/'logs';logs.mkdir(exist_ok=True);state=dict(status='running',controller_pid=os.getpid(),started=time.time());wake=None
    jobs=[dict(p['preflight'],preflight=True)]+[dict(w,preflight=False) for w in p['windows']]
    try:
        if os.name=='nt':
            import ctypes
            wake=ctypes.WinDLL('kernel32',use_last_error=True).SetThreadExecutionState;wake.argtypes=[ctypes.c_uint32];wake.restype=ctypes.c_uint32;wake(0x80000001)
        for i,s in enumerate(jobs):
            mode='preflight' if s['preflight'] else 'replay';name=f'{mode}_{s["cell"]}_{s["seed"]}_{s["phase"]}'
            state.update(job=name,completed_jobs=i,total_jobs=13,updated=time.time());write(STAGE/'pipeline_status.json',state)
            receipt=STAGE/('preflight' if s['preflight'] else 'replays')/s['cell']/f'seed_{s["seed"]}'/s['phase']/'results.json'
            if receipt.exists() and read(receipt)['numeric_replay_bitwise_equal']:continue
            stamp=time.time_ns();out=logs/f'{name}_{stamp}.out.log';err=logs/f'{name}_{stamp}.err.log'
            args=[sys.executable,'-X','utf8','-u',str(Path(__file__).resolve()),mode,'--cell',s['cell'],'--seed',str(s['seed']),'--phase',s['phase']]
            with out.open('wb') as stdout,err.open('wb') as stderr:
                child=subprocess.Popen(args,cwd=ROOT,stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                state.update(child_pid=child.pid,stdout=str(out),stderr=str(err));write(STAGE/'pipeline_status.json',state)
                while child.poll() is None:state.update(updated=time.time());write(STAGE/'pipeline_status.json',state);time.sleep(3)
            assert child.returncode==0,f'Replay failed; see {err}'
            assert read(receipt)['numeric_replay_bitwise_equal']
        report();state.update(status='complete',completed_jobs=13,child_pid=None,finished=time.time());write(STAGE/'pipeline_status.json',state)
    except BaseException as error:state.update(status='failed',error=str(error),finished=time.time());write(STAGE/'pipeline_status.json',state);raise
    finally:
        if wake:wake(0x80000000)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['setup','preflight','replay','report','run']);p.add_argument('--cell',choices=['literal','pickup_prefix']);p.add_argument('--seed',type=int);p.add_argument('--phase',choices=['early','late','preflight']);a=p.parse_args()
    if a.mode=='preflight':replay(verify()['preflight'],True)
    elif a.mode=='replay':replay(next(s for s in verify()['windows'] if s['cell']==a.cell and s['seed']==a.seed and s['phase']==a.phase))
    else:globals()[a.mode]()
