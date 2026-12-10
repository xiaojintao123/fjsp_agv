"""Exact historical candidate PPO replay with observation-only machine hooks.

Updates execute on isolated reconstructions. This is not new training or a
performance intervention. Original runtime, models, and histories stay immutable.
"""
import argparse
import copy
import ctypes
import gzip
import json
import math
import os
import statistics as st
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import machine_sequence_v39 as prior
import train_candidate_v32 as driver

ROOT=prior.ROOT
STAGE=ROOT/'experiments/machine_ppo_audit_20261120'
read,sha,atomic=prior.read,prior.sha,prior.atomic
SEEDS=(310,312,311)


def source(seed):return ROOT/'experiments/candidate_improvement_20261118/training/attention'/f'seed_{seed}'
def lines(path):return [json.loads(s) for s in Path(path).read_text(encoding='utf8').splitlines() if s.strip()]


def register():
    prior.verify();assert read(prior.STAGE/'completion_review.json')['status']=='verified_complete'
    assert not (STAGE/'plan.json').exists()
    locked={};windows=[]
    for seed in SEEDS:
        folder=source(seed)
        for name in ('runtime_previous.pth','runtime_latest.pth','history.jsonl','updates.jsonl','validation.jsonl'):
            path=folder/name;locked[path.relative_to(ROOT).as_posix()]=sha(path)
        history=lines(folder/'history.jsonl')
        start=next(r['updates'] for r in history if r['episode']==290)
        end=next(r['updates'] for r in history if r['episode']==300)
        windows.append(dict(seed=seed,start=290,end=300,expected_update_cycles=end-start))
    names=['machine_ppo_audit_v40.py','live_machine_ppo_audit_v40.py']
    (STAGE/'source').mkdir(parents=True)
    for name in names:(STAGE/'source'/name).write_bytes((ROOT/name).read_bytes())
    p=dict(client_date='2026-11-20',purpose='audit actual machine PPO advantage, Adam direction and executed ranking by exact candidate historical replay',
        windows=windows,priority_sources=[310,312],bridge_source=311,source_inputs=locked,
        source_sha256={n:sha(ROOT/n) for n in names},v39_plan_sha256=sha(prior.STAGE/'plan.json'),v39_review_sha256=sha(prior.STAGE/'completion_review.json'),
        replayed_recorded_training_episodes=30,replayed_recorded_validation_schedules=36,new_training_episodes=0,
        optimization='reproduce all original task/machine/AGV Adam steps on isolated copies only; count copied steps explicitly',
        controls='history, each full update metric, validation rows, final actor/critic/Adam/PopArt/noise/RMS/buffers/cycle/all RNG must exactly match saved300 endpoint',
        sampling='all actual minibatch rows for aggregates;32 evenly spaced minibatch positions for detailed rows, no random draw/no outcome filtering',
        strata='active nonforced machine decisions by feasible/normalization count; SDPT and SCTM strict-max sets disjoint defines conflict; all negative and zero findings retained',
        metrics=['exact behavior log probability and masks','independently reconstructed GAE/PopArt/standardized advantage',
            'preclip group gradients and actual parameter change','advantage-weighted chosen probability delta','positive/negative advantage directional agreement',
            'minibatch PPO surrogate and entropy before/after','full/rule-only/residual-only choice/probability changes on identical saved inputs',
            'whole scheduled update probability and choice changes','raw weight direction versus scale drift','joint role advantage correlation'],
        component_probe='old prior+old residual, new prior+old residual, old prior+new residual, new prior+new residual; score-only diagnostics, not four training arms',
        inputs='saved normalized on-policy inputs remain fixed for each update probe; historical RMS collection and AGV residual remain exactly as original training',
        captures='retain each actual machine update input buffer, machine actor/critic/Adam/PopArt/noise, RNG, joint raw advantages and post-machine state for later controlled offline work',
        preflight='entire source310 historical window must exactly match before starting312/311; retained among3 formal windows, no extra replay budget',
        limits=['final300 training window, while v39 source310 uses selected200; no claim of exact200 learning history',
            'historical attention training has AGV residual ON, unlike v39 frozen diagnosis OFF; cannot transfer v39 TTC labels to cached actions',
            'same-minibatch probability direction need not agree with every individual advantage because of shared parameters, Adam, entropy and clipping',
            'eight epochs reuse observations; minibatch exposures are not independent sample counts','no new TTC efficacy test or model promotion',
            'keep public reward/MS/sigma/environment and local Lei unchanged'],
        formal_model_optimizer_steps=0,formal_models_replaced=False,automatic_training=False)
    atomic(STAGE/'plan.json',p);atomic(STAGE/'plan_lock.json',dict(sha256=sha(STAGE/'plan.json')))
    research=STAGE/'research';research.mkdir()
    text='''# v40 机器头真实PPO更新审计\n\n重放注意力候选310、312、311的第291..300历史训练回合，每来源三次已记录MUC更新，随后重放第300回合12条既有验证。源310全窗口作为预检并复用，共30个已记录训练回合、36条已有验证；没有增加正式训练预算。副本执行原actor/critic/Adam步骤，明确统计，不能称零优化器计算。\n\n所有旧history、update指标、validation逐行精确相同，终点actor/critic/optimizer/PopArt/noise/RMS/pending buffers/cycle/所有RNG必须逐位相同，才接受观察器结果。所有源文件和原始模型锁hash，记录每个machine更新前后及完整缓存，便于以后受控回放。\n\n在实际opt_actor.step前后只读观察相同小批量。全部行用于汇总，每批32个均匀位置保存详情，不耗RNG。核对原生logp、掩码、独立GAE/PopArt/标准化优势。按有效/归一化候选数、SDPT与SCTM最大集合是否不相交分层，报告正负优势希望提高/降低已采样动作概率时的实际变化、PPO surrogate/熵、规则/残差部件的排序和概率变化、组梯度及实际参数位移。\n\n部件2x2是同输入影子打分，不是新增训练方法。全更新前后也比较完整缓存，联合task/AGV优势只作信用分配描述。个别动作逆优势变化不能单独判bug，须同时看共享参数干扰、Adam、熵、裁剪和总体目标。\n\n这里是末300训练分布：历史AGV残差开启、原RMS按原训练收集；v39诊断AGV残差关闭且310 selected200。明确二者差异，禁止把v39冻结TTC结果当作实际缓存动作的优势标签，不冒充对selected200的历史复现。\n\n不改变公开状态/奖励/MS1/sigma、训练代码、Lei、正式模型或选模；本轮不启动新短训。有限隔离控制器，310预检后两个独立进程并行312/311，网页只读。\n'''
    (research/'protocol.md').write_text(text,encoding='utf8')
    (research/'research-state.yaml').write_text('phase: preregistered\nnew_training_started: false\n',encoding='utf8')
    (research/'research-log.md').write_text('# Log\n\nLocked exact historical replay and all strata/metrics before inspecting machine update outcomes.\n',encoding='utf8')
    (research/'findings.md').write_text('# Findings\n\nPending actual replay; no actual update inference from static gradient magnitudes.\n',encoding='utf8')
    subprocess.run(['git','init','--quiet',str(STAGE)],check=True)
    subprocess.run(['git','-C',str(STAGE),'add','plan.json','plan_lock.json','source','research'],check=True)
    subprocess.run(['git','-C',str(STAGE),'commit','--quiet','-m','research(protocol): exact candidate PPO advantage and ranking replay'],check=True)
    print('registered',sha(STAGE/'plan.json'),flush=True)


def verify():
    prior.verify();p=read(STAGE/'plan.json')
    assert sha(STAGE/'plan.json')==read(STAGE/'plan_lock.json')['sha256']
    assert sha(prior.STAGE/'plan.json')==p['v39_plan_sha256'] and sha(prior.STAGE/'completion_review.json')==p['v39_review_sha256']
    for name,digest in p['source_inputs'].items():assert sha(ROOT/name)==digest,name
    for name,digest in p['source_sha256'].items():assert sha(ROOT/name)==sha(STAGE/'source'/name)==digest,name
    return p


def mixed(torch,scores,mask):
    valid=mask>0
    lp=torch.log_softmax(scores.masked_fill(~valid,-1e9),-1)
    out=torch.logaddexp(lp+math.log1p(-.05),-valid.sum(-1,keepdim=True).to(scores.dtype).log()+math.log(.05))
    return out.masked_fill(~valid,-1e9)


def tensors(w,buffer):
    np,torch=w.np,w.torch
    n=len(buffer);size=max(len(f) for f in buffer.cands)
    features=np.zeros((n,size,4),dtype=np.float32);mask=np.zeros((n,size),dtype=np.float32)
    for i,f in enumerate(buffer.cands):
        features[i,:len(f)]=f
        mask[i,:len(f)]=1. if buffer.cand_masks[i] is None else buffer.cand_masks[i]
    return torch.as_tensor(np.asarray(buffer.states),dtype=torch.float32),torch.as_tensor(features),torch.as_tensor(mask),torch.as_tensor(buffer.act_idx,dtype=torch.long)


def components(w,agent,states,features,mask,raw=None):
    import candidate_policy_v32 as policy
    with w.torch.no_grad():
        if raw is None:raw=agent.actor(states)[0]
        raw=raw.detach().clone()
        prior=policy.ORIGINAL_LOGITS('machine',raw[:,:3],features,mask,1.)
        residual=agent.actor.residual(raw[:,3:],features,mask)
        return dict(raw=raw,prior=prior.detach().clone(),residual=residual.detach().clone())


def transition(w,before,after,features,mask,actions,adv,policy_mask,oldlp,clip,entropy_coef):
    torch,np=w.torch,w.np
    combos={
        'before':(before['prior'],before['residual']),
        'rule_only':(after['prior'],before['residual']),
        'residual_only':(before['prior'],after['residual']),
        'after':(after['prior'],after['residual'])}
    out={}
    for key,(p,r) in combos.items():
        dist=torch.distributions.Categorical(logits=mixed(torch,p+r,mask))
        out[key]=dict(logp=dist.log_prob(actions),p=dist.probs.gather(1,actions[:,None]).squeeze(1),
            greedy=dist.probs.argmax(-1),entropy=dist.entropy())
    feasible=(mask>0).sum(-1);normal=(mask!=0).sum(-1);active=policy_mask>0;effective=active&(feasible>1)
    pdr=features[:,:,:3];valid=mask>0
    maxpt=pdr[:,:,1].masked_fill(~valid,-torch.inf).max(-1,keepdim=True).values
    maxct=pdr[:,:,2].masked_fill(~valid,-torch.inf).max(-1,keepdim=True).values
    bestpt=valid&(pdr[:,:,1]>=maxpt-1e-7);bestct=valid&(pdr[:,:,2]>=maxct-1e-7)
    conflict=~(bestpt&bestct).any(-1)
    sampled_pt=bestpt.gather(1,actions[:,None]).squeeze(1);sampled_ct=bestct.gather(1,actions[:,None]).squeeze(1)
    oldprior=before['prior'].argmax(-1);newprior=after['prior'].argmax(-1)
    rawdiff=after['raw'][:,:3]-before['raw'][:,:3]
    denom=before['raw'][:,:3].square().sum(-1).clamp_min(1e-20)
    radial=(rawdiff*before['raw'][:,:3]).sum(-1,keepdim=True)/denom[:,None]*before['raw'][:,:3]
    per=dict(feasible=feasible,normalization=normal,active=active,effective=effective,conflict=conflict,
        advantage=adv,sampled_PT_best=sampled_pt,sampled_CT_best=sampled_ct,
        before_greedy=out['before']['greedy'],after_greedy=out['after']['greedy'],sampled=actions,
        full_choice_changed=out['before']['greedy']!=out['after']['greedy'],prior_choice_changed=oldprior!=newprior,
        rule_only_choice_changed=out['before']['greedy']!=out['rule_only']['greedy'],residual_only_choice_changed=out['before']['greedy']!=out['residual_only']['greedy'],
        raw_delta_energy=rawdiff.square().sum(-1),raw_radial_energy=radial.square().sum(-1))
    for key in ('after','rule_only','residual_only'):
        per[f'{key}_p_delta']=out[key]['p']-out['before']['p']
        per[f'{key}_adv_p_delta']=adv*per[f'{key}_p_delta']
        per[f'{key}_aligned']=(per[f'{key}_adv_p_delta']>1e-10)
        per[f'{key}_opposed']=(per[f'{key}_adv_p_delta']<-1e-10)
    ratio=(out['before']['logp']-oldlp).exp()
    per['PPO_clipped']=((adv>0)&(ratio>1+clip))|((adv<0)&(ratio<1-clip))
    objective={}
    for key in ('before','after'):
        ratio=(out[key]['logp']-oldlp).exp()
        surrogate=(torch.minimum(ratio*adv,ratio.clamp(1-clip,1+clip)*adv)*policy_mask).sum()/policy_mask.sum().clamp_min(1.)
        objective[key]=float(surrogate+entropy_coef*out[key]['entropy'].mean())
    arrays={k:v.detach().cpu().numpy() for k,v in per.items()}
    groups={'all_effective':effective,'positive_adv':effective&(adv>0),'negative_adv':effective&(adv<0),
        'SDPT_SCTM_conflict':effective&conflict,'conflict_sampled_SDPT':effective&conflict&sampled_pt,'conflict_sampled_SCTM':effective&conflict&sampled_ct}
    for nf,nn in sorted(set(zip(feasible[effective].tolist(),normal[effective].tolist()))):
        groups[f'{nf}/{nn}']=effective&(feasible==nf)&(normal==nn)
        groups[f'{nf}/{nn}_conflict']=groups[f'{nf}/{nn}']&conflict
    metrics={}
    for key,take in groups.items():
        take=take.cpu().numpy();n=int(take.sum())
        if not n:continue
        sums={k:float(v[take].sum()) for k,v in arrays.items() if k not in ('feasible','normalization','before_greedy','after_greedy','sampled')}
        metrics[key]=dict(rows=n,sums=sums)
    sample=np.linspace(0,len(actions)-1,min(32,len(actions)),dtype=int)
    details=[dict(position=int(i),**{k:(bool(v[i]) if v.dtype==np.bool_ else float(v[i])) for k,v in arrays.items()}) for i in sample]
    return dict(groups=metrics,objective=objective,details=details,
        old_logp=out['before']['logp'].detach(),active_rows=int(active.sum()),effective_rows=int(effective.sum()))


class Observer:
    def __init__(self,w,agents,dest,seed):
        self.w,self.agents,self.dest,self.seed=w,agents,dest,seed
        self.agent=agents['machine'];self.total_steps=0;self.updates=[];self.clip_info={}

    def install(self):
        w=self.w;self.old_step=self.agent.opt_actor.step;self.old_clip=w.torch.nn.utils.clip_grad_norm_
        self.actor_ids=tuple(id(p) for p in self.agent.actor.parameters())
        def clip(parameters,*args,**kwargs):
            params=list(parameters)
            if tuple(id(p) for p in params)==self.actor_ids:
                groups=defaultdict(float)
                for name,p in self.agent.actor.named_parameters():
                    if p.grad is not None:groups[name.split('.')[0]]+=float(p.grad.detach().double().square().sum())
                self.clip_info=dict(group_preclip_gradient_norm={k:math.sqrt(v) for k,v in groups.items()})
            value=self.old_clip(params,*args,**kwargs)
            if tuple(id(p) for p in params)==self.actor_ids:self.clip_info['preclip_norm']=float(value)
            return value
        def step(*args,**kwargs):
            frame=sys._getframe(1);loc=frame.f_locals
            assert loc['self'] is self.agent and frame.f_code is self.agent.update.__func__.__code__
            return self.observe_step(loc,args,kwargs)
        w.torch.nn.utils.clip_grad_norm_=clip;self.agent.opt_actor.step=step

    def uninstall(self):
        self.w.torch.nn.utils.clip_grad_norm_=self.old_clip;self.agent.opt_actor.step=self.old_step

    def begin(self,buffers,episode,update):
        self.buffer=buffers['machine'];self.episode,self.update_id=episode,update;self.steps=[]
        w,torch,np=self.w,self.w.torch,self.w.np
        self.tensor=tensors(w,self.buffer)
        self.pre_components=components(w,self.agent,*self.tensor[:3])
        self.joint={}
        for role,b in buffers.items():
            assert b.rewards==self.buffer.rewards and b.dones==self.buffer.dones
            self.joint[role]=w.tm.compute_gae(b.rewards,b.values,b.dones,self.agents[role].gamma,self.agents[role].gae_lambda)[0]
        self.raw_adv=self.joint['machine']
        payload=dict(episode=episode,update=update,machine=copy.deepcopy(driver.capture(w,{'machine':self.agent})['agents']['machine']),
            norm=copy.deepcopy(w.sa.state_norm_state_dict()),buffer=copy.deepcopy(vars(self.buffer)),rng=driver.rng(w),joint_raw_advantages=self.joint,
            plan_sha256=sha(STAGE/'plan.json'))
        self.dest.mkdir(parents=True,exist_ok=True);torch.save(payload,self.dest/f'update_{update}_input.pth')
        self.standard_adv=None

    def observe_step(self,loc,args,kwargs):
        w,torch=self.w,self.w.torch;agent=self.agent
        states=loc['mb_states'];idx=loc['mb'];features=loc['feats_t'][idx];mask=loc['mask_t'][idx]
        actions=loc['act_idx'][idx];adv=loc['mb_adv'].detach();pm=loc['pm'].detach();oldlp=loc['mb_old_lp'].detach()
        if self.standard_adv is None:
            allpm=loc['policy_masks'];raw=torch.as_tensor(self.raw_adv/float(loc['scale']),dtype=torch.float32)
            expected=w.tm.standardize_advantages(raw,allpm,active_only=w.config.MACHINE_ACTIVE_ADV_NORM)
            torch.testing.assert_close(expected,loc['adv_t'],rtol=0,atol=2e-6)
            self.standard_adv=loc['adv_t'].detach().clone()
        before=components(w,agent,states,features,mask,loc['mean'])
        params={k:p.detach().clone() for k,p in agent.actor.named_parameters()}
        result=self.old_step(*args,**kwargs)
        after=components(w,agent,states,features,mask)
        probe=transition(w,before,after,features,mask,actions,adv,pm,oldlp,agent.clip_eps,agent.entropy_coef)
        error=float((probe['old_logp']-loc['log_probs'].detach()).abs().max());assert error<2e-6,error
        del probe['old_logp']
        change=defaultdict(float)
        for name,p in agent.actor.named_parameters():change[name.split('.')[0]]+=float((p.detach()-params[name]).double().square().sum())
        self.total_steps+=1
        self.steps.append(dict(index=len(self.steps),behavior_logp_error=error,clip=copy.deepcopy(self.clip_info),
            group_parameter_step_norm={k:math.sqrt(v) for k,v in change.items()},**probe))
        return result

    def finish(self):
        w,agent=self.w,self.agent;states,features,mask,actions=self.tensor
        after=components(w,agent,states,features,mask)
        pm=w.torch.as_tensor(self.buffer.policy_masks,dtype=w.torch.float32)
        oldlp=w.torch.as_tensor(self.buffer.log_probs,dtype=w.torch.float32)
        whole=transition(w,self.pre_components,after,features,mask,actions,self.standard_adv,pm,oldlp,agent.clip_eps,agent.entropy_coef)
        active=pm>0;error=float((whole['old_logp'][active]-oldlp[active]).abs().max());assert error<1e-4,error
        del whole['old_logp']
        effective=(pm.numpy()>0)&((mask>0).sum(-1).numpy()>1)
        joint={}
        for role in ('task','agv'):
            a,b=self.joint['machine'][effective],self.joint[role][effective]
            joint[role]=dict(correlation=float(w.np.corrcoef(a,b)[0,1]) if a.std()>0 and b.std()>0 else None,
                sign_agreement=float(w.np.mean((a>0)==(b>0))))
        record=dict(status='complete',seed=self.seed,episode=self.episode,update=self.update_id,buffer_rows=len(self.buffer),
            copied_machine_actor_steps=len(self.steps),cached_behavior_logp_max_error=error,actual_standardized_advantage_reconstructed=True,
            joint_raw_advantage=joint,whole_update=whole,steps=self.steps,plan_sha256=sha(STAGE/'plan.json'))
        path=self.dest/f'update_{self.update_id}.json.gz'
        with gzip.open(path,'wt',encoding='utf8',compresslevel=3) as f:json.dump(record,f,ensure_ascii=False,allow_nan=False)
        w.torch.save(copy.deepcopy(driver.capture(w,{'machine':agent})['agents']['machine']),self.dest/f'update_{self.update_id}_post.pth')
        self.updates.append(dict(update=self.update_id,episode=self.episode,path=str(path),sha256=sha(path),
            buffer_rows=len(self.buffer),copied_machine_actor_steps=len(self.steps)))


def worker(seed):
    from check_candidate_v32 import equal
    p=verify();window=next(s for s in p['windows'] if s['seed']==seed)
    original=source(seed);dest=STAGE/'replays'/f'seed_{seed}'
    w,agents,cycle,episode,prepare=driver.setup('attention',seed);torch,np,tm=w.torch,w.np,w.tm
    start=torch.load(original/'runtime_previous.pth',map_location='cpu',weights_only=False)
    end=torch.load(original/'runtime_latest.pth',map_location='cpu',weights_only=False)
    assert start['episode']==290 and end['episode']==300
    driver.restore(w,agents,start);cycle.__dict__.clear();cycle.__dict__.update(start['cycle'])
    buffers={r:tm.RolloutBuffer() for r in agents}
    for role,b in buffers.items():b.__dict__.update(start['buffers'][role])
    driver.restore_rng(w,start);updates=start['updates'];copied_all_steps=0
    history={r['episode']:r for r in lines(original/'history.jsonl')};old_updates={r['episode']:r for r in lines(original/'updates.jsonl')}
    observer=Observer(w,agents,dest,seed);observer.install()
    def publish(ep,phase='historical_training',n=0):
        atomic(STAGE/'progress'/f'seed_{seed}.json',dict(status='running',episode=ep,start=290,end=300,completed=ep-290,total=10,
            phase=phase,validation_completed=n,validation_total=12,copied_machine_actor_steps=observer.total_steps,completed_update_cycles=len(observer.updates)))
    try:
        for ep in range(290,300):
            prepare();tm.prepare_training_episode(agents,ep,2000)
            problem=dict(index=cycle.index,seed=cycle.problem_seed,case=dict(cycle.case))
            r=episode(agents,cycle.case,cycle.problem_seed,training=True,collect=True)
            for role,b in zip(agents,r[2:5]):buffers[role].extend(b)
            if len(buffers['task'])>=w.config.MEMORY_SIZE:
                metrics={}
                observer.begin(buffers,ep+1,updates+1)
                for role,a in agents.items():
                    copied_all_steps+=a.update_epochs*math.ceil(len(buffers[role])/tm.BATCH_SIZE)
                    metrics[role]=a.update(buffers[role])
                    if role=='machine':observer.finish()
                    buffers[role].clear()
                updates+=1;cycle.after_update()
                equal(dict(episode=ep+1,update=updates,metrics=metrics),old_updates[ep+1],torch,np)
            row=dict(episode=ep+1,ttc=r[0],decisions=r[1],done=r[-1]['done'],updates=updates,problem=problem,
                reward=r[-1]['reward_total'],lr=agents['task'].opt_actor.param_groups[0]['lr'])
            equal(row,history[ep+1],torch,np)
            publish(ep+1);print('seed',seed,'replayed',ep+1,'cycles',len(observer.updates),'machine_steps',observer.total_steps,flush=True)
        record=end['record'];publish(300,'validation',0)
        validation=driver.evaluate(w,agents,episode,record['cases'],record['validation_seeds'],callback=lambda n:publish(300,'validation',n))
        old_validation=next(r for r in lines(original/'validation.jsonl') if r['episode']==300)
        equal(validation['mean_ttc'],old_validation['mean_ttc'],torch,np);equal(validation['rows'],old_validation['rows'],torch,np)
        actual=driver.capture(w,agents)
        actual.update(driver.rng(w),cycle=vars(cycle),buffers={r:vars(b) for r,b in buffers.items()})
        for key,value in actual.items():equal(value,end[key],torch,np)
        assert updates==end['updates'] and len(observer.updates)==window['expected_update_cycles']==3
    finally:observer.uninstall()
    verify()
    result=dict(status='verified_complete',seed=seed,historical_episodes_replayed=10,old_validation_schedules_replayed=12,
        update_cycles=3,copied_machine_actor_steps=observer.total_steps,copied_machine_critic_steps=observer.total_steps,
        copied_all_actor_steps=copied_all_steps,copied_all_critic_steps=copied_all_steps,formal_optimizer_steps=0,
        numeric_endpoint_exact=True,history_updates_validation_exact=True,updates=observer.updates,new_training_episodes=0,formal_models_replaced=False)
    atomic(dest/'result.json',result)
    atomic(STAGE/'progress'/f'seed_{seed}.json',dict(status='complete',completed=10,total=10,episode=300,start=290,end=300,
        copied_machine_actor_steps=observer.total_steps,completed_update_cycles=3,validation_completed=12,validation_total=12,numeric_endpoint_exact=True))
    print('seed',seed,'all numeric endpoint gates passed',flush=True)


def run():
    verify();(STAGE/'logs').mkdir(exist_ok=True)
    if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    def execute(seed,wait):
        out=(STAGE/'logs'/f'seed_{seed}.out').open('a',encoding='utf8');err=(STAGE/'logs'/f'seed_{seed}.err').open('a',encoding='utf8')
        job=subprocess.Popen([sys.executable,'-X','utf8',__file__,'worker','--seed',str(seed)],cwd=ROOT,stdout=out,stderr=err)
        if wait:
            code=job.wait();out.close();err.close();assert code==0,('seed failed',seed,code)
        return job,out,err
    try:
        atomic(STAGE/'queue.json',dict(status='running',phase='source310_preflight',new_training_episodes=0))
        if not (STAGE/'replays/seed_310/result.json').exists():execute(310,True)
        assert read(STAGE/'replays/seed_310/result.json')['numeric_endpoint_exact']
        atomic(STAGE/'preflight/gate.json',dict(status='passed',source310_full_window_exact=True,formal_window_reused=True,new_training_episodes=0))
        atomic(STAGE/'queue.json',dict(status='running',phase='sources312_311',new_training_episodes=0))
        jobs=[]
        for seed in (312,311):
            if not (STAGE/f'replays/seed_{seed}/result.json').exists():jobs.append((seed,*execute(seed,False)))
        failures=[]
        for seed,job,out,err in jobs:
            code=job.wait();out.close();err.close()
            if code:failures.append((seed,code))
        assert not failures,failures
        atomic(STAGE/'queue.json',dict(status='replay_complete',phase='awaiting_analysis',new_training_episodes=0))
    except Exception as e:
        atomic(STAGE/'queue.json',dict(status='failed',error=repr(e),new_training_episodes=0));raise
    finally:
        if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['register','run','worker']);parser.add_argument('--seed',type=int);args=parser.parse_args()
    if args.command=='register':register()
    elif args.command=='run':run()
    else:worker(args.seed)
