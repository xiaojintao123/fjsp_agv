"""Read-only PPO credit audit and expanded frozen role confirmations.

No optimizer.step calls, new training episodes, parameter changes, or model
selection. Full-cache gradients/first-order directions are explicitly proxies.
"""
from pathlib import Path
import argparse
import copy
import gc
import itertools
import json
import math
import os
import statistics as st
import subprocess
import sys
import time

import diagnose_long_training_v26 as prior

ROOT=prior.ROOT
STAGE=ROOT/'experiments/policy_credit_audit_20261116'
REPORT=ROOT.parent/'output/机器策略更新与联合信用分配审计-v27-2026-11-16.md'
SEEDS=(90,91,92)
ROLES=prior.ROLES


def read(p):return prior.read(p)
def write(p,v):prior.write(p,v)
def lines(p):return prior.lines(p)


def setup():
    prior.verify();assert read(prior.STAGE/'independent_review_20261116.json')['status']=='passed'
    inputs={}
    for method,cell,seed in [('main',cell,s) for cell in ('pickup_prefix','literal') for s in SEEDS]+[('Lei','pickup_prefix',s) for s in SEEDS]:
        folders=[prior.c.folder(method,cell,seed)]
        if method=='main':folders.append(ROOT/'experiments/eatp_short_training_20261111/training'/cell/f'seed_{seed}')
        for folder in folders:
            for name in ('runtime_latest.pth','runtime_previous.pth'):
                path=folder/name
                if path.exists():inputs[path.relative_to(ROOT).as_posix()]=prior.c.sha(path)
    p=dict(purpose='audit radial versus tangential policy updates and joint task/AGV credit, then expand frozen role evidence',
        post_hoc_after_v25_v26=True,training_seeds=list(SEEDS),cache_main_semantics=['pickup_prefix','literal'],
        cache_main_phases=['early300','late2000_or_latest_nonempty1990'],cache_Lei_semantics=['pickup_prefix'],
        cache_Lei_phases=['latest_nonempty_late'],cache_selection='latest pending buffer with active machine actions; otherwise previous; record exact episode',
        cache_decoder_context='restore frozen breakdown configure with saved cycle case; assert after_priority before replay',
        gradient='reconstruct original GAE/PopArt/advantage normalization and full-cache frozen PPO loss at behavior policy',
        parameter_direction='negative loss gradient and algebraic Adam direction from saved moments after norm1 clipping; JVP only, no parameter or optimizer update',
        caveat='pending caches can be below MUC6400; full-cache gradient is not the actual512 minibatch8-epoch training sequence or its historical cause',
        masks='original policy mask; separately report forced-single-candidate and sampled-choice-equals-mean populations',
        literal_control=True,role_confirmation_semantic='pickup_prefix',case_indices=list(range(6)),instance_seeds=[83001,83002],
        instance_scope='additional existing validation instances, not independent new ranking tests; reserve99001 untouched',
        role_bundles='all eight early300/late2000 actor+role RMS combinations; main task/machine/AGV, Lei high/task/machine',
        frozen_confirmation_schedules=576,golden_endpoint_replays=144,baseline_Lei_AGV='original fixed SCTA',
        original_selection_and_v25_tests_unchanged=True,new_training_episodes=0,optimizer_steps=0,
        public_state_reward_TS_MS_AS_sigma_unchanged=True,worker_concurrency=1,all_results_retained=True,
        script_sha256=prior.c.sha(__file__),locked_runtime_files=inputs)
    if (STAGE/'plan.json').exists():assert read(STAGE/'plan.json')==p
    else:
        STAGE.mkdir(parents=True);write(STAGE/'plan.json',p);write(STAGE/'plan_lock.json',dict(sha256=prior.c.sha(STAGE/'plan.json')))
        (STAGE/'source').mkdir();(STAGE/'source'/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    return p


def verify():
    prior.verify();p=read(STAGE/'plan.json')
    assert prior.c.sha(STAGE/'plan.json')==read(STAGE/'plan_lock.json')['sha256']
    assert prior.c.sha(__file__)==p['script_sha256']==prior.c.sha(STAGE/'source'/Path(__file__).name)
    for name,h in p['locked_runtime_files'].items():assert prior.c.sha(ROOT/name)==h,name
    return p


def context(method,cell):
    if method=='main':
        import train_eatp_full_main_v25 as w
        w.prepare(cell)
    else:
        import train_eatp_full_lei_v25 as w
        w.prepare(cell);w.ex.prepare();w.metadata()
    w.torch.set_num_threads(1)
    return w


def correlation(a,b,np):
    return float(np.corrcoef(a,b)[0,1]) if len(a)>1 and np.std(a)>0 and np.std(b)>0 else None


def vec(grads,parameters,torch):
    return torch.cat([(g if g is not None else torch.zeros_like(p)).detach().flatten() for g,p in zip(grads,parameters)])


def direction_metrics(actor,states,mean,direction,torch):
    named=dict(actor.named_parameters())
    def forward(params):return torch.func.functional_call(actor,params,(states,))[0]
    _,change=torch.func.jvp(forward,(named,),(direction,))
    mu=mean.detach();norm=mu.norm(dim=-1).clamp_min(1e-12);unit=mu/norm[:,None]
    radial=(change.detach()*unit).sum(-1)
    total=float(change.detach().double().square().sum());rad_energy=float(radial.double().square().sum())
    return dict(radial_energy_share=rad_energy/total if total else None,
        mean_radial_change=float(radial.mean()),outward_state_fraction=float((radial>0).float().mean()),
        mean_tangential_change_norm=float((change.detach()-radial[:,None]*unit).norm(dim=-1).mean()),
        mean_output_change_norm=float(change.detach().norm(dim=-1).mean()))


def role_gradient(w,method,role,saved):
    np,torch,tm,sa=w.np,w.torch,w.tm,w.sa
    b=saved['buffers'][role];n=len(b['rewards']);active=np.asarray(b['policy_masks'],dtype=np.float32)>0
    assert n and active.any()
    dim=int(saved['dims'][role]);width=sa.CAND_W_DIM[role]
    agent=tm.PPOAgent(dim,width,name=role,**({'critic_state_dim':27} if method=='main' else {}))
    s=saved['agents'][role]
    for part in ('actor','critic'):getattr(agent,part).load_state_dict(s[part]);getattr(agent,part).eval()
    agent.popart.rms.__dict__.update(s['popart']);agent.noise=s['noise']
    signature=(w.initial_signatures if method=='main' else w.prior.state_signatures)({role:agent})
    states=torch.as_tensor(np.asarray(b['states']),dtype=torch.float32)
    critic=torch.as_tensor(np.asarray(b['critic_states']),dtype=torch.float32)
    mask=torch.as_tensor(active,dtype=torch.float32)
    oldlp=torch.as_tensor(b['log_probs'],dtype=torch.float32)
    rewards=np.asarray(b['rewards'],dtype=np.float64);values=np.asarray(b['values'],dtype=np.float64)
    advantages,returns=tm.compute_gae(rewards,values,b['dones'],agent.gamma,agent.gae_lambda)
    assert agent.gamma==.99 and agent.gae_lambda==.95
    normalizer=copy.deepcopy(agent.popart);normalizer.update_stats(returns)
    _,scaled=normalizer.normalize(returns,advantages)
    adv=torch.as_tensor(scaled,dtype=torch.float32)
    if method=='main':adv=tm.standardize_advantages(adv,mask,active_only=role=='machine' and w.config.MACHINE_ACTIVE_ADV_NORM)
    elif len(adv)>1:adv=(adv-adv.mean())/(adv.std()+1e-8)
    mean,std=agent.actor(states);use_cat=method=='Lei'
    forced=np.zeros(n,dtype=bool);mean_choices=np.zeros(n,dtype=np.int64);sample_choices=np.asarray(b['act_idx'],dtype=np.int64)
    if not use_cat:
        actions=torch.as_tensor(np.asarray(b['actions']),dtype=torch.float32)
        dist=torch.distributions.Normal(mean,std);logp=dist.log_prob(actions).sum(-1)
        entropy=dist.entropy().sum(-1).mean()
        assert agent.actor.log_std is None and bool(torch.all(std==1))
        with torch.no_grad():
            for i in np.flatnonzero(active):
                f,m=agent._feats_tensor(b['cands'][i],b['cand_masks'][i]);forced[i]=int((m>0).sum())==1
                mean_choices[i]=int(tm.select_candidate_indices(role,mean[i:i+1],f,m,agent.logit_scale))
                actual=int(tm.select_candidate_indices(role,actions[i:i+1],f,m,agent.logit_scale))
                assert actual==sample_choices[i]
    else:
        size=max(len(f) for f in b['cands']);width=sa.CAND_FEAT_DIM[role]
        ff=np.zeros((n,size,width),dtype=np.float32);mm=np.zeros((n,size),dtype=np.float32)
        for i,f in enumerate(b['cands']):
            count=len(f);ff[i,:count]=f
            mm[i,:count]=1 if b['cand_masks'][i] is None else b['cand_masks'][i]
        f=torch.as_tensor(ff);m=torch.as_tensor(mm)
        scores=w.prior.w.logits(role,mean,f,m,agent.logit_scale)
        dist=torch.distributions.Categorical(logits=scores);logp=dist.log_prob(torch.as_tensor(sample_choices))
        entropy=dist.entropy().mean();forced=(mm>0).sum(-1)==1;mean_choices=scores.detach().argmax(-1).numpy()
    lp_error=float((logp-oldlp)[active].abs().max());assert lp_error<=1e-4,(role,lp_error)
    ratio=(logp-oldlp).exp();surrogate=torch.minimum(ratio*adv,ratio.clamp(1-agent.clip_eps,1+agent.clip_eps)*adv)
    policy_loss=-(surrogate*mask).sum()/mask.sum();loss=policy_loss-agent.entropy_coef*entropy
    parameters=list(agent.actor.parameters());named=list(agent.actor.named_parameters())
    gradients=torch.autograd.grad(loss,parameters,retain_graph=True,allow_unused=True)
    flat=vec(gradients,parameters,torch);assert bool(torch.isfinite(flat).all())
    split={}
    if method=='main' and role=='machine':
        for name,which in dict(forced_single=forced&active,sampled_choice_equals_mean=(sample_choices==mean_choices)&active,
                               sampled_choice_differs_mean=(sample_choices!=mean_choices)&active).items():
            take=torch.as_tensor(which,dtype=torch.float32)
            part_loss=-(surrogate*take).sum()/mask.sum()
            gg=torch.autograd.grad(part_loss,parameters,retain_graph=True,allow_unused=True);v=vec(gg,parameters,torch)
            den=float(v.norm()*flat.norm())
            split[name]=dict(rows=int(which.sum()),parameter_gradient_norm=float(v.norm()),
                cosine_with_total_gradient=float(torch.dot(v,flat))/den if den else None,
                contribution_along_total=float(torch.dot(v,flat))/float(flat.square().sum()) if float(flat.square().sum()) else None)
    dirs={};first_order={}
    if method=='main':
        dirs['negative_gradient']={name:-(g if g is not None else torch.zeros_like(parameter)).detach() for (name,parameter),g in zip(named,gradients)}
        opt=s['opt_actor'];ids=[pid for group in opt['param_groups'] for pid in group['params']]
        assert len(ids)==len(named) and len(opt['param_groups'])==1
        group=opt['param_groups'][0];assert not group.get('weight_decay',0) and not group.get('amsgrad',False) and not group.get('maximize',False)
        beta1,beta2=group['betas'];factor=min(1.,1./(float(flat.norm())+1e-6));adam={}
        for pid,(name,parameter),g in zip(ids,named,gradients):
            grad=(g if g is not None else torch.zeros_like(parameter)).detach()*factor
            state=opt['state'].get(pid,{})
            step=float(state.get('step',0))+1
            m=state.get('exp_avg',torch.zeros_like(parameter))*beta1+(1-beta1)*grad
            v=state.get('exp_avg_sq',torch.zeros_like(parameter))*beta2+(1-beta2)*grad.square()
            adam[name]=-group['lr']*(m/(1-beta1**step))/((v/(1-beta2**step)).sqrt()+group['eps'])
        dirs['saved_Adam_full_cache_proxy']=adam
        for name,direction in dirs.items():first_order[name]=direction_metrics(agent.actor,states[active],mean[active],direction,torch)
    with torch.no_grad():
        predicted=agent.critic(critic).squeeze(-1)*agent.popart.rms.std+agent.popart.rms.mean
        residual=float(np.max(np.abs(predicted.numpy()-values)))
    variance=float(np.var(returns));cache_variance=float(np.var(returns-values))
    row=dict(role=role,cache_episode=saved['episode'],cached_rows=n,active_rows=int(active.sum()),
        completed_episodes=int(sum(b['dones'])),forced_single_active_rows=int((forced&active).sum()),
        sampled_choice_equals_mean_rate=float(np.mean(sample_choices[active]==mean_choices[active])),
        maximum_behavior_logprob_error=lp_error,maximum_stored_value_forward_error=residual,
        critic_explained_variance=1-cache_variance/variance if variance else None,
        raw_advantage_mean=float(advantages[active].mean()),raw_advantage_std=float(advantages[active].std()),
        full_cache_actor_gradient_norm=float(flat.norm()),gradient_splits=split,first_order_output_directions=first_order,
        entropy=float(entropy.detach()),entropy_requires_gradient=bool(entropy.requires_grad),
        advantage_normalization='active machine only' if method=='main' and role=='machine' else 'all cache rows',
        optimizer_steps=0,scope='frozen pending-cache surrogate; not actual historical PPO minibatches')
    assert signature==(w.initial_signatures if method=='main' else w.prior.state_signatures)({role:agent})
    arrays=dict(advantages=advantages,normalized_advantages=adv.detach().numpy(),returns=returns,active=active,
        sampled_choices=sample_choices,mean_choices=mean_choices,rewards=rewards,dones=np.asarray(b['dones']))
    return row,arrays


def cache_worker(method,cell,seed):
    plan=verify();folder=STAGE/'cache'/method/cell/f'seed_{seed}'
    if (folder/'results.json').exists():assert read(folder/'results.json')['status']=='complete';return
    w=context(method,cell);np,torch=w.np,w.torch;results=[];joints=[]
    phases=[('late',prior.c.folder(method,cell,seed))]
    if method=='main':phases.insert(0,('early',ROOT/'experiments/eatp_short_training_20261111/training'/cell/f'seed_{seed}'))
    for phase,path in phases:
        chosen=None
        for name in ('runtime_latest.pth','runtime_previous.pth'):
            candidate=path/name
            if not candidate.exists():continue
            saved=torch.load(candidate,map_location='cpu',weights_only=False)
            if any(saved['buffers']['machine']['policy_masks']):chosen=candidate;break
            del saved
        assert chosen is not None
        w.configure('breakdown',saved['cycle']['case'])
        assert w.config.DECODE_FILTER_ORDER=='after_priority'
        per_role={}
        for role in (('task','machine','agv') if method=='main' else ('task','machine')):
            row,arrays=role_gradient(w,method,role,saved)
            row.update(phase=phase,runtime_path=str(chosen),runtime_sha256=prior.c.sha(chosen))
            results.append(row);per_role[role]=arrays
            write(folder/f'{phase}_{role}.json',row)
            print(method,cell,seed,phase,role,'gradient checked',flush=True)
            gc.collect()
        if method=='main':
            a,b=per_role['task'],per_role['agv']
            for key in ('rewards','dones','returns'):np.testing.assert_array_equal(a[key],b[key])
            joints.append(dict(phase=phase,cache_episode=saved['episode'],rows=len(a['advantages']),
                rewards_dones_discounted_returns_exactly_shared=True,
                task_AGV_advantage_correlation=correlation(a['advantages'],b['advantages'],np),
                task_AGV_advantage_sign_disagreement=float(np.mean((a['normalized_advantages']>0)!=(b['normalized_advantages']>0))),
                machine_task_advantage_correlation=correlation(per_role['machine']['advantages'],a['advantages'],np),
                scope='same joint trajectory reward, separate value estimates; correlation is not causal credit quality'))
        del saved,per_role;gc.collect()
    verify();write(folder/'results.json',dict(status='complete',method=method,cell=cell,seed=seed,rows=results,joint_credit=joints,
        new_shop_schedules=0,new_training_episodes=0,optimizer_steps=0,original_models_unchanged=True))


def rollout_worker(method,seed):
    p=verify();cell='pickup_prefix';dest=STAGE/'confirmation'/method/f'seed_{seed}'
    if (dest/'results.json').exists():assert read(dest/'results.json')['status']=='complete';return
    w=context(method,cell);sa,np=w.sa,w.np;agents={};norms={};signatures={}
    signature=w.initial_signatures if method=='main' else w.prior.state_signatures
    for ep in (300,2000):
        agents[ep]=w.load_model(prior.c.folder(method,cell,seed)/f'checkpoints/ep_{ep}',cell)
        norms[ep]=copy.deepcopy(sa.state_norm_state_dict());signatures[ep]=signature(agents[ep])
    validation=lines(prior.c.folder(method,cell,seed)/'validation.jsonl');cases=read(prior.c.STAGE/'plan.json')['cases'];rows=[]
    from main_followup_common_v15 import norm_equal
    for instance in p['instance_seeds']:
        for mask in (0,7,1,2,4,3,5,6):
            hybrid=dict(agents[300]);normal=copy.deepcopy(norms[300])
            for i,role in enumerate(ROLES[method]):
                ep=2000 if mask&(1<<i) else 300;hybrid[role]=agents[ep][role];normal[role]=copy.deepcopy(norms[ep][role])
            sa.load_state_norm(normal);sa.set_norm_training(False)
            if method=='Lei':w.prior.w.AGENTS.update(hybrid)
            for ci in p['case_indices']:
                target=dest/f'instance_{instance}_mask_{mask}_case_{ci}.json'
                if target.exists():row=read(target)
                else:
                    start=time.time()
                    if method=='main':r=w.checked_episode(hybrid,cases[ci],instance);env=w.legacy.prior.old.CheckedEnv.last
                    else:r=w.episode(hybrid,cases[ci],instance);env=w.prior.w.d.TraceEnv.last
                    info=r[-1];assert info['done'] and abs(r[0]-info['independent_ttc'])<=1e-7
                    norm_equal(normal,sa.state_norm_state_dict(),np);golden=mask in (0,7)
                    if golden:
                        ep=300 if mask==0 else 2000
                        ref=next(x for x in next(v for v in validation if v['episode']==ep)['rows'] if x['case_index']==ci and x['seed']==instance)
                        assert abs(ref['ttc']-r[0])<=1e-7 and ref['workload_fingerprint']==info['workload_fingerprint']
                    row=dict(method=method,seed=seed,cell=cell,instance_seed=instance,case_index=ci,mask=mask,
                        ttc=r[0],done=True,decisions=r[1],reward_total=info['reward_total'],
                        idle_penalty=float(w.tm.ALPHA_IDLE)*env.cum_machine_idle_time/len(env.machines),
                        workload_fingerprint=info['workload_fingerprint'],golden_endpoint=golden,
                        plan_sha256=prior.c.sha(STAGE/'plan.json'),wall_seconds=time.time()-start)
                    write(target,row)
                assert row['method']==method and row['seed']==seed and row['instance_seed']==instance and row['mask']==mask and row['case_index']==ci
                assert row['plan_sha256']==prior.c.sha(STAGE/'plan.json')
                rows.append(row);write(dest/'progress.json',dict(status='running',completed=len(rows),total=96))
                print(method,seed,'confirmation',len(rows),'/96',flush=True)
    assert len(rows)==96
    for ep in (300,2000):assert signature(agents[ep])==signatures[ep]
    verify();write(dest/'results.json',dict(status='complete',rows=rows,parameters_unchanged=True,normalizers_frozen=True,new_training_episodes=0,optimizer_steps=0))
    write(dest/'progress.json',dict(status='complete',completed=96,total=96))


def report():
    p=verify();cache=[];joint=[];rows=[]
    cache_jobs=[('main',cell,s) for cell in ('pickup_prefix','literal') for s in SEEDS]+[('Lei','pickup_prefix',s) for s in SEEDS]
    for method,cell,seed in cache_jobs:
        r=read(STAGE/'cache'/method/cell/f'seed_{seed}/results.json');assert r['status']=='complete'
        cache.extend(dict(x,method=method,cell=cell,seed=seed) for x in r['rows']);joint.extend(dict(x,cell=cell,seed=seed) for x in r['joint_credit'])
    for method in ('main','Lei'):
        for seed in SEEDS:
            r=read(STAGE/'confirmation'/method/f'seed_{seed}/results.json');assert r['status']=='complete' and r['parameters_unchanged'];rows+=r['rows']
    assert len(rows)==576 and sum(r['golden_endpoint'] for r in rows)==144
    for ci in range(6):
        for instance in p['instance_seeds']:assert len({r['workload_fingerprint'] for r in rows if r['case_index']==ci and r['instance_seed']==instance})==1
    summaries=[];games=[]
    for method in ('main','Lei'):
        for seed in SEEDS:
            for ci in range(6):
                for instance in p['instance_seeds']:
                    g={r['mask']:r for r in rows if r['method']==method and r['seed']==seed and r['case_index']==ci and r['instance_seed']==instance};assert set(g)==set(range(8))
                    con={}
                    for i,role in enumerate(ROLES[method]):
                        con[role]=sum(math.factorial(m.bit_count())*math.factorial(2-m.bit_count())/6*(g[m|(1<<i)]['ttc']-g[m]['ttc']) for m in range(8) if not m&(1<<i))
                    assert abs(sum(con.values())-(g[7]['ttc']-g[0]['ttc']))<1e-7
                    interactions={}
                    for i,j in itertools.combinations(range(3),2):
                        other=next(k for k in range(3) if k not in (i,j))
                        interactions[ROLES[method][i]+'_'+ROLES[method][j]]=st.mean(g[m|(1<<i)|(1<<j)]['ttc']-g[m|(1<<i)]['ttc']-g[m|(1<<j)]['ttc']+g[m]['ttc'] for m in (0,1<<other))
                    games.append(dict(method=method,seed=seed,case_index=ci,instance_seed=instance,early_ttc=g[0]['ttc'],late_ttc=g[7]['ttc'],contributions=con,interactions=interactions))
        rr=[g for g in games if g['method']==method];early=st.mean(r['early_ttc'] for r in rr);late=st.mean(r['late_ttc'] for r in rr)
        summaries.append(dict(method=method,games=len(rr),early_ttc=early,late_ttc=late,change_pct=(late/early-1)*100,
            mean_role_contributions={role:st.mean(r['contributions'][role] for r in rr) for role in ROLES[method]},
            role_TTC_improvement_games={role:sum(r['contributions'][role]<0 for r in rr) for role in ROLES[method]},
            mean_pair_interactions={key:st.mean(r['interactions'][key] for r in rr) for key in rr[0]['interactions']}))
    result=dict(status='complete',cache_role_audits=len(cache),cache_rows=cache,joint_credit=joint,confirmation_schedules=576,
        golden_endpoint_replays=144,confirmation_summary=summaries,games=games,new_training_episodes=0,optimizer_steps=0,
        original_sources_models_and_rankings_unchanged=True,scope='post-hoc mechanism audit; existing validation instances; not a new independent ranking test')
    write(STAGE/'results.json',result)
    text=['# 机器策略更新与联合信用分配审计（v27）','','新增训练0回合，优化器步数0；公开状态、奖励、TS/MS/AS、σ及原模型、选模、正式测试排名不变。',
        '', '## 扩展角色归因', '', '全部六故障工况、两个额外既有验证实例83001/83002、三个seed、两方法各八种早300/晚2000角色组合，共576次冻结排程。144次原生端点复现原验证TTC与实例指纹。前缀语义仍为作者未确认解释。',
        '', '|方法|早期TTC|晚期TTC|变化|平均角色TTC贡献|降低TTC的样本数/36|','|---|---:|---:|---:|---|---|']
    for s in summaries:
        con=', '.join(f'{k} {v:+.2f}' for k,v in s['mean_role_contributions'].items());wins=', '.join(f'{k} {v}/36' for k,v in s['role_TTC_improvement_games'].items())
        text.append(f'|{s["method"]}|{s["early_ttc"]:.2f}|{s["late_ttc"]:.2f}|{s["change_pct"]:+.2f}%|{con}|{wins}|')
    text+=['','贡献负数表示TTC降低，正数表示增加。这是冻结组合的条件Shapley贡献，不能当作单独重训该角色的收益。三个角色之间允许交互，成对交互详见results.json；正交互表示联合替换比单独替换的和增加更多TTC。',
        '', '## 待更新缓存与一阶方向', '', '|方法/语义/seed/时期/角色|缓存回合|行数/有效行|log概率最大误差|强制单候选有效行|完整缓存梯度范数|', '|---|---:|---|---:|---:|---:|']
    for r in cache:text.append(f'|{r["method"]}/{r["cell"]}/{r["seed"]}/{r["phase"]}/{r["role"]}|{r["cache_episode"]}|{r["cached_rows"]}/{r["active_rows"]}|{r["maximum_behavior_logprob_error"]:.3g}|{r["forced_single_active_rows"]}|{r["full_cache_actor_gradient_norm"]:.5f}|')
    text+=['','一阶方向在复制的参数表达上通过JVP计算，未执行参数或优化器更新。保存Adam矩的代数预测使用完整待更新缓存梯度和norm1裁剪；实际训练是512小批量、8次复用，且这些缓存可能尚未达到MUC6400，因此这不是历史真实更新的重放或其因果证明。',
        '', '机器头分别记录强制单候选、采样选择等于/不同于均值选择的梯度分量。单候选高斯权重仍有分数函数梯度，不代表其实际离散动作可改变；分类分布单候选的策略梯度为零。不能把“采样选择与均值相同”的每一行都称为无用梯度，也不能仅据此修改论文算法。',
        '', '## 任务与AGV的联合信用', '', '|语义/seed/时期|缓存行数|优势相关|标准化优势符号分歧|', '|---|---:|---:|---:|']
    for r in joint:text.append(f'|{r["cell"]}/{r["seed"]}/{r["phase"]}|{r["rows"]}|{r["task_AGV_advantage_correlation"]:.6f}|{r["task_AGV_advantage_sign_disagreement"]:.2%}|')
    text+=['','任务、机器、AGV奖励/终止与折扣回报在同一联合轨迹上共享；本轮额外核验任务与AGV逐项相等。优势因各自critic而不同。高相关不是信用分配错误的证明；共享奖励本身是既定方法结构，不能因诊断直接替换。',
        '', '## 边界','','两额外实例仍来自既有固定验证集，不能称为全新独立测试；三个训练seed的范围也没有扩大。原v25独立测试与全部负结果保持原样；本轮没有证明任何参数修改能取得主方法优势。原定义作为缓存审计对照，扩展角色排程仅用于前缀语义。']
    REPORT.write_text('\n'.join(text)+'\n',encoding='utf8')
    write(STAGE/'completion_audit.json',dict(status='passed',report=str(REPORT),sha256=prior.c.sha(REPORT),cache_roles=len(cache),frozen_schedules=576,golden_endpoints=144,new_training_episodes=0,optimizer_steps=0))


def run():
    setup();logs=STAGE/'logs';logs.mkdir(exist_ok=True);state=dict(status='running',controller_pid=os.getpid(),started=time.time());wake=None
    jobs=[('cache',m,cell,s) for m,cell,s in [('main','pickup_prefix',s) for s in SEEDS]+[('Lei','pickup_prefix',s) for s in SEEDS]+[('main','literal',s) for s in SEEDS]]
    jobs += [('rollout',m,'pickup_prefix',s) for s in SEEDS for m in ('main','Lei')]
    try:
        if os.name=='nt':
            import ctypes
            wake=ctypes.WinDLL('kernel32',use_last_error=True).SetThreadExecutionState;wake.argtypes=[ctypes.c_uint32];wake.restype=ctypes.c_uint32;wake(0x80000001)
        for i,(kind,method,cell,seed) in enumerate(jobs):
            state.update(job=f'{kind}/{method}/{cell}/{seed}',completed_jobs=i,total_jobs=len(jobs),updated=time.time());write(STAGE/'pipeline_status.json',state)
            receipt=(STAGE/'cache'/method/cell/f'seed_{seed}/results.json' if kind=='cache' else STAGE/'confirmation'/method/f'seed_{seed}/results.json')
            if receipt.exists() and read(receipt)['status']=='complete':continue
            stamp=time.time_ns();out=logs/f'{kind}_{method}_{cell}_{seed}_{stamp}.out.log';err=logs/f'{kind}_{method}_{cell}_{seed}_{stamp}.err.log'
            args=[sys.executable,'-u',str(Path(__file__).resolve()),kind,'--method',method,'--cell',cell,'--seed',str(seed)]
            with out.open('wb') as stdout,err.open('wb') as stderr:
                child=subprocess.Popen(args,cwd=ROOT,stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                state.update(child_pid=child.pid,stdout=str(out),stderr=str(err));write(STAGE/'pipeline_status.json',state)
                while child.poll() is None:state.update(updated=time.time());write(STAGE/'pipeline_status.json',state);time.sleep(3)
            assert child.returncode==0,f'{kind} failed; see {err}'
        report();state.update(status='complete',completed_jobs=len(jobs),child_pid=None,finished=time.time());write(STAGE/'pipeline_status.json',state)
    except BaseException as error:state.update(status='failed',error=str(error),finished=time.time());write(STAGE/'pipeline_status.json',state);raise
    finally:
        if wake:wake(0x80000000)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['setup','cache','rollout','report','run']);p.add_argument('--method',choices=['main','Lei']);p.add_argument('--cell',choices=['literal','pickup_prefix']);p.add_argument('--seed',type=int,choices=SEEDS);a=p.parse_args()
    if a.mode=='cache':cache_worker(a.method,a.cell,a.seed)
    elif a.mode=='rollout':rollout_worker(a.method,a.seed)
    else:globals()[a.mode]()
