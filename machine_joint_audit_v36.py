"""Read-only joint rule/residual learning audit on existing fixed observations.

No new rollouts, optimizer steps, checkpoint selection, or policy changes.
Original choices are references, not oracle optimal actions or TTC labels.
"""
import argparse
import copy
import json
import math
import os
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

import machine_factors_v35 as previous

ROOT=previous.ROOT
STAGE=ROOT/'experiments/machine_joint_learning_20261119'
read,sha,atomic=previous.read,previous.sha,previous.atomic
EPOCHS=(100,200,300)
NORMS=('native','shared_original_selected')


def folder(arm,seed):return ROOT/'experiments/candidate_improvement_20261118/training'/arm/f'seed_{seed}'


def register():
    previous.verify();assert not (STAGE/'plan.json').exists()
    (STAGE/'source').mkdir(parents=True)
    (STAGE/'source'/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    refs={}
    for seed in (310,311,312):
        for arm in ('attention','original'):
            for ep in EPOCHS:
                cp=folder(arm,seed)/f'checkpoints/ep_{ep}'
                refs[f'{seed}/{arm}/{ep}']=dict(path=cp.relative_to(ROOT).as_posix(),manifest_sha256=sha(cp/'checkpoint_manifest.json'))
            refs[f'{seed}/{arm}/runtime']=dict(path=(folder(arm,seed)/'runtime_latest.pth').relative_to(ROOT).as_posix(),sha256=sha(folder(arm,seed)/'runtime_latest.pth'))
    p=dict(client_date='2026-11-19',purpose='inspect machine rule rankings, residual corrections, temporal drift and learning gradient paths',
        seeds=[310,311,312],epochs=list(EPOCHS),normalization_modes=list(NORMS),checkpoints=refs,
        old_plan_sha256=sha(previous.STAGE/'plan.json'),old_review_sha256=sha(previous.STAGE/'completion_review.json'),
        snapshots_manifest_sha256=sha(previous.prev.STAGE/'result_manifest.json'),source_sha256={Path(__file__).name:sha(__file__)},
        snapshots='all fixed machine observations from v34 endpoints0 and7, every six-case/two-instance anchor,16 nonforced samples per endpoint;384 per seed,1152 total; no outcome-based resampling',
        score_panel='both methods at100/200/300 on identical raw observations/features/masks; native saved RMS or one shared original-selected RMS',
        component_matrix='6 rule actors x (zero or attention residual at100/200/300) x2 RMS modes; same pure-priority decoder for comparisons; also retain both first and learned-PDR exact-tie choices',
        native_gates='selected checkpoint, own saved RMS, exact actor outputs and normalized observations; attention actual mixed logits/argmax; original frozen learned-PDR selector; match each recorded choice',
        gradient_probe='entire final300 machine residual cache per method/seed; reconstruct active log-probabilities <=1e-4; exact public GAE/PopArt/advantage scaling for frozen full-cache proxy; no update',
        gradient_hypotheses=['hard MinMax may block the rule head in low-cardinality priority sets; count feasible and normalization candidates separately',
            'residual can supply useful choices while co-learning with a weak or stable rule head',
            'common-state rank drift and gradient sensitivities do not themselves prove a TTC improvement'],
        metrics=['PDR weights and L1 directions','prior/residual score spans','machine ranking disagreements','residual moves toward/away from original reference','temporal actor/raw-direction/choice drift',
            'residual gain/sacrifice in score','PDR raw gradient versus query gradient','parameter gradient by rule/query/embed/score','gradient by feasible and normalization set sizes','forced/inactive fractions','native replay errors'],
        new_rollouts=0,new_training_episodes=0,optimizer_steps=0,
        limits=['previously exposed fixed observations, not independent test','original policy is not an optimal-action oracle',
            'same observations at different checkpoints measure functional drift, not actual historical decision frequencies',
            'final runtime cache is incomplete residual data below the MUC threshold, not an actual scheduled update minibatch',
            'full-cache gradient proxy is not a replayed Adam step or proof that a proposed change improves TTC',
            'the attention categorical improvement and original Gaussian-weight reproduction have different gradient estimators; do not generalize attention-head findings to the formal paper replica',
            'no model or decoder changes or follow-on training are automatically authorized by these offline metrics'])
    atomic(STAGE/'plan.json',p);atomic(STAGE/'plan_lock.json',dict(sha256=sha(STAGE/'plan.json')))
    research=STAGE/'research';research.mkdir()
    text='''# v36 机器规则与残差联合学习离线审计\n\n冻结既有源文件和模型，不新增轨迹、不更新优化器。从v34两端已固定的机器状态全部取样，三个来源seed各384，共1152；每状态保持相同原始状态、候选和掩码，对比原版/注意力候选第100、200、300回合。分别使用各检查点原生RMS和同一原版selected RMS。\n\n逐状态保存六种规则权重与三个残差检查点/零残差的交叉分数矩阵，两种RMS坐标共48种组合，统一原始优先级的并列规则用于部件比较；另外准确重放原生分类混合argmax和原版机器学习PDR并列选择。对所有1152个源端点原生状态执行归一化、actor输出和选择断言。原版选择仅作为参照，不是TTC最优标签。\n\n用两个方法第300回合完整残余machine缓存重算原生logp（活动记录误差<=1e-4），严格按现有GAE/PopArt/优势标准化构造全缓存梯度探针。统计规则输出、查询输出及规则/query/embed/score参数组的梯度，按可用候选数和优先级归一化候选数分层；被故障屏蔽的机器是否仍参与归一化必须独立计数。该缓存不是实际MUC更新批，禁止将探针描述为已执行优化器更新。\n\n优先检验硬MinMax是否造成低候选数时规则分支梯度不足，以及残差在何种状态把选择推近或推离原版。使用第100/200/300回合对同一状态的功能漂移度量，不能当作真实历史选择率。固定方案后提交，再分析全部样本，所有正负发现保留。有限顺序控制器承担连续运行与汇总，不启动外部自动化或训练。\n'''
    (research/'protocol.md').write_text(text,encoding='utf8')
    (research/'research-state.yaml').write_text('phase: preregistered\ntraining_started: false\n',encoding='utf8')
    (research/'research-log.md').write_text('# Log\n\nPreregistered offline score/gradient hypotheses before new score or gradient results.\n',encoding='utf8')
    (research/'findings.md').write_text('# Findings\n\nPending offline audit.\n',encoding='utf8')
    subprocess.run(['git','init','--quiet',str(STAGE)],check=True)
    subprocess.run(['git','-C',str(STAGE),'add','plan.json','plan_lock.json','source','research'],check=True)
    subprocess.run(['git','-C',str(STAGE),'commit','--quiet','-m','research(protocol): joint machine rule residual ranking and gradient audit'],check=True)
    print('registered',sha(STAGE/'plan.json'),flush=True)


def verify():
    previous.verify();p=read(STAGE/'plan.json')
    assert sha(STAGE/'plan.json')==read(STAGE/'plan_lock.json')['sha256']
    assert sha(previous.STAGE/'plan.json')==p['old_plan_sha256'] and sha(previous.STAGE/'completion_review.json')==p['old_review_sha256']
    assert sha(previous.prev.STAGE/'result_manifest.json')==p['snapshots_manifest_sha256']
    assert sha(__file__)==p['source_sha256'][Path(__file__).name]==sha(STAGE/'source'/Path(__file__).name)
    for key,ref in p['checkpoints'].items():
        path=ROOT/ref['path']
        assert sha(path if key.endswith('/runtime') else path/'checkpoint_manifest.json')==ref.get('sha256',ref.get('manifest_sha256'))
    return p


def mixed(scores,m,torch):
    lp=scores.log_softmax(-1)
    return torch.logaddexp(lp+math.log1p(-.05),-(m>0).sum(-1,keepdim=True).to(scores.dtype).log()+math.log(.05)).masked_fill(m<=0,-1e9)


def tie_choice(score,weights,f,m,torch):
    top=(m>0)&(score==score.max(-1,keepdim=True).values)
    secondary=(f[:,:,:3]*weights[:,None,:3]).sum(-1)
    return int(secondary.masked_fill(~top,-torch.inf).argmax(-1).item())


def cosine(a,b,np):
    den=float(np.linalg.norm(a)*np.linalg.norm(b));return float(np.dot(a,b)/den) if den else None


def snapshots(seed):
    out=[]
    for ci in range(6):
        for inst in (97011,97012):
            for origin in (0,7):
                path=previous.prev.resultpath(seed,ci,inst,origin)
                manifest=read(previous.prev.STAGE/'result_manifest.json')['files']
                assert sha(path)==manifest[path.relative_to(previous.prev.STAGE).as_posix()]
                r=read(path)
                for s in sorted(r['samples']['machine'],key=lambda x:x['decision_call']):out.append(dict(s,seed=seed,case_index=ci,instance=inst))
    assert len(out)==384
    return out


def rank_audit(seed):
    p=verify();w,aa,normal,episode,selected=previous.context(seed)
    import candidate_policy_v32 as policy
    torch,np,sa=w.torch,w.np,w.sa
    agents={};norms={}
    for arm in ('original','attention'):
        template=aa[arm]['machine']
        for ep in EPOCHS:
            ref=p['checkpoints'][f'{seed}/{arm}/{ep}'];path=ROOT/ref['path']
            for n,h in read(path/'checkpoint_manifest.json')['files'].items():assert sha(path/n)==h
            state=torch.load(path/'model.pth',map_location='cpu',weights_only=False)
            a=copy.deepcopy(template);a.actor.load_state_dict(state['agents']['machine']['actor']);a.actor.eval()
            agents[f'{arm}/{ep}']=a;norms[f'{arm}/{ep}']=state['norm']['machine']
    samples=snapshots(seed);details=[];panels=[];cross=[];native_checks=0
    refnorm=norms[f'original/{selected["original"]["episode"]}']
    for si,s in enumerate(samples):
        f,m=aa['attention']['machine']._feats_tensor(s['features'],s['mask']);valid=m[0]>0
        cache={}
        for mode in NORMS:
            for key,a in agents.items():
                n=sa.RunningNorm(len(s['raw_state']));n.load_state_dict(norms[key] if mode=='native' else refnorm)
                state=n(np.asarray(s['raw_state'],dtype=np.float32))
                with torch.no_grad():
                    raw,_=a.actor(torch.as_tensor(state)[None]);weights=raw[:,:3]
                    prior=policy.ORIGINAL_LOGITS('machine',weights,f,m,1.)
                    residual=a.actor.residual(raw[:,3:],f,m) if key.startswith('attention/') else torch.zeros_like(prior)
                    full=(prior+residual).masked_fill(m<=0,w.tm.MASKNEG)
                    cat=mixed(full,m,torch);pcat=mixed(prior,m,torch)
                    choice=int(cat.argmax(-1)) if key.startswith('attention/') else tie_choice(prior,weights,f,m,torch)
                    priorchoice=int(pcat.argmax(-1)) if key.startswith('attention/') else choice
                    span=lambda x:float(x[0,valid].max()-x[0,valid].min())
                    values=dict(choice=choice,prior_choice=priorchoice,raw_weights=weights[0].tolist(),L1_direction=(weights[0]/weights[0].abs().sum().clamp_min(1e-12)).tolist(),
                        prior_span=span(prior),residual_span=span(residual),changed_by_residual=choice!=priorchoice,
                        sacrificed_prior=float(prior[0,priorchoice]-prior[0,choice]),gained_residual=float(residual[0,choice]-residual[0,priorchoice]),
                        residual_larger_than_prior=span(residual)>span(prior),MS_deficit=float(f[0,valid,-1].max()-f[0,choice,-1]),clip_fraction=float(np.mean(np.abs(state)>=7.99999)))
                    cache[(mode,key)]=(prior,residual,weights,raw,state,values)
                    arm,ep=key.split('/');is_source=(arm==('attention' if s['origin_mask']==0 else 'original') and int(ep)==selected[arm]['episode'] and mode=='native')
                    if is_source:
                        np.testing.assert_array_equal(state,np.asarray(s['normalized_state'],dtype=np.float32))
                        np.testing.assert_array_equal(raw[0].numpy(),np.asarray(s['actor_output'],dtype=np.float32))
                        assert choice==s['choice'],(seed,si,key,choice,s['choice']);native_checks+=1
            reference=cache[('native',f'original/{selected["original"]["episode"]}')][-1]['choice']
            for key in agents:
                v=cache[(mode,key)][-1]
                panels.append(dict(sample=si,seed=seed,case_index=s['case_index'],instance=s['instance'],origin_mask=s['origin_mask'],mode=mode,model=key,
                    reference_choice=reference,**v,toward_reference=v['prior_choice']!=reference and v['choice']==reference,
                    away_from_reference=v['prior_choice']==reference and v['choice']!=reference))
            for key in agents:
                prior,_,weights,*_=cache[(mode,key)]
                for residual_key in ('zero','attention/100','attention/200','attention/300'):
                    residual=torch.zeros_like(prior) if residual_key=='zero' else cache[(mode,residual_key)][1]
                    score=(prior+residual).masked_fill(m<=0,w.tm.MASKNEG)
                    cross.append(dict(sample=si,seed=seed,mode=mode,rule=key,residual=residual_key,first_choice=int(score.argmax(-1)),
                        learned_tie_choice=tie_choice(score,weights,f,m,torch),reference_choice=reference))
        drift=[]
        for mode in NORMS:
            for arm in ('attention','original'):
                for before,after in ((100,200),(200,300),(100,300)):
                    x=cache[(mode,f'{arm}/{before}')][-1];y=cache[(mode,f'{arm}/{after}')][-1]
                    drift.append(dict(mode=mode,arm=arm,before=before,after=after,prior_choice_changed=x['prior_choice']!=y['prior_choice'],
                        full_choice_changed=x['choice']!=y['choice'],weight_norm_ratio=float(np.linalg.norm(y['raw_weights'])/max(np.linalg.norm(x['raw_weights']),1e-12)),
                        weight_direction_cosine=cosine(np.asarray(x['raw_weights']),np.asarray(y['raw_weights']),np)))
        details.append(dict(sample=si,seed=seed,case_index=s['case_index'],instance=s['instance'],origin_mask=s['origin_mask'],decision_call=s['decision_call'],drift=drift))
        if (si+1)%48==0:
            atomic(STAGE/'progress'/f'seed_{seed}.json',dict(status='running',phase='rank',completed=si+1,total=384))
            print('seed',seed,'rank',si+1,'/384',flush=True)
    assert native_checks==384
    atomic(STAGE/'rank'/f'seed_{seed}.json',dict(status='complete',samples=384,native_checks=native_checks,panels=panels,cross=cross,drift=details,new_rollouts=0,optimizer_steps=0))
    return w,aa


def grad_audit(seed,w,aa):
    import candidate_policy_v32 as policy
    torch,np,tm=w.torch,w.np,w.tm
    output={}
    for arm in ('attention','original'):
        saved=torch.load(folder(arm,seed)/'runtime_latest.pth',map_location='cpu',weights_only=False)
        assert saved['episode']==300
        a=aa[arm]['machine'];s=saved['agents']['machine']
        a.actor.load_state_dict(s['actor']);a.popart.rms.__dict__.update(s['popart']);b=saved['buffers']['machine']
        before=previous.prev.frozen.parameter_hash({'machine':a})
        states=torch.as_tensor(np.asarray(b['states']),dtype=torch.float32);mask=torch.as_tensor(b['policy_masks'],dtype=torch.float32)
        active=mask>0;n=len(states)
        raw,std=a.actor(states);mean3=raw[:,:3]
        nmax=max(len(x) for x in b['cands']);features=np.zeros((n,nmax,4),dtype=np.float32);masks=np.zeros((n,nmax),dtype=np.float32)
        for i,f in enumerate(b['cands']):
            size=len(f);features[i,:size]=f;masks[i,:size]=1 if b['cand_masks'][i] is None else b['cand_masks'][i]
        f,m=torch.as_tensor(features),torch.as_tensor(masks);valid=m>0
        feasible=valid.sum(-1).numpy();norm_count=((m!=0) if w.config.DECODE_FILTER_ORDER=='after_priority' else valid).sum(-1).numpy()
        if arm=='attention':
            prior=policy.ORIGINAL_LOGITS('machine',mean3,f,m,1.)
            residual=a.actor.residual(raw[:,3:],f,m)
            logits=mixed((prior+residual).masked_fill(~valid,tm.MASKNEG),m,torch)
            dist=torch.distributions.Categorical(logits=logits);logp=dist.log_prob(torch.as_tensor(b['act_idx'],dtype=torch.long));entropy=dist.entropy()
        else:
            dist=torch.distributions.Normal(raw,std);logp=dist.log_prob(torch.as_tensor(np.asarray(b['actions']),dtype=torch.float32)).sum(-1);entropy=dist.entropy().sum(-1)
            assert bool((std==1).all())
        lp_error=float((logp-torch.as_tensor(b['log_probs']))[active].abs().max());assert lp_error<=1e-4,(arm,seed,lp_error)
        sensitivity=torch.autograd.grad((logp*mask).sum(),raw,retain_graph=True)[0].detach()
        rule_sens=sensitivity[:,:3].norm(dim=-1).numpy();query_sens=sensitivity[:,3:].norm(dim=-1).numpy() if arm=='attention' else np.zeros(n)
        adv,ret=tm.compute_gae(np.asarray(b['rewards'],dtype=np.float64),np.asarray(b['values'],dtype=np.float64),b['dones'],a.gamma,a.gae_lambda)
        assert a.gamma==.99 and a.gae_lambda==.95 and tm.ADV_MODE=='gae'
        norm=copy.deepcopy(a.popart);norm.update_stats(ret);_,scaled=norm.normalize(ret,adv)
        adv_t=tm.standardize_advantages(torch.as_tensor(scaled,dtype=torch.float32),mask,active_only=w.config.MACHINE_ACTIVE_ADV_NORM)
        loss=-(logp*adv_t*mask).sum()/mask.sum().clamp_min(1)-a.entropy_coef*entropy.mean()
        named=list(a.actor.named_parameters());grads=torch.autograd.grad(loss,[p for _,p in named],allow_unused=True)
        groups={}
        for (name,param),g in zip(named,grads):
            group=name.split('.')[0] if arm=='attention' else 'Gaussian_rule'
            d=groups.setdefault(group,dict(parameters=0,squared_gradient=0.,nonzero_parameters=0))
            d['parameters']+=param.numel()
            if g is not None:
                assert bool(torch.isfinite(g).all());d['squared_gradient']+=float(g.detach().double().square().sum());d['nonzero_parameters']+=int((g!=0).sum())
        for d in groups.values():d['gradient_norm']=math.sqrt(d.pop('squared_gradient'))
        strata={}
        for nf,nn in sorted(set(zip(feasible.tolist(),norm_count.tolist()))):
            take=active.numpy()&(feasible==nf)&(norm_count==nn)
            if not take.any():continue
            strata[f'feasible{nf}/normalization{nn}']=dict(rows=int(take.sum()),rule_logp_gradient_near_zero_fraction=float(np.mean(rule_sens[take]<=1e-8)),
                mean_rule_logp_gradient=float(np.mean(rule_sens[take])),median_rule_logp_gradient=float(np.median(rule_sens[take])),mean_query_logp_gradient=float(np.mean(query_sens[take])))
        effective=active.numpy()&(feasible>1)
        proxy=dict(rows=n,active_rows=int(active.sum()),nonforced_active_rows=int(effective.sum()),completed_episodes=int(sum(b['dones'])),
            active_logp_max_error=lp_error,rule_logp_gradient_near_zero_fraction=float(np.mean(rule_sens[effective]<=1e-8)),
            mean_rule_logp_gradient=float(np.mean(rule_sens[effective])),mean_query_logp_gradient=float(np.mean(query_sens[effective])),
            rule_gradient_p50=float(np.median(rule_sens[effective])),rule_gradient_p90=float(np.quantile(rule_sens[effective],.9)),
            gradient_groups=groups,strata=strata,source_episode=300,optimizer_steps=0,full_cache_proxy=True)
        assert before==previous.prev.frozen.parameter_hash({'machine':a})
        output[arm]=proxy
    atomic(STAGE/'gradient'/f'seed_{seed}.json',dict(status='complete',methods=output,new_rollouts=0,new_training_episodes=0,optimizer_steps=0))


def worker(seed):
    verify();w,aa=rank_audit(seed);grad_audit(seed,w,aa);verify()
    atomic(STAGE/'progress'/f'seed_{seed}.json',dict(status='complete',phase='complete',completed=384,total=384,optimizer_steps=0))


def report():
    p=verify();panel=[];drift=[];cross=[];grad={};files={}
    for seed in p['seeds']:
        assert read(STAGE/'progress'/f'seed_{seed}.json')['status']=='complete'
        f=STAGE/'rank'/f'seed_{seed}.json';r=read(f);assert r['native_checks']==r['samples']==384
        files[f.relative_to(STAGE).as_posix()]=sha(f);panel+=r['panels'];cross+=r['cross'];drift += [dict(d,seed=seed) for x in r['drift'] for d in x['drift']]
        f=STAGE/'gradient'/f'seed_{seed}.json';grad[str(seed)]=read(f)['methods'];files[f.relative_to(STAGE).as_posix()]=sha(f)
    keys=sorted({(r['seed'],r['mode'],r['model']) for r in panel});stats={}
    for seed,mode,model in keys:
        rr=[r for r in panel if (r['seed'],r['mode'],r['model'])==(seed,mode,model)]
        stats[f'{seed}/{mode}/{model}']=dict(samples=len(rr),residual_choice_change_rate=st.mean(r['changed_by_residual'] for r in rr),
            agreement_with_original_reference=st.mean(r['choice']==r['reference_choice'] for r in rr),prior_agreement_with_original_reference=st.mean(r['prior_choice']==r['reference_choice'] for r in rr),
            moved_toward_reference_rate=st.mean(r['toward_reference'] for r in rr),moved_away_from_reference_rate=st.mean(r['away_from_reference'] for r in rr),
            mean_prior_span=st.mean(r['prior_span'] for r in rr),mean_residual_span=st.mean(r['residual_span'] for r in rr),
            residual_larger_than_prior_rate=st.mean(r['residual_larger_than_prior'] for r in rr),mean_sacrificed_prior=st.mean(r['sacrificed_prior'] for r in rr),
            raw_weight_means=[st.mean(r['raw_weights'][i] for r in rr) for i in range(3)])
    driftstats={}
    for seed in p['seeds']:
        for mode in NORMS:
            for arm in ('attention','original'):
                for before,after in ((100,200),(200,300),(100,300)):
                    rr=[r for r in drift if (r['seed'],r['mode'],r['arm'],r['before'],r['after'])==(seed,mode,arm,before,after)]
                    driftstats[f'{seed}/{mode}/{arm}/{before}-{after}']=dict(samples=len(rr),prior_choice_change_rate=st.mean(r['prior_choice_changed'] for r in rr),full_choice_change_rate=st.mean(r['full_choice_changed'] for r in rr),
                        mean_weight_norm_ratio=st.mean(r['weight_norm_ratio'] for r in rr),mean_weight_direction_cosine=st.mean(r['weight_direction_cosine'] for r in rr if r['weight_direction_cosine'] is not None))
    matrix={}
    for seed in p['seeds']:
        for mode in NORMS:
            for rule in ('attention/100','attention/200','attention/300','original/100','original/200','original/300'):
                for residual in ('zero','attention/100','attention/200','attention/300'):
                    rr=[r for r in cross if (r['seed'],r['mode'],r['rule'],r['residual'])==(seed,mode,rule,residual)]
                    matrix[f'{seed}/{mode}/{rule}+{residual}']=dict(samples=len(rr),first_agreement=st.mean(r['first_choice']==r['reference_choice'] for r in rr),learned_tie_agreement=st.mean(r['learned_tie_choice']==r['reference_choice'] for r in rr))
    summary=dict(status='complete',samples=1152,native_replay_gates=1152,score_panels=len(panel),component_comparisons=len(cross),panel=stats,drift=driftstats,matrix=matrix,gradient=grad,
        new_rollouts=0,new_training_episodes=0,optimizer_steps=0,formal_models_replaced=False,independent_TTC_validation=False)
    atomic(STAGE/'result_manifest.json',dict(files=files));atomic(STAGE/'summary.json',summary)
    lines=['# 机器规则排序与残差联合学习审计（v36）','', '三个来源seed、六种故障工况、两个已打开实例、两端已固定的机器状态，共1152个状态；不新增轨迹或训练。原生归一化、actor输出、选择全部准确重放。','', '## 第300回合残余缓存的梯度探针','', '| seed | 方法 | 非强制活动状态 | 规则输出logp梯度近零比例 | 规则梯度均值 | 查询梯度均值 |','|---|---|---:|---:|---:|---:|']
    for seed,methods in grad.items():
        for arm,v in methods.items():lines.append(f'|{seed}|{arm}|{v["nonforced_active_rows"]}|{v["rule_logp_gradient_near_zero_fraction"]:.2%}|{v["mean_rule_logp_gradient"]:.6g}|{v["mean_query_logp_gradient"]:.6g}|')
    lines+=['','注意：Gaussian权重与categorical候选使用不同梯度估计量，梯度大小不可直接用来排名性能。缓存低于MUC，是全缓存探针，不是实际执行的下一次更新。','', '## 同状态原生坐标：规则与残差排序','', '| seed | 回合 | 残差改变选择 | 规则单独与原版参照一致 | 完整选择与原版参照一致 |','|---|---:|---:|---:|---:|']
    for seed in p['seeds']:
        for ep in EPOCHS:
            v=stats[f'{seed}/native/attention/{ep}'];lines.append(f'|{seed}|{ep}|{v["residual_choice_change_rate"]:.2%}|{v["prior_agreement_with_original_reference"]:.2%}|{v["agreement_with_original_reference"]:.2%}|')
    lines+=['','## 共享原版归一化：第100到300回合的功能漂移','', '| seed | 方法 | 规则选择变化 | 完整选择变化 | 权重模长比 | 权重方向余弦 |','|---|---|---:|---:|---:|---:|']
    for seed in p['seeds']:
        for arm in ('attention','original'):
            v=driftstats[f'{seed}/shared_original_selected/{arm}/100-300'];lines.append(f'|{seed}|{arm}|{v["prior_choice_change_rate"]:.2%}|{v["full_choice_change_rate"]:.2%}|{v["mean_weight_norm_ratio"]:.3f}|{v["mean_weight_direction_cosine"]:.6f}|')
    lines+=['','## 解释边界','','原版选择不是最优标签，与原版一致不等于TTC改善。同一状态下的检查点比较属于功能漂移，不是真实历史选择率。跨部件组合仅作离线打分，不是候选方法已验证。所有参数与优化器更新次数为0，论文复现版、Lei及旧结果保持不变。','', '完整的逐状态分数、交叉组合、可用/归一化候选分层梯度与参数组梯度保存在实验目录。只有后续固定模型的TTC反事实验证才能决定是否修改算法或短训。']
    text='\n'.join(lines)+'\n';path=ROOT.parent/'output/机器规则排序与残差联合学习审计-v36-2026-11-19.md';path.write_text(text,encoding='utf8')
    (STAGE/'research/findings.md').write_text(text,encoding='utf8');(STAGE/'research/research-state.yaml').write_text('phase: complete\ntraining_started: false\nsummary: ../summary.json\n',encoding='utf8')
    atomic(STAGE/'queue.json',dict(status='complete',samples=1152,report=str(path),new_training_episodes=0));return summary


def run():
    p=verify();(STAGE/'logs').mkdir(exist_ok=True)
    try:
        for seed in p['seeds']:
            prog=STAGE/'progress'/f'seed_{seed}.json'
            if prog.exists() and read(prog)['status']=='complete':continue
            atomic(STAGE/'queue.json',dict(status='running',seed=seed,pid=os.getpid(),new_training_episodes=0))
            with (STAGE/'logs'/f'seed_{seed}.out').open('a',encoding='utf8') as out,(STAGE/'logs'/f'seed_{seed}.err').open('a',encoding='utf8') as err:
                subprocess.run([sys.executable,'-X','utf8',str(Path(__file__).resolve()),'worker','--seed',str(seed)],cwd=ROOT,stdout=out,stderr=err,check=True)
        summary=report();print(json.dumps(dict(status='complete',samples=summary['samples'],native=summary['native_replay_gates'])),flush=True)
    except Exception as e:
        atomic(STAGE/'queue.json',dict(status='failed',error=repr(e),new_training_episodes=0));raise


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['register','worker','run','report']);ap.add_argument('--seed',type=int);a=ap.parse_args()
    if a.command=='register':register()
    elif a.command=='worker':worker(a.seed)
    elif a.command=='run':run()
    else:report()
