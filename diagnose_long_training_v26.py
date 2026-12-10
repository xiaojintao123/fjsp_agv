"""Post-hoc, frozen-checkpoint longitudinal diagnostics; zero optimizer steps.

Each method runs in a separate process to preserve the v10/v8 import graphs.
The original v25 experiment, model selection and independent tests are read-only.
"""
from pathlib import Path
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

import eatp_full_common_v25 as c

ROOT = c.ROOT
STAGE = ROOT / 'experiments/long_training_diagnosis_20261116'
REPORT = ROOT.parent / 'output/长期学习与决策差异诊断-v26-2026-11-16.md'
SEEDS = (90, 91, 92)
EPOCHS = (300, 1000, 2000)
ROLES = dict(main=('task', 'machine', 'agv'), Lei=('high', 'task', 'machine'))


def read(p): return c.read(p)
def write(p, value): c.atomic(p, value)
def lines(p): return [json.loads(s) for s in Path(p).read_text(encoding='utf8').splitlines() if s.strip()]


def setup():
    c.verify()
    assert read(c.STAGE / 'completion_audit.json')['status'] == 'passed'
    inputs = {}
    for method, cell, seed in read(c.STAGE / 'plan.json')['training_order']:
        folder = c.folder(method, cell, seed)
        for name in ('history.jsonl', 'validation.jsonl', 'updates.jsonl'):
            p = folder / name; inputs[p.relative_to(ROOT).as_posix()] = c.sha(p)
        for ep in EPOCHS:
            cp = folder / f'checkpoints/ep_{ep}'; c.verify_bundle(cp)
            for p in cp.iterdir():
                if p.is_file(): inputs[p.relative_to(ROOT).as_posix()] = c.sha(p)
    plan = dict(purpose='longitudinal learning and decision diagnosis after v25 outcomes were known',
        post_hoc=True, training_seeds=list(SEEDS), epochs=list(EPOCHS),
        case_indices=[2, 3], instance_seed=83000,
        instance_scope='reuse fixed validation instances only; no new ranking test or reserved99001',
        primary_semantic='pickup_prefix', literal_control='early and late endpoints only',
        roles={k:list(v) for k,v in ROLES.items()},
        intervention='all eight early300/late2000 role bundles; bundle includes actor and its role normalizer',
        main_AGV='unchanged learned AGV per checkpoint', Lei_AGV='unchanged original fixed SCTA; no intervention',
        role_mixture_not_a_formal_method=True, selection_unchanged=True,
        schedules_primary=96, schedules_literal_control=24, total_shop_schedules=120,
        golden_checks='all 48 unmixed endpoint schedules must reproduce stored validation TTC and fingerprints',
        snapshot_nonforced_per_role_origin_case=24, gaussian_samples_per_snapshot=128,
        replay_modes=[[300,300],[300,2000],[2000,300],[2000,2000],[1000,1000]],
        replay='same raw state and candidates within each method/seed; own actors and role RMS; no cross-method state equivalence claim',
        physical_capture='separate local reservoir RNG, original physical actions unchanged',
        public_state_reward_MS_sigma_unchanged=True, new_training_episodes=0, optimizer_steps=0,
        limitations=['two jnew150 fault levels and one validation instance; exploratory mechanism evidence only',
            'role replacement includes actor and RMS; offline crossed RMS separates input/action changes but not TTC causality',
            'Shapley values describe these frozen mixtures, not independently trained component effects',
            'candidate entropy is decoded Gaussian MC128 for main and exact categorical for Lei',
            'different trajectory distributions across methods; summaries are not same-state cross-method comparisons',
            'prefix interpretation and Lei undisclosed local definitions remain unconfirmed by authors'],
        script_sha256=c.sha(__file__), locked_inputs=inputs)
    if (STAGE/'plan.json').exists():
        assert read(STAGE/'plan.json') == plan
    else:
        STAGE.mkdir(parents=True)
        write(STAGE/'plan.json', plan); write(STAGE/'plan_lock.json', dict(sha256=c.sha(STAGE/'plan.json')))
        (STAGE/'source').mkdir(); (STAGE/'source'/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    return plan


def verify():
    c.verify(); p=read(STAGE/'plan.json')
    assert c.sha(STAGE/'plan.json') == read(STAGE/'plan_lock.json')['sha256']
    assert c.sha(__file__)==p['script_sha256']==c.sha(STAGE/'source'/Path(__file__).name)
    for name,digest in p['locked_inputs'].items(): assert c.sha(ROOT/name)==digest,name
    return p


def curves():
    p=verify(); curves=[]; summaries=[]; update_summaries=[]
    for method,cell,seed in read(c.STAGE/'plan.json')['training_order']:
        folder=c.folder(method,cell,seed); vv=lines(folder/'validation.jsonl'); hh=lines(folder/'history.jsonl')
        assert [r['episode'] for r in vv]==list(range(100,2001,100))
        assert [r['episode'] for r in hh]==list(range(1,2001))
        selected=read(folder/'selection.json')['refs']['selected']['episode']
        for v in vv:
            curves.append(dict(method=method,cell=cell,seed=seed,episode=v['episode'],ttc=v['mean_ttc']))
        at=lambda ep:next(v['mean_ttc'] for v in vv if v['episode']==ep)
        best=min(vv,key=lambda v:(v['mean_ttc'],v['episode']))
        summaries.append(dict(method=method,cell=cell,seed=seed,ep300=at(300),ep1000=at(1000),ep2000=at(2000),
            selected_episode=selected,selected_ttc=at(selected),best_all_episode=best['episode'],best_all_ttc=best['mean_ttc'],
            selected_vs_300_pct=(at(selected)/at(300)-1)*100,final_vs_300_pct=(at(2000)/at(300)-1)*100,
            best_all_not_used_for_new_selection=True,updates=hh[-1]['updates']))
        updates=lines(folder/'updates.jsonl')
        for lo,hi in ((1,300),(301,1000),(1001,2000)):
            for role in ROLES[method]:
                rr=[u['metrics'][role] for u in updates if lo<=u['episode']<=hi]
                fields=('actor_loss','critic_loss','rew_scale','entropy')
                update_summaries.append(dict(method=method,cell=cell,seed=seed,role=role,window=[lo,hi],updates=len(rr),
                    means={f:st.mean(r[f] for r in rr) for f in fields if rr and all(f in r for r in rr)}))
    write(STAGE/'curves.json',dict(status='complete',curves=curves,summaries=summaries,update_summaries=update_summaries,
        caveat='Gaussian entropy is weight entropy, not candidate entropy; normalized critic loss and raw reward scales are not cross-method quality scores'))


def worker(method,cell,seed):
    plan=verify(); dest=STAGE/'diagnosis'/method/cell/f'seed_{seed}'
    if (dest/'results.json').exists():
        assert read(dest/'results.json')['status']=='complete';return
    if method=='main':
        import train_eatp_full_main_v25 as w
        def one(agents,case):return w.checked_episode(agents,case,plan['instance_seed'])
        def env():return w.legacy.prior.old.CheckedEnv.last
        def signature(agents):return w.initial_signatures(agents)
        adapter=None
    else:
        import train_eatp_full_lei_v25 as w
        def one(agents,case):return w.episode(agents,case,plan['instance_seed'])
        def env():return w.prior.w.d.TraceEnv.last
        def signature(agents):return w.prior.state_signatures(agents)
        adapter=w.prior.w
    np,torch,sa,tm=w.np,w.torch,w.sa,w.tm
    torch.set_num_threads(1)
    agents={}; norms={}; sigs={}; network=[]
    for ep in EPOCHS:
        agents[ep]=w.load_model(c.folder(method,cell,seed)/f'checkpoints/ep_{ep}',cell)
        norms[ep]=copy.deepcopy(sa.state_norm_state_dict());sigs[ep]=signature(agents[ep])
        for role in ROLES[method]:
            network.append(dict(episode=ep,role=role,actor_parameter_l2=math.sqrt(sum(float(t.detach().double().square().sum()) for t in agents[ep][role].actor.parameters())),
                RMS_count=float(norms[ep][role]['count'])))
    raw_seen={};original_norm=sa.RunningNorm.__call__
    def capture_norm(self,x):
        out=original_norm(self,x)
        role=next((r for r,n in sa._NORMS.items() if n is self),None)
        if role in ROLES[method]:raw_seen[role]=(np.asarray(x,dtype=np.float32).copy(),out.copy())
        return out
    sa.RunningNorm.__call__=capture_norm
    samples={}; reservoirs={}; counts={}; stats={}; current={}
    def observer(a,state,feats,mask,result):
        role=a.name
        if role not in ROLES[method]:return
        f=np.asarray(feats,dtype=np.float32); m=np.ones(len(f),dtype=np.float32) if mask is None else np.asarray(mask,dtype=np.float32)
        valid=m>0; n=int(valid.sum()); choice=int(result[1]);assert valid[choice]
        d=stats.setdefault(role,dict(calls=0,nonforced=0,clip_sum=0.,candidates_sum=0.,raw_l2_sum=0.,pure_attribute_diff=0,chosen_BEWT_sum=0.))
        d['calls']+=1;d['clip_sum']+=float(np.mean(np.abs(state)>=7.99999))
        if n<=1:return
        d['nonforced']+=1;d['candidates_sum']+=n;d['raw_l2_sum']+=float(np.linalg.norm(result[0]))
        if role=='task':d['chosen_BEWT_sum']+=float(f[choice,0])
        if method=='main':
            k=5 if role=='task' else 3
            pure=int(np.where(valid,f[:,k],-np.inf).argmax()); d['pure_attribute_diff']+=int(choice!=pure)
        if cell!='pickup_prefix' or current['mask'] not in (0,7):return
        key=(current['mask'],current['case'],role)
        raw,reconstructed=raw_seen[role];np.testing.assert_array_equal(state,reconstructed)
        counts[key]=counts.get(key,0)+1
        rows=samples.setdefault(key,[]);rng=reservoirs.setdefault(key,random.Random(26000+current['mask']*100+current['case']*10+ROLES[method].index(role)))
        payload=dict(origin_epoch=300 if current['mask']==0 else 2000,case_index=current['case'],role=role,
            raw_state=raw.tolist(),normalized_state=np.asarray(state).tolist(),features=f.tolist(),mask=m.tolist(),choice=choice)
        if len(rows)<plan['snapshot_nonforced_per_role_origin_case']:rows.append(payload)
        else:
            i=rng.randrange(counts[key])
            if i<len(rows):rows[i]=payload
    if method=='main':
        original_act=w.old.base.light_trace
        def trace(self,state,feats,deterministic=False,mask=None,critic_state=None):
            r=original_act(self,state,feats,deterministic,mask,critic_state);observer(self,state,feats,mask,r);return r
        w.old.base.light_trace=trace
    else:
        original_act=adapter.LeiAgent.act
        def trace(self,state,feats,deterministic=False,mask=None,critic_state=None):
            r=original_act(self,state,feats,deterministic,mask,critic_state);observer(self,state,feats,mask,r);return r
        adapter.LeiAgent.act=trace
    validation=lines(c.folder(method,cell,seed)/'validation.jsonl')
    cases=read(c.STAGE/'plan.json')['cases']; rows=[]
    masks=[0,7,1,2,4,3,5,6] if cell=='pickup_prefix' else [0,7]
    from main_followup_common_v15 import norm_equal
    for mask in masks:
        hybrid=dict(agents[300]);normal=copy.deepcopy(norms[300])
        for i,role in enumerate(ROLES[method]):
            ep=2000 if mask&(1<<i) else 300
            hybrid[role]=agents[ep][role];normal[role]=copy.deepcopy(norms[ep][role])
        sa.load_state_norm(normal);sa.set_norm_training(False)
        if adapter:adapter.AGENTS.update(hybrid)
        for ci in plan['case_indices']:
            current.update(mask=mask,case=ci);stats={}
            start=time.time();r=one(hybrid,cases[ci]);info=r[-1];e=env()
            assert info['done'] and abs(r[0]-info['independent_ttc'])<=1e-7
            norm_equal(normal,sa.state_norm_state_dict(),np)
            idle=float(e.cum_machine_idle_time/len(e.machines));penalty=float(tm.ALPHA_IDLE)*idle
            initial=float(info['reward_expected']+r[0]+penalty)
            assert abs(info['reward_total']-info['reward_expected'])<=1e-4
            golden=False
            if mask in (0,7):
                ep=300 if mask==0 else 2000
                reference=next(x for x in next(v for v in validation if v['episode']==ep)['rows'] if x['case_index']==ci and x['seed']==plan['instance_seed'])
                assert abs(r[0]-reference['ttc'])<=1e-7 and info['workload_fingerprint']==reference['workload_fingerprint']
                golden=True
            summary={}
            for role,s in stats.items():
                n=s['nonforced'];summary[role]=dict(s,mean_clip_fraction=s['clip_sum']/s['calls'],
                    mean_valid_candidates=s['candidates_sum']/n if n else None,
                    mean_raw_l2=s['raw_l2_sum']/n if n else None,
                    pure_attribute_choice_difference=s['pure_attribute_diff']/n if n and method=='main' else None,
                    mean_chosen_BEWT=s['chosen_BEWT_sum']/n if n and role=='task' else None)
            row=dict(method=method,cell=cell,seed=seed,mask=mask,roles=list(ROLES[method]),case_index=ci,
                instance_seed=plan['instance_seed'],ttc=r[0],decisions=r[1],done=True,
                mean_machine_idle=idle,idle_penalty=penalty,initial_ewt=initial,reward_total=info['reward_total'],
                reward_identity_verified=True,workload_fingerprint=info['workload_fingerprint'],golden_endpoint=golden,
                admission=info.get('admission'),holding_wait=info.get('holding_wait'),decision_metrics=summary,wall_seconds=time.time()-start)
            rows.append(row);write(dest/f'mask_{mask}_case_{ci}.json',row)
            write(dest/'progress.json',dict(status='running',phase='rollout',completed=len(rows),total=len(masks)*2))
            print(method,cell,seed,'rollout',len(rows),'/',len(masks)*2,flush=True)
    replay=[]
    if cell=='pickup_prefix':
        flat=[s for key in sorted(samples) for s in samples[key]]
        for si,snap in enumerate(flat):
            role=snap['role'];f=torch.tensor(snap['features'],dtype=torch.float32)[None];m=torch.tensor(snap['mask'],dtype=torch.float32)[None]
            valid=m[0]>0; n=int(valid.sum());outputs={}
            width=5 if role=='task' else 3
            generator=torch.Generator().manual_seed(268000+seed*10000+si)
            eps=torch.randn(plan['gaussian_samples_per_snapshot'],width,generator=generator)
            for ae,ne in plan['replay_modes']:
                a=agents[ae][role];sa.load_state_norm(norms[ne]);sa.set_norm_training(False)
                state=sa.get_norm(role,len(snap['raw_state']))(np.asarray(snap['raw_state'],dtype=np.float32))
                with torch.no_grad():
                    raw,std=a.actor(torch.as_tensor(state)[None])
                    if adapter:
                        adapter.AGENTS.update(agents[ae]);scores=adapter.logits(role,raw,f,m,1.);choice=int(scores.argmax(-1));probs=scores.softmax(-1)[0]
                    else:
                        scores=tm.candidate_logits(role,raw,f,m,a.logit_scale)
                        choice=int(tm.select_candidate_indices(role,raw,f,m,a.logit_scale))
                        sampled=raw+std*eps
                        ids=tm.select_candidate_indices(role,sampled,f.expand(len(eps),-1,-1),m.expand(len(eps),-1),a.logit_scale)
                        probs=torch.bincount(ids,minlength=f.shape[1]).float()/len(eps)
                    pp=probs[valid];entropy=float(-(pp[pp>0]*pp[pp>0].log()).sum())/math.log(n)
                    if ae==ne==snap['origin_epoch']:
                        np.testing.assert_array_equal(state,np.asarray(snap['normalized_state'],dtype=np.float32));assert choice==snap['choice']
                    outputs[f'{ae}/{ne}']=dict(choice=choice,normalized_candidate_entropy=entropy,
                        deterministic_choice_probability=float(probs[choice]),raw_l2=float(raw.norm()),clip_fraction=float(np.mean(np.abs(state)>=7.99999)),
                        chosen_BEWT=float(f[0,choice,0]) if role=='task' else None)
            replay.append(dict(role=role,origin_epoch=snap['origin_epoch'],case_index=snap['case_index'],valid_candidates=n,outputs=outputs))
        write(dest/'snapshots.json',dict(rows=flat,sampling='independent local reservoir RNG; nonforced only'))
        write(dest/'replay.json',dict(rows=replay,same_physical_inputs_within_each_snapshot=True,source_inputs_and_choices_exact=True))
    for ep in EPOCHS:assert sigs[ep]==signature(agents[ep])
    verify()
    write(dest/'results.json',dict(status='complete',method=method,cell=cell,seed=seed,rows=rows,network=network,
        replay_snapshots=len(replay),new_training_episodes=0,optimizer_steps=0,parameters_unchanged=True,
        golden_endpoints=sum(r['golden_endpoint'] for r in rows)))
    write(dest/'progress.json',dict(status='complete',completed=len(rows),total=len(rows)))


def report():
    p=verify();allrows=[];replay_groups={};bundles=[]
    for cell in ('pickup_prefix','literal'):
        for seed in SEEDS:
            for method in ('main','Lei'):
                folder=STAGE/'diagnosis'/method/cell/f'seed_{seed}'
                result=read(folder/'results.json');assert result['status']=='complete' and result['parameters_unchanged']
                allrows+=result['rows']
                if cell=='pickup_prefix':
                    rr=read(folder/'replay.json')['rows']
                    for role in ROLES[method]:replay_groups.setdefault((method,role),[]).extend(r for r in rr if r['role']==role)
    assert len(allrows)==120 and sum(r['golden_endpoint'] for r in allrows)==48
    for ci in p['case_indices']:
        assert len({r['workload_fingerprint'] for r in allrows if r['case_index']==ci})==1
    for method in ('main','Lei'):
        rr=[r for r in allrows if r['method']==method and r['cell']=='pickup_prefix']
        games={}
        for seed in SEEDS:
            for ci in p['case_indices']:
                one={r['mask']:r for r in rr if r['seed']==seed and r['case_index']==ci}
                contributions={}
                for i,role in enumerate(ROLES[method]):
                    value=0.
                    for subset in range(8):
                        if subset&(1<<i):continue
                        k=subset.bit_count();weight=math.factorial(k)*math.factorial(2-k)/math.factorial(3)
                        value+=weight*(one[subset|(1<<i)]['ttc']-one[subset]['ttc'])
                    contributions[role]=value
                assert abs(sum(contributions.values())-(one[7]['ttc']-one[0]['ttc']))<1e-7
                games[f'{seed}/{ci}']=dict(early_ttc=one[0]['ttc'],late_ttc=one[7]['ttc'],contributions=contributions,
                    pure_late_reward_minus_early=one[7]['reward_total']-one[0]['reward_total'],
                    pure_late_idle_penalty_minus_early=one[7]['idle_penalty']-one[0]['idle_penalty'])
        mean_early=st.mean(g['early_ttc'] for g in games.values());mean_late=st.mean(g['late_ttc'] for g in games.values())
        bundles.append(dict(method=method,early_ttc=mean_early,late_ttc=mean_late,change_pct=(mean_late/mean_early-1)*100,
            mean_contributions={role:st.mean(g['contributions'][role] for g in games.values()) for role in ROLES[method]},games=games))
    replay_summary=[]
    for (method,role),rr in replay_groups.items():
        out=dict(method=method,role=role,snapshots=len(rr),
            actual_late_vs_early_choice_change=st.mean(r['outputs']['300/300']['choice']!=r['outputs']['2000/2000']['choice'] for r in rr),
            actor_only_choice_change_early_RMS=st.mean(r['outputs']['300/300']['choice']!=r['outputs']['2000/300']['choice'] for r in rr),
            RMS_only_choice_change_early_actor=st.mean(r['outputs']['300/300']['choice']!=r['outputs']['300/2000']['choice'] for r in rr),modes={})
        for mode in ('300/300','1000/1000','2000/2000','300/2000','2000/300'):
            out['modes'][mode]={key:st.mean(r['outputs'][mode][key] for r in rr)
                for key in ('normalized_candidate_entropy','deterministic_choice_probability','raw_l2','clip_fraction')}
        replay_summary.append(out)
    result=dict(status='complete',new_shop_schedules=120,golden_endpoint_replays=48,new_training_episodes=0,optimizer_steps=0,
        role_bundle_attribution=bundles,replay_summary=replay_summary,all_original_sources_and_models_unchanged=True,
        original_v25_ranking_and_selection_unchanged=True,all_results_retained=True,limitations=p['limitations'])
    write(STAGE/'results.json',result)
    cv=read(STAGE/'curves.json');s=cv['summaries']
    text=['# 长期学习与决策差异诊断（v26）','','本轮为v25结果已知后的机制诊断。新增训练0回合、优化器更新0步；原v25源代码、模型、选模和测试结果均保持不变。',
        '', '## 完整固定验证曲线', '', '|方法/语义|第300回合|第1000回合|第2000回合|预登记后期选模|后期选模相对300|','|---|---:|---:|---:|---:|---:|']
    for method,cell in itertools.product(('main','Lei'),('literal','pickup_prefix')):
        rr=[r for r in s if r['method']==method and r['cell']==cell];a=st.mean(r['ep300'] for r in rr);b=st.mean(r['selected_ttc'] for r in rr)
        text.append(f'|{method}/{cell}|{a:.2f}|{st.mean(r["ep1000"] for r in rr):.2f}|{st.mean(r["ep2000"] for r in rr):.2f}|{b:.2f}|{(b/a-1)*100:+.2f}%|')
    text+=['','## 角色替换对完整排程的贡献','','jnew150轻/重故障，固定验证实例83000，三个训练seed。主分析采用取料前缀；主方法替换任务/机器/AGV，Lei替换高层/任务/机器且AGV始终保留原固定SCTA。每角色同时使用对应时期的actor与归一化快照。八种组合均保留。',
        '', '|方法|早期TTC|晚期TTC|晚期变化|角色Shapley贡献（TTC单位）|','|---|---:|---:|---:|---|']
    for b in bundles:
        labels=', '.join(f'{r} {v:+.2f}' for r,v in b['mean_contributions'].items())
        text.append(f'|{b["method"]}|{b["early_ttc"]:.2f}|{b["late_ttc"]:.2f}|{b["change_pct"]:+.2f}%|{labels}|')
    text+=['','贡献负值表示替换成晚期角色降低TTC；正值表示提高TTC。这是冻结组合的条件贡献，不是单独重训该角色的预期收益。每seed、每故障等级结果均在results.json中保留。',
        '', '## 同状态下的选择与探索变化', '', '|方法/角色|快照数|早→晚选择变化|仅换actor（早RMS）|仅换RMS（早actor）|早/晚候选熵|早/晚首选采样概率|', '|---|---:|---:|---:|---:|---|---|']
    for r in replay_summary:
        a=r['modes']['300/300'];b=r['modes']['2000/2000']
        text.append(f'|{r["method"]}/{r["role"]}|{r["snapshots"]}|{r["actual_late_vs_early_choice_change"]:.2%}|{r["actor_only_choice_change_early_RMS"]:.2%}|{r["RMS_only_choice_change_early_actor"]:.2%}|{a["normalized_candidate_entropy"]:.4f}/{b["normalized_candidate_entropy"]:.4f}|{a["deterministic_choice_probability"]:.2%}/{b["deterministic_choice_probability"]:.2%}|')
    text+=['','主方法候选熵由每快照128次σ=1高斯权重经真实解码估计，Lei为精确categorical熵。固定σ的权重高斯熵不能用来判断候选探索是否充足。快照只在各方法、各seed内部进行相同物理状态的时间比较；双方轨迹不同，不声称跨方法状态一致。',
        '', '## 奖励与检查','','每次排程记录TTC、机器平均空闲、α=10空闲惩罚及完整奖励，并复核 reward_total = initial_EWT - TTC - 10×平均机器空闲。奖励差异可能同时包含拖期和空闲的权衡，不能只按奖励大小判断TTC改善。归一化critic loss、raw reward scale不能直接跨算法判断学习质量。',
        '', '共120次冻结排程，其中48次原生端点逐次复现原验证TTC与实例指纹。三个时期网络参数未改，归一化器在排程内冻结。所有输入和原模型哈希复核通过。',
        '', '## 解释边界','','两个故障等级、一个既有验证实例属于定位性样本，不能替代六工况20新实例的原v25排名测试。取料前缀及Lei未公开细节的本地定义仍未获得作者确认；不因本诊断改变论文公开的状态、奖励、MS=1、σ=1或削弱Lei。']
    REPORT.write_text('\n'.join(text)+'\n',encoding='utf8')
    write(STAGE/'completion_audit.json',dict(status='passed',schedules=120,golden_endpoints=48,report=str(REPORT),report_sha256=c.sha(REPORT)))


def run():
    setup();curves();logs=STAGE/'logs';logs.mkdir(exist_ok=True)
    state=dict(status='running',controller_pid=os.getpid(),started=time.time(),total_jobs=12)
    wake=None
    try:
        if os.name=='nt':
            import ctypes
            wake=ctypes.WinDLL('kernel32',use_last_error=True).SetThreadExecutionState
            wake.argtypes=[ctypes.c_uint32];wake.restype=ctypes.c_uint32;wake(0x80000001)
        jobs=[(m,cell,s) for cell in ('pickup_prefix','literal') for s in SEEDS for m in ('main','Lei')]
        for i,(method,cell,seed) in enumerate(jobs):
            state.update(job=f'{method}/{cell}/{seed}',completed_jobs=i,updated=time.time());write(STAGE/'pipeline_status.json',state)
            target=STAGE/'diagnosis'/method/cell/f'seed_{seed}/results.json'
            if target.exists() and read(target)['status']=='complete':continue
            stamp=time.time_ns();out=logs/f'{method}_{cell}_{seed}_{stamp}.out.log';err=logs/f'{method}_{cell}_{seed}_{stamp}.err.log'
            with out.open('wb') as stdout,err.open('wb') as stderr:
                child=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'worker','--method',method,'--cell',cell,'--seed',str(seed)],cwd=ROOT,stdout=stdout,stderr=stderr,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                state.update(child_pid=child.pid,stdout=str(out),stderr=str(err));write(STAGE/'pipeline_status.json',state)
                while child.poll() is None:
                    state.update(updated=time.time());write(STAGE/'pipeline_status.json',state);time.sleep(3)
            assert child.returncode==0,f'Worker failed; see {err}'
        report();state.update(status='complete',completed_jobs=12,child_pid=None,finished=time.time());write(STAGE/'pipeline_status.json',state)
    except BaseException as error:
        state.update(status='failed',error=str(error),finished=time.time());write(STAGE/'pipeline_status.json',state);raise
    finally:
        if wake:wake(0x80000000)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['setup','curves','worker','report','run'])
    p.add_argument('--method',choices=['main','Lei']);p.add_argument('--cell',choices=['literal','pickup_prefix'])
    p.add_argument('--seed',type=int,choices=SEEDS);a=p.parse_args()
    if a.mode=='worker':worker(a.method,a.cell,a.seed)
    else:globals()[a.mode]()
