"""One-decision machine interventions with current task and AGV held fixed.

Sample snapshots before alternative outcomes. Later all agents follow the
frozen attention policy with AGV residual off, responding to the new state.
"""
import argparse
import copy
import ctypes
import inspect
import json
import math
import os
import pickle
import random
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

import machine_joint_audit_v36 as audit
import machine_counterfactual_v30 as suffix

v35=audit.previous
ROOT=audit.ROOT
STAGE=ROOT/'experiments/machine_suffix_counterfactual_20261119'
read,sha,atomic=audit.read,audit.sha,audit.atomic
STRATA=('2/2','2/3','3/3')
ARMS=('full','rule_only','original_rule')


def register():
    audit.verify();assert not (STAGE/'plan.json').exists()
    (STAGE/'source').mkdir(parents=True)
    names=['machine_suffix_cf_v37.py','live_machine_suffix_cf_v37.py']
    for n in names:(STAGE/'source'/n).write_bytes((ROOT/n).read_bytes())
    previous=read(v35.prev.STAGE/'plan.json')
    p=dict(client_date='2026-11-19',purpose='causal suffix diagnosis for machine rule/residual choices, not independent method ranking',
        seeds=[310,311,312],cases=previous['cases'],instances=[97011,97012],anchor_schedules=36,
        strata=list(STRATA),strata_semantics='available machines / machines used in PDR priority normalization; only nonforced decisions',
        sampling='one uniform private reservoir sample per available stratum per anchor; no outcome-based selection, no substitute if stratum absent',
        reservoir_seed='37000000+source_seed*10000+case_index*100+instance-97000+stratum_index*1000000',
        max_states=108,max_unique_suffix_runs=324,arms=list(ARMS),
        choices=dict(full='current attention prior+machine residual, native categorical mix argmax',
            rule_only='same attention machine rule weights and fixed MS1, residual omitted only to choose this one machine; native categorical mix argmax',
            original_rule='same-source selected original Gaussian machine actor mean using own saved RMS on identical raw state/candidates, fixed MS1 and frozen learned-PDR exact tie rule'),
        intervention='only replace current machine ID, retain current task index/job/operation and AGV ID; subsequent all3 actors and RMS frozen, follow current full attention policy with AGV residual off',
        deduplication='run each distinct machine ID once at each state; all three logical arms retained with mapping to unique result',
        checkpoint_rule='reuse v33/v34 selected source checkpoints unchanged; no new selection; source310 attention200,311/312attention300',
        lock='all sampled snapshots and all method machine choices locked before any alternative continuation outcome',
        preflight='first anchor plus one original-choice suffix exact replay before remaining anchors; original-only engineering preflight retained separately, never changes sampling or hypotheses',
        native_gate='exact suffix actions/times/rewards/machine critic values, final TTC, job completion times, makespan, idle, waits, fault events and global/environment RNG; no relaxed tolerance',
        fault_gate='same exogenous fault/repair events on shared time horizon; variable transport, fuzzy transport and rework disabled',
        metrics=['final independently recomputed TTC','full undiscounted paper reward','suffix discounted reward gamma0.99','suffix machine GAE lambda0.95','machine idle penalty','AGV wait','drop wait','makespan'],
        analysis='report both alternatives vs full, all sampled states and changed-machine subset, per source/case/stratum; retain all zero/negative results; states nested in36 anchors and3 source models',
        material_TTC_reduction_pct=1.,no_automatic_training=True,new_training_episodes=0,optimizer_steps=0,
        source_sha256={n:sha(ROOT/n) for n in names},helper_sha256={'machine_counterfactual_v30.py':sha(ROOT/'machine_counterfactual_v30.py')},
        audit_plan_sha256=sha(audit.STAGE/'plan.json'),audit_review_sha256=sha(audit.STAGE/'completion_review.json'),
        v34_manifest_sha256=sha(v35.prev.STAGE/'result_manifest.json'),
        limits=['existing exposed instances, no independent performance confirmation','only the current task and AGV are fixed; later decisions react normally to altered state',
            'one-decision suffix effects cannot be added across states or treated as a deployable scheduling policy','original-rule actor is a reference, not an optimal-action oracle',
            'frozen deterministic suffix returns and GAE are not historical training advantages','full paper reward can trade off tardiness and idle; direction disagreement alone is not an implementation bug',
            'no follow-on training or reward/public-parameter changes without separately justified and locked protocol'])
    atomic(STAGE/'plan.json',p);atomic(STAGE/'plan_lock.json',dict(sha256=sha(STAGE/'plan.json')))
    r=STAGE/'research';r.mkdir()
    (r/'protocol.md').write_text('''# v37 单次选机续跑反事实\n\n来源310/311/312的既有selected注意力模型，AGV残差关闭。六故障工况、两个已打开实例，共36条基准排程，必须准确重放v34 mask0。每条按可用/归一化候选数2/2、2/3、3/3用独立随机源均匀抽1状态，最多108状态。缺失层原样报告，不按结果补样。\n\n在原collector调用env.step(action)之前克隆完整环境和环境/全局/模糊运输RNG，保存前缀奖励及EWT/idle，当前任务/AGV固定。当前机器分别取完整策略、仅规则（含MS1）、同源原版规则（含MS1和原并列规则）的选择，所有选择都只能用当前观测。后续全部决策仍按冻结的完整候选策略执行，AGV残差保持关闭，归一化不更新。\n\n全部快照和方法选择在替代续跑前锁定。同机器ID只续跑一次，三种逻辑方法结果全部保留。先做首锚点完整策略原分支的工程预检，再完成其余锚点；该预检只复现已知原分支，不打开替代结果，单独保留。\n\n每状态原机器分支必须精确复现全部后续动作、时间、奖励、机器value、TTC、完工时间、空闲、等待、故障事件和最终RNG。替代分支必须保持共同时间段外生故障事件不变。逐分支核验full reward = initial EWT - TTC - idle penalty以及独立TTC。\n\n按来源seed、六工况、三个候选层分解TTC与完整论文奖励的联合改善/分歧，报告全体和实际换机子集。至少降低1%定义为本诊断中的实质改善，统计全部正负结果，不挑最好状态。折扣回报与GAE仅是冻结续跑探针，不冒充训练优势。不能把单次替代收益累加为新策略收益，不据此宣称超越Lei或自动启动训练。有限持久控制器按预检、36锚点、快照锁、分支、汇总顺序执行并支持恢复。\n''',encoding='utf8')
    (r/'research-state.yaml').write_text('phase: preregistered\ntraining_started: false\n',encoding='utf8')
    (r/'research-log.md').write_text('# Log\n\nRegistered v37 before new snapshots or suffix outcomes.\n',encoding='utf8')
    (r/'findings.md').write_text('# Findings\n\nPending frozen suffix diagnosis.\n',encoding='utf8')
    subprocess.run(['git','init','--quiet',str(STAGE)],check=True)
    subprocess.run(['git','-C',str(STAGE),'add','plan.json','plan_lock.json','source','research'],check=True)
    subprocess.run(['git','-C',str(STAGE),'commit','--quiet','-m','research(protocol): fixed task AGV machine rule suffix counterfactual'],check=True)
    print('registered',sha(STAGE/'plan.json'),flush=True)


def verify():
    audit.verify();p=read(STAGE/'plan.json')
    assert sha(STAGE/'plan.json')==read(STAGE/'plan_lock.json')['sha256']
    assert sha(audit.STAGE/'plan.json')==p['audit_plan_sha256'] and sha(audit.STAGE/'completion_review.json')==p['audit_review_sha256']
    assert sha(v35.prev.STAGE/'result_manifest.json')==p['v34_manifest_sha256']
    for n,h in p['source_sha256'].items():assert sha(ROOT/n)==h==sha(STAGE/'source'/n)
    for n,h in p['helper_sha256'].items():assert sha(ROOT/n)==h
    return p


def context(seed):
    w,aa,norms,episode,refs=v35.context(seed)
    v35.install_norm(w,norms,0)
    assert w.config.DECODE_FILTER_ORDER=='after_priority' and w.config.MACHINE_TIE_POLICY=='learned_pdr'
    assert dict(w.config.W_ADJ_VALUES)==dict(task=5.,machine=1.,agv=5.)
    for agents in aa.values():
        for a in agents.values():a.actor.eval();a.critic.eval()
    return w,aa,norms,episode,refs


def afolder(seed,ci,inst):return STAGE/'anchors'/f'seed_{seed}'/f'c{ci}_i{inst}'


def anchor_one(w,aa,norms,episode,seed,ci,inst):
    import candidate_policy_v32 as policy
    p=read(STAGE/'plan.json');case=p['cases'][ci];agents=aa['attention'];w.configure('breakdown',case)
    cls=w.legacy.prior.old.CheckedEnv;tm,np,torch=w.tm,w.np,w.torch
    old_step=cls.step;own_step=cls.__dict__.get('step');old_reward=tm.compute_reward;old_norm=w.sa.RunningNorm.__call__
    private={key:random.Random(37000000+seed*10000+ci*100+inst-97000+i*1000000) for i,key in enumerate(STRATA)}
    counts={key:0 for key in STRATA};chosen={};raw_machine=None;actions=[];rewards=[];values=[]
    def normalization(n,x):
        nonlocal raw_machine
        result=old_norm(n,x)
        if w.sa._NORMS.get('machine') is n:raw_machine=np.asarray(x,dtype=np.float32).copy()
        return result
    def reward(env,ewt,idle):
        result=old_reward(env,ewt,idle);rewards.append(float(result[0]));return result
    def observed(env,action=None):
        if action is not None:
            frame=inspect.currentframe().f_back
            assert frame.f_code is tm.collect_episode.__code__
            loc=frame.f_locals;record=suffix.action_record(env,action);actions.append(record);values.append(float(loc['mv']))
            if loc['machine_active']:
                mm=np.asarray(loc['machine_mask']);nf=int((mm>0).sum());nn=int((mm!=0).sum());key=f'{nf}/{nn}'
                if key in counts:
                    counts[key]+=1
                    if private[key].randrange(counts[key])==0:
                        mids=loc['mids'];f,m=agents['machine']._feats_tensor(loc['mc'],mm)
                        current=np.asarray(loc['mw'],dtype=np.float32)
                        with torch.no_grad():
                            prior=policy.ORIGINAL_LOGITS('machine',torch.as_tensor(current)[None,:3],f,m,1.)
                            rule_index=int(audit.mixed(prior,m,torch).argmax(-1))
                            n=w.sa.RunningNorm(len(raw_machine));n.load_state_dict(norms['original']['machine'])
                            original_weights,_=aa['original']['machine'].actor(torch.as_tensor(n(raw_machine))[None])
                            old_mode=policy.MODE
                            try:
                                policy.MODE='original';original_index=int(policy.ORIGINAL_SELECT('machine',original_weights,f,m,1.))
                            finally:policy.MODE=old_mode
                        assert bool(m[0,rule_index]>0) and bool(m[0,original_index]>0)
                        clone=copy.deepcopy(env,{id(env.cfg):None})
                        assert clone.rng.getstate()==env.rng.getstate()
                        assert clone.task_pool[action[0]]['job'] is next(j for j in clone.jobs if j.job_id==record['job_id'])
                        chosen[key]=dict(env=clone,global_rng=suffix.global_rng(w),decision_index=len(rewards),original_action=list(action),
                            valid_machines=[mid for mid,mask in zip(mids,mm) if mask>0],previous_ewt=float(loc['prev_ewt']),previous_idle=float(loc['prev_idle']),initial_ewt=float(loc['initial_ewt']),
                            prefix_rewards=list(rewards),original_machine_value=float(loc['mv']),machine_state=np.asarray(loc['ms']).tolist(),machine_raw_state=raw_machine.tolist(),
                            machine_features=np.asarray(loc['mc']).tolist(),machine_mask=mm.tolist(),machine_mean=current.tolist(),original_rule_weights=original_weights[0].numpy().tolist(),
                            current_task=record,source=seed,case_index=ci,instance=inst,stratum=key,
                            choices=dict(full=int(action[1]),rule_only=int(mids[rule_index]),original_rule=int(mids[original_index])))
            del frame
        return old_step(env,action)
    cls.step=observed;tm.compute_reward=reward;w.sa.RunningNorm.__call__=normalization
    try:
        with v35.Policy(w,agents,0),suffix.fault_observer(cls):r=episode(agents,case,inst,training=False,collect=False)
    finally:
        tm.compute_reward=old_reward;w.sa.RunningNorm.__call__=old_norm
        if own_step is None:del cls.step
        else:cls.step=own_step
    env=cls.last;assert env._disruption_on('breakdown') and not env._disruption_on('transport') and not env._disruption_on('rework')
    assert sys.modules['env.agv']._FUZZY_AMP==0.
    assert len(actions)==len(rewards)==len(values)==r[1] and sum(rewards)==r[-1]['reward_total']
    outcome=suffix.ending(w,env,rewards,values)
    reference=read(v35.prev.resultpath(seed,ci,inst,0))
    assert outcome['ttc']==r[0] and abs(reference['ttc']-r[0])<1e-7 and abs(reference['reward']-r[-1]['reward_total'])<1e-5
    assert r[-1]['workload_fingerprint']==reference['workload_fingerprint']
    dest=afolder(seed,ci,inst);specs=[]
    for key in STRATA:
        if key not in chosen:continue
        s=chosen[key];path=dest/f'state_{key.replace("/","_")}.pkl';suffix.put_pickle(path,s)
        specs.append(dict(path=str(path),sha256=sha(path),stratum=key,decision_index=s['decision_index'],current_task=s['current_task'],
            choices=s['choices'],valid_machines=s['valid_machines'],original_machine=s['choices']['full']))
    suffix.put_pickle(dest/'ending_rng.pkl',dict(global_rng=suffix.global_rng(w),environment_rng=env.rng.getstate()))
    row=dict(status='complete',source=seed,case_index=ci,instance=inst,counts=counts,missing_strata=[key for key in STRATA if key not in chosen],snapshots=specs,
        original_validation_exact=True,workload_fingerprint=r[-1]['workload_fingerprint'],actions=actions,rewards=rewards,machine_values=values,
        full_reward=r[-1]['reward_total'],outcome=outcome,ending_rng_path=str(dest/'ending_rng.pkl'),ending_rng_sha256=sha(dest/'ending_rng.pkl'),
        plan_sha256=sha(STAGE/'plan.json'))
    atomic(dest/'anchor.json',row);return row


def anchors(seed,limit=None):
    from check_candidate_v32 import equal
    p=verify();w,aa,norms,episode,refs=context(seed);agents=aa['attention']
    before={a:v35.prev.frozen.parameter_hash(x) for a,x in aa.items()};normal=copy.deepcopy(w.sa.state_norm_state_dict());n=0
    for ci in range(6):
        for inst in p['instances']:
            if limit is not None and n>=limit:return
            path=afolder(seed,ci,inst)/'anchor.json'
            if path.exists():
                row=read(path);assert row['plan_sha256']==sha(STAGE/'plan.json')
                for spec in row['snapshots']:assert sha(spec['path'])==spec['sha256']
            else:row=anchor_one(w,aa,norms,episode,seed,ci,inst)
            equal(normal,w.sa.state_norm_state_dict(),w.torch,w.np);assert before=={a:v35.prev.frozen.parameter_hash(x) for a,x in aa.items()}
            n+=1;atomic(STAGE/'progress'/f'anchors_{seed}.json',dict(status='running',completed=n,total=12,states=sum(len(read(f)['snapshots']) for f in (STAGE/'anchors'/f'seed_{seed}').glob('*/anchor.json'))))
            print(f'anchor seed{seed} c{ci} i{inst} strata{list(row["counts"])} {n}/12',flush=True)
    verify();atomic(STAGE/'progress'/f'anchors_{seed}.json',dict(status='complete',completed=12,total=12,models_optimizers_RMS_unchanged=True))


def lock():
    p=verify();specs=[];missing=[]
    for seed in p['seeds']:
        assert read(STAGE/'progress'/f'anchors_{seed}.json')['status']=='complete'
        for ci in range(6):
            for inst in p['instances']:
                path=afolder(seed,ci,inst)/'anchor.json';a=read(path)
                missing.extend(dict(source=seed,case_index=ci,instance=inst,stratum=key) for key in a['missing_strata'])
                for snap in a['snapshots']:
                    assert sha(snap['path'])==snap['sha256']
                    mids=[snap['choices']['full']]+sorted(set(snap['choices'].values())-{snap['choices']['full']})
                    assert all(m in snap['valid_machines'] for m in mids)
                    specs.append(dict(source=seed,case_index=ci,instance=inst,anchor_path=str(path),anchor_sha256=sha(path),snapshot=snap,machine_ids=mids))
    value=dict(status='locked',records=specs,states=len(specs),logical_branches=3*len(specs),unique_continuations=sum(len(s['machine_ids']) for s in specs),missing_strata=missing,
        locked_before_alternative_outcomes=True,plan_sha256=sha(STAGE/'plan.json'))
    path=STAGE/'snapshot_lock.json'
    if path.exists():assert read(path)==value
    else:atomic(path,value)
    print('locked states',len(specs),'unique continuations',value['unique_continuations'],flush=True)


def preflight():
    from check_candidate_v32 import equal
    verify();path=afolder(310,0,97011)/'anchor.json';a=read(path)
    assert a['snapshots'];snap=a['snapshots'][0]
    w,aa,norms,episode,refs=context(310);normal=copy.deepcopy(w.sa.state_norm_state_dict());before={k:v35.prev.frozen.parameter_hash(v) for k,v in aa.items()}
    w.configure('breakdown',read(STAGE/'plan.json')['cases'][0]);w.sa.set_norm_training(False)
    payload=pickle.loads(Path(snap['path']).read_bytes());assert payload['choices']['full']==payload['original_action'][1]
    assert all(mid in payload['valid_machines'] for mid in payload['choices'].values())
    with v35.Policy(w,aa['attention'],0):row,endrng=suffix.continuation(w,aa['attention'],snap,snap['choices']['full'])
    suffix.original_gate(a,payload,row,endrng);fault=suffix.fault_gate(a,row)
    equal(normal,w.sa.state_norm_state_dict(),w.torch,w.np);assert before=={k:v35.prev.frozen.parameter_hash(v) for k,v in aa.items()}
    atomic(STAGE/'preflight/native_first.json',dict(status='passed',source=310,snapshot_sha256=snap['sha256'],original_suffix_exact=True,all_actions_rewards_values_times_RNG=True,
        fault_stream_gate=fault,outcome=row['outcome'],technical_native_only_continuations=1,new_training_episodes=0,optimizer_steps=0,plan_sha256=sha(STAGE/'plan.json')))
    print('native suffix preflight passed',flush=True)


def branch_folder(spec):return STAGE/'branches'/f'seed_{spec["source"]}'/f'c{spec["case_index"]}_i{spec["instance"]}_{spec["snapshot"]["stratum"].replace("/","_")}'


def branches(seed):
    from check_candidate_v32 import equal
    p=verify();locked=read(STAGE/'snapshot_lock.json');assert locked['locked_before_alternative_outcomes']
    specs=[r for r in locked['records'] if r['source']==seed]
    w,aa,norms,episode,refs=context(seed);agents=aa['attention'];normal=copy.deepcopy(w.sa.state_norm_state_dict());before={k:v35.prev.frozen.parameter_hash(v) for k,v in aa.items()}
    completed=0;total=sum(len(s['machine_ids']) for s in specs)
    for spec in specs:
        assert sha(spec['anchor_path'])==spec['anchor_sha256'];a=read(spec['anchor_path']);snap=spec['snapshot'];assert sha(snap['path'])==snap['sha256']
        payload=pickle.loads(Path(snap['path']).read_bytes())
        w.configure('breakdown',p['cases'][spec['case_index']]);w.sa.set_norm_training(False)
        control=None
        for index,mid in enumerate(spec['machine_ids']):
            path=branch_folder(spec)/f'machine_{mid}.json'
            if path.exists():
                row=read(path);assert row['snapshot_sha256']==snap['sha256'] and row['snapshot_lock_sha256']==sha(STAGE/'snapshot_lock.json')
            else:
                with v35.Policy(w,agents,0):row,endrng=suffix.continuation(w,agents,snap,mid)
                if index==0:suffix.original_gate(a,payload,row,endrng)
                fault=suffix.fault_gate(a,row)
                # Same task/op/AGV on this first action; only the machine differs.
                first=row['actions'][0];base=payload['current_task']
                for k in ('time','task_index','job_id','op_idx','task_type','agv_id'):assert first[k]==base[k]
                assert first['machine_id']==mid
                row.update(status='complete',source=seed,case_index=spec['case_index'],instance=spec['instance'],stratum=snap['stratum'],machine_id=mid,
                    decision_index=snap['decision_index'],original_choice=index==0,original_suffix_exact=index==0,fault_stream_gate=fault,
                    fixed_task_AGV=True,snapshot_sha256=snap['sha256'],snapshot_lock_sha256=sha(STAGE/'snapshot_lock.json'),plan_sha256=sha(STAGE/'plan.json'))
                atomic(path,row)
            if index==0:assert row['original_suffix_exact'];control=row
            else:assert control is not None and control['original_suffix_exact']
            equal(normal,w.sa.state_norm_state_dict(),w.torch,w.np);assert before=={k:v35.prev.frozen.parameter_hash(v) for k,v in aa.items()}
            completed+=1;atomic(STAGE/'progress'/f'branches_{seed}.json',dict(status='running',completed=completed,total=total))
            print(f'branch seed{seed} c{spec["case_index"]} i{spec["instance"]} {snap["stratum"]} machine{mid} {completed}/{total}',flush=True)
    verify();atomic(STAGE/'progress'/f'branches_{seed}.json',dict(status='complete',completed=completed,total=total,states=len(specs),native_exact_replays=len(specs),models_optimizers_RMS_unchanged=True))


def summarize():
    p=verify();locked=read(STAGE/'snapshot_lock.json');pairs=[];states=[];files={}
    for spec in locked['records']:
        rows={}
        for mid in spec['machine_ids']:
            path=branch_folder(spec)/f'machine_{mid}.json';r=read(path)
            assert r['status']=='complete' and r['fixed_task_AGV'] and r['fault_stream_gate']['same_exogenous_events']
            rows[mid]=r;files[path.relative_to(STAGE).as_posix()]=sha(path)
        full=rows[spec['snapshot']['choices']['full']];assert full['original_suffix_exact']
        baseline=full['outcome'];record=dict(source=spec['source'],case_index=spec['case_index'],instance=spec['instance'],stratum=spec['snapshot']['stratum'],choices=spec['snapshot']['choices'],baseline_TTC=baseline['ttc'])
        for arm in ('rule_only','original_rule'):
            mid=spec['snapshot']['choices'][arm];other=rows[mid]['outcome'];delta=other['ttc']-baseline['ttc'];rd=other['full_reward']-baseline['full_reward'];idle=other['idle_penalty']-baseline['idle_penalty']
            assert abs(rd+delta+idle)<1e-4
            d=dict(record,arm=arm,changed_machine=mid!=spec['snapshot']['choices']['full'],machine_id=mid,TTC_delta=delta,
                TTC_change_pct=100*delta/baseline['ttc'] if baseline['ttc'] else None,reward_delta=rd,idle_penalty_delta=idle,
                candidate_TTC=other['ttc'],discounted_suffix_delta=other['suffix_discounted_return']-baseline['suffix_discounted_return'],
                suffix_GAE_delta=other['suffix_machine_gae']-baseline['suffix_machine_gae'],
                TTC_improved=delta < -1e-7,joint_TTC_reward_improved=delta < -1e-7 and rd>1e-7,reward_disagreement=delta < -1e-7 and rd < -1e-7)
            pairs.append(d)
        states.append(record)
    def aggregate(rr):
        if not rr:return dict(states=0)
        base=st.mean(r['baseline_TTC'] for r in rr);alt=st.mean(r['candidate_TTC'] for r in rr)
        return dict(states=len(rr),changed_machine=sum(r['changed_machine'] for r in rr),TTC_improved=sum(r['TTC_improved'] for r in rr),
            TTC_material_improved=sum(r['TTC_change_pct'] is not None and r['TTC_change_pct']<=-1. for r in rr),
            joint_TTC_reward_improved=sum(r['joint_TTC_reward_improved'] for r in rr),reward_disagreement=sum(r['reward_disagreement'] for r in rr),
            TTC_unchanged=sum(abs(r['TTC_delta'])<=1e-7 for r in rr),mean_TTC_delta=alt-base,ratio_of_mean_TTC_change_pct=100*(alt/base-1) if base else None,
            mean_paired_TTC_change_pct=st.mean(r['TTC_change_pct'] for r in rr if r['TTC_change_pct'] is not None),mean_reward_delta=st.mean(r['reward_delta'] for r in rr),mean_idle_penalty_delta=st.mean(r['idle_penalty_delta'] for r in rr))
    results={arm:dict(all=aggregate([r for r in pairs if r['arm']==arm]),changed_only=aggregate([r for r in pairs if r['arm']==arm and r['changed_machine']]),
        by_seed={str(seed):aggregate([r for r in pairs if r['arm']==arm and r['source']==seed]) for seed in p['seeds']},
        by_stratum={key:aggregate([r for r in pairs if r['arm']==arm and r['stratum']==key]) for key in STRATA},
        by_case={str(ci):aggregate([r for r in pairs if r['arm']==arm and r['case_index']==ci]) for ci in range(6)}) for arm in ('rule_only','original_rule')}
    value=dict(status='complete',anchor_schedules=36,states=locked['states'],unique_continuations=locked['unique_continuations'],logical_arms=locked['logical_branches'],
        technical_native_preflight_continuations=1,native_exact_replays=locked['states'],results=results,missing_strata=locked['missing_strata'],pairs=pairs,
        new_training_episodes=0,optimizer_steps=0,formal_models_replaced=False,independent_test=False)
    atomic(STAGE/'result_manifest.json',dict(files=files));atomic(STAGE/'summary.json',value)
    lines=['# 固定任务和AGV的机器选择续跑反事实（v37）','',f'36条基准排程，{locked["states"]}个预先锁定状态，{locked["unique_continuations"]}次不同机器续跑；另保留1次原分支工程预检。所有原机器分支均精确重放。新增训练0回合、优化器更新0次。','',
        '只在当前决策固定任务、工序和AGV编号，替换机器；后续三个策略照常响应新状态，网络及RMS冻结，AGV残差关闭。原版规则用同源原版自己的归一化，不包含残差；候选仅规则仍保留MS1。','',
        '| 当前机器选择 | 状态数 | 实际换机 | TTC改善 | TTC与奖励同改善 | TTC改善但奖励下降 | 均值TTC变化 |','|---|---:|---:|---:|---:|---:|---:|']
    for arm,d in results.items():
        r=d['all'];lines.append(f'|{arm}|{r["states"]}|{r["changed_machine"]}|{r["TTC_improved"]}|{r["joint_TTC_reward_improved"]}|{r["reward_disagreement"]}|{r["ratio_of_mean_TTC_change_pct"]:+.3f}%|')
    lines+=['','## 候选结构分层','','| 选择 | 可用/归一化机器数 | 状态 | 换机 | TTC改善 | 同时改善奖励 | 均值TTC变化 |','|---|---|---:|---:|---:|---:|---:|']
    for arm,d in results.items():
        for key,r in d['by_stratum'].items():
            if r['states']:lines.append(f'|{arm}|{key}|{r["states"]}|{r["changed_machine"]}|{r["TTC_improved"]}|{r["joint_TTC_reward_improved"]}|{r["ratio_of_mean_TTC_change_pct"]:+.3f}%|')
    lines+=['','## 来源seed分层','','| 选择 | seed | 状态 | 换机 | TTC改善 | 同时改善奖励 | 均值TTC变化 |','|---|---|---:|---:|---:|---:|---:|']
    for arm,d in results.items():
        for seed,r in d['by_seed'].items():lines.append(f'|{arm}|{seed}|{r["states"]}|{r["changed_machine"]}|{r["TTC_improved"]}|{r["joint_TTC_reward_improved"]}|{r["ratio_of_mean_TTC_change_pct"]:+.3f}%|')
    lines+=['','缺失状态层：'+json.dumps(locked['missing_strata'],ensure_ascii=False),'',
        '## 解释范围','','状态嵌套在36条已暴露实例排程及3个来源模型中，不是独立训练重复。未用未来收益选机器或选状态，同机器分支被复用。逐分支保证当前任务/AGV固定、共有时间段外生故障事件相同、独立TTC与完整奖励恒等式成立。','',
        '原分支必须精确复现完整后续动作/时间/奖励/value/完工时间/随机数。单次替换收益不能跨状态相加，不代表整条新策略已有效或超越Lei。折扣后续回报和GAE只作为冻结续跑探针，不等于真实历史训练优势。完整奖励与TTC分歧本身不等于实现错误；不据排名改变公开奖励或参数。','',
        '本轮不自动修改模型或启动训练。后续应根据收益是否在两个/三个归一化候选的状态中稳定出现、是否同时被论文奖励支持，再登记一个单因素候选。全部负结果保留。']
    text='\n'.join(lines)+'\n';output=ROOT.parent/'output/固定任务AGV的机器选择续跑反事实-v37-2026-11-19.md';output.write_text(text,encoding='utf8')
    (STAGE/'research/findings.md').write_text(text,encoding='utf8');(STAGE/'research/research-state.yaml').write_text('phase: complete\ntraining_started: false\nsummary: ../summary.json\n',encoding='utf8')
    atomic(STAGE/'queue.json',dict(status='complete',report=str(output),new_training_episodes=0));return value


def run(preflight_only=False):
    p=verify();(STAGE/'logs').mkdir(exist_ok=True)
    def job(name,args,phase):
        atomic(STAGE/'queue.json',dict(status='running',phase=phase,current=name,pid=os.getpid(),new_training_episodes=0))
        with (STAGE/'logs'/f'{name}.out').open('a',encoding='utf8') as out,(STAGE/'logs'/f'{name}.err').open('a',encoding='utf8') as err:
            subprocess.run([sys.executable,'-X','utf8',str(Path(__file__).resolve()),*args],cwd=ROOT,stdout=out,stderr=err,check=True)
    if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        if not (afolder(310,0,97011)/'anchor.json').exists():job('anchor_first',['anchors','--seed','310','--limit','1'],'preflight')
        if not (STAGE/'preflight/native_first.json').exists():job('native_preflight',['preflight'],'preflight')
        assert read(STAGE/'preflight/native_first.json')['status']=='passed'
        if preflight_only:
            atomic(STAGE/'queue.json',dict(status='preflight_complete',phase='preflight',new_training_episodes=0));return
        (STAGE/'research/research-state.yaml').write_text('phase: anchors\ntraining_started: false\n',encoding='utf8')
        for seed in p['seeds']:
            prog=STAGE/'progress'/f'anchors_{seed}.json'
            if not prog.exists() or read(prog)['status']!='complete':job(f'anchors_{seed}',['anchors','--seed',str(seed)],'anchors')
        job('lock_snapshots',['lock'],'snapshot_lock')
        (STAGE/'research/research-state.yaml').write_text('phase: suffix_branches\ntraining_started: false\n',encoding='utf8')
        for seed in p['seeds']:
            prog=STAGE/'progress'/f'branches_{seed}.json'
            if not prog.exists() or read(prog)['status']!='complete':job(f'branches_{seed}',['branches','--seed',str(seed)],'suffix_branches')
        job('summarize',['summarize'],'analysis');verify()
        paths=['summary.json','result_manifest.json','snapshot_lock.json','research']
        subprocess.run(['git','-C',str(STAGE),'add',*paths],check=True)
        subprocess.run(['git','-C',str(STAGE),'commit','--quiet','-m','research(results): fixed task AGV machine suffix outcomes'],check=True)
    except Exception as e:
        previous=read(STAGE/'queue.json') if (STAGE/'queue.json').exists() else {}
        atomic(STAGE/'queue.json',dict(previous,status='failed',error=repr(e)));raise
    finally:
        if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['register','anchors','lock','preflight','branches','summarize','run']);ap.add_argument('--seed',type=int);ap.add_argument('--limit',type=int);ap.add_argument('--preflight-only',action='store_true');a=ap.parse_args()
    if a.command=='register':register()
    elif a.command=='anchors':anchors(a.seed,a.limit)
    elif a.command=='lock':lock()
    elif a.command=='preflight':preflight()
    elif a.command=='branches':branches(a.seed)
    elif a.command=='summarize':summarize()
    else:run(a.preflight_only)
