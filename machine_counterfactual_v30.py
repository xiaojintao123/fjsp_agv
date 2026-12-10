"""Frozen-policy machine-choice continuations. No training or model selection.

Snapshots are taken by observing the original collector immediately before its
joint env.step(action). The collector and all protected sources stay unchanged.
Every original-choice continuation must reproduce the full original suffix.
"""
from pathlib import Path
from contextlib import contextmanager
import argparse
import copy
import hashlib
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

import eatp_full_common_v25 as c

ROOT = c.ROOT
STAGE = ROOT / 'experiments/machine_counterfactual_20261117'
REPORT = ROOT.parent / 'output/机器选择反事实验证-v30-2026-11-17.md'
SEEDS = (90, 91, 92)
INSTANCES = (83001, 83002)
read, write, sha = c.read, c.atomic, c.sha


def lines(path):
    return [json.loads(s) for s in Path(path).read_text(encoding='utf8').splitlines() if s]


def put_pickle(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_bytes(pickle.dumps(value, protocol=5)); os.replace(temp, path)


def setup():
    original = c.verify()
    models = {}
    for seed in SEEDS:
        folder = c.folder('main', 'pickup_prefix', seed)
        ref = read(folder / 'selection.json')['refs']['final']
        assert ref['episode'] == 2000
        path = folder / ref['path']; c.verify_bundle(path)
        models[str(seed)] = dict(path=str(path), manifest_sha256=sha(path / 'checkpoint_manifest.json'),
                                 validation_path=str(folder / 'validation.jsonl'),
                                 validation_sha256=sha(folder / 'validation.jsonl'))
    plan = dict(version=30, purpose='local conditional machine-choice diagnosis, not a deployable oracle or independent method ranking',
        semantic='pickup_prefix', semantic_author_confirmed=False, checkpoint_rule='fixed final episode2000, no new selection',
        seeds=list(SEEDS), instance_seeds=list(INSTANCES), cases=original['cases'], models=models,
        anchor_schedules=36, snapshots_per_anchor=2, expected_snapshots=72,
        sampling='two uniform reservoir positions among nonforced machine decisions; private random.Random, no outcome-based selection',
        reservoir_seed_formula='303000+training_seed*1000+case_index*10+instance_seed-83000',
        alternatives='all other available machines, ascending machine id; evaluate at most first2 (current environment has <=3 per type)',
        expected_max_continuations=216, all_snapshots_locked_before_any_continuation=True,
        intervention='one machine id only; keep current task index/job/op and AGV id; later policies frozen and react to changed states',
        randomness='clone entire environment including env.rng; restore Torch/NumPy/Python and AGV fuzzy RNG; assert fuzzy/rework/variable transport off; compare fault event logs on shared time horizon',
        original_branch_gate='exact TTC, complete suffix actions/times/rewards, job completion times, fault events and final RNG',
        outcomes=['TTC','undiscounted full paper reward','suffix discounted return gamma0.99','suffix GAE lambda0.95','mean machine idle','AGV waiting','completion/makespan'],
        interpretation='a reward/TTC disagreement alone is not an implementation bug; the public idle penalty and discount may create tradeoffs',
        diagnostic_material_pct=1.0, aggregation='states nested in36 anchors and3 training seeds; best-of-alternatives is diagnostic only',
        training_gate='no automatic short training; first identify a justified single factor from the results, then register paired three-fresh-seed300-episode control/candidate experiment',
        untouched='formal models, original scores, Lei, public states/reward/MS1/sigma1, test85000..85019 and reserve99001',
        validation_scope='existing validation instances83001/83002; not new independent tests',
        new_training_episodes=0, optimizer_steps=0,
        implementation_sha256={name:sha(ROOT/name) for name in ('machine_counterfactual_v30.py','live_machine_counterfactual_v30.py')})
    if (STAGE/'plan.json').exists():
        assert read(STAGE/'plan.json') == plan
    else:
        STAGE.mkdir(parents=True, exist_ok=True)
        write(STAGE/'plan.json',plan); write(STAGE/'plan_lock.json',dict(sha256=sha(STAGE/'plan.json')))
        for name in plan['implementation_sha256']:
            dest=STAGE/'source'/name; dest.parent.mkdir(exist_ok=True); dest.write_bytes((ROOT/name).read_bytes())
        text = '\n'.join(['# 机器选择反事实验证方案 v30','',
            '固定取料前缀主方法第2000回合三个seed90/91/92；六种故障工况×既有验证实例83001/83002，共36条基准排程。每条用独立随机源均匀抽两个多机器可选状态，预计72状态。全部状态锁定后才运行分支。', '',
            '仅替换当前机器；当前任务和AGV编号固定，后续三个策略及归一化冻结。原机器分支必须逐步复现动作、时间、奖励、TTC、完工时间和最终随机数，才能解释替代分支。每状态按机器编号升序评估最多两台其他可用机器，预计最多216次续跑。', '',
            '完整克隆仿真随机数，恢复全局及AGV随机数；本轮仅开故障扰动。另比对共有时间范围内故障/修复事件，避免把随机故障变更当成机器选择收益。', '',
            '报告TTC、完整论文奖励、折扣后续回报、GAE、空闲及AGV等待。GAE来自冻结策略的确定性续跑，仅作信号诊断，不是历史训练优势。单点最优替换是诊断上界，不是可部署策略，不将72状态当72次独立训练。', '',
            '结果不直接触发训练：先判断收益是否同时体现在奖励、是否存在已确认的实现冲突，再登记单因素、三个新seed、原版/候选各300回合的配对短训。无依据时不自动追加训练。所有分支及失败保留；公开定义、Lei、正式模型和独立测试不变。'])
        (ROOT.parent/'output/机器选择反事实方案-v30-2026-11-17.md').write_text(text+'\n',encoding='utf8')
    return plan


def verify():
    c.verify(); p=read(STAGE/'plan.json')
    assert sha(STAGE/'plan.json')==read(STAGE/'plan_lock.json')['sha256']
    for name,h in p['implementation_sha256'].items():assert sha(ROOT/name)==h==sha(STAGE/'source'/name),name
    for ref in p['models'].values():
        assert sha(Path(ref['path'])/'checkpoint_manifest.json')==ref['manifest_sha256'];c.verify_bundle(ref['path'])
        assert sha(ref['validation_path'])==ref['validation_sha256']
    return p


def context(seed):
    p=verify()
    import train_eatp_full_main_v25 as w
    w.torch.set_num_threads(1); ref=p['models'][str(seed)]
    agents=w.load_model(ref['path'],'pickup_prefix')
    w.configure('breakdown',p['cases'][0]);w.sa.set_norm_training(False)
    assert w.config.DECODE_FILTER_ORDER=='after_priority' and w.config.MACHINE_TIE_POLICY=='learned_pdr'
    assert dict(w.config.W_ADJ_VALUES)==dict(task=5.,machine=1.,agv=5.)
    for a in agents.values():
        a.actor.eval();a.critic.eval()
        assert a.gamma==.99 and a.gae_lambda==.95 and a.actor.log_std is None and a.actor.std_value==1.
    return w,agents


def global_rng(w):
    agv=sys.modules['env.agv']
    return dict(torch=w.torch.get_rng_state().clone(),numpy=copy.deepcopy(w.np.random.get_state()),
                python=random.getstate(),fuzzy=agv._FUZZY_RNG.getstate())


def restore_rng(w,r):
    w.torch.set_rng_state(r['torch']);w.np.random.set_state(r['numpy']);random.setstate(r['python'])
    sys.modules['env.agv']._FUZZY_RNG.setstate(r['fuzzy'])


def assert_equal(a,b):
    from check_fault_factorial_v11 import equal
    equal(a,b)


@contextmanager
def fault_observer(cls):
    saved={name:cls.__dict__.get(name) for name in ('_break_machine','_repair_machine')}
    oldbreak,oldrepair=cls._break_machine,cls._repair_machine
    def broken(self,m,t):
        oldbreak(self,m,t)
        if not hasattr(self,'_v30_events'):self._v30_events=[]
        self._v30_events.append(['failure',m.machine_id,float(t),float(m.broken_until)])
    def repaired(self,m,t):
        oldrepair(self,m,t)
        if not hasattr(self,'_v30_events'):self._v30_events=[]
        self._v30_events.append(['repair',m.machine_id,float(t),float(m.next_failure_time)])
    cls._break_machine=broken;cls._repair_machine=repaired
    try:yield
    finally:
        for name,value in saved.items():
            if value is None:delattr(cls,name)
            else:setattr(cls,name,value)


def action_record(env,action):
    ti,mid,aid=action; task=env.task_pool[ti]
    return dict(time=float(env.current_time),task_index=int(ti),job_id=int(task['job'].job_id),
                op_idx=int(task['op_idx']),task_type=task['type'],machine_id=mid,agv_id=int(aid))


def ending(w,env,rewards,values):
    ttc=float(env.finalize());independent=sum(j.weight*max(0.,j.completion_time-j.due_date) for j in env.jobs)
    assert env.done and len(env.jobs)==len(env.initial) and all(j.completed and j.location=='finished' for j in env.jobs)
    assert ttc==independent and math.isfinite(ttc)
    for j in env.jobs:assert w.legacy.prior.old.static_job(j)==env.initial[j.job_id]
    discounted=sum((.99**i)*r for i,r in enumerate(rewards))
    dones=[False]*len(rewards)
    if dones:dones[-1]=True
    adv,_=w.tm.compute_gae(rewards,values,dones,.99,.95)
    return dict(ttc=ttc,independent_ttc=float(independent),done=True,makespan=float(env.current_time),
        final_ewt=float(w.tm.compute_ewt(env)),cum_machine_idle=float(env.cum_machine_idle_time),
        mean_machine_idle=float(env.cum_machine_idle_time/len(env.machines)),
        idle_penalty=float(w.tm.ALPHA_IDLE*env.cum_machine_idle_time/len(env.machines)),
        agv_wait_total=float(env.agv_wait_total),drop_wait_total=float(env.drop_wait_total),
        suffix_reward=float(sum(rewards)),suffix_discounted_return=float(discounted),
        suffix_machine_gae=float(adv[0]) if len(adv) else 0.,
        completion_times=[[j.job_id,float(j.completion_time)] for j in env.jobs],
        fault_events=getattr(env,'_v30_events',[]),n_breakdowns=env.n_breakdowns,n_repairs=env.n_repairs)


def anchor_one(w,agents,seed,ci,instance,dest):
    p=read(STAGE/'plan.json');case=p['cases'][ci]
    w.configure('breakdown',case)
    cls=w.legacy.prior.old.CheckedEnv;tm=w.tm
    original_step=cls.step;own_step=cls.__dict__.get('step');original_reward=tm.compute_reward
    reservoir=random.Random(303000+seed*1000+ci*10+instance-83000)
    snapshots=[];eligible=0;actions=[];rewards=[];values=[]
    def observed_step(env,action=None):
        nonlocal eligible
        if action is not None:
            frame=inspect.currentframe().f_back
            assert frame.f_code is tm.collect_episode.__code__
            loc=frame.f_locals;record=action_record(env,action);actions.append(record);values.append(float(loc['mv']))
            mids=loc.get('mids',[]) if loc['machine_active'] else []
            valid=sorted(mid for mid in mids if env.machine_available(mid))
            if len(valid)>1:
                eligible+=1
                slot=len(snapshots) if len(snapshots)<2 else reservoir.randrange(eligible)
                if slot<2:
                    clone=copy.deepcopy(env,{id(env.cfg):None})
                    assert clone.rng.getstate()==env.rng.getstate()
                    assert clone.task_pool[action[0]]['job'] is next(j for j in clone.jobs if j.job_id==record['job_id'])
                    payload=dict(env=clone,global_rng=global_rng(w),decision_index=len(rewards),
                        original_action=list(action),valid_machines=valid,previous_ewt=float(loc['prev_ewt']),
                        previous_idle=float(loc['prev_idle']),initial_ewt=float(loc['initial_ewt']),
                        prefix_rewards=list(rewards),original_machine_value=float(loc['mv']),
                        machine_state=w.np.asarray(loc['ms']).tolist(),machine_features=w.np.asarray(loc['mc']).tolist(),
                        machine_mask=w.np.asarray(loc['machine_mask']).tolist(),machine_mean=w.np.asarray(loc['mw']).tolist(),
                        current_task=record,training_seed=seed,case_index=ci,instance_seed=instance)
                    if slot==len(snapshots):snapshots.append(payload)
                    else:snapshots[slot]=payload
            del frame
        return original_step(env,action)
    def observed_reward(env,ewt,idle):
        result=original_reward(env,ewt,idle);rewards.append(float(result[0]));return result
    cls.step=observed_step;tm.compute_reward=observed_reward
    try:
        with fault_observer(cls):result=w.checked_episode(agents,case,instance)
    finally:
        tm.compute_reward=original_reward
        if own_step is None:delattr(cls,'step')
        else:cls.step=own_step
    env=cls.last
    assert env._disruption_on('breakdown') and not env._disruption_on('transport') and not env._disruption_on('rework')
    assert sys.modules['env.agv']._FUZZY_AMP==0.
    assert len(actions)==len(rewards)==len(values)==result[1] and len(snapshots)==2
    assert sum(rewards)==result[-1]['reward_total']
    outcome=ending(w,env,rewards,values)
    reference=next(row for v in lines(p['models'][str(seed)]['validation_path']) if v['episode']==2000
                   for row in v['rows'] if row['case_index']==ci and row['seed']==instance)
    assert result[0]==reference['ttc'] and result[-1]['workload_fingerprint']==reference['workload_fingerprint']
    assert result[0]==outcome['ttc']
    files=[]
    for i,s in enumerate(sorted(snapshots,key=lambda x:x['decision_index'])):
        path=dest/f'snapshot_{i}.pkl';put_pickle(path,s)
        files.append(dict(path=str(path),sha256=sha(path),decision_index=s['decision_index'],
                          current_task=s['current_task'],original_machine=s['original_action'][1],valid_machines=s['valid_machines']))
    put_pickle(dest/'ending_rng.pkl',dict(global_rng=global_rng(w),environment_rng=env.rng.getstate()))
    row=dict(status='complete',seed=seed,case_index=ci,instance_seed=instance,eligible_machine_decisions=eligible,
        original_validation_exact=True,workload_fingerprint=result[-1]['workload_fingerprint'],actions=actions,
        rewards=rewards,machine_values=values,full_reward=result[-1]['reward_total'],outcome=outcome,
        initial_ewt=float(result[-1]['reward_expected']+result[0]+outcome['idle_penalty']),
        snapshots=files,ending_rng_path=str(dest/'ending_rng.pkl'),ending_rng_sha256=sha(dest/'ending_rng.pkl'))
    write(dest/'anchor.json',row)
    return row


def anchors(seed):
    p=verify();w,agents=context(seed)
    norm=copy.deepcopy(w.sa.state_norm_state_dict());signatures=w.initial_signatures(agents)
    from main_followup_common_v15 import norm_equal
    dest=STAGE/'anchors'/f'seed_{seed}';completed=0
    for ci in range(6):
        for instance in INSTANCES:
            out=dest/f'case_{ci}_instance_{instance}'
            if (out/'anchor.json').exists():row=read(out/'anchor.json')
            else:row=anchor_one(w,agents,seed,ci,instance,out)
            assert row['status']=='complete'
            completed+=1;norm_equal(norm,w.sa.state_norm_state_dict(),w.np);assert signatures==w.initial_signatures(agents)
            write(dest/'progress.json',dict(status='running',completed=completed,total=12))
            print('anchor',seed,completed,'/12',flush=True)
    verify();write(dest/'results.json',dict(status='complete',anchors=12,snapshots=24,parameters_and_normalizers_unchanged=True))
    write(dest/'progress.json',dict(status='complete',completed=12,total=12))


def lock():
    p=verify();records=[]
    for seed in SEEDS:
        assert read(STAGE/'anchors'/f'seed_{seed}/results.json')['status']=='complete'
        for ci in range(6):
            for instance in INSTANCES:
                path=STAGE/'anchors'/f'seed_{seed}'/f'case_{ci}_instance_{instance}/anchor.json'
                a=read(path)
                for si,s in enumerate(a['snapshots']):
                    assert sha(s['path'])==s['sha256']
                    alternatives=[m for m in s['valid_machines'] if m!=s['original_machine']][:2]
                    records.append(dict(seed=seed,case_index=ci,instance_seed=instance,snapshot_index=si,
                        anchor_path=str(path),anchor_sha256=sha(path),snapshot=s,
                        machine_ids=[s['original_machine']]+alternatives))
    assert len(records)==72
    value=dict(status='locked',records=records,states=len(records),continuations=sum(len(r['machine_ids']) for r in records),
               models_and_snapshots_locked_before_branches=True)
    if (STAGE/'snapshot_lock.json').exists():assert read(STAGE/'snapshot_lock.json')==value
    else:write(STAGE/'snapshot_lock.json',value)


def next_action(w,agents,env):
    tm,np=w.tm,w.np
    assert env._is_decision_point() and env.task_pool
    gs=tm.get_global_state(env);ts=tm.build_task_state(env,gs);cs=ts.copy()
    tc=tm.task_candidate_features(env);mask=tm.task_candidate_mask(env)
    _,ti,_,_=agents['task'].act(ts,tc,deterministic=True,mask=mask,critic_state=cs)
    task=env.task_pool[ti];ms=tm.build_machine_state(env,task,gs);mid=None
    if task['type']=='to_machine':
        mids,mc=tm.machine_candidate_features(env,task);assert mids is not None
        mm=np.asarray([1. if env.machine_available(m) else -1. for m in mids],dtype=np.float32)
        _,mi,_,mv=agents['machine'].act(ms,mc,deterministic=True,critic_state=cs,mask=mm);mid=mids[mi]
        assert mm[mi]>0
    else:mv=agents['machine'].value_only(cs)
    avs=tm.build_agv_state(env,task,gs,machine_id=mid);aids,ac=tm.agv_candidate_features(env,task)
    _,ai,_,_=agents['agv'].act(avs,ac,deterministic=True,critic_state=cs)
    return (ti,mid,aids[ai]),float(mv)


def continuation(w,agents,snapshot,machine_id):
    s=pickle.loads(Path(snapshot['path']).read_bytes());env=s['env'];env.cfg=w.config
    assert env.machine_available(machine_id) and machine_id in s['valid_machines']
    restore_rng(w,s['global_rng']);w.legacy.prior.old.CheckedEnv.last=env
    action=list(s['original_action']);action[1]=machine_id
    prev_ewt,prev_idle=s['previous_ewt'],s['previous_idle'];actions=[];rewards=[];values=[]
    mv=s['original_machine_value']
    with fault_observer(type(env)):
        while not env.done:
            assert s['decision_index']+len(rewards)<w.tm.MAX_DECISIONS
            actions.append(action_record(env,action));values.append(mv)
            env.step(tuple(action));env.step()
            reward,prev_ewt,prev_idle=w.tm.compute_reward(env,prev_ewt,prev_idle);rewards.append(float(reward))
            if not env.done:action,mv=next_action(w,agents,env)
    outcome=ending(w,env,rewards,values)
    outcome['full_reward']=float(sum(s['prefix_rewards']+rewards))
    expected=s['initial_ewt']-outcome['ttc']-outcome['idle_penalty']
    assert abs(outcome['full_reward']-expected)<1e-4
    return dict(actions=actions,rewards=rewards,machine_values=values,outcome=outcome,
                reward_identity_error=float(outcome['full_reward']-expected)),dict(global_rng=global_rng(w),environment_rng=env.rng.getstate())


def original_gate(anchor,snap,row,end_rng):
    index=snap['decision_index'];o=row['outcome'];b=anchor['outcome']
    assert row['actions']==anchor['actions'][index:]
    assert row['rewards']==anchor['rewards'][index:] and row['machine_values']==anchor['machine_values'][index:]
    for key in ('ttc','makespan','final_ewt','cum_machine_idle','agv_wait_total','drop_wait_total','completion_times','fault_events','n_breakdowns','n_repairs'):
        assert o[key]==b[key],key
    assert o['full_reward']==anchor['full_reward']
    assert sha(anchor['ending_rng_path'])==anchor['ending_rng_sha256']
    assert_equal(end_rng,pickle.loads(Path(anchor['ending_rng_path']).read_bytes()))


def fault_gate(anchor,row):
    horizon=min(anchor['outcome']['makespan'],row['outcome']['makespan'])
    base=[e for e in anchor['outcome']['fault_events'] if e[2]<=horizon]
    changed=[e for e in row['outcome']['fault_events'] if e[2]<=horizon]
    assert base==changed,'exogenous failure/repair stream changed within shared horizon'
    return dict(common_horizon=horizon,common_fault_events=len(base),same_exogenous_events=True)


def branches(seed,limit=None):
    p=verify();locked=read(STAGE/'snapshot_lock.json');assert locked['status']=='locked'
    w,agents=context(seed);norm=copy.deepcopy(w.sa.state_norm_state_dict());signatures=w.initial_signatures(agents)
    from main_followup_common_v15 import norm_equal
    specs=[r for r in locked['records'] if r['seed']==seed]
    if limit is not None:specs=specs[:limit]
    total=sum(len(s['machine_ids']) for s in specs);completed=0
    dest=STAGE/('preflight' if limit else 'branches')/f'seed_{seed}'
    for spec in specs:
        assert sha(spec['anchor_path'])==spec['anchor_sha256'];a=read(spec['anchor_path']);s=spec['snapshot']
        assert sha(s['path'])==s['sha256']
        w.configure('breakdown',p['cases'][spec['case_index']]);w.sa.set_norm_training(False)
        folder=dest/f'case_{spec["case_index"]}_instance_{spec["instance_seed"]}_state_{spec["snapshot_index"]}'
        control=None
        for mi,mid in enumerate(spec['machine_ids']):
            path=folder/f'machine_{mid}.json'
            if path.exists():row=read(path)
            else:
                row,end_rng=continuation(w,agents,s,mid)
                if mi==0:original_gate(a,s,row,end_rng)
                row.update(status='complete',seed=seed,case_index=spec['case_index'],instance_seed=spec['instance_seed'],
                    snapshot_index=spec['snapshot_index'],decision_index=s['decision_index'],machine_id=mid,
                    original_machine=spec['machine_ids'][0],original_choice=(mi==0),snapshot_sha256=s['sha256'],
                    original_suffix_exact=(mi==0),plan_sha256=sha(STAGE/'plan.json'))
                row['fault_stream_gate']=fault_gate(a,row)
                write(path,row)
            assert row['status']=='complete' and row['snapshot_sha256']==s['sha256'] and row['plan_sha256']==sha(STAGE/'plan.json')
            if mi==0:assert row['original_suffix_exact'];control=row
            else:assert control is not None and control['original_suffix_exact']
            norm_equal(norm,w.sa.state_norm_state_dict(),w.np);assert signatures==w.initial_signatures(agents)
            completed+=1;write(dest/'progress.json',dict(status='running',completed=completed,total=total))
            print('branch',seed,completed,'/',total,flush=True)
    verify();write(dest/'results.json',dict(status='complete',states=len(specs),continuations=completed,original_suffix_gates=len(specs),
        parameters_and_normalizers_unchanged=True,new_training_episodes=0,optimizer_steps=0))
    write(dest/'progress.json',dict(status='complete',completed=completed,total=total))


def summarize():
    verify();lockdata=read(STAGE/'snapshot_lock.json');states=[];pairs=[]
    for spec in lockdata['records']:
        dest=STAGE/'branches'/f'seed_{spec["seed"]}'/f'case_{spec["case_index"]}_instance_{spec["instance_seed"]}_state_{spec["snapshot_index"]}'
        rows=[read(dest/f'machine_{mid}.json') for mid in spec['machine_ids']];base=rows[0]
        assert base['original_suffix_exact'] and all(r['fault_stream_gate']['same_exogenous_events'] for r in rows)
        bb=base['outcome'];changes=[]
        for r in rows[1:]:
            oo=r['outcome'];d=dict(seed=spec['seed'],case_index=spec['case_index'],instance_seed=spec['instance_seed'],
                snapshot_index=spec['snapshot_index'],machine_id=r['machine_id'],
                ttc_delta=oo['ttc']-bb['ttc'],ttc_change_pct=(oo['ttc']/bb['ttc']-1)*100,
                full_reward_delta=oo['full_reward']-bb['full_reward'],
                discounted_return_delta=oo['suffix_discounted_return']-bb['suffix_discounted_return'],
                gae_delta=oo['suffix_machine_gae']-bb['suffix_machine_gae'],idle_penalty_delta=oo['idle_penalty']-bb['idle_penalty'])
            assert abs(d['full_reward_delta']+d['ttc_delta']+d['idle_penalty_delta'])<1e-4
            changes.append(d);pairs.append(d)
        best=min(changes,key=lambda r:(r['ttc_delta'],r['machine_id']))
        states.append(dict(seed=spec['seed'],case_index=spec['case_index'],instance_seed=spec['instance_seed'],
            snapshot_index=spec['snapshot_index'],original_ttc=bb['ttc'],best_alternative=best,
            any_TTC_improvement=best['ttc_delta']< -1e-7,
            any_material_TTC_improvement=best['ttc_change_pct']<=-1.,
            any_joint_TTC_reward_improvement=any(r['ttc_delta']< -1e-7 and r['full_reward_delta']>1e-7 for r in changes),
            any_TTC_reward_disagreement=any(r['ttc_delta']< -1e-7 and r['full_reward_delta']< -1e-7 for r in changes),
            any_TTC_discounted_disagreement=any(r['ttc_delta']< -1e-7 and r['discounted_return_delta']< -1e-7 for r in changes)))
    assert len(states)==72
    def group(rr):
        return dict(states=len(rr),any_improvement=sum(r['any_TTC_improvement'] for r in rr),
            material_improvement=sum(r['any_material_TTC_improvement'] for r in rr),
            joint_improvement=sum(r['any_joint_TTC_reward_improvement'] for r in rr),
            reward_disagreement=sum(r['any_TTC_reward_disagreement'] for r in rr),
            discounted_disagreement=sum(r['any_TTC_discounted_disagreement'] for r in rr),
            diagnostic_best_single_change_mean_pct=st.mean(min(0.,r['best_alternative']['ttc_change_pct']) for r in rr))
    result=dict(status='complete',summary=group(states),per_seed={str(s):group([r for r in states if r['seed']==s]) for s in SEEDS},
        per_case={str(ci):group([r for r in states if r['case_index']==ci]) for ci in range(6)},
        anchor_schedules=36,continuations=lockdata['continuations'],original_suffix_gates=72,
        states=states,alternative_pairs=pairs,formal_model_changed=False,new_training_episodes=0,optimizer_steps=0,
        next_step='inspect whether matched better machine decisions are rewarded and reachable; no confirmed repair or automatic training',
        limitations='deterministic frozen-policy continuations on existing validation instances; best alternative is selected with future information, not deployable or additive across states')
    write(STAGE/'results.json',result)
    g=result['summary'];text=['# 机器选择反事实验证 v30','',
        '三个固定第2000回合取料前缀模型、六种故障工况、既有验证实例83001/83002。无训练或优化器更新，正式模型、Lei和独立测试保持不变。','',
        f'36条基准排程，72个预先抽样状态，{result["continuations"]}次续跑。72条原选择分支均逐步复现原TTC、动作/时间、奖励、完工时间及最终随机数；各分支共有时段的外生故障事件一致。','',
        '|诊断指标|状态数（共72）|','|---|---:|',
        f'|存在TTC更低的替代机器|{g["any_improvement"]}|',
        f'|存在TTC至少降低1%的替代机器|{g["material_improvement"]}|',
        f'|存在TTC和完整论文奖励同时改善的替代|{g["joint_improvement"]}|',
        f'|存在TTC改善但完整奖励下降的替代|{g["reward_disagreement"]}|',
        f'|存在TTC改善但折扣后续回报下降的替代|{g["discounted_disagreement"]}|','',
        '上述类别可重叠；72状态嵌套在36排程和3训练seed中，不是72次独立训练。单点替代收益不能累加，也不是实际策略性能或超越Lei的证据。','',
        '完整奖励差等于负TTC差减空闲惩罚差，逐分支核验。奖励与TTC方向不一致时，先辨别公开目标本身的权衡与实现冲突，不据排名改奖励。折扣回报与GAE仅来自冻结策略确定性续跑，不冒充原训练优势。','',
        '|seed|TTC改善状态|至少改善1%|同时改善奖励|奖励方向分歧|','|---|---:|---:|---:|---:|']
    for seed,v in result['per_seed'].items():text.append(f'|{seed}|{v["any_improvement"]}/{v["states"]}|{v["material_improvement"]}|{v["joint_improvement"]}|{v["reward_disagreement"]}|')
    text+=['','下一步依结果定位选择边界与学习信号；本轮不自动启动300回合短训，尚需确定有依据的单因素候选。全部正负结果保留。']
    REPORT.write_text('\n'.join(text)+'\n',encoding='utf8')


def run():
    setup();logs=STAGE/'logs';logs.mkdir(exist_ok=True);state=dict(status='running',controller_pid=os.getpid(),started=time.time())
    wake=None
    def job(name,args,receipt):
        if receipt.exists() and read(receipt).get('status') in ('complete','locked'):return
        stamp=time.time_ns();out=logs/f'{name}_{stamp}.out.log';err=logs/f'{name}_{stamp}.err.log'
        with out.open('wb') as stdout,err.open('wb') as stderr:
            child=subprocess.Popen([sys.executable,'-X','utf8','-u',str(Path(__file__).resolve()),*args],cwd=ROOT,
                stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            state.update(job=name,child_pid=child.pid,stdout=str(out),stderr=str(err),updated=time.time());write(STAGE/'pipeline_status.json',state)
            while child.poll() is None:
                state.update(updated=time.time());write(STAGE/'pipeline_status.json',state);time.sleep(3)
        state.update(child_pid=None,exit_code=child.returncode)
        assert child.returncode==0,f'{name} failed; see {err}'
    try:
        if os.name=='nt':
            import ctypes
            wake=ctypes.WinDLL('kernel32',use_last_error=True).SetThreadExecutionState
            wake.argtypes=[ctypes.c_uint32];wake.restype=ctypes.c_uint32;wake(0x80000001)
        write(STAGE/'pipeline_status.json',state)
        for seed in SEEDS:job(f'anchors_{seed}',['anchors','--seed',str(seed)],STAGE/'anchors'/f'seed_{seed}/results.json')
        lock()
        job('preflight_90',['branches','--seed','90','--limit','1'],STAGE/'preflight/seed_90/results.json')
        for seed in SEEDS:job(f'branches_{seed}',['branches','--seed',str(seed)],STAGE/'branches'/f'seed_{seed}/results.json')
        summarize();state.update(status='complete',child_pid=None,finished=time.time());write(STAGE/'pipeline_status.json',state)
    except BaseException as error:
        state.update(status='failed',error=str(error),finished=time.time());write(STAGE/'pipeline_status.json',state);raise
    finally:
        if wake:wake(0x80000000)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['setup','anchors','lock','branches','summarize','run'])
    parser.add_argument('--seed',type=int,choices=SEEDS);parser.add_argument('--limit',type=int);args=parser.parse_args()
    if args.mode=='anchors':anchors(args.seed)
    elif args.mode=='branches':branches(args.seed,args.limit)
    else:globals()[args.mode]()
