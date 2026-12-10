"""Frozen sequence diagnosis on all v38 source310/source312 anchors.

Observation only: all executed actions/outcomes must exactly replay v38.
Tardiness exposure is partitioned by physical job phase, not causal attribution.
"""
import argparse
import copy
import ctypes
import gzip
import json
import math
import os
import pickle
import statistics as st
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import MethodType

import machine_horizon_cf_v38 as previous

ROOT = previous.ROOT
STAGE = ROOT / 'experiments/machine_sequence_diagnosis_20261120'
read, sha, atomic = previous.read, previous.sha, previous.atomic
HORIZONS = ('0', 'remaining')
PHASES = ('processing', 'machine_queue', 'repair_at_buffer', 'loaded_transport',
          'pickup', 'all_type_machines_broken', 'AGV_or_release_wait')


def folder(spec):
    return STAGE / 'results' / f'seed_{spec["source"]}' / f'c{spec["case_index"]}_i{spec["instance"]}'


def register():
    previous.verify()
    review = previous.STAGE / 'completion_review_20261120.json'
    assert read(review)['status'] == 'verified_complete'
    assert not (STAGE / 'plan.json').exists()
    records = [s for s in read(previous.STAGE / 'state_lock.json')['records'] if s['source'] in (310, 312)]
    assert len(records) == 24
    refs = {}
    for s in records:
        for h in HORIZONS:
            path = previous.destination(s) / f'h{h}.json'
            refs[str(path)] = sha(path)
    names = ['machine_sequence_v39.py', 'live_machine_sequence_v39.py']
    (STAGE / 'source').mkdir(parents=True)
    for name in names:
        (STAGE / 'source' / name).write_bytes((ROOT / name).read_bytes())
    plan = dict(client_date='2026-11-20', purpose='explain heterogeneous sustained machine takeover in sources310 and312',
        sources=[310,312], records=records, horizons=list(HORIZONS), suffix_runs=48,
        selection='all12 v38 locked anchors for each source310 and312; no outcome filtering; initial state strata/times differ across sources',
        reference_sha256=refs, v38_plan_sha256=sha(previous.STAGE/'plan.json'),
        v38_state_lock_sha256=sha(previous.STAGE/'state_lock.json'), v38_review_sha256=sha(review),
        source_sha256={n:sha(ROOT/n) for n in names},
        hypotheses=['effect exposure differs by remaining horizon and selected snapshot time',
            'on common current observations, candidate rule/residual and original-rule order differ in feature preferences',
            'TTC differences accumulate in machine queues, repairs, processing or transport/release waiting; subsequent task/AGV choices can mediate'],
        probes='every executed machine choice: candidate prior, residual, full order; original actor with own RMS and attention RMS; candidate with original RMS; original exact tie decoder; all probes shadow-only',
        accounting='integrate weight*unfinished*1(t>due) per job over each event interval, partition by mutually exclusive current physical phase; phase totals sum to suffix accrued tardiness, branch differences sum to final TTC difference; AGV wait identity includes pre-snapshot active wait and cancelled waiting tasks',
        phase_priority=list(PHASES), phase_limits='physical occupancy description only; repair-related downstream delay can appear in other phases; future waiting/inflight reservations are not equated to current physical phase',
        controls='each of48 instrumented suffixes must exactly reproduce all v38 actions,rewards,values and outcomes; H0 native RNG gate remains executed by v38 helper; shadow probes restore policy MODE; unchanged parameter/optimizer/RMS assertions',
        preflight='first source310 case0 instance97011 H0 and remaining; both are retained among48 formal traces, no extra rollouts',
        execution='bounded resumable controller; two isolated seed worker processes; read-only progress viewer; no external automation',
        metrics=['TTC','full paper reward','per-job TTC delta','physical-phase tardiness exposure','machine busy/idle/broken time','AGV physical phases',
                 'nonforced decision counts and rule disagreements','common-state RMS/rule/residual shadow choices','first divergence','per-operation task/AGV/machine assignment agreement'],
        decision='synthesize all24 branch pairs and both sources; no automatic training; identify a supported implementation conflict or a specific learning hypothesis before a separately locked paired training protocol',
        limits=['all instances already exposed, diagnostic only','cross-source start states/checkpoints differ; not a randomized seed-treatment comparison',
            'original machine actor plus own RMS remains a compound intervention','same-operation assignments later may be repeated by rescheduling, compare first and counts explicitly',
            'phase decomposition is exact accounting, not isolated causal effects','do not turn reference actions into an inference-time oracle or weaken Lei'],
        new_training_episodes=0, optimizer_steps=0, formal_models_replaced=False)
    atomic(STAGE/'plan.json',plan)
    atomic(STAGE/'plan_lock.json',dict(sha256=sha(STAGE/'plan.json')))
    research=STAGE/'research';research.mkdir()
    protocol='''# v39 连续选机的seed差异诊断\n\n纳入v38来源310和312的全部24个锁定状态，每来源六故障工况×两个既有诊断实例。各自重放H0和持续原版机器规则接管，共48条续跑；首个310/c0/97011两分支用于预检并保留为正式记录。两来源状态时点、候选层和可剩余接管长度不同，完整报告暴露差异，不把来源差异解释为随机化处理效应。\n\n每分支仅加只读观察器，调用冻结v38续跑函数。记录每次实际选机的候选prior/残差/完整排序与原版规则排序，额外影子比较双方RMS，不改变执行。当前任务/AGV按原v38固定，未来正常响应。逐分支精确比对全部动作、奖励、value和主要终态；保持原H0终态RNG、故障流、模型/优化器/RMS门控。\n\n在事件间隔中对已到交期且未完成工件积分weight×dt，按互斥物理状态（加工、机器缓冲排队、缓冲维修、载货、取货、该类型机器全坏、等待派车/释放）记账。逐工件核对累计拖期恒等式，分支差分之和必须等于最终TTC差。它解释拖期在哪种状态累积，不把占用时间直接当成隔离的因果贡献。机器空闲和车辆等待另作一致性核对。\n\n报告全部工况与正负结果、每job拖期差、首次分歧、按相同job/op匹配的任务/AGV/机器变化、各来源和候选层的规则差异。RMS影子探针只能说明同状态选择敏感性，不能直接证明TTC收益。\n\n0训练、0优化器更新，不替换正式模型，不修改奖励或论文参数，不改Lei。根据完成结果决定下一步有证据的学习验证方向；本轮不自动启动短训。独立进程运行两个seed，有限控制器支持恢复，网页只读显示进度。\n'''
    (research/'protocol.md').write_text(protocol,encoding='utf8')
    (research/'research-state.yaml').write_text('phase: preregistered\ntraining_started: false\n',encoding='utf8')
    (research/'research-log.md').write_text('# Log\n\n2026-11-20: Locked all24 states,48 exact-replay traces, shadow probes and accounting identities before instrumentation outcomes.\n',encoding='utf8')
    (research/'findings.md').write_text('# Findings\n\nPending registered sequence instrumentation. v38 outcomes already known; this is a mechanism diagnosis, not new independent efficacy evidence.\n',encoding='utf8')
    subprocess.run(['git','init','--quiet',str(STAGE)],check=True)
    subprocess.run(['git','-C',str(STAGE),'add','plan.json','plan_lock.json','source','research'],check=True)
    subprocess.run(['git','-C',str(STAGE),'commit','--quiet','-m','research(protocol): full source310 and312 machine sequence diagnosis'],check=True)
    print('registered',sha(STAGE/'plan.json'),flush=True)


def verify():
    previous.verify();p=read(STAGE/'plan.json')
    assert sha(STAGE/'plan.json')==read(STAGE/'plan_lock.json')['sha256']
    for name,key in [('plan.json','v38_plan_sha256'),('state_lock.json','v38_state_lock_sha256'),('completion_review_20261120.json','v38_review_sha256')]:
        assert sha(previous.STAGE/name)==p[key]
    for name,digest in p['source_sha256'].items():assert sha(ROOT/name)==sha(STAGE/'source'/name)==digest
    for path,digest in p['reference_sha256'].items():assert sha(path)==digest
    return p


class Observer:
    def __init__(self,w,aa,norms,spec):
        self.w,self.aa,self.norms,self.spec=w,aa,norms,spec
        self.payload=pickle.loads(Path(spec['snapshot']['path']).read_bytes())
        self.env=None;self.last=None;self.raw=None;self.normalized=None;self.pending=None
        self.decisions=[];self.job_exposure=defaultdict(lambda:defaultdict(float));self.job_time=defaultdict(lambda:defaultdict(float))
        self.machine_time=defaultdict(float);self.agv_time=defaultdict(float);self.events=0
        self.initial_completed_ttc=None;self.initial_unfinished_ttc=None;self.initial_time=None;self.initial_idle=None;self.initial_agv_wait=None
        self.jobs={};self.initial_job_prefix={};self.initial_wait_carry=0.;self.cancelled_wait=0.

    def snapshot(self,env):
        now=env.current_time
        running={m.current_job.job_id for m in env.machines if m.current_job and not m.is_broken(now)}
        buffered={j.job_id:m for m in env.machines for j in m.input_buffer
                  if m.queue_operations.get(j.job_id,j.current_op_idx)==j.current_op_idx
                  and j.deliveries_completed>j.current_op_idx and j.location==f'machine_{m.machine_id}'}
        trips={}
        for a in env.agvs:
            t=a.current_task
            if t and not t.get('cancelled') and t['op_idx']==t['job'].current_op_idx:
                trips[t['job'].job_id]=a.phase
        down={mt:all(m.is_broken(now) for m in env.machines if m.machine_type==mt)
              for mt in {m.machine_type for m in env.machines}}
        jobs=[]
        for j in env.jobs:
            self.jobs[j.job_id]=dict(job_id=j.job_id,due_date=float(j.due_date),weight=float(j.weight),arrival_time=float(j.arrival_time))
            if j.completed:continue
            if j.job_id in running:phase='processing'
            elif j.job_id in buffered:phase='repair_at_buffer' if buffered[j.job_id].is_broken(now) else 'machine_queue'
            elif trips.get(j.job_id)=='delivery':phase='loaded_transport'
            elif trips.get(j.job_id)=='pickup':phase='pickup'
            elif j.current_op_idx<len(j.operations) and down[j.operations[j.current_op_idx]['machine_type']]:phase='all_type_machines_broken'
            else:phase='AGV_or_release_wait'
            jobs.append((j.job_id,j.due_date,j.weight,phase))
        machines=Counter()
        for m in env.machines:
            if m.is_broken(now):phase='broken'
            elif m.current_job:phase='busy'
            elif not m.input_buffer:phase='idle_empty_buffer'
            else:
                head=m.input_buffer[0];idx=m.queue_operations.get(head.job_id,head.current_op_idx)
                ready=head.current_op_idx==idx and head.deliveries_completed>idx and head.location==f'machine_{m.machine_id}'
                phase='idle_ready_buffer' if ready else 'idle_unready_head'
            machines[phase]+=1
        agvs=Counter(a.phase if a.current_task else 'idle' for a in env.agvs)
        return float(now),jobs,machines,agvs

    def tick(self,env):
        self.env=env;now=float(env.current_time)
        if self.initial_time is None:
            self.initial_time=now;self.initial_idle=float(env.cum_machine_idle_time);self.initial_agv_wait=float(env.agv_wait_total)
            self.initial_completed_ttc=sum(j.weight*max(0.,j.completion_time-j.due_date) for j in env.jobs if j.completed)
            self.initial_unfinished_ttc=sum(j.weight*max(0.,now-j.due_date) for j in env.jobs if not j.completed)
            self.initial_job_prefix={j.job_id:j.weight*max(0.,(j.completion_time if j.completed else now)-j.due_date) for j in env.jobs}
            self.initial_wait_carry=sum(max(0.,now-a.current_task['pickup_end']) for a in env.agvs if a.current_task and a.phase=='waiting')
        if self.last is not None:
            prev,jobs,machines,agvs=self.last
            assert now>=prev
            if now>prev:
                self.events+=1;dt=now-prev
                for jid,due,weight,phase in jobs:
                    self.job_time[jid][phase]+=dt
                    self.job_exposure[jid][phase]+=weight*max(0.,now-max(prev,due))
                for phase,n in machines.items():self.machine_time[phase]+=n*dt
                for phase,n in agvs.items():self.agv_time[phase]+=n*dt
        self.last=self.snapshot(env)

    def probe(self,state,features,mask,raw,full_choice):
        import candidate_policy_v32 as policy
        w=self.w;torch,np=w.torch,w.np
        f,m=self.aa['attention']['machine']._feats_tensor(features,mask)
        raw=torch.as_tensor(raw,dtype=torch.float32)[None]
        with torch.no_grad():
            prior=policy.ORIGINAL_LOGITS('machine',raw[:,:3],f,m,1.)
            residual=self.aa['attention']['machine'].actor.residual(raw[:,3:],f,m)
            scores=(prior+residual).masked_fill(m<=0,w.tm.MASKNEG)
            assert int(policy.logits('machine',raw,f,m,1.).argmax(-1))==int(full_choice)
            choices={};weights={}
            for norm_name in ('attention','original'):
                n=w.sa.RunningNorm(len(state));n.load_state_dict(self.norms[norm_name]['machine'])
                normalized=n(np.asarray(state,dtype=np.float32))
                original,_=self.aa['original']['machine'].actor(torch.as_tensor(normalized)[None])
                mode=policy.MODE
                try:
                    policy.MODE='original';index=int(policy.ORIGINAL_SELECT('machine',original,f,m,1.))
                finally:policy.MODE=mode
                choices[f'original_{norm_name}_RMS']=index
                weights[f'original_{norm_name}_RMS']=original[0].tolist()
                if norm_name=='original':
                    shadow,_=self.aa['attention']['machine'].actor(torch.as_tensor(normalized)[None])
                    choices['attention_original_RMS']=int(policy.logits('machine',shadow,f,m,1.).argmax(-1))
            valid=m[0]>0
            def values(x):return [float(v) for v in x[0].tolist()]
            return dict(full_choice=int(full_choice),rule_choice=int(prior.argmax(-1)),shadow_choices=choices,
                rule_weights=raw[0,:3].tolist(),reference_weights=weights,
                features=np.asarray(features).tolist(),mask=np.asarray(mask).tolist(),prior=values(prior),residual=values(residual),
                normalized_state=np.asarray(self.normalized).tolist() if self.normalized is not None else None,
                prior_span=float(prior[0,valid].max()-prior[0,valid].min()),residual_span=float(residual[0,valid].max()-residual[0,valid].min()),
                feasible=int(valid.sum()),normalization_candidates=int((m[0]!=0).sum()))

    def __enter__(self):
        w=self.w;agent=self.aa['attention']['machine'];self.agent=agent
        self.old_norm=w.sa.RunningNorm.__call__;self.had_act='act' in agent.__dict__;self.old_act_attribute=agent.__dict__.get('act');self.old_act=agent.act
        def norm(n,x):
            out=self.old_norm(n,x)
            if w.sa._NORMS.get('machine') is n:self.raw=w.np.asarray(x,dtype=w.np.float32).copy();self.normalized=out.copy()
            return out
        def act(a,state,feats,deterministic=False,mask=None,critic_state=None):
            result=self.old_act(state,feats,deterministic=deterministic,mask=mask,critic_state=critic_state)
            assert deterministic and self.raw is not None
            w.np.testing.assert_array_equal(w.np.asarray(state),self.normalized)
            self.pending=self.probe(self.raw,feats,mask,result[0],result[1])
            return result
        self.cls=w.legacy.prior.old.CheckedEnv
        self.old_step=self.cls.step;self.own_step=self.cls.__dict__.get('step')
        self.old_begin=self.cls._begin_ready_deliveries;self.own_begin=self.cls.__dict__.get('_begin_ready_deliveries')
        self.old_reschedule=self.cls._reschedule_operation;self.own_reschedule=self.cls.__dict__.get('_reschedule_operation')
        def reschedule(env,job,index,reason):
            self.tick(env)
            waiting=[(a,a.current_task,max(0.,env.current_time-a.current_task['pickup_end'])) for a in env.agvs
                     if a.current_task and a.phase=='waiting' and a.current_task['job'] is job and a.current_task['op_idx']>=index]
            result=self.old_reschedule(env,job,index,reason)
            self.cancelled_wait+=sum(duration for a,task,duration in waiting if a.current_task is not task)
            self.tick(env);return result
        def begin(env):
            result=self.old_begin(env);self.tick(env);return result
        def step(env,action=None):
            self.tick(env)
            if action is not None:
                record=previous.previous.suffix.action_record(env,action)
                item=dict(action=record,task_ready=bool(env._task_ready(env.task_pool[action[0]]['job'],env.task_pool[action[0]])),
                    task_pool_size=len(env.task_pool),broken_machines=sum(m.is_broken(env.current_time) for m in env.machines))
                if action[1] is not None:
                    if self.pending is None:
                        s=self.payload;self.normalized=w.np.asarray(s['machine_state'],dtype=w.np.float32)
                        mm=w.np.asarray(s['machine_mask']);mids,features=w.tm.machine_candidate_features(env,env.task_pool[action[0]])
                        w.np.testing.assert_array_equal(features,w.np.asarray(s['machine_features'],dtype=w.np.float32))
                        raw=w.np.asarray(s['machine_mean'],dtype=w.np.float32)
                        self.pending=self.probe(s['machine_raw_state'],features,mm,raw,mids.index(s['choices']['full']))
                    else:mids,features=w.tm.machine_candidate_features(env,env.task_pool[action[0]])
                    item['machine']=dict(self.pending,machine_ids=list(mids),selected_index=mids.index(action[1]),
                        input_queue_lengths=[len(env.machines[mid].input_buffer) for mid in mids],
                        current_remaining_processing=[max(0.,env.machines[mid].busy_until-env.current_time) if env.machines[mid].current_job else 0. for mid in mids])
                self.decisions.append(item);self.pending=None
            result=self.old_step(env,action);self.tick(env);return result
        w.sa.RunningNorm.__call__=norm;agent.act=MethodType(act,agent)
        self.cls.step=step;self.cls._begin_ready_deliveries=begin;self.cls._reschedule_operation=reschedule
        return self

    def __exit__(self,*args):
        self.w.sa.RunningNorm.__call__=self.old_norm
        if self.had_act:self.agent.act=self.old_act_attribute
        else:del self.agent.act
        for name,own in [('step',self.own_step),('_begin_ready_deliveries',self.own_begin),('_reschedule_operation',self.own_reschedule)]:
            if own is None:delattr(self.cls,name)
            else:setattr(self.cls,name,own)

    def finish(self,row):
        self.tick(self.env);env=self.env
        assert [d['action'] for d in self.decisions]==row['actions']
        exposure=sum(sum(v.values()) for v in self.job_exposure.values())
        error=exposure+self.initial_completed_ttc+self.initial_unfinished_ttc-row['outcome']['ttc']
        assert abs(error)<1e-5,('tardiness accounting',error)
        idle=sum(v for k,v in self.machine_time.items() if k.startswith('idle'))
        idle_error=idle-(env.cum_machine_idle_time-self.initial_idle)
        assert abs(idle_error)<1e-5,('idle accounting',idle_error)
        wait_error=self.agv_time.get('waiting',0.)+self.initial_wait_carry-(env.agv_wait_total-self.initial_agv_wait)-self.cancelled_wait
        assert abs(wait_error)<1e-5,('AGV wait accounting',wait_error)
        jobs=[]
        for j in env.jobs:
            r=dict(self.jobs[j.job_id],completion_time=float(j.completion_time),ttc=j.weight*max(0.,j.completion_time-j.due_date),
                phase_tardiness=dict(self.job_exposure[j.job_id]),phase_time=dict(self.job_time[j.job_id]),
                initial_ttc_prefix=self.initial_job_prefix.get(j.job_id,0.))
            assert abs(sum(r['phase_tardiness'].values())+r['initial_ttc_prefix']-r['ttc'])<1e-6
            jobs.append(r)
        return dict(decisions=self.decisions,jobs=jobs,event_intervals=self.events,initial_time=self.initial_time,
            initial_completed_ttc=self.initial_completed_ttc,initial_unfinished_ttc=self.initial_unfinished_ttc,
            initial_AGV_wait_carry=self.initial_wait_carry,cancelled_AGV_wait=self.cancelled_wait,
            machine_time=dict(self.machine_time),agv_time=dict(self.agv_time),
            phase_tardiness={k:sum(v.get(k,0.) for v in self.job_exposure.values()) for k in PHASES},
            accounting_errors=dict(tardiness=error,machine_idle=idle_error,agv_wait=wait_error))


def one(w,aa,norms,spec,horizon):
    previous.prepare(spec,w)
    with Observer(w,aa,norms,spec) as observer:
        row=previous.continuation(w,aa,norms,spec,horizon)
    reference=read(previous.destination(spec)/f'h{horizon}.json')
    previous.exact_v37(row,reference)
    assert row['outcome']==reference['outcome']
    assert row['overrides']==reference['overrides']
    trace=observer.finish(row)
    # Align probes against actual reference machine intervention, including the initial fixed action.
    for d in trace['decisions']:
        if 'machine' not in d:continue
        m=d['machine'];expected=m['full_choice'] if horizon=='0' else (m['shadow_choices']['original_original_RMS'] if m['feasible']>1 else m['full_choice'])
        assert m['selected_index']==expected,(horizon,m['selected_index'],expected)
    value=dict(status='complete',source=spec['source'],case_index=spec['case_index'],instance=spec['instance'],horizon=horizon,
        initial_stratum=spec['snapshot']['stratum'],initial_decision_index=spec['snapshot']['decision_index'],
        v38_reference_sha256=sha(previous.destination(spec)/f'h{horizon}.json'),all_v38_actions_rewards_values_outcome_exact=True,
        outcome=row['outcome'],overrides=row['overrides'],fault_stream_gate=row['fault_stream_gate'],trace=trace,
        plan_sha256=sha(STAGE/'plan.json'),new_training_episodes=0,optimizer_steps=0)
    dest=folder(spec);dest.mkdir(parents=True,exist_ok=True)
    path=dest/f'h{horizon}.json.gz'
    with gzip.open(path.with_suffix('.tmp'),'wt',encoding='utf8',compresslevel=3) as stream:json.dump(value,stream,ensure_ascii=False,allow_nan=False)
    path.with_suffix('.tmp').replace(path)
    atomic(dest/f'h{horizon}.meta.json',dict(status='complete',trace_sha256=sha(path),
        source=spec['source'],case_index=spec['case_index'],instance=spec['instance'],horizon=horizon,
        decisions=len(trace['decisions']),event_intervals=trace['event_intervals'],ttc=row['outcome']['ttc'],
        exact_replay=True,accounting_errors=trace['accounting_errors'],plan_sha256=sha(STAGE/'plan.json')))
    return value


def load_trace(spec,horizon):
    path=folder(spec)/f'h{horizon}.json.gz'
    meta=read(folder(spec)/f'h{horizon}.meta.json')
    assert sha(path)==meta['trace_sha256'] and meta['plan_sha256']==sha(STAGE/'plan.json')
    with gzip.open(path,'rt',encoding='utf8') as stream:return json.load(stream)


def worker(seed,preflight=False):
    p=verify();specs=[s for s in p['records'] if s['source']==seed]
    if preflight:specs=specs[:1]
    w,aa,norms,episode,refs=previous.previous.context(seed)
    before={k:previous.previous.v35.prev.frozen.parameter_hash(a) for k,a in aa.items()}
    normal=copy.deepcopy(w.sa.state_norm_state_dict())
    done=0
    for spec in specs:
        for horizon in HORIZONS:
            dest=folder(spec);path=dest/f'h{horizon}.json.gz'
            if path.exists() and (dest/f'h{horizon}.meta.json').exists():value=load_trace(spec,horizon)
            else:value=one(w,aa,norms,spec,horizon)
            from check_candidate_v32 import equal
            equal(normal,w.sa.state_norm_state_dict(),w.torch,w.np)
            assert before=={k:previous.previous.v35.prev.frozen.parameter_hash(a) for k,a in aa.items()}
            done+=1
            atomic(STAGE/'progress'/f'seed_{seed}.json',dict(status='running',completed=done,total=24,
                case_index=spec['case_index'],instance=spec['instance'],horizon=horizon))
            print(f'seed{seed} c{spec["case_index"]} i{spec["instance"]} H{horizon} exact TTC={value["outcome"]["ttc"]:.3f} {done}/24',flush=True)
    if preflight:
        atomic(STAGE/'preflight/gate.json',dict(status='passed',two_formal_traces_reused=True,all_actions_rewards_values_outcome_exact=True,
            phase_tardiness_machine_idle_AGV_wait_identities=True,parameters_optimizers_RMS_unchanged=True,plan_sha256=sha(STAGE/'plan.json')))
    else:
        verify();atomic(STAGE/'progress'/f'seed_{seed}.json',dict(status='complete',completed=24,total=24,parameters_optimizers_RMS_unchanged=True))


def run():
    verify();(STAGE/'logs').mkdir(exist_ok=True)
    if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        if not (STAGE/'preflight/gate.json').exists():
            atomic(STAGE/'queue.json',dict(status='running',phase='preflight',new_training_episodes=0))
            with (STAGE/'logs/preflight.out').open('a',encoding='utf8') as out,(STAGE/'logs/preflight.err').open('a',encoding='utf8') as err:
                subprocess.run([sys.executable,'-X','utf8',__file__,'worker','--seed','310','--preflight'],cwd=ROOT,stdout=out,stderr=err,check=True)
        assert read(STAGE/'preflight/gate.json')['status']=='passed'
        atomic(STAGE/'queue.json',dict(status='running',phase='tracing',new_training_episodes=0))
        (STAGE/'research/research-state.yaml').write_text('phase: tracing\ntraining_started: false\n',encoding='utf8')
        with (STAGE/'research/research-log.md').open('a',encoding='utf8') as stream:stream.write('\nBoth first formal traces passed exact v38 replay and all phase/idle/wait identities; proceeding with bounded full queue.\n')
        jobs=[]
        for seed in (310,312):
            progress=STAGE/'progress'/f'seed_{seed}.json'
            if progress.exists() and read(progress)['status']=='complete':continue
            out=(STAGE/'logs'/f'seed_{seed}.out').open('a',encoding='utf8');err=(STAGE/'logs'/f'seed_{seed}.err').open('a',encoding='utf8')
            process=subprocess.Popen([sys.executable,'-X','utf8',__file__,'worker','--seed',str(seed)],cwd=ROOT,stdout=out,stderr=err)
            jobs.append((seed,process,out,err))
        failures=[]
        for seed,process,out,err in jobs:
            code=process.wait();out.close();err.close()
            if code:failures.append((seed,code))
        assert not failures,failures
        atomic(STAGE/'queue.json',dict(status='traces_complete',phase='awaiting_analysis',new_training_episodes=0))
        (STAGE/'research/research-state.yaml').write_text('phase: traces_complete\ntraining_started: false\n',encoding='utf8')
    except Exception as error:
        atomic(STAGE/'queue.json',dict(status='failed',error=repr(error),new_training_episodes=0));raise
    finally:
        if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['register','run','worker']);parser.add_argument('--seed',type=int);parser.add_argument('--preflight',action='store_true');args=parser.parse_args()
    if args.command=='register':register()
    elif args.command=='run':run()
    else:worker(args.seed,args.preflight)
