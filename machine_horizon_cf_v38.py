"""Frozen horizon interventions separating isolated and accumulated decisions."""
import argparse
import copy
import ctypes
import json
import os
import pickle
import statistics as st
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import MethodType

import machine_suffix_cf_v37 as previous

ROOT=previous.ROOT
STAGE=ROOT/'experiments/machine_horizon_counterfactual_20261119'
read,sha,atomic=previous.read,previous.sha,previous.atomic
HORIZONS=('0','1','5','20','remaining')


def destination(spec):
    return STAGE/'results'/f'seed_{spec["source"]}'/f'c{spec["case_index"]}_i{spec["instance"]}_{spec["snapshot"]["stratum"].replace("/","_")}'


def register():
    old=previous.verify();assert not (STAGE/'plan.json').exists()
    locked=read(previous.STAGE/'snapshot_lock.json');assert locked['states']==108 and read(previous.STAGE/'completion_review.json')['status']=='verified_complete'
    records=[]
    for si,seed in enumerate(old['seeds']):
        for ci in range(6):
            for ii,instance in enumerate(old['instances']):
                stratum=previous.STRATA[(si+ci+ii)%3]
                ref=next(r for r in locked['records'] if (r['source'],r['case_index'],r['instance'],r['snapshot']['stratum'])==(seed,ci,instance,stratum))
                spec=copy.deepcopy(ref);refs={}
                for h,arm in (('0','full'),('1','original_rule')):
                    path=previous.branch_folder(ref)/f'machine_{ref["snapshot"]["choices"][arm]}.json'
                    refs[h]=dict(path=str(path),sha256=sha(path))
                spec['v37_references']=refs;records.append(spec)
    assert len(records)==36 and Counter(s['source'] for s in records)==Counter({310:12,311:12,312:12})
    assert Counter(s['snapshot']['stratum'] for s in records)==Counter({'2/2':12,'2/3':12,'3/3':12})
    (STAGE/'source').mkdir(parents=True)
    names=['machine_horizon_cf_v38.py','live_machine_horizon_cf_v38.py']
    for n in names:(STAGE/'source'/n).write_bytes((ROOT/n).read_bytes())
    p=dict(client_date='2026-11-19',purpose='separate isolated machine-choice effects from repeated frozen-rule intervention',
        seeds=old['seeds'],cases=old['cases'],instances=old['instances'],states=36,horizons=list(HORIZONS),
        selection='one existing v37 state per anchor; stratum index=(source_index+case_index+instance_index)%3;12 states per stratum,4 per source/stratum; no outcome selection',
        intervention='H0 original current full policy; H1 original-rule machine once; H5/H20 original-rule machine on current and next4/19 nonforced machine selections; remaining through suffix; subsequent task/AGV full frozen policy',
        fixed='current task/op/AGV fixed for all arms; later task/AGV respond normally; networks and all native attention RMS fixed; AGV residual off; original-rule branch uses own original saved RMS',
        budget_unit='machine decisions with at least2 currently feasible candidates; forced-single or inactive decisions do not consume budget',
        values='keep attention machine critic values for signal probes; only machine ID chosen by original rule is replaced',
        controls='H0 rerun and exactly replay v37 full suffix for all36 states; H1 reuse immutable v37 one-step results after one direct engineering replay; first H5 preflight is reused in formal results',
        new_formal_suffix_runs=144,reused_H1_results=36,logical_results=180,extra_H1_preflight_runs=1,
        analysis='all predefined horizons vs same H0 state cohort; per source/case/stratum and actual number of overrides; no winner selection or automatic training',
        metrics=['TTC','full undiscounted paper reward','idle penalty','AGV wait','makespan','shared-time fault stream','overridden and changed machine decisions'],
        v37_plan_sha256=sha(previous.STAGE/'plan.json'),v37_snapshot_lock_sha256=sha(previous.STAGE/'snapshot_lock.json'),
        v37_result_manifest_sha256=sha(previous.STAGE/'result_manifest.json'),v37_review_sha256=sha(previous.STAGE/'completion_review.json'),
        source_sha256={n:sha(ROOT/n) for n in names},new_training_episodes=0,optimizer_steps=0,
        limits=['existing exposed diagnostic states, not independent test','one preselected state per anchor rather than the full108-state v37 cohort',
            'finite-horizon effects may be nonlinear and need not be monotonic; report all horizons and failures','a pretrained original actor reference is not a deployable training repair or optimal oracle',
            'no posthoc tuning to the largest v37 gain; balanced rotation locked before all new horizon outcomes','does not justify changing public reward/parameters or weakening Lei',
            'no automatic short training or formal-model replacement'])
    atomic(STAGE/'plan.json',p);atomic(STAGE/'plan_lock.json',dict(sha256=sha(STAGE/'plan.json')))
    atomic(STAGE/'state_lock.json',dict(status='locked',records=records,states=36,locked_before_new_horizon_outcomes=True,plan_sha256=sha(STAGE/'plan.json')))
    research=STAGE/'research';research.mkdir()
    text='''# v38 多步选机累积效应\n\nv37单点替代收益弱且集中，v34整条排程替换机器策略包有收益。检验其是否来自连续决策累积。\n\n从v37每个锚点取一个已有状态：stratum=(source_index+case_index+instance_index)%3，共36状态，三个候选结构各12、每seed各4。选择不使用TTC结果，状态与引用hash先锁定。\n\nH=0完整策略；H=1原版规则只选当前机器，复用v37；H=5/20原版规则作用当前和之后4/19个非强制选机；remaining作用到结束。当前任务和AGV编号固定，未来三个策略仍依据状态决策；只接管机器编号，保留候选machine critic值。所有网络和RMS冻结，AGV残差关闭。原版规则用自身保存RMS，其他状态维持候选原生RMS；单候选/非机器任务不耗接管预算。\n\nH0每状态重跑，精确重现v37全部后续动作、时间、奖励、value、TTC、完工时间、故障和终态RNG。H1先做首状态直接重放，再复用36条锁定v37结果。新正式续跑144次，H1复用36条，另1次H1工程重放。首状态H5预检复用正式结果。\n\n逐分支核对当前任务/AGV固定、实际接管数不超预算、公共时间段故障流相同、完整奖励恒等式。报告所有预定时域、来源seed、工况和候选结构，不挑最好H，不预设单调。0训练、0优化器更新，不修改正式模型或Lei，不直接推广为从头训练修复。有限控制器顺序执行并恢复，无外部自动化。\n'''
    (research/'protocol.md').write_text(text,encoding='utf8')
    (research/'research-state.yaml').write_text('phase: preregistered\ntraining_started: false\n',encoding='utf8')
    (research/'research-log.md').write_text('# Log\n\nLocked balanced horizon protocol and36 states before new horizon outcomes.\n',encoding='utf8')
    (research/'findings.md').write_text('# Findings\n\nPending frozen horizon interventions.\n',encoding='utf8')
    subprocess.run(['git','init','--quiet',str(STAGE)],check=True)
    subprocess.run(['git','-C',str(STAGE),'add','plan.json','plan_lock.json','state_lock.json','source','research'],check=True)
    subprocess.run(['git','-C',str(STAGE),'commit','--quiet','-m','research(protocol): balanced frozen machine horizon interventions'],check=True)
    print('registered',sha(STAGE/'plan.json'),flush=True)


def verify():
    previous.verify();p=read(STAGE/'plan.json');lock=read(STAGE/'state_lock.json')
    assert sha(STAGE/'plan.json')==read(STAGE/'plan_lock.json')['sha256'] and lock['plan_sha256']==sha(STAGE/'plan.json')
    for name,key in [('plan.json','v37_plan_sha256'),('snapshot_lock.json','v37_snapshot_lock_sha256'),('result_manifest.json','v37_result_manifest_sha256'),('completion_review.json','v37_review_sha256')]:
        assert sha(previous.STAGE/name)==p[key]
    for n,h in p['source_sha256'].items():assert sha(ROOT/n)==h==sha(STAGE/'source'/n)
    for spec in lock['records']:
        assert sha(spec['snapshot']['path'])==spec['snapshot']['sha256']
        for ref in spec['v37_references'].values():assert sha(ref['path'])==ref['sha256']
    return p


def exact_v37(row,old):
    for k in ('actions','rewards','machine_values'):assert row[k]==old[k],k
    for k in ('ttc','full_reward','makespan','final_ewt','cum_machine_idle','agv_wait_total','drop_wait_total','completion_times','fault_events','n_breakdowns','n_repairs'):
        assert row['outcome'][k]==old['outcome'][k],k


def continuation(w,aa,norms,spec,horizon):
    import candidate_policy_v32 as policy
    from check_candidate_v32 import equal
    agents=aa['attention'];agent=agents['machine'];snap=spec['snapshot']
    native=read(spec['anchor_path']);normal=copy.deepcopy(w.sa.state_norm_state_dict());before={k:previous.v35.prev.frozen.parameter_hash(v) for k,v in aa.items()}
    full=snap['choices']['full'];first=full if horizon=='0' else snap['choices']['original_rule']
    limit=None if horizon=='remaining' else int(horizon);left=None if limit is None else max(0,limit-1)
    stats=dict(used_nonforced_machine_decisions=0 if horizon=='0' else 1,changed_machine_decisions=int(first!=full),future_nonforced_seen=0)
    old_norm=w.sa.RunningNorm.__call__;had='act' in agent.__dict__;old_attribute=agent.__dict__.get('act');old_act=agent.act;raw_seen=None
    def normalization(n,x):
        nonlocal raw_seen
        out=old_norm(n,x)
        if w.sa._NORMS.get('machine') is n:raw_seen=(w.np.asarray(x,dtype=w.np.float32).copy(),out.copy())
        return out
    def act(a,state,feats,deterministic=False,mask=None,critic_state=None):
        nonlocal left
        assert deterministic
        result=old_act(state,feats,deterministic=True,mask=mask,critic_state=critic_state)
        f,m=a._feats_tensor(feats,mask)
        if int((m>0).sum())>1:
            stats['future_nonforced_seen']+=1
            if left is None or left>0:
                assert raw_seen is not None;w.np.testing.assert_array_equal(w.np.asarray(state),raw_seen[1])
                n=w.sa.RunningNorm(len(raw_seen[0]));n.load_state_dict(norms['original']['machine'])
                with w.torch.no_grad():
                    weights,_=aa['original']['machine'].actor(w.torch.as_tensor(n(raw_seen[0]))[None])
                    mode=policy.MODE
                    try:
                        policy.MODE='original';choice=int(policy.ORIGINAL_SELECT('machine',weights,f,m,1.))
                    finally:policy.MODE=mode
                assert bool(m[0,choice]>0)
                stats['used_nonforced_machine_decisions']+=1;stats['changed_machine_decisions']+=int(choice!=result[1])
                if left is not None:left-=1
                return result[0],choice,result[2],result[3]
        return result
    w.sa.RunningNorm.__call__=normalization;agent.act=MethodType(act,agent)
    try:
        with previous.v35.Policy(w,agents,0):row,endrng=previous.suffix.continuation(w,agents,snap,first)
    finally:
        w.sa.RunningNorm.__call__=old_norm
        if had:agent.act=old_attribute
        else:del agent.act
    if limit is not None:assert stats['used_nonforced_machine_decisions']<=limit
    if horizon in ('0','1'):exact_v37(row,read(spec['v37_references'][horizon]['path']))
    if horizon=='0':
        payload=pickle.loads(Path(snap['path']).read_bytes());previous.suffix.original_gate(native,payload,row,endrng)
    fault=previous.suffix.fault_gate(native,row);current=row['actions'][0];ref=snap['current_task']
    for k in ('time','task_index','job_id','op_idx','task_type','agv_id'):assert current[k]==ref[k]
    assert current['machine_id']==first
    equal(normal,w.sa.state_norm_state_dict(),w.torch,w.np);assert before=={k:previous.v35.prev.frozen.parameter_hash(v) for k,v in aa.items()}
    return dict(row,status='complete',source=spec['source'],case_index=spec['case_index'],instance=spec['instance'],stratum=snap['stratum'],horizon=horizon,
        overrides=stats,fixed_current_task_AGV=True,original_suffix_exact=horizon=='0',matches_v37_one_step=horizon=='1',fault_stream_gate=fault,
        reused_v37=False,plan_sha256=sha(STAGE/'plan.json'),state_lock_sha256=sha(STAGE/'state_lock.json'))


def prepare(spec,w):
    w.configure('breakdown',read(STAGE/'plan.json')['cases'][spec['case_index']]);w.sa.set_norm_training(False)


def preflight():
    verify();spec=read(STAGE/'state_lock.json')['records'][0];w,aa,norms,episode,refs=previous.context(spec['source']);prepare(spec,w)
    for h in ('0','1','5'):
        row=continuation(w,aa,norms,spec,h)
        path=(STAGE/'preflight/h1_direct_replay.json') if h=='1' else destination(spec)/f'h{h}.json'
        atomic(path,row)
    atomic(STAGE/'preflight/gate.json',dict(status='passed',native_H0_exact=True,H1_exact_v37=True,H5_budget_and_fault_gate=True,
        formal_H0_H5_reused=True,extra_H1_direct_replay=1,new_training_episodes=0,optimizer_steps=0,plan_sha256=sha(STAGE/'plan.json')))
    print('horizon preflight passed H0/H1 exact and H5 budget',flush=True)


def worker(seed):
    verify();specs=[r for r in read(STAGE/'state_lock.json')['records'] if r['source']==seed]
    w,aa,norms,episode,refs=previous.context(seed);done=0
    for spec in specs:
        prepare(spec,w)
        for h in HORIZONS:
            path=destination(spec)/f'h{h}.json'
            if path.exists():
                row=read(path);assert row['plan_sha256']==sha(STAGE/'plan.json') and row['state_lock_sha256']==sha(STAGE/'state_lock.json')
            elif h=='1':
                old=read(spec['v37_references']['1']['path'])
                row=dict(old,horizon='1',reused_v37=True,reused_reference=spec['v37_references']['1'],matches_v37_one_step=True,
                    reused_source_plan_sha256=old['plan_sha256'],
                    overrides=dict(used_nonforced_machine_decisions=1,changed_machine_decisions=int(spec['snapshot']['choices']['original_rule']!=spec['snapshot']['choices']['full'])),
                    plan_sha256=sha(STAGE/'plan.json'),state_lock_sha256=sha(STAGE/'state_lock.json'))
                atomic(path,row)
            else:
                row=continuation(w,aa,norms,spec,h);atomic(path,row)
            done+=1;atomic(STAGE/'progress'/f'seed_{seed}.json',dict(status='running',completed=done,total=60,case_index=spec['case_index'],instance=spec['instance'],horizon=h))
            print(f'seed{seed} c{spec["case_index"]} i{spec["instance"]} H{h}: TTC={row["outcome"]["ttc"]:.2f} {done}/60',flush=True)
    verify();atomic(STAGE/'progress'/f'seed_{seed}.json',dict(status='complete',completed=60,total=60,native_exact_replays=12,parameters_optimizers_RMS_unchanged=True))


def summarize():
    p=verify();specs=read(STAGE/'state_lock.json')['records'];pairs=[];files={}
    for spec in specs:
        rows={}
        for h in HORIZONS:
            path=destination(spec)/f'h{h}.json';r=read(path);rows[h]=r;files[path.relative_to(STAGE).as_posix()]=sha(path)
            assert r['status']=='complete'
            assert r.get('fixed_task_AGV',r.get('fixed_current_task_AGV',False))
            assert r['fault_stream_gate']['same_exogenous_events']
        assert rows['0']['original_suffix_exact'];base=rows['0']['outcome']
        for h in HORIZONS[1:]:
            r=rows[h];o=r['outcome'];delta=o['ttc']-base['ttc'];rd=o['full_reward']-base['full_reward'];idle=o['idle_penalty']-base['idle_penalty']
            assert abs(rd+delta+idle)<1e-4
            pairs.append(dict(source=spec['source'],case_index=spec['case_index'],instance=spec['instance'],stratum=spec['snapshot']['stratum'],horizon=h,
                baseline_TTC=base['ttc'],alternative_TTC=o['ttc'],TTC_delta=delta,TTC_change_pct=100*delta/base['ttc'],reward_delta=rd,idle_penalty_delta=idle,
                TTC_improved=delta < -1e-7,joint_improved=delta < -1e-7 and rd>1e-7,reward_disagreement=delta < -1e-7 and rd < -1e-7,
                used_machine_decisions=r['overrides']['used_nonforced_machine_decisions'],changed_machine_decisions=r['overrides']['changed_machine_decisions']))
    def group(rr):
        return dict(states=len(rr),TTC_improved=sum(r['TTC_improved'] for r in rr),joint_improved=sum(r['joint_improved'] for r in rr),reward_disagreement=sum(r['reward_disagreement'] for r in rr),
            ratio_of_mean_TTC_change_pct=100*(st.mean(r['alternative_TTC'] for r in rr)/st.mean(r['baseline_TTC'] for r in rr)-1),mean_paired_TTC_change_pct=st.mean(r['TTC_change_pct'] for r in rr),
            mean_reward_delta=st.mean(r['reward_delta'] for r in rr),mean_idle_penalty_delta=st.mean(r['idle_penalty_delta'] for r in rr),
            mean_used_machine_decisions=st.mean(r['used_machine_decisions'] for r in rr),mean_changed_machine_decisions=st.mean(r['changed_machine_decisions'] for r in rr))
    results={h:dict(all=group([r for r in pairs if r['horizon']==h]),
        by_seed={str(s):group([r for r in pairs if r['horizon']==h and r['source']==s]) for s in p['seeds']},
        by_stratum={k:group([r for r in pairs if r['horizon']==h and r['stratum']==k]) for k in previous.STRATA},
        by_case={str(ci):group([r for r in pairs if r['horizon']==h and r['case_index']==ci]) for ci in range(6)}) for h in HORIZONS[1:]}
    value=dict(status='complete',states=36,logical_results=180,new_formal_suffix_runs=144,reused_H1_results=36,extra_H1_preflight=1,native_exact_replays=36,results=results,pairs=pairs,
        new_training_episodes=0,optimizer_steps=0,formal_models_replaced=False,independent_test=False)
    atomic(STAGE/'summary.json',value);atomic(STAGE/'result_manifest.json',dict(files=files))
    lines=['# 机器规则多步续跑反事实（v38）','', '固定36个平衡状态，每条v37锚点一个，三个候选结构各12；H0完整策略重放，H1单次原版规则复用v37，H5/H20/remaining持续接管原版规则机器选择。当前任务和AGV固定，未来正常响应状态，全部网络和RMS冻结。','',
        '| 原版规则作用时域 | 状态 | TTC改善 | 同时改善奖励 | TTC改善但奖励下降 | 平均TTC变化 | 平均实际接管数 |','|---|---:|---:|---:|---:|---:|---:|']
    for h in HORIZONS[1:]:
        r=results[h]['all'];lines.append(f'|{h}|{r["states"]}|{r["TTC_improved"]}|{r["joint_improved"]}|{r["reward_disagreement"]}|{r["ratio_of_mean_TTC_change_pct"]:+.3f}%|{r["mean_used_machine_decisions"]:.2f}|')
    lines+=['','## 来源seed','','| 时域 | seed | TTC变化 | TTC改善状态 | 同时改善奖励 |','|---|---|---:|---:|---:|']
    for h in HORIZONS[1:]:
        for seed,r in results[h]['by_seed'].items():lines.append(f'|{h}|{seed}|{r["ratio_of_mean_TTC_change_pct"]:+.3f}%|{r["TTC_improved"]}/{r["states"]}|{r["joint_improved"]}|')
    lines+=['','## 解释范围','','144次新正式续跑，36条H1复用结果，另1次H1工程重放。H0每状态精确复现v37完整后续动作、时间、奖励、value、TTC、完工时间和最终RNG；H1首状态直接重放通过。有限时域仅在至少两台可用机器时消耗预算。每分支保持外生故障流与奖励恒等式，全部负结果保留。','',
        '该36状态是预先平衡抽取子集，不直接比较v37全108状态的比例。不同H的效果无需单调；没有挑选最好H作为最终模型。已有原版actor的诊断接管不等于可训练修复或独立性能确认，未训练或修改正式模型、论文参数、Lei。']
    text='\n'.join(lines)+'\n';out=ROOT.parent/'output/机器规则多步续跑反事实-v38-2026-11-19.md';out.write_text(text,encoding='utf8')
    (STAGE/'research/findings.md').write_text(text,encoding='utf8');(STAGE/'research/research-state.yaml').write_text('phase: complete\ntraining_started: false\nsummary: ../summary.json\n',encoding='utf8')
    atomic(STAGE/'queue.json',dict(status='complete',report=str(out),new_training_episodes=0));return value


def run(preflight_only=False):
    p=verify();(STAGE/'logs').mkdir(exist_ok=True)
    def job(name,args,phase):
        atomic(STAGE/'queue.json',dict(status='running',phase=phase,current=name,pid=os.getpid(),new_training_episodes=0))
        with (STAGE/'logs'/f'{name}.out').open('a',encoding='utf8') as out,(STAGE/'logs'/f'{name}.err').open('a',encoding='utf8') as err:
            subprocess.run([sys.executable,'-X','utf8',str(Path(__file__).resolve()),*args],cwd=ROOT,stdout=out,stderr=err,check=True)
    if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        if not (STAGE/'preflight/gate.json').exists():job('preflight',['preflight'],'preflight')
        assert read(STAGE/'preflight/gate.json')['status']=='passed'
        if preflight_only:atomic(STAGE/'queue.json',dict(status='preflight_complete',new_training_episodes=0));return
        (STAGE/'research/research-state.yaml').write_text('phase: horizon_runs\ntraining_started: false\n',encoding='utf8')
        for seed in p['seeds']:
            path=STAGE/'progress'/f'seed_{seed}.json'
            if not path.exists() or read(path)['status']!='complete':job(f'seed_{seed}',['worker','--seed',str(seed)],'horizon_runs')
        job('summarize',['summarize'],'analysis');verify()
        subprocess.run(['git','-C',str(STAGE),'add','summary.json','result_manifest.json','research'],check=True)
        subprocess.run(['git','-C',str(STAGE),'commit','--quiet','-m','research(results): balanced machine horizon effects'],check=True)
    except Exception as e:
        before=read(STAGE/'queue.json') if (STAGE/'queue.json').exists() else {}
        atomic(STAGE/'queue.json',dict(before,status='failed',error=repr(e)));raise
    finally:
        if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['register','preflight','worker','summarize','run']);ap.add_argument('--seed',type=int);ap.add_argument('--preflight-only',action='store_true');a=ap.parse_args()
    if a.command=='register':register()
    elif a.command=='preflight':preflight()
    elif a.command=='worker':worker(a.seed)
    elif a.command=='summarize':summarize()
    else:run(a.preflight_only)
