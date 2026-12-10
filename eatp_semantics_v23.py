"""Consistent EATP semantics in every actor/critic state and candidate column.

Frozen models and normalizer snapshots. Separate workers for main/Lei imports.
No on-disk source changes, optimizer steps, or automatic retraining.
"""
from pathlib import Path
from collections import Counter
import argparse
import copy
import hashlib
import json
import math
import os
import random
import statistics as st
import time

ROOT = Path(__file__).resolve().parent
STAGE = ROOT/'experiments/eatp_semantics_20261111'
SEMANTICS = ('literal', 'pickup_prefix', 'current_forecast')


def read(p):
    return json.loads(Path(p).read_text(encoding='utf8'))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p, data):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    os.replace(tmp, p)


def init():
    import audit_task_readiness_v22 as old
    prior = old.verify()
    import paired_lei_common_v16 as lock
    models = prior['models']
    for model in models.values():
        lock.verify_bundle(model['model_path'])
    plan = dict(schema=1, purpose='consistent EATP semantic sensitivity with frozen actors and original normalizers',
        registered_at=time.time(), methods=['A', 'Lei'], training_seeds=[84,85,86], models=models,
        cases=read(ROOT/'experiments/paired_lei_20261108/plan.json')['cases'],
        instance_seeds=[82000,82001], semantics=list(SEMANTICS),
        definitions=dict(literal='unchanged registered one-based Eq6 implementation',
                         pickup_prefix='remaining_processing(job,i)+remaining_delivery(job,i), i=destination operation zero-based index; final transport i=N',
                         current_forecast='max(0,env._job_ready_time(job,task)-now); current information only, may be optimistic'),
        affected_channels=['SF4 EATP mean/std/min/max in task actor and all critics',
                           'SF5 selected-job EATP in machine actor',
                           'SF6 selected-job EATP in AGV actor', 'task candidate SEAT',
                           'Lei high actor/critics SF4; low candidate SEAT'],
        fixed=dict(TS=5,MS=1,AS=5,sigma=1,weights=True,normalizer_snapshots=True,reward=True,
                   simulator=True,release_rules=True,masks=True,Lei_architecture=True),
        total_schedules=216, golden_schedules=6, golden_instance_seed=73000,
        primary_comparison='main A pickup_prefix versus literal',
        secondary_comparison='current_forecast and all Lei sensitivities; no promotion by ranking',
        order='preflight all six models, then method A/Lei, training seed84/85/86, instance seed, case, all three semantics',
        nomination_gate=dict(mean_change_pct_at_most=-3.,both_instance_batches_improve=True,
                             minimum_improving_training_seeds=2,worst_seed_change_pct_at_most=2.,
                             worst_case_change_pct_at_most=5.,paired_win_rate_above=.5,
                             action='nominate primary prefix only for a separately specified short-training study; never auto-start'),
        caveats=['frozen normalizers were learned with literal semantics; changed inputs can be out of distribution',
                 'raw semantics change consistently, but pretrained networks are not retrained to match',
                 'new meanings remain local sensitivity branches, not author-confirmed corrections',
                 'only three training seeds and two shared instance-seed clusters; exploratory intervals',
                 'changing policies may change subsequent failure-event draws despite the same workload seed'],
        new_training_episodes=0,optimizer_steps=0,author_definition_confirmed=False,
        script_sha256=sha(__file__),dependencies={n:sha(ROOT/n) for n in
            ('audit_task_readiness_v22.py','audit_candidate_learning_v21.py','audit_rule_guidance_v19.py','main_followup_common_v15.py','v8_lei_adapter.py')})
    STAGE.mkdir(parents=True,exist_ok=True)
    if (STAGE/'plan.json').exists():
        old_plan=read(STAGE/'plan.json');plan['registered_at']=old_plan['registered_at'];assert old_plan==plan
    else:
        write(STAGE/'plan.json',plan);write(STAGE/'plan_lock.json',dict(sha256=sha(STAGE/'plan.json')))
        (STAGE/'source').mkdir(exist_ok=True)
        (STAGE/'source'/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    target=ROOT.parent/'output/EATP全状态同步语义对照方案-v23-2026-11-11.md'
    target.write_text('''# EATP全状态同步语义对照方案（v23）

参考主方法A与本地Lei各3个冻结模型，训练seed84/85/86。先完成6次原v16排程精确重放，再在全部6种故障工况、新实例82000/82001上，对literal、pickup_prefix、current_forecast三分支完成216次排程。所有分支保留，新增训练0回合。

- literal保持已登记式(6)字面解释。
- pickup_prefix只累计当前运输任务取料前的前序加工与配送服务量。
- current_forecast采用当前车间信息估计的取料就绪等待，可能乐观，不读取未来事件。

三分支均同步用于任务SF4、机器SF5、AGV SF6、主方法critic及任务SEAT候选列；Lei的高层SF4、critic和低层候选同步使用同一语义。状态维度与全部其他字段保持原结构。TS/MS/AS=5/1/5、sigma=1、奖励、任务释放、物理执行及候选掩码不变。

各模型继续使用其原有归一化快照，禁止测试时更新。新语义会导致输入分布变化，因此这是冻结策略敏感性诊断，不是新语义下的重训结果，也不是已确认的作者修复。

主要比较预先固定为主方法A的pickup_prefix对literal。短训提名需均值改善至少3%、两实例批次均改善、至少2/3训练seed改善、最差seed退化不超过2%、最差工况退化不超过5%、配对胜率超过50%。该门槛仅提名，不自动训练。current_forecast与Lei作为补充诊断，不按排名替换主结果。

检查原始EATP字段与SEAT列同步、原模型/归一化哈希不变、完整完工、独立TTC与工件拖期积分一致、实例指纹配对、机器和AGV时间分区。报告所有seed、工况、批次及有限样本的探索性区间。
''',encoding='utf8')
    print('v23 registered: 216 schedules + 6 golden replays; zero training',flush=True)


def verify(bundles=False):
    plan=read(STAGE/'plan.json')
    assert sha(STAGE/'plan.json')==read(STAGE/'plan_lock.json')['sha256']
    assert sha(__file__)==plan['script_sha256']==sha(STAGE/'source'/Path(__file__).name)
    for name,digest in plan['dependencies'].items():assert sha(ROOT/name)==digest,name
    import audit_task_readiness_v22 as old
    old.verify()
    if bundles:
        import paired_lei_common_v16 as lock
        for model in plan['models'].values():
            lock.verify_bundle(model['model_path'])
            assert sha(Path(model['model_path'])/'checkpoint_manifest.json')==model['manifest_sha256']
    return plan


def setup(method,seed):
    import audit_candidate_learning_v21 as base
    ctx=base.context(method,seed)
    from main_followup_common_v15 import AccountingMixin
    if method=='A':
        import fault_full_budget_v14 as w
        parent=w.legacy.prior.old.CheckedEnv
        class Accounted(AccountingMixin,parent):pass
        w.legacy.prior.old.CheckedEnv=Accounted
    else:
        parent=ctx['adapter'].HoldingEnv
        class Accounted(AccountingMixin,parent):pass
        ctx['adapter'].HoldingEnv=Accounted
    ctx['semantic']='literal';ctx['selected_task']=None;ctx['counts']=Counter()
    sa,np=ctx['sa'],ctx['np']
    original_eatp=sa._job_eatp

    def expected(env,job,task):
        assert task is not None,'All production EATP callers must supply the task'
        if job.completed:return 0.
        if ctx['semantic']=='literal':return original_eatp(env,job,task)
        if ctx['semantic']=='pickup_prefix':
            i=int(task['op_idx']);return env.remaining_processing(job,i)+env.remaining_delivery(job,i)
        assert ctx['semantic']=='current_forecast'
        return max(0.,float(env._job_ready_time(job,task))-float(env.current_time))
    sa._job_eatp=expected
    ctx['expected_eatp']=expected
    for name in ('build_task_state','build_machine_state','build_agv_state','task_candidate_features'):
        assert getattr(sa,name).__globals__['_job_eatp'] is expected
    original_norm=sa.RunningNorm.__call__
    def normalization(self,x):
        role=next((k for k,v in sa._NORMS.items() if v is self),None)
        if role in ('task','machine','agv','high'):
            ctx['counts'][f'{role}_raw_calls']+=1
            # Validate all first calls and periodic calls in each complete schedule.
            if ctx['counts'][f'{role}_raw_calls']<=4 or ctx['counts'][f'{role}_raw_calls']%50==0:
                env=ctx['env']()
                if role in ('task','high'):
                    es=np.asarray([expected(env,tk['job'],tk) for tk in env.task_pool] or [0.],dtype=np.float64)
                    want=np.asarray([es.mean(),es.std(),es.min(),es.max()],dtype=np.float32)
                    got=np.asarray(x,dtype=np.float32)[19:23]
                else:
                    tk=ctx['selected_task'];assert tk is not None
                    want=np.asarray([expected(env,tk['job'],tk)],dtype=np.float32)
                    got=np.asarray(x,dtype=np.float32)[[-2 if role=='machine' else -3]]
                error=float(np.max(np.abs(got-want)))
                assert error<=2e-5,(role,ctx['semantic'],error)
                ctx['counts'][f'{role}_raw_checks']+=1
        return original_norm(self,x)
    sa.RunningNorm.__call__=normalization

    def observer(agent,state,feats,mask,result,env):
        if agent.name!='task':return
        ctx['selected_task']=env.task_pool[result[1]]
        es=np.asarray([expected(env,tk['job'],tk) for tk in env.task_pool],dtype=np.float64)
        seat=np.full(len(es),1/len(es)) if np.ptp(es)<1e-6 else (es.max()-es)/np.ptp(es)
        error=float(np.max(np.abs(np.asarray(feats)[:,5]-seat)))
        assert error<=2e-6,error
        ctx['counts']['task_candidate_SEAT_checks']+=1
        valid=np.ones(len(es),dtype=bool) if mask is None else np.asarray(mask)>0
        assert valid[result[1]]
        ready=[env._task_ready(t['job'],t) for t in env.task_pool]
        chosen=int(result[1]);ctx['counts']['task_decisions']+=1
        ctx['counts']['selected_unready']+=int(not ready[chosen])
        if any(valid[i] and ready[i] for i in range(len(es))):
            ctx['counts']['ready_alternative_exists']+=1
            ctx['counts']['selected_unready_with_ready_alternative']+=int(not ready[chosen])
        if method=='A':
            assert ctx['config'].W_ADJ_VALUES==dict(task=5.,machine=1.,agv=5.)
            assert ctx['config'].SIGMOID_SCOPE=='task_only'
            for a in ctx['agents'].values():assert a.actor.log_std is None and float(a.actor.std_value)==1.
    ctx['install'](observer)
    return ctx


def one(ctx,semantic,case,instance_seed):
    import audit_candidate_learning_v21 as base
    ctx['semantic']=semantic;ctx['counts']=Counter();ctx['selected_task']=None
    before=base.prior.signature(ctx['agents']);norms=copy.deepcopy(ctx['sa'].state_norm_state_dict())
    tick=time.time();r=ctx['one'](case,instance_seed);env=ctx['env']()
    assert r[-1]['done'] and math.isfinite(r[0]) and abs(r[0]-r[-1]['independent_ttc'])<1e-7
    ledger=env.accounting(r[0])
    assert before==base.prior.signature(ctx['agents']);base.norm_equal(ctx,norms)
    counts=dict(ctx['counts'])
    for role in ('task','machine','agv'):assert counts[f'{role}_raw_checks']>0
    if ctx['adapter']:assert counts['high_raw_checks']>0
    assert counts['task_candidate_SEAT_checks']==r[1]
    return dict(ttc=r[0],independent_ttc=r[-1]['independent_ttc'],done=True,decisions=r[1],
                workload_fingerprint=r[-1]['workload_fingerprint'],makespan=env.current_time,
                agv_actual_wait=float(env.agv_wait_total),machine_idle=float(env.cum_machine_idle_time),
                accounting=ledger,semantic_channel_checks=counts,wall_seconds=time.time()-tick,
                model_parameters_unchanged=True,normalizers_unchanged=True,
                all_EATP_channels_synchronized=True,new_training_episodes=0,optimizer_steps=0)


def worker(method,seed,preflight=False):
    plan=verify(True);ctx=setup(method,seed)
    if preflight:
        row=one(ctx,'literal',plan['cases'][0],plan['golden_instance_seed'])
        ref=read(ROOT/f'experiments/paired_lei_20261108/evaluation/selected/{method}/seed_{seed}/case_0_seed_73000.json')
        assert abs(row['ttc']-ref['ttc'])<1e-7 and row['workload_fingerprint']==ref['workload_fingerprint']
        write(STAGE/'preflight'/f'{method}_{seed}.json',dict(status='passed',golden_replay_exact=True,**row))
        print('v23 preflight',method,seed,'passed',flush=True);return
    assert all(read(STAGE/'preflight'/f'{m}_{s}.json')['status']=='passed' for m in plan['methods'] for s in plan['training_seeds'])
    for instance in plan['instance_seeds']:
        for ci,case in enumerate(plan['cases']):
            for semantic in plan['semantics']:
                path=STAGE/'evaluation'/method/f'seed_{seed}'/semantic/f'case_{ci}_instance_{instance}.json'
                identity=dict(method=method,training_seed=seed,instance_seed=instance,case_index=ci,case=case,semantic=semantic,
                              model=plan['models'][f'{method}/{seed}/selected'],plan_sha256=sha(STAGE/'plan.json'))
                if path.exists():
                    row=read(path);assert all(row[k]==v for k,v in identity.items())
                    assert row['done'] and row['all_EATP_channels_synchronized']
                else:
                    write(STAGE/'active.json',dict(method=method,training_seed=seed,instance_seed=instance,
                          case_index=ci,case=case,semantic=semantic,started=time.time()))
                    row=dict(identity,**one(ctx,semantic,case,instance));write(path,row)
                n=len(list((STAGE/'evaluation').glob('*/seed_*/*/case_*.json')))
                write(STAGE/'progress.json',dict(status='running',completed=n,total=216,updated=time.time(),
                      method=method,training_seed=seed,case_index=ci,semantic=semantic,new_training_episodes=0))
                print(f'v23 {n}/216 {method} seed{seed} case{ci} instance{instance} {semantic} TTC={row["ttc"]:.2f}',flush=True)
    verify(True)


def effect(pairs):
    b=st.mean(x['baseline'] for x in pairs);a=st.mean(x['alternative'] for x in pairs)
    return dict(n=len(pairs),baseline_mean_ttc=b,alternative_mean_ttc=a,TTC_change_pct=(a/b-1)*100,
                wins=sum(x['alternative']<x['baseline']-1e-7 for x in pairs),
                losses=sum(x['alternative']>x['baseline']+1e-7 for x in pairs),
                ties=sum(abs(x['alternative']-x['baseline'])<=1e-7 for x in pairs))


def compare(rows,method,semantic,plan):
    pairs=[]
    for seed in plan['training_seeds']:
        for instance in plan['instance_seeds']:
            for ci in range(6):
                b=rows[(method,seed,instance,ci,'literal')];a=rows[(method,seed,instance,ci,semantic)]
                assert a['workload_fingerprint']==b['workload_fingerprint']
                pairs.append(dict(seed=seed,instance=instance,case_index=ci,baseline=b['ttc'],alternative=a['ttc']))
    out=effect(pairs)
    out['per_seed']={str(s):effect([r for r in pairs if r['seed']==s]) for s in plan['training_seeds']}
    out['per_instance_batch']={str(s):effect([r for r in pairs if r['instance']==s]) for s in plan['instance_seeds']}
    out['per_case']={str(c):effect([r for r in pairs if r['case_index']==c]) for c in range(6)}
    rng=random.Random(2026111123);draws=[]
    for _ in range(10000):
        seeds=rng.choices(plan['training_seeds'],k=3);instances=rng.choices(plan['instance_seeds'],k=2)
        selected=[r for s in seeds for i in instances for r in pairs if r['seed']==s and r['instance']==i]
        draws.append((sum(r['alternative'] for r in selected)/sum(r['baseline'] for r in selected)-1)*100)
    draws.sort();out['exploratory_interval95']=[draws[250],draws[9750]]
    return out


def report():
    plan=verify(True);rows={}
    for path in (STAGE/'evaluation').glob('*/seed_*/*/case_*.json'):
        r=read(path);key=(r['method'],r['training_seed'],r['instance_seed'],r['case_index'],r['semantic'])
        assert key not in rows and r['done'] and math.isfinite(r['ttc'])
        assert r['model_parameters_unchanged'] and r['normalizers_unchanged'] and r['all_EATP_channels_synchronized']
        assert all(r['accounting'][k] for k in ('job_partition_verified','ttc_partition_verified','resource_partition_verified'))
        rows[key]=r
    assert len(rows)==216
    for seed in plan['training_seeds']:
        for i in plan['instance_seeds']:
            for ci in range(6):
                assert len({rows[(m,seed,i,ci,p)]['workload_fingerprint'] for m in plan['methods'] for p in SEMANTICS})==1
    comparisons={f'{m}/{p}':compare(rows,m,p,plan) for m in plan['methods'] for p in SEMANTICS[1:]}
    primary=comparisons['A/pickup_prefix']
    checks=dict(mean_improves3pct=primary['TTC_change_pct']<=-3.,
                both_batches_improve=all(x['TTC_change_pct']<0 for x in primary['per_instance_batch'].values()),
                at_least_two_seeds_improve=sum(x['TTC_change_pct']<0 for x in primary['per_seed'].values())>=2,
                worst_seed_within2pct=max(x['TTC_change_pct'] for x in primary['per_seed'].values())<=2.,
                worst_case_within5pct=max(x['TTC_change_pct'] for x in primary['per_case'].values())<=5.,
                paired_wins_above_half=primary['wins']>primary['n']/2)
    means={f'{m}/{p}':st.mean(r['ttc'] for r in rows.values() if r['method']==m and r['semantic']==p)
           for m in plan['methods'] for p in SEMANTICS}
    gaps={p:(means[f'A/{p}']/means[f'Lei/{p}']-1)*100 for p in SEMANTICS}
    accounting={}
    for m in plan['methods']:
        for p in SEMANTICS:
            rr=[r for r in rows.values() if r['method']==m and r['semantic']==p]
            accounting[f'{m}/{p}']=dict(mean_agv_wait=st.mean(r['agv_actual_wait'] for r in rr),
                mean_machine_idle=st.mean(r['machine_idle'] for r in rr),
                overdue_partition={k:st.mean(r['accounting']['overdue_cost_by_state'].get(k,0.) for r in rr)
                                   for k in ('processing','repair_wait','machine_queue','logistics_wait','loaded_transport')})
    result=dict(status='complete',comparisons=comparisons,mean_ttc=means,main_relative_Lei_pct=gaps,
                accounting=accounting,nomination_checks=checks,prefix_short_training_nominated=all(checks.values()),
                nominee='pickup_prefix' if all(checks.values()) else None,formal_definition_changed=False,
                author_semantics_confirmed=False,new_training_episodes=0,optimizer_steps=0,caveats=plan['caveats'])
    write(STAGE/'results.json',result)
    lines=['# EATP全状态同步语义对照（v23）','','2026-11-11。三训练seed84/85/86、两批新实例82000/82001、全部6种故障工况；A与Lei各3个冻结模型，每模型三语义共216次排程，另6次原结果精确重放。新增训练0回合。',
           '', 'EATP在SF4/SF5/SF6、critic及任务SEAT候选列同步改变，Lei高层SF4同步改变。不是只替换评分列。权重和各自原归一化快照保持不变；新语义仍会带来训练分布之外的输入，不能等同重训效果或作者确认修复。',
           '', '|方法|语义|平均TTC|相对该方法literal|配对胜/负/平|探索性95%区间|','|---|---|---:|---:|---|---|']
    for m in plan['methods']:
        lines.append(f'|{m}|literal|{means[f"{m}/literal"]:.2f}|参考|—|—|')
        for p in SEMANTICS[1:]:
            c=comparisons[f'{m}/{p}'];lo,hi=c['exploratory_interval95']
            lines.append(f'|{m}|{p}|{c["alternative_mean_ttc"]:.2f}|{c["TTC_change_pct"]:+.2f}%|{c["wins"]}/{c["losses"]}/{c["ties"]}|[{lo:+.2f}%, {hi:+.2f}%]|')
    lines+=['','变化负值表示TTC改善。每个分支36对排程，不是36次独立训练。区间交叉重采样3个训练seed及2个共用实例seed簇，六种工况固定，仅作探索性参考。',
            '', '|语义|主方法相对同语义Lei的TTC变化|','|---|---:|']
    for p in SEMANTICS:lines.append(f'|{p}|{gaps[p]:+.2f}%|')
    lines+=['','上述同语义比较同时改变双方输入；原模型均在literal下训练，不能据新语义排名宣称重现了论文优势。',
            '', '## 主方法逐seed与逐工况', '', '|分组|取料前缀变化|当前预测变化|','|---|---:|---:|']
    for group in ('per_seed','per_instance_batch','per_case'):
        for name,c in comparisons['A/pickup_prefix'][group].items():
            other=comparisons['A/current_forecast'][group][name]
            lines.append(f'|{group}/{name}|{c["TTC_change_pct"]:+.2f}%|{other["TTC_change_pct"]:+.2f}%|')
    lines+=['','## 取料前缀短训提名', '']
    lines += [f'- {k}: '+('通过' if v else '未通过') for k,v in checks.items()]
    lines+=['','提名结果：'+('通过，可另行指定短训方案。' if all(checks.values()) else '未通过，不启动短训或正式重训。'),
            '', 'current_forecast是预先登记的补充诊断，不因其排名替代主要比较或作者定义。取料前缀、预测等待均作为本地敏感性解释保留，原literal主结果不覆盖。',
            '', '机器/AGV资源时间及拖期成本发生阶段的分解保存在results.json。时间分区属于描述性记账，不是独立组件的因果贡献。所有原始逐排程结果、同步字段检查次数及模型/归一化校验均保留。']
    target=ROOT.parent/'output/EATP全状态同步语义对照-v23-2026-11-11.md'
    target.write_text('\n'.join(lines)+'\n',encoding='utf8')
    verify(True)
    write(STAGE/'completion_audit.json',dict(status='passed',evaluation_schedules=216,golden_replays=6,frozen_models=6,
          protected_sources_and_checkpoints_verified=True,raw_EATP_and_SEAT_synchronized=True,
          original_normalizers_unchanged=True,workload_fingerprints_paired=True,time_partitions_verified=True,
          new_training_episodes=0,optimizer_steps=0,report=str(target),report_sha256=sha(target)))
    write(STAGE/'progress.json',dict(status='complete',completed=216,total=216,report=str(target)))
    print('v23 complete; prefix nomination:',all(checks.values()),'; mean TTC:',means,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['init','preflight','evaluate','report'])
    p.add_argument('--method',choices=['A','Lei']);p.add_argument('--seed',type=int,choices=[84,85,86]);a=p.parse_args()
    try:
        if a.mode=='init':init()
        elif a.mode=='report':report()
        else:
            assert a.method and a.seed
            worker(a.method,a.seed,a.mode=='preflight')
    except Exception as error:
        if STAGE.exists():write(STAGE/'error.json',dict(mode=a.mode,method=a.method,seed=a.seed,error=repr(error),time=time.time()))
        raise
