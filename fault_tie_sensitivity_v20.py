"""Frozen-policy exact-tie sensitivity; no training and no Lei modifications."""
from pathlib import Path
from collections import Counter
import argparse,copy,hashlib,json,math,os,random,statistics as st,time

ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/fault_tie_sensitivity_20261110'
PREVIOUS=ROOT/'experiments/rule_guidance_audit_20261110'
POLICIES=('learned_pdr','first','sctm')
CURRENT='learned_pdr'

def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);temp=p.with_suffix(p.suffix+f'.{os.getpid()}.tmp')
    with temp.open('w',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(temp,p)

def init():
    import paired_lei_common_v16 as c
    c.verify();assert read(PREVIOUS/'completion_audit.json')['status']=='passed'
    locks=read(PREVIOUS/'plan.json')['models']
    models={str(s):locks[f'A/{s}/selected'] for s in (84,85,86)}
    plan=dict(purpose='fixed-network machine exact-tie intervention after v19; descriptive diagnostic, not a new trained algorithm',
        registered_at=time.time(),main_reference='A, retained as primary in v16 before this diagnosis',
        training_seeds=[84,85,86],models=models,cases=read(PREVIOUS/'plan.json')['cases'],
        instance_seeds=[79000,79001],instance_batches=['screen','replication'],policies=list(POLICIES),
        primary_comparison='sctm versus learned_pdr',secondary_comparison='first versus learned_pdr',
        tie_definition='exact equality of valid highest float32 final scores at the unchanged logit scale; no epsilon expansion',
        policy_definitions=dict(learned_pdr='among exact top ties, maximize learned weighted PDR; remaining ties use original candidate order',
            first='first candidate among exact top ties',
            sctm='among exact top ties maximize SCTM priority; remaining ties use learned weighted PDR then original order'),
        unchanged=dict(MS=1.,TS=5.,AS=5.,sigma=1.,networks=True,normalizers=True,states=True,rewards=True,
            candidate_filters=True,non_tied_priorities=True,Lei=True),
        new_training_episodes=0,optimizer_steps=0,formal_retraining_started=False,
        total_evaluation_schedules=108,preflight_golden_schedules=3,
        execution_order='training seed, instance seed, case, policy; all arms retained without outcome-based stopping',
        scope_limit='three training seeds; two common instance-seed clusters and six fixed cases; exploratory uncertainty only',
        short_training_nomination_gate=dict(overall_TTC_change_pct_at_most=-3.,each_instance_batch_must_improve=True,
            minimum_improving_training_seeds=2,worst_training_seed_change_pct_at_most=2.,
            worst_case_change_pct_at_most=5.,paired_win_rate_above=.5,
            action='nominate only SCTM for a separately specified short-training protocol; do not start training automatically'),
        previous_audit_result_sha256=sha(PREVIOUS/'results.json'),
        protected_definition_sha256=sha(ROOT/'v8_lei_adapter.py'),implementation_sha256=sha(__file__))
    if (STAGE/'plan.json').exists():
        old=read(STAGE/'plan.json');plan['registered_at']=old['registered_at'];assert old==plan
    else:
        write(STAGE/'plan.json',plan);write(STAGE/'plan_lock.json',dict(sha256=sha(STAGE/'plan.json')))
        dest=STAGE/'source'/Path(__file__).name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(Path(__file__).read_bytes())
    print('v20 registered: 108 frozen-policy schedules, 0 training episodes',flush=True)

def verify(bundles=False):
    import paired_lei_common_v16 as c
    c.verify();p=read(STAGE/'plan.json')
    assert sha(STAGE/'plan.json')==read(STAGE/'plan_lock.json')['sha256']
    assert sha(__file__)==p['implementation_sha256']==sha(STAGE/'source'/Path(__file__).name)
    assert sha(PREVIOUS/'results.json')==p['previous_audit_result_sha256']
    assert sha(ROOT/'v8_lei_adapter.py')==p['protected_definition_sha256']
    if bundles:
        for v in p['models'].values():
            c.verify_bundle(v['model_path']);assert sha(Path(v['model_path'])/'checkpoint_manifest.json')==v['manifest_sha256']
    return p

def load(seed):
    import fault_full_budget_v14 as w
    w.torch.set_num_threads(1);w.verify();p=verify();lock=p['models'][str(seed)]
    agents=w.load_model(Path(lock['model_path']),'A')
    for agent in agents.values():agent.actor.eval();agent.critic.eval()
    return w,agents

def install(w):
    original=w.tm.select_candidate_indices
    def choose(role,raw,feats,mask,scale=1.):
        if role!='machine':return original(role,raw,feats,mask,scale)
        scores=w.tm.candidate_logits(role,raw,feats,mask,scale)
        valid=mask>0
        if not bool(w.torch.all(valid.any(-1))):raise ValueError('No valid machine')
        top=valid&(scores==scores.max(-1,keepdim=True).values)
        if CURRENT=='first':return scores.argmax(-1)
        if CURRENT=='sctm':
            sctm=feats[:,:,2].masked_fill(~top,-w.torch.inf)
            top=top&(sctm==sctm.max(-1,keepdim=True).values)
        else:assert CURRENT=='learned_pdr'
        weighted=(feats[:,:,:3]*raw[:,:3].unsqueeze(1)).sum(-1)
        return weighted.masked_fill(~top,-w.torch.inf).argmax(-1)
    w.tm.select_candidate_indices=choose
    def trace(self,state,feats,deterministic=False,mask=None,critic_state=None):
        assert deterministic,'This module never trains or samples training actions'
        result=w.legacy.prior.old.ORIGINAL_ACT(self,state,feats,deterministic,mask,critic_state)
        if self.name!='machine':return result
        assert w.config.W_ADJ_VALUES==dict(task=5.,machine=1.,agv=5.)
        assert w.config.MACHINE_TIE_POLICY=='learned_pdr' and w.config.SIGMOID_SCOPE=='task_only'
        assert self.actor.log_std is None and self.actor.std_value==1. and self.actor.mean_l2_cap==0.
        f,m=self._feats_tensor(feats,mask);raw=w.torch.as_tensor(result[0])[None]
        with w.torch.no_grad():
            scores=w.tm.candidate_logits('machine',raw,f,m,self.logit_scale)
            top=(m>0)&(scores==scores.max(-1,keepdim=True).values)
            expected=choose('machine',raw,f,m,self.logit_scale)
            baseline=original('machine',raw,f,m,self.logit_scale)
        ix=int(result[1]);assert ix==int(expected) and bool(top[0,ix])
        changed=ix!=int(baseline)
        if changed:assert int(top.sum())>1
        env=w.legacy.prior.old.CheckedEnv.last;counts=env.v20_counts
        env.machine_choices+=1;env.machine_ties+=int(int(top.sum())>1)
        env.tie_choices_changed+=int(ix!=int(scores.argmax(-1)))
        counts['machine_decisions']+=1;counts['exact_tie_decisions']+=int(int(top.sum())>1)
        counts['choice_differs_from_learned_on_same_state']+=int(changed)
        counts['strict_priority_violations']+=int(not bool(top[0,ix]))
        counts['selected_maximum_SCTM']+=int(float(f[0,ix,2])>=float(f[0,m[0]>0,2].max())-1e-7)
        if int((m>0).sum())==2 and int((m!=0).sum())==2:
            counts['two_real_two_valid']+=1;counts['two_real_two_valid_ties']+=int(int(top.sum())>1)
            counts['two_real_two_valid_changed']+=int(changed)
        return result
    original_env=w.legacy.prior.old.CheckedEnv
    class Checked(original_env):
        def reset(self):
            r=super().reset();self.v20_counts=Counter();return r
    w.legacy.prior.old.CheckedEnv=Checked
    w.legacy.prior.traced_act=trace
    return original,choose

def contract_tests(w,original,choose):
    global CURRENT
    torch=w.torch
    f=torch.tensor([[[.5,0.,1.,1.],[.5,1.,0.,0.]]]);raw=torch.tensor([[.778,4.685,1.773]]);m=torch.ones((1,2))
    out={}
    for policy in POLICIES:
        CURRENT=policy;out[policy]=int(choose('machine',raw,f,m,6.))
    assert out==dict(learned_pdr=1,first=0,sctm=0),out
    generator=torch.Generator().manual_seed(2026111020);changes=checks=0
    for n in (2,3):
        ff=torch.rand((128,n,4),generator=generator);ff[:,:,3]=ff[:,:,2]
        rr=torch.randn((128,3),generator=generator);mm=torch.ones((128,n));mm[::3,0]=-1.
        scores=w.tm.candidate_logits('machine',rr,ff,mm,6.)
        base=original('machine',rr,ff,mm,6.)
        for policy in POLICIES:
            CURRENT=policy;actual=choose('machine',rr,ff,mm,6.)
            assert bool(w.torch.all(mm.gather(1,actual[:,None])>0))
            assert bool(w.torch.all(scores.gather(1,actual[:,None])==scores.max(-1,keepdim=True).values))
            if policy=='learned_pdr':assert bool(torch.equal(base,actual))
            changes+=int((base!=actual).sum());checks+=128
    CURRENT='learned_pdr'
    return dict(forced_two_machine_tie=out,random_contract_checks=checks,changes_within_exact_ties=changes)

def one(w,agents,policy,case,instance_seed):
    global CURRENT
    CURRENT=policy;w.prepare('A',agents)
    before=w.initial_signatures(agents);norm=copy.deepcopy(w.sa.state_norm_state_dict());tick=time.time()
    r=w.checked_episode(agents,case,instance_seed)
    env=w.legacy.prior.old.CheckedEnv.last
    assert r[-1]['done'] and math.isfinite(r[0]) and abs(r[0]-r[-1]['independent_ttc'])<1e-7
    assert before==w.initial_signatures(agents)
    from main_followup_common_v15 import norm_equal
    norm_equal(norm,w.sa.state_norm_state_dict(),w.np)
    return dict(ttc=r[0],done=True,independent_ttc=r[-1]['independent_ttc'],decisions=r[1],
        workload_fingerprint=r[-1]['workload_fingerprint'],machine_counts=dict(env.v20_counts),
        machine_available_idle_minutes=float(env.cum_machine_idle_time),makespan_minutes=float(env.current_time),
        parameters_unchanged=True,normalizers_unchanged=True,strict_priority_preserved=True,
        wall_seconds=time.time()-tick)

def worker(seed,mode):
    plan=verify(True);assert seed in plan['training_seeds']
    w,agents=load(seed);original,choose=install(w);synthetic=contract_tests(w,original,choose)
    if mode=='preflight':
        row=one(w,agents,'learned_pdr',plan['cases'][0],73000)
        ref=read(ROOT/'experiments/paired_lei_20261108/evaluation/selected/A'/f'seed_{seed}/case_0_seed_73000.json')
        assert abs(row['ttc']-ref['ttc'])<1e-7 and row['workload_fingerprint']==ref['workload_fingerprint']
        assert row['machine_counts']['choice_differs_from_learned_on_same_state']==0
        write(STAGE/'preflight'/f'seed_{seed}.json',dict(status='passed',golden_replay_exact=True,synthetic=synthetic,**row))
        print('v20 preflight',seed,'passed',flush=True);return
    assert all(read(STAGE/'preflight'/f'seed_{s}.json')['status']=='passed' for s in plan['training_seeds'])
    for batch,instance_seed in enumerate(plan['instance_seeds']):
        for ci,case in enumerate(plan['cases']):
            for policy in plan['policies']:
                path=STAGE/'evaluation'/f'seed_{seed}'/policy/f'case_{ci}_instance_{instance_seed}.json'
                identity=dict(training_seed=seed,policy=policy,instance_seed=instance_seed,batch=batch,case_index=ci,case=case,
                    checkpoint=plan['models'][str(seed)],plan_sha256=sha(STAGE/'plan.json'))
                if path.exists():
                    saved=read(path);assert all(saved[k]==v for k,v in identity.items())
                else:
                    write(STAGE/'active.json',dict(training_seed=seed,policy=policy,case=case,instance_seed=instance_seed,started=time.time()))
                    saved=dict(identity,**one(w,agents,policy,case,instance_seed));write(path,saved)
                done=len(list((STAGE/'evaluation').glob('seed_*/*/case_*.json')))
                write(STAGE/'progress.json',dict(status='running',completed=done,total=108,training_seed=seed,
                    policy=policy,case_index=ci,instance_seed=instance_seed,updated=time.time(),training_episodes_added=0))
                print(f'v20 {done}/108 seed={seed} instance={instance_seed} case={ci} policy={policy} TTC={saved["ttc"]:.2f}',flush=True)
    verify(True)

def comparison(rows,policy,plan):
    pairs=[]
    for seed in plan['training_seeds']:
        for ins in plan['instance_seeds']:
            for ci in range(6):
                b=rows[(seed,ins,ci,'learned_pdr')];x=rows[(seed,ins,ci,policy)]
                assert b['workload_fingerprint']==x['workload_fingerprint']
                pairs.append(dict(training_seed=seed,instance_seed=ins,case_index=ci,baseline=b['ttc'],alternative=x['ttc']))
    def effect(rr):
        b=st.mean(r['baseline'] for r in rr);x=st.mean(r['alternative'] for r in rr)
        return dict(baseline_mean_ttc=b,alternative_mean_ttc=x,TTC_change_pct=(x/b-1)*100,
            paired_wins=sum(r['alternative']<r['baseline']-1e-7 for r in rr),
            paired_losses=sum(r['alternative']>r['baseline']+1e-7 for r in rr),
            paired_ties=sum(abs(r['alternative']-r['baseline'])<=1e-7 for r in rr),n=len(rr))
    out=effect(pairs)
    out['per_training_seed']={str(s):effect([r for r in pairs if r['training_seed']==s]) for s in plan['training_seeds']}
    out['per_instance_batch']={str(s):effect([r for r in pairs if r['instance_seed']==s]) for s in plan['instance_seeds']}
    out['per_case']={str(ci):effect([r for r in pairs if r['case_index']==ci]) for ci in range(6)}
    rng=random.Random(2026111020);draws=[]
    blocks={(s,i):(sum(r['baseline'] for r in pairs if (r['training_seed'],r['instance_seed'])==(s,i)),
                     sum(r['alternative'] for r in pairs if (r['training_seed'],r['instance_seed'])==(s,i)))
             for s in plan['training_seeds'] for i in plan['instance_seeds']}
    for _ in range(20000):
        ss=rng.choices(plan['training_seeds'],k=3);ii=rng.choices(plan['instance_seeds'],k=2)
        b=sum(blocks[(s,i)][0] for s in ss for i in ii);x=sum(blocks[(s,i)][1] for s in ss for i in ii)
        draws.append((x/b-1)*100)
    draws.sort();out['exploratory_interval95']=[draws[500],draws[19500]]
    out['uncertainty']='crossed paired bootstrap over only 3 training seeds and 2 common instance-seed clusters; six cases fixed; not a formal superiority test'
    return out

def report():
    plan=verify(True);rows={}
    for path in sorted((STAGE/'evaluation').glob('seed_*/*/case_*.json')):
        r=read(path);assert r['done'] and r['parameters_unchanged'] and r['normalizers_unchanged']
        assert r['machine_counts'].get('strict_priority_violations',0)==0
        key=(r['training_seed'],r['instance_seed'],r['case_index'],r['policy']);assert key not in rows
        assert r['plan_sha256']==sha(STAGE/'plan.json');rows[key]=r
    assert len(rows)==108
    effects={p:comparison(rows,p,plan) for p in ('first','sctm')};x=effects['sctm'];gate=plan['short_training_nomination_gate']
    criteria=dict(overall_improves_at_least_3pct=x['TTC_change_pct']<=gate['overall_TTC_change_pct_at_most'],
        both_batches_improve=all(v['TTC_change_pct']<0 for v in x['per_instance_batch'].values()),
        at_least_two_seeds_improve=sum(v['TTC_change_pct']<0 for v in x['per_training_seed'].values())>=2,
        worst_seed_within_2pct=max(v['TTC_change_pct'] for v in x['per_training_seed'].values())<=2.,
        worst_case_within_5pct=max(v['TTC_change_pct'] for v in x['per_case'].values())<=5.,
        paired_win_rate_above_half=x['paired_wins']/x['n']>.5)
    eligible=all(criteria.values());totals={}
    for policy in plan['policies']:
        rr=[r for k,r in rows.items() if k[-1]==policy];counts=Counter()
        for r in rr:counts.update(r['machine_counts'])
        totals[policy]=dict(mean_ttc=st.mean(r['ttc'] for r in rr),schedules=len(rr),machine_counts=dict(counts),
            mean_machine_idle_minutes=st.mean(r['machine_available_idle_minutes'] for r in rr))
    write(STAGE/'results.json',dict(status='complete',effects=effects,policy_totals=totals,
        short_training_nomination_criteria=criteria,short_training_eligible=eligible,
        formal_retraining_started=False,new_training_episodes=0,optimizer_steps=0,Lei_modified=False,
        all_108_results_retained=True,source_definitions_unchanged=True))
    lines=['# 故障场景三种并列处理的固定模型对照（v20）','',
        '沿用已冻结的参考主方法A，训练seed84/85/86；每个模型保持其权重、归一化快照、状态、奖励、MS=1及σ=1。两批新实例79000/79001覆盖全部6种故障工况，三种并列处理全部保留，共108次排程。另有3次既有实例精确重放。新增训练0回合，Lei保持不变。','',
        '只在有效候选的最高float32总分完全相等时干预；严格优先级不变，不使用近似并列阈值。SCTM分支先按SCTM打破并列，仍同分时按原网络得分，再按候选顺序。网络分支是原参考定义；本轮敏感性结果不会覆盖它。','',
        '|并列处理|平均TTC|相对网络处理|配对胜/负/平|探索性95%区间|','|---|---:|---:|---|---|',
        f'|网络得分|{totals["learned_pdr"]["mean_ttc"]:.2f}|参考|—|—|']
    for p,name in [('first','候选顺序'),('sctm','SCTM优先')]:
        r=effects[p];lo,hi=r['exploratory_interval95']
        lines.append(f'|{name}|{totals[p]["mean_ttc"]:.2f}|{r["TTC_change_pct"]:+.2f}%|{r["paired_wins"]}/{r["paired_losses"]}/{r["paired_ties"]}|[{lo:+.2f}%, {hi:+.2f}%]|')
    lines+=['','变化负值表示TTC改善。每个替代分支对应36对排程；不是36次独立训练。区间仅重采样3个训练seed与2个共享实例seed簇，六种工况固定，不能作正式优越性结论。','',
        '|训练seed|候选顺序变化|SCTM变化|','|---|---:|---:|']
    for s in plan['training_seeds']:lines.append(f'|{s}|{effects["first"]["per_training_seed"][str(s)]["TTC_change_pct"]:+.2f}%|{effects["sctm"]["per_training_seed"][str(s)]["TTC_change_pct"]:+.2f}%|')
    lines+=['','|实例批次|候选顺序变化|SCTM变化|','|---|---:|---:|']
    for s in plan['instance_seeds']:lines.append(f'|{s}|{effects["first"]["per_instance_batch"][str(s)]["TTC_change_pct"]:+.2f}%|{effects["sctm"]["per_instance_batch"][str(s)]["TTC_change_pct"]:+.2f}%|')
    lines+=['','|新工件数|Ag|候选顺序变化|SCTM变化|','|---|---|---:|---:|']
    for ci,case in enumerate(plan['cases']):lines.append(f'|{case["jnew"]}|{case["Ag"]}|{effects["first"]["per_case"][str(ci)]["TTC_change_pct"]:+.2f}%|{effects["sctm"]["per_case"][str(ci)]["TTC_change_pct"]:+.2f}%|')
    lines+=['','预登记的主要比较是SCTM对原网络处理，候选顺序是次要诊断。SCTM短训提名条件如下：','']
    for key,passed in criteria.items():lines.append(f'- {key}: {"通过" if passed else "未通过"}')
    lines+=['',f'短训提名门槛：{"通过" if eligible else "未通过"}。本轮不会自动开始短训或正式重训，也不据测试排名变更冻结主结果。',
        '', '固定模型推理干预会改变其后续状态分布；改善或退化不能直接代替相应规则重新训练后的结果。它只能回答当前冻结策略对并列处理有多敏感。',
        '', '原论文没有披露并列处理细节，本地三种定义均作为透明敏感性分支。SEAT文字与式(19)/(20)的符号歧义沿用已登记的最小EATP解释，本轮未切换。',
        '', '所有逐排程结果、工作负载指纹、同状态并列改变次数、各训练seed/工况/实例批次结果均保存在`experiments/fault_tie_sensitivity_20261110`。','']
    dest=ROOT.parent/'output/机器并列处理固定模型对照-v20-2026-11-10.md';dest.write_text('\n'.join(lines),encoding='utf8')
    audit=dict(status='passed',frozen_models=3,evaluation_schedules=108,golden_replays=3,new_training_episodes=0,
        optimizer_steps=0,strict_priority_violations=0,paired_workload_fingerprints=True,
        parameters_and_normalizers_unchanged=True,protected_sources_and_checkpoints_verified=True,
        report=str(dest),report_sha256=sha(dest),script_sha256=sha(__file__))
    write(STAGE/'completion_audit.json',audit);write(STAGE/'progress.json',dict(status='complete',completed=108,total=108,training_episodes_added=0))
    print(json.dumps(dict(effects={p:dict(change_pct=r['TTC_change_pct'],wins=r['paired_wins'],losses=r['paired_losses'],interval=r['exploratory_interval95']) for p,r in effects.items()},eligible=eligible,report=str(dest)),ensure_ascii=True),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['init','preflight','evaluate','report']);p.add_argument('--seed',type=int,choices=[84,85,86]);args=p.parse_args()
    if args.mode=='init':init()
    elif args.mode=='report':report()
    else:
        assert args.seed is not None;worker(args.seed,args.mode)
