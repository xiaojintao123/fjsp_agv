"""Match real stochastic training states to conditional returns and PPO credit.

Reconstruct only the recorded rollout prefix before its first MUC update. No
optimizer steps, additional training budget, or changes to protected artifacts.
"""
from pathlib import Path
from contextlib import contextmanager
import argparse
import copy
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

import machine_counterfactual_v30 as prev
import machine_update_trial_v29 as saved_update

ROOT=prev.ROOT
STAGE=ROOT/'experiments/training_machine_credit_20261117'
REPORT=ROOT.parent/'output/真实训练机器探索与长期信用-v31-2026-11-17.md'
SEEDS=(90,91,92)
ROLES=('task','machine','agv')
read,write,sha=prev.read,prev.write,prev.sha


def setup():
    prev.verify();saved_update.verify()
    assert read(prev.STAGE/'completion_audit.json')['status']=='passed'
    sources={}
    for seed in SEEDS:
        folder=ROOT/'experiments/eatp_full_matched_20261112/training/main/pickup_prefix'/f'seed_{seed}'
        old= saved_update.STAGE/'captures'/f'seed_{seed}'
        receipt=read(old/'capture.json');assert receipt['original_control_window_numeric_endpoint_exact']
        files=[folder/'runtime_previous.pth',folder/'history.jsonl',old/'original_machine_update_input.pth',Path(receipt['bundles']['control_clip1']['path'])]
        sources[str(seed)]=dict(folder=str(folder),target_episode=receipt['episode'],
            machine_input=str(files[2]),control_bundle=str(files[3]),files={str(f):sha(f) for f in files})
    plan=dict(version=31,post_v30=True,seeds=list(SEEDS),sources=sources,
        scope='recorded episodes1991 up to first late-window MUC update; sampled training problems, not six fixed validation cases',
        capture='reconstruct original rollout prefix without performing any optimizer update; match historical TTC/history and complete original MUC machine buffer',
        sampling='per seed two uniform reservoir states with actual machine=mean decoding and two with actual machine different; eligible multi-machine states newly replayed only',
        sampling_rng='independent random.Random(313000+seed*10+stratum); no future outcomes used',
        states=12,replicates=4,max_branch_continuations=144,
        intervention='current task and AGV fixed, change machine only; later all three policies use original Gaussian sigma1 and original training normalization flow',
        normalization='same root RMS snapshot for all branches; follows original online observation updates thereafter, not frozen statistics',
        replicate0='restore recorded post-current-action RNG; original machine must reproduce the historical entire suffix and terminal RMS/RNG',
        replicate1to3='Torch-only private planned stream seed31400000+training_seed*10000+state_index*100+rep; same stream initialization across machines',
        external_events='same cloned environment RNG, no rework/fuzzy transport; verify failure/repair events on common time horizon',
        model='parameters, critic noise and PopArt frozen during each continuation; original actor/critic before first update',
        gate='all12 original machine replicate0 continuations exact before opening alternative branches',
        probability_audit='8192 shared-noise Gaussian samples before/after saved original machine update at the exact cached normalized observation',
        recorded_credit='raw and exact standardized original MUC GAE; root buffer offset/weights/logprob/value must match',
        pilot_pattern='mean TTC lower >=1%, complete reward higher, and TTC+reward wins >=3of4 common-policy streams; descriptive only, not significance or train gate',
        limitations='12 stratified states, three late update buffers and four policy streams per action; no population win rates or independent test ranking',
        no_training_or_optimization=True,formal_models_and_Lei_unchanged=True,
        script_sha256={n:sha(ROOT/n) for n in ('training_machine_credit_v31.py','live_training_machine_credit_v31.py')})
    if (STAGE/'plan.json').exists():assert read(STAGE/'plan.json')==plan
    else:
        STAGE.mkdir(parents=True,exist_ok=True);write(STAGE/'plan.json',plan);write(STAGE/'plan_lock.json',dict(sha256=sha(STAGE/'plan.json')))
        for n in plan['script_sha256']:
            dest=STAGE/'source'/n;dest.parent.mkdir(exist_ok=True);dest.write_bytes((ROOT/n).read_bytes())
        (ROOT.parent/'output/真实训练机器信用方案-v31-2026-11-17.md').write_text('\n'.join([
            '# 真实训练机器探索与长期信用 v31','',
            '固定三个seed各自1990回合运行状态，重建到末期首个MUC更新之前；不执行优化器。要求原训练历史及完整机器缓存与已保存v29输入一致。只抽新增重建片段中的状态，不把未观察的旧缓存当成已捕获仿真。','',
            '每seed分层均匀抽样：实际选择等于均值选择2状态、探索选择2状态，共12状态。全部锁定后，先用原选择和原随机数复现12条历史后缀，核对动作/时间/奖励/值、TTC、故障及最终RMS/RNG；通过后才续跑全部候选机器×4条固定后续随机流，最多144条唯一分支。','',
            '当前任务与AGV固定，后续三角色均按原sigma1随机策略执行，归一化从相同快照出发按原训练流程更新。外生故障流保持一致并核验。原始模型、公开定义和Lei不修改。','',
            '把同一状态的配对长期TTC/完整奖励/折扣回报与真实MUC优势、有效掩码、整次原更新前后的机器选择概率对应起来。四条随机流仅为诊断样本，不作为正式显著性、训练或领先结论。尚无单因素修复时不启动300回合短训。'])+'\n',encoding='utf8')
    return plan


def verify():
    prev.verify();saved_update.verify();p=read(STAGE/'plan.json')
    assert sha(STAGE/'plan.json')==read(STAGE/'plan_lock.json')['sha256']
    for n,h in p['script_sha256'].items():assert sha(ROOT/n)==h==sha(STAGE/'source'/n),n
    for source in p['sources'].values():
        for path,h in source['files'].items():assert sha(path)==h,path
    return p


def load_context(seed):
    p=verify();ref=p['sources'][str(seed)]
    import train_eatp_full_main_v25 as w
    tm,sa,torch,np=w.tm,w.sa,w.torch,w.np;torch.set_num_threads(1)
    state=torch.load(Path(ref['folder'])/'runtime_previous.pth',map_location='cpu',weights_only=False)
    assert state['episode']==1990
    w.prepare('pickup_prefix');w.configure('breakdown',state['cycle']['case']);sa._NORMS.clear()
    assert sa.get_state_dims()==state['dims'] and not w.legacy.MASK_ACTIVE
    agents={r:tm.PPOAgent(state['dims'][r],sa.CAND_W_DIM[r],name=r) for r in ROLES}
    for r in ROLES:saved_update.restore(agents[r],state['agents'][r])
    sa.load_state_norm(state['norm'],expected_dims=state['dims'])
    w.legacy.AUDIT_TOTALS.clear();w.legacy.AUDIT_TOTALS.update(state['normalization_audit'])
    return w,agents,state


def capture(seed):
    p=verify();ref=p['sources'][str(seed)];dest=STAGE/'capture'/f'seed_{seed}'
    dest.mkdir(parents=True,exist_ok=True)
    w,agents,state=load_context(seed);tm,sa,torch,np=w.tm,w.sa,w.torch,w.np
    target=torch.load(ref['machine_input'],map_location='cpu',weights_only=False)
    post=torch.load(ref['control_bundle'],map_location='cpu',weights_only=False)['agents']['machine']
    buffer=tm.RolloutBuffer();buffer.__dict__.update(copy.deepcopy(state['buffers']['machine']))
    cycle=w.ProblemCycle('breakdown',seed);cycle.__dict__.clear();cycle.__dict__.update(copy.deepcopy(state['cycle']))
    torch.set_rng_state(state['torch_rng']);np.random.set_state(state['numpy_rng']);random.setstate(state['python_rng'])
    histories={r['episode']:r for r in prev.lines(Path(ref['folder'])/'history.jsonl')}
    original_step=w.legacy.prior.old.CheckedEnv.step;cls=w.legacy.prior.old.CheckedEnv
    own_step=cls.__dict__.get('step');original_reward=tm.compute_reward
    reservoirs={k:random.Random(313000+seed*10+i) for i,k in enumerate(('mean','exploration'))}
    samples={k:[] for k in reservoirs};counts={k:0 for k in reservoirs};anchor_paths=[];cur={}
    def step(env,action=None):
        if action is not None:
            frame=inspect.currentframe().f_back;assert frame.f_code is tm.collect_episode.__code__
            loc=frame.f_locals;cur['actions'].append(prev.action_record(env,action));cur['values'].append(float(loc['mv']))
            if loc['machine_active']:
                mask=np.asarray(loc['machine_mask']);mids=loc['mids']
                if int((mask>0).sum())>1:
                    with torch.no_grad():
                        mean,_=agents['machine'].actor(torch.as_tensor(loc['ms'],dtype=torch.float32)[None])
                        f,m=agents['machine']._feats_tensor(loc['mc'],mask)
                        greedy=int(tm.select_candidate_indices('machine',mean,f,m,agents['machine'].logit_scale))
                    stratum='mean' if greedy==loc['mi'] else 'exploration';counts[stratum]+=1
                    rr=samples[stratum];slot=len(rr) if len(rr)<2 else reservoirs[stratum].randrange(counts[stratum])
                    if slot<2:
                        clone=copy.deepcopy(env,{id(env.cfg):None})
                        value=dict(env=clone,global_rng=prev.global_rng(w),norm=copy.deepcopy(sa.state_norm_state_dict()),
                            decision_index=len(cur['rewards']),buffer_index=cur['offset']+len(cur['rewards']),episode=cur['episode'],
                            original_action=list(action),valid_machines=sorted(mid for mid in mids if env.machine_available(mid)),mids=list(mids),
                            previous_ewt=float(loc['prev_ewt']),previous_idle=float(loc['prev_idle']),initial_ewt=float(loc['initial_ewt']),
                            prefix_rewards=list(cur['rewards']),original_machine_value=float(loc['mv']),
                            machine_state=np.asarray(loc['ms']).copy(),machine_features=np.asarray(loc['mc']).copy(),machine_mask=mask.copy(),
                            machine_action=np.asarray(loc['mw']).copy(),machine_mean=mean[0].numpy().copy(),
                            original_logprob=float(loc['mlp']),greedy_machine=mids[greedy],stratum=stratum,
                            case=copy.deepcopy(cycle.case),anchor_path=str(cur['path']/'anchor.json'),current_task=cur['actions'][-1])
                        if slot==len(rr):rr.append(value)
                        else:rr[slot]=value
            del frame
        return original_step(env,action)
    def reward(env,ewt,idle):
        r=original_reward(env,ewt,idle);cur['rewards'].append(float(r[0]));return r
    cls.step=step;tm.compute_reward=reward
    frozen_signatures=w.initial_signatures(agents)
    prev.put_pickle(dest/'model_states.pkl',dict(dims=state['dims'],agents={r:saved_update.agent_state(a) for r,a in agents.items()}))
    try:
        with prev.fault_observer(cls):
            for ep in range(1990,ref['target_episode']):
                w.prepare('pickup_prefix',agents);tm.prepare_training_episode(agents,ep,2000)
                cur=dict(actions=[],rewards=[],values=[],offset=len(buffer),episode=ep+1,path=dest/f'episode_{ep+1}')
                problem=dict(index=cycle.index,seed=cycle.problem_seed,case=dict(cycle.case))
                r=w.checked_episode(agents,cycle.case,cycle.problem_seed,training=True,collect=True)
                env=cls.last;h=histories[ep+1]
                assert r[0]==h['ttc'] and r[1]==h['decisions'] and problem==h['problem']
                assert r[-1]['normalization_population']==h['normalization_population']
                assert (r[-1]['machine_choices'],r[-1]['machine_ties'],r[-1]['tie_choices_changed'])==(h['machine_choices'],h['machine_ties'],h['tie_choices_changed'])
                assert len(cur['actions'])==len(cur['rewards'])==len(cur['values'])==r[1]
                buffer.extend(r[3])
                if ep+1<ref['target_episode']:assert len(buffer)<w.config.MEMORY_SIZE
                outcome=prev.ending(w,env,cur['rewards'],cur['values'])
                prev.put_pickle(cur['path']/'ending_rng.pkl',dict(global_rng=prev.global_rng(w),environment_rng=env.rng.getstate()))
                prev.put_pickle(cur['path']/'ending_norm.pkl',sa.state_norm_state_dict())
                anchor=dict(status='complete',episode=ep+1,ttc=r[0],problem=problem,actions=cur['actions'],rewards=cur['rewards'],
                    machine_values=cur['values'],outcome=outcome,full_reward=r[-1]['reward_total'],
                    ending_rng_path=str(cur['path']/'ending_rng.pkl'),ending_rng_sha256=sha(cur['path']/'ending_rng.pkl'),
                    ending_norm_path=str(cur['path']/'ending_norm.pkl'),ending_norm_sha256=sha(cur['path']/'ending_norm.pkl'))
                write(cur['path']/'anchor.json',anchor);anchor_paths.append(str(cur['path']/'anchor.json'))
                write(dest/'progress.json',dict(status='running',episode=ep+1,completed=ep+1-1990,total=ref['target_episode']-1990))
                print('recorded rollout',seed,ep+1,flush=True)
    finally:
        tm.compute_reward=original_reward
        if own_step is None:delattr(cls,'step')
        else:cls.step=own_step
    prev.assert_equal(vars(buffer),target['buffer']);prev.assert_equal(sa.state_norm_state_dict(),target['norm'])
    for key in ('actor','critic','noise','popart','rew_rms'):prev.assert_equal(saved_update.agent_state(agents['machine'])[key],target['machine'][key])
    assert frozen_signatures==w.initial_signatures(agents)
    adv,_=tm.compute_gae(buffer.rewards,buffer.values,buffer.dones,.99,.95)
    after=tm.PPOAgent(state['dims']['machine'],3,name='machine');saved_update.restore(after,post)
    z=tm.standardize_advantages(torch.as_tensor(adv/after.popart.rms.std,dtype=torch.float32),torch.as_tensor(buffer.policy_masks),active_only=True)
    locked=[]
    for stratum in ('mean','exploration'):
        assert len(samples[stratum])==2
        for s in sorted(samples[stratum],key=lambda x:(x['episode'],x['decision_index'])):
            i=s['buffer_index'];np.testing.assert_array_equal(s['machine_state'],buffer.states[i]);np.testing.assert_array_equal(s['machine_action'],buffer.actions[i])
            assert s['original_logprob']==buffer.log_probs[i] and s['original_machine_value']==buffer.values[i]
            assert s['original_action'][1]==s['mids'][buffer.act_idx[i]] and buffer.policy_masks[i]==1.
            s.update(raw_recorded_GAE=float(adv[i]),standardized_recorded_GAE=float(z[i]),policy_mask=float(buffer.policy_masks[i]))
            index=len(locked);path=dest/f'state_{index}.pkl';prev.put_pickle(path,s)
            locked.append(dict(state_index=index,path=str(path),sha256=sha(path),stratum=stratum,episode=s['episode'],
                decision_index=s['decision_index'],buffer_index=i,case=s['case'],anchor_path=s['anchor_path'],anchor_sha256=sha(s['anchor_path']),
                original_machine=s['original_action'][1],machine_ids=[s['original_action'][1]]+[m for m in s['valid_machines'] if m!=s['original_action'][1]]))
    write(dest/'results.json',dict(status='complete',seed=seed,recorded_episode_replays=ref['target_episode']-1990,
        complete_machine_MUC_exact=True,normalizer_endpoint_exact=True,all_observed_history_exact=True,
        optimizer_steps=0,new_training_episodes=0,sampling_population=counts,states=locked,anchor_paths=anchor_paths,
        model_states_path=str(dest/'model_states.pkl'),model_states_sha256=sha(dest/'model_states.pkl')))
    write(dest/'progress.json',dict(status='complete',completed=ref['target_episode']-1990,total=ref['target_episode']-1990))


def lock():
    verify();rows=[]
    for seed in SEEDS:
        r=read(STAGE/'capture'/f'seed_{seed}/results.json');assert r['status']=='complete' and r['complete_machine_MUC_exact']
        for s in r['states']:
            assert sha(s['path'])==s['sha256'] and sha(s['anchor_path'])==s['anchor_sha256']
            rows.append(dict(seed=seed,**s,model_states_path=r['model_states_path'],model_states_sha256=r['model_states_sha256']))
    value=dict(status='locked',states=rows,number_of_states=12,continuations=sum(len(s['machine_ids'])*4 for s in rows))
    assert len(rows)==12
    if (STAGE/'state_lock.json').exists():assert read(STAGE/'state_lock.json')==value
    else:write(STAGE/'state_lock.json',value)


def random_action(w,agents,env):
    tm,np=w.tm,w.np
    assert env._is_decision_point() and env.task_pool
    gs=tm.get_global_state(env);ts=tm.build_task_state(env,gs);cs=ts.copy()
    tc=tm.task_candidate_features(env);mask=tm.task_candidate_mask(env)
    _,ti,_,_=agents['task'].act(ts,tc,deterministic=False,mask=mask,critic_state=cs)
    task=env.task_pool[ti];ms=tm.build_machine_state(env,task,gs);mid=None
    if task['type']=='to_machine':
        mids,mc=tm.machine_candidate_features(env,task);assert mids is not None
        mm=np.asarray([1. if env.machine_available(m) else -1. for m in mids],dtype=np.float32)
        _,mi,_,mv=agents['machine'].act(ms,mc,deterministic=False,mask=mm,critic_state=cs);mid=mids[mi];assert mm[mi]>0
    else:mv=agents['machine'].value_only(cs)
    avs=tm.build_agv_state(env,task,gs,machine_id=mid);aids,ac=tm.agv_candidate_features(env,task)
    _,ai,_,_=agents['agv'].act(avs,ac,deterministic=False,critic_state=cs)
    return (ti,mid,aids[ai]),float(mv)


def continue_one(w,agents,spec,mid,rep):
    assert sha(spec['path'])==spec['sha256']
    s=pickle.loads(Path(spec['path']).read_bytes());env=s['env'];env.cfg=w.config
    w.configure('breakdown',s['case']);w.sa.load_state_norm(s['norm']);w.sa.set_norm_training(True)
    assert not w.legacy.MASK_ACTIVE and sys.modules['env.agv']._FUZZY_AMP==0.
    assert env._disruption_on('breakdown') and not env._disruption_on('rework') and not env._disruption_on('transport')
    prev.restore_rng(w,s['global_rng'])
    if rep:w.torch.manual_seed(31400000+spec['seed']*10000+spec['state_index']*100+rep)
    w.legacy.prior.old.CheckedEnv.last=env
    action=list(s['original_action']);action[1]=mid;mv=s['original_machine_value']
    ewt,idle=s['previous_ewt'],s['previous_idle'];actions=[];rewards=[];values=[]
    with prev.fault_observer(type(env)):
        while not env.done:
            assert s['decision_index']+len(rewards)<w.tm.MAX_DECISIONS
            actions.append(prev.action_record(env,action));values.append(mv)
            env.step(tuple(action));env.step()
            reward,ewt,idle=w.tm.compute_reward(env,ewt,idle);rewards.append(float(reward))
            if not env.done:action,mv=random_action(w,agents,env)
    outcome=prev.ending(w,env,rewards,values);outcome['full_reward']=float(sum(s['prefix_rewards']+rewards))
    assert abs(outcome['full_reward']-(s['initial_ewt']-outcome['ttc']-outcome['idle_penalty']))<1e-4
    result=dict(status='complete',seed=spec['seed'],state_index=spec['state_index'],machine_id=mid,replicate=rep,
        original_choice=(mid==spec['original_machine']),actions=actions,rewards=rewards,machine_values=values,outcome=outcome,
        state_sha256=spec['sha256'],plan_sha256=sha(STAGE/'plan.json'))
    return result,dict(global_rng=prev.global_rng(w),environment_rng=env.rng.getstate()),w.sa.state_norm_state_dict()


def branch_path(spec,mid,rep):
    return STAGE/'branches'/f'seed_{spec["seed"]}'/f'state_{spec["state_index"]}'/f'machine_{mid}_rep_{rep}.json'


def branches(seed,phase):
    verify();locked=read(STAGE/'state_lock.json')
    if phase=='full':assert read(STAGE/'original_gate.json')['status']=='passed'
    w,agents,_=load_context(seed);signatures=w.initial_signatures(agents)
    records=[s for s in locked['states'] if s['seed']==seed];n=0
    total=len(records) if phase=='control' else sum(4*len(s['machine_ids']) for s in records)
    for spec in records:
        assert sha(spec['model_states_path'])==spec['model_states_sha256']
        states=pickle.loads(Path(spec['model_states_path']).read_bytes())
        for r in ROLES:saved_update.restore(agents[r],states['agents'][r])
        assert sha(spec['anchor_path'])==spec['anchor_sha256'];anchor=read(spec['anchor_path'])
        for mid in (spec['machine_ids'][:1] if phase=='control' else spec['machine_ids']):
            for rep in ([0] if phase=='control' else range(4)):
                path=branch_path(spec,mid,rep)
                if path.exists():row=read(path)
                else:
                    row,end_rng,end_norm=continue_one(w,agents,spec,mid,rep)
                    if mid==spec['original_machine'] and rep==0:
                        prev.original_gate(anchor,spec,row,end_rng)
                        assert sha(anchor['ending_norm_path'])==anchor['ending_norm_sha256']
                        prev.assert_equal(end_norm,pickle.loads(Path(anchor['ending_norm_path']).read_bytes()))
                        s=pickle.loads(Path(spec['path']).read_bytes())
                        assert abs(row['outcome']['suffix_machine_gae']-s['raw_recorded_GAE'])<1e-7
                        row['recorded_stochastic_suffix_and_norm_exact']=True
                    row['fault_stream_gate']=prev.fault_gate(anchor,row);write(path,row)
                assert row['state_sha256']==spec['sha256'] and row['plan_sha256']==sha(STAGE/'plan.json')
                assert signatures==w.initial_signatures(agents)
                n+=1;write(STAGE/phase/f'seed_{seed}/progress.json',dict(status='running',completed=n,total=total))
                print(phase,seed,n,'/',total,flush=True)
    verify();write(STAGE/phase/f'seed_{seed}/results.json',dict(status='complete',completed=n,total=total,new_training_episodes=0,optimizer_steps=0))
    write(STAGE/phase/f'seed_{seed}/progress.json',dict(status='complete',completed=n,total=total))


def control_gate():
    verify();locked=read(STAGE/'state_lock.json')
    for spec in locked['states']:
        row=read(branch_path(spec,spec['original_machine'],0));assert row['recorded_stochastic_suffix_and_norm_exact']
    write(STAGE/'original_gate.json',dict(status='passed',exact_recorded_stochastic_suffixes=12,terminal_normalization_and_RNG_exact=True))


def report():
    p=verify();locked=read(STAGE/'state_lock.json');allstates=[]
    for seed in SEEDS:
        w,agents,runtime=load_context(seed);torch,np,tm=w.torch,w.np,w.tm
        ref=p['sources'][str(seed)];post=torch.load(ref['control_bundle'],map_location='cpu',weights_only=False)['agents']['machine']
        after=tm.PPOAgent(runtime['dims']['machine'],3,name='machine');saved_update.restore(after,post)
        for spec in [s for s in locked['states'] if s['seed']==seed]:
            s=pickle.loads(Path(spec['path']).read_bytes());rows={mid:[read(branch_path(spec,mid,rep)) for rep in range(4)] for mid in spec['machine_ids']}
            base=rows[spec['original_machine']]
            f,m=agents['machine']._feats_tensor(s['machine_features'],s['machine_mask'])
            obs=torch.as_tensor(s['machine_state'],dtype=torch.float32)[None];prob=[]
            gen=torch.Generator().manual_seed(31500000+seed*1000+spec['state_index'])
            eps=torch.randn(8192,3,generator=gen)
            with torch.no_grad():
                for a in (agents['machine'],after):
                    mu,std=a.actor(obs)
                    ids=tm.select_candidate_indices('machine',mu+std*eps,f.expand(8192,-1,-1),m.expand(8192,-1),a.logit_scale)
                    counts=torch.bincount(ids,minlength=len(s['mids'])).tolist();prob.append({str(mid):counts[i]/8192 for i,mid in enumerate(s['mids'])})
            comparisons=[]
            for mid in spec['machine_ids'][1:]:
                changed=rows[mid];deltas=[]
                for rep,(r,b) in enumerate(zip(changed,base)):
                    o,bo=r['outcome'],b['outcome']
                    deltas.append(dict(replicate=rep,ttc_delta=o['ttc']-bo['ttc'],reward_delta=o['full_reward']-bo['full_reward'],
                        discounted_return_delta=o['suffix_discounted_return']-bo['suffix_discounted_return'],gae_delta=o['suffix_machine_gae']-bo['suffix_machine_gae']))
                base_mean=st.mean(r['outcome']['ttc'] for r in base);alt_mean=st.mean(r['outcome']['ttc'] for r in changed)
                delta_reward=st.mean(d['reward_delta'] for d in deltas)
                wins=sum(d['ttc_delta']< -1e-7 and d['reward_delta']>1e-7 for d in deltas)
                comparisons.append(dict(machine_id=mid,base_mean_ttc=base_mean,alternative_mean_ttc=alt_mean,
                    mean_ttc_change_pct=(alt_mean/base_mean-1)*100,mean_reward_delta=delta_reward,paired_joint_wins=wins,
                    mean_discounted_return_delta=st.mean(d['discounted_return_delta'] for d in deltas),mean_gae_delta=st.mean(d['gae_delta'] for d in deltas),
                    probability_before=prob[0][str(mid)],probability_after=prob[1][str(mid)],probability_delta=prob[1][str(mid)]-prob[0][str(mid)],
                    pilot_consistent_improvement=(alt_mean/base_mean<=.99 and delta_reward>0 and wins>=3),deltas=deltas))
            allstates.append(dict(seed=seed,state_index=spec['state_index'],stratum=spec['stratum'],episode=s['episode'],case=s['case'],
                original_machine=spec['original_machine'],greedy_machine=s['greedy_machine'],policy_mask=s['policy_mask'],
                raw_recorded_GAE=s['raw_recorded_GAE'],standardized_recorded_GAE=s['standardized_recorded_GAE'],
                decoded_probabilities_before=prob[0],decoded_probabilities_after=prob[1],comparisons=comparisons))
    consistent=[(s,d) for s in allstates for d in s['comparisons'] if d['pilot_consistent_improvement']]
    summary=dict(states=12,unique_continuations=locked['continuations'],exact_original_suffixes=12,
        recorded_rollout_replays=sum(p['sources'][str(seed)]['target_episode']-1990 for seed in SEEDS),
        states_with_pilot_consistent_better_machine=len({(s['seed'],s['state_index']) for s,d in consistent}),
        pilot_consistent_better_pairs=len(consistent),
        those_pairs_probability_below_5pct=sum(d['probability_before']<.05 for s,d in consistent),
        those_pairs_probability_decreased=sum(d['probability_delta']<0 for s,d in consistent),
        those_pairs_recorded_original_advantage_positive=sum(s['standardized_recorded_GAE']>0 for s,d in consistent),
        those_pairs_mean_GAE_lower=sum(d['mean_gae_delta']<0 for s,d in consistent),
        those_pairs_mean_discounted_return_lower=sum(d['mean_discounted_return_delta']<0 for s,d in consistent))
    result=dict(status='complete',summary=summary,states=allstates,new_training_episodes=0,optimizer_steps=0,formal_model_changed=False,
        scope=p['scope'],limitations=p['limitations'],no_confirmed_new_code_conflict=True,short_training_started=False)
    write(STAGE/'results.json',result)
    text=['# 真实训练机器探索与长期信用 v31','',
        f'三个seed的真实末期训练片段已重建，共{summary["recorded_rollout_replays"]}个已记录回合。原训练历史、完整MUC机器缓存和末端归一化与已有记录一致。未执行优化器、未增加训练预算；本轮另做条件仿真续跑，不称零仿真计算。','',
        f'分层抽样12状态（每seed均值选择2个、探索选择2个），均从新增重建片段抽取。全部锁定后，12条原选择/原随机数分支完整复现随机训练后缀、TTC、动作/奖励/值、归一化及最终RNG。随后共{summary["unique_continuations"]}条唯一分支，候选机器分别使用4条相同初始化的后续策略随机流。外生故障在各分支共有时间范围内一致。','',
        '后续三个角色按原sigma1随机策略执行；归一化从相同根状态出发按原训练流程更新。当前任务与AGV固定，仅替换当前机器。不同分支的后续状态、归一化、策略动作自然可以不同。','',
        '|探索与信用指标|数量|','|---|---:|',
        f'|存在试验性一致改善替代的状态|{summary["states_with_pilot_consistent_better_machine"]}/12|',
        f'|试验性一致改善的替代配对|{len(consistent)}|',
        f'|上述替代原选择概率低于5%|{summary["those_pairs_probability_below_5pct"]}|',
        f'|上述替代整次原更新后概率下降|{summary["those_pairs_probability_decreased"]}|',
        f'|上述替代对应实际原动作优势为正|{summary["those_pairs_recorded_original_advantage_positive"]}|',
        f'|上述替代平均续跑GAE更低|{summary["those_pairs_mean_GAE_lower"]}|','',
        '“试验性一致改善”预先定义为：4流均值TTC降低至少1%、完整奖励均值改善，并且至少3/4流同时改善TTC和奖励。它是小样本诊断模式，不是显著性判定、可部署oracle或训练准入门槛。全部候选和全部随机流保留。','',
        '|seed/状态|来源|实际动作标准化优势|替代机器|TTC均值变化|同时改善流数|替代概率前→后|','|---|---|---:|---:|---:|---:|---|']
    for s in allstates:
        for d in s['comparisons']:
            text.append(f'|{s["seed"]}/{s["state_index"]}|{s["stratum"]}|{s["standardized_recorded_GAE"]:+.3f}|{d["machine_id"]}|{d["mean_ttc_change_pct"]:+.2f}%|{d["paired_joint_wins"]}/4|{d["probability_before"]:.3%}→{d["probability_after"]:.3%}|')
    text+=['','## 解释范围','',
        '这里把同一真实训练状态的动作、实际MUC优势与更新前后概率接在一起，比跨验证状态移植标签更直接。但每动作仅4条未来策略随机流，且先选“更好”替代仍会有选择偏差；分层抽样也不代表总体访问比例。优势是单条已实现轨迹的估计，不是动作价值真值；整次PPO更新还受其他数千状态影响。概率由8192个共同噪声样本估计，微小差异含Monte Carlo误差。','',
        '本轮只覆盖每seed的一个末期MUC问题片段，工况由原问题循环采样，并非六种固定故障网格或新测试。结果用于定位探索/信用问题，不据此认定新的代码冲突，不直接改公开gamma、lambda、sigma、MS或奖励。','',
        '尚未启动300回合短训。正式模型、Lei和独立测试保持原状；要进入短训仍需明确可复核的单因素候选及依据。']
    REPORT.write_text('\n'.join(text)+'\n',encoding='utf8')
    write(STAGE/'completion_audit.json',dict(status='passed',summary=summary,report=str(REPORT),report_sha256=sha(REPORT),
        original_models_unchanged=True,new_training_episodes=0,optimizer_steps=0))


def run():
    setup();logs=STAGE/'logs';logs.mkdir(exist_ok=True);state=dict(status='running',controller_pid=os.getpid(),started=time.time());wake=None
    def job(name,args,receipt):
        if receipt.exists() and read(receipt).get('status')=='complete':return
        stamp=time.time_ns();out=logs/f'{name}_{stamp}.out.log';err=logs/f'{name}_{stamp}.err.log'
        with out.open('wb') as stdout,err.open('wb') as stderr:
            child=subprocess.Popen([sys.executable,'-X','utf8','-u',str(Path(__file__).resolve()),*args],cwd=ROOT,stdout=stdout,stderr=stderr,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            state.update(job=name,child_pid=child.pid,stdout=str(out),stderr=str(err),updated=time.time());write(STAGE/'pipeline_status.json',state)
            while child.poll() is None:state.update(updated=time.time());write(STAGE/'pipeline_status.json',state);time.sleep(3)
        assert child.returncode==0,f'{name} failed; see {err}'
    try:
        if os.name=='nt':
            import ctypes
            wake=ctypes.WinDLL('kernel32',use_last_error=True).SetThreadExecutionState;wake.argtypes=[ctypes.c_uint32];wake.restype=ctypes.c_uint32;wake(0x80000001)
        for seed in SEEDS:job(f'capture_{seed}',['capture','--seed',str(seed)],STAGE/'capture'/f'seed_{seed}/results.json')
        lock()
        for seed in SEEDS:job(f'control_{seed}',['branches','--seed',str(seed),'--phase','control'],STAGE/'control'/f'seed_{seed}/results.json')
        control_gate()
        for seed in SEEDS:job(f'full_{seed}',['branches','--seed',str(seed),'--phase','full'],STAGE/'full'/f'seed_{seed}/results.json')
        report();state.update(status='complete',child_pid=None,finished=time.time());write(STAGE/'pipeline_status.json',state)
    except BaseException as error:state.update(status='failed',error=str(error),finished=time.time());write(STAGE/'pipeline_status.json',state);raise
    finally:
        if wake:wake(0x80000000)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['setup','capture','lock','branches','control_gate','report','run'])
    p.add_argument('--seed',type=int,choices=SEEDS);p.add_argument('--phase',choices=['control','full']);a=p.parse_args()
    if a.mode=='capture':capture(a.seed)
    elif a.mode=='branches':branches(a.seed,a.phase)
    else:globals()[a.mode]()
