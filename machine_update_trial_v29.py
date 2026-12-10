"""One-factor machine-actor clipping trial on matched original MUC buffers.

Only reconstructed copies are optimized. Control historical replays must still
match the original v25 runtimes exactly. Offline optimization is counted, even
though no additional sampling/training episodes are introduced.
"""
from pathlib import Path
from types import FunctionType
import argparse
import copy
import json
import math
import os
import random
import statistics as st
import subprocess
import sys
import time

import replay_actual_ppo_v28 as old

ROOT=old.ROOT
STAGE=ROOT/'experiments/machine_update_factor_20261117'
REPORT=ROOT.parent/'output/机器头单次更新单因素验证-v29-2026-11-17.md'
LABELS=('control_clip1','candidate_clip2','no_machine_actor_step')
SEEDS=(90,91,92)


def read(p):return old.read(p)
def write(p,v):old.write(p,v)
def sha(p):return old.sha(p)


def setup():
    old.verify();assert read(old.STAGE/'independent_review_20261117.json')['status']=='passed'
    p=dict(purpose='one-factor copied machine actor update trial, not a confirmed author repair or full retraining',
        post_hoc_after_v28=True,seeds=list(SEEDS),semantic='pickup_prefix',
        source_windows=[s for s in read(old.STAGE/'plan.json')['windows'] if s['cell']=='pickup_prefix' and s['phase']=='late'],
        target_update='first actual MUC>=6400 update in each registered1991..2000 window',
        factor='machine actor gradient norm cap only',control_cap=1.,candidate_cap=2.,
        factor_provenance='gradient norm cap not found in supplied supplement hyperparameter list; local sensitivity, not author-confirmed correction',
        public_PPO_ratio_clip=.2,critic_gradient_norm_cap=1.,other_actor_gradient_norm_caps=1.,
        unchanged='same pristine actor/critic/Adam state, same complete on-policy original MUC buffer, same minibatch RNG,512x8,LR,states,rewards,MS1,sigma1',
        no_step_reference='control post-update task/AGV/critics/RMS with only machine actor and its optimizer restored to pre-update; diagnostic reference, not a formal method',
        labels=list(LABELS),screen_instance_seeds=[83001,83002],confirmation_instance_seeds=[83003,83004],
        cases=read(old.prior.prior.c.STAGE/'plan.json')['cases'],screen_schedules=108,conditional_confirmation_schedules=72,
        gate=dict(mean_TTC_improvement_at_least_pct=3.,maximum_per_seed_regression_pct=2.,minimum_improving_seeds=2),
        gate_uses='candidate versus control only; no-step reference does not select candidates',
        all_three_bundles_all_three_seeds_locked_before_screening=True,
        validation_scope='existing validation instances, not fresh independent tests; reserve99001 and v25 test85000 untouched',
        control_replay=dict(recorded_training_episodes=30,recorded_validation_replays=90,numeric_endpoints_must_be_bitwise_equal=True),
        new_sampling_training_episodes=0,original_optimizer_steps=0,
        extra_offline_optimization='one additional machine update per seed on recorded buffers, actor+critic optimizer steps counted; not called zero training compute',
        no_formal_model_replacement=True,all_results_retained=True,worker_concurrency=1,
        replay_source_sha256=sha(old.__file__),script_sha256=sha(__file__),
        supplement_sha256=sha(Path.home()/'Desktop/supp1-3520381.docx'),sample_positions_per_minibatch=32)
    if (STAGE/'plan.json').exists():assert read(STAGE/'plan.json')==p
    else:
        STAGE.mkdir(parents=True);write(STAGE/'plan.json',p);write(STAGE/'plan_lock.json',dict(sha256=sha(STAGE/'plan.json')))
        (STAGE/'source').mkdir();(STAGE/'source'/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    return p


def verify():
    old.verify();p=read(STAGE/'plan.json')
    assert sha(STAGE/'plan.json')==read(STAGE/'plan_lock.json')['sha256']
    assert sha(__file__)==p['script_sha256']==sha(STAGE/'source'/Path(__file__).name)
    assert sha(old.__file__)==p['replay_source_sha256']
    assert sha(Path.home()/'Desktop/supp1-3520381.docx')==p['supplement_sha256']
    return p


def agent_state(a):
    return copy.deepcopy(dict(actor=a.actor.state_dict(),critic=a.critic.state_dict(),opt_actor=a.opt_actor.state_dict(),
        opt_critic=a.opt_critic.state_dict(),noise=a.noise,popart=vars(a.popart.rms),rew_rms=vars(a.rew_rms)))


def restore(a,s):
    for name in ('actor','critic','opt_actor','opt_critic'):getattr(a,name).load_state_dict(copy.deepcopy(s[name]))
    a.noise=s['noise'].copy();a.popart.rms.__dict__.update(copy.deepcopy(s['popart']));a.rew_rms.__dict__.update(copy.deepcopy(s['rew_rms']))


def rng(w):return dict(torch=w.torch.get_rng_state(),numpy=w.np.random.get_state(),python=random.getstate())
def set_rng(w,s):w.torch.set_rng_state(s['torch']);w.np.random.set_state(s['numpy']);random.setstate(s['python'])


def save_tensor(w,path,value):
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp')
    w.torch.save(value,temp);os.replace(temp,path)


class TrialObserver(old.Observer):
    def begin(self,role,buffer,episode,update_id):
        if not hasattr(self,'trial_ready'):self.trial_ready=False;self.trial_done=False
        if role=='machine' and not self.trial_ready:
            self.trial_ready=True
            self.pre_machine=agent_state(self.agents['machine'])
            self.machine_buffer=copy.deepcopy(vars(buffer));self.before_machine_rng=rng(self.w)
            self.trial_episode=episode;self.trial_update=update_id
        super().begin(role,buffer,episode,update_id)

    def finish(self,role):
        if role=='machine' and self.trial_ready and not self.trial_done:
            self.control_machine=agent_state(self.agents['machine']);self.after_machine_rng=rng(self.w)
        super().finish(role)
        if role=='agv' and self.trial_ready and not self.trial_done:
            self.make_trial();self.trial_done=True

    def make_trial(self):
        w=self.w;np,torch,tm,sa=w.np,w.torch,w.tm,w.sa
        from check_fault_factorial_v11 import equal
        plan=verify();seed=int(self.dest.parent.name.split('_')[-1])
        out=STAGE/'captures'/f'seed_{seed}'
        states={r:agent_state(a) for r,a in self.agents.items()};norm=copy.deepcopy(sa.state_norm_state_dict());after_all_rng=rng(w)
        assert len(self.machine_buffer['rewards'])>=6400
        original_clip=torch.nn.utils.clip_grad_norm_;clip_records=[]
        try:
            candidate=tm.PPOAgent(len(self.machine_buffer['states'][0]),sa.CAND_W_DIM['machine'],name='machine')
            restore(candidate,self.pre_machine);buf=tm.RolloutBuffer();buf.__dict__.update(copy.deepcopy(self.machine_buffer))
            assert candidate.clip_eps==.2 and candidate.actor.log_std is None and float(candidate.actor.std_value)==1.
            assert dict(w.config.W_ADJ_VALUES)==dict(task=5.,machine=1.,agv=5.)
            actor_ids=tuple(id(p) for p in candidate.actor.parameters())
            def cap(parameters,max_norm,*args,**kwargs):
                pp=list(parameters);target=tuple(id(p) for p in pp)==actor_ids
                result=original_clip(pp,plan['candidate_cap'] if target else max_norm,*args,**kwargs)
                if target:clip_records.append(dict(preclip_norm=float(result),cap=plan['candidate_cap']))
                return result
            torch.nn.utils.clip_grad_norm_=cap;set_rng(w,self.before_machine_rng)
            metrics=candidate.update(buf);after_candidate_rng=rng(w)
            equal(after_candidate_rng,self.after_machine_rng)
            state=agent_state(candidate)
            for key in ('critic','opt_critic','noise','popart','rew_rms'):equal(state[key],self.control_machine[key])
            source=next(s for s in plan['source_windows'] if s['seed']==seed)
            reference=next(x for x in old.lines(Path(source['source'])/'updates.jsonl') if x['episode']==self.trial_episode)['metrics']['machine']
            for key in ('critic_loss','rew_scale','entropy'):assert metrics[key]==reference[key]
            expected_steps=8*math.ceil(len(buf)/512);assert len(clip_records)==expected_steps
            indices=[]
            for i,active in enumerate(buf.policy_masks):
                if active:
                    _,m=candidate._feats_tensor(buf.cands[i],buf.cand_masks[i])
                    if int((m>0).sum())>1:indices.append(i)
            if len(indices)>256:indices=[indices[int(i)] for i in np.linspace(0,len(indices)-1,256)]
            comparison={}
            for label,s in [('pre',self.pre_machine),('control',self.control_machine),('candidate',state)]:
                a=tm.PPOAgent(len(buf.states[0]),sa.CAND_W_DIM['machine'],name='machine');restore(a,s)
                choices=[];raw_l2=[]
                with torch.no_grad():
                    for i in indices:
                        mean,_=a.actor(torch.tensor(buf.states[i],dtype=torch.float32)[None]);f,m=a._feats_tensor(buf.cands[i],buf.cand_masks[i])
                        choices.append(int(tm.select_candidate_indices('machine',mean,f,m,a.logit_scale)));raw_l2.append(float(mean.norm()))
                comparison[label]=dict(choices=choices,mean_raw_l2=st.mean(raw_l2))
            fingerprints={}
            for label in LABELS:
                ss=copy.deepcopy(states)
                if label=='candidate_clip2':ss['machine']=state
                elif label=='no_machine_actor_step':
                    ss['machine']['actor']=copy.deepcopy(self.pre_machine['actor']);ss['machine']['opt_actor']=copy.deepcopy(self.pre_machine['opt_actor'])
                payload=dict(label=label,seed=seed,cell='pickup_prefix',episode=self.trial_episode,update=self.trial_update,
                    dims={r:len(norm[r]['mean']) for r in old.ROLES},norm=norm,agents=ss,plan_sha256=sha(STAGE/'plan.json'),
                    purpose='single-update diagnostic bundle, not formal retrained model')
                path=out/label/'bundle.pth';save_tensor(w,path,payload);fingerprints[label]=dict(path=str(path),sha256=sha(path))
            save_tensor(w,out/'original_machine_update_input.pth',dict(machine=self.pre_machine,buffer=self.machine_buffer,
                before_machine_rng=self.before_machine_rng,after_machine_rng=self.after_machine_rng,norm=norm,episode=self.trial_episode,update=self.trial_update))
            record=dict(status='captured',seed=seed,episode=self.trial_episode,update=self.trial_update,buffer_rows=len(buf),
                all_nonmachine_actors_and_all_critics_held_equal=True,same_original_minibatch_rng_verified=True,
                extra_candidate_actor_steps=expected_steps,extra_candidate_critic_steps=expected_steps,
                candidate_gradient_clipped_fraction=st.mean(r['preclip_norm']>r['cap'] for r in clip_records),
                sampled_training_states=len(indices),control_vs_pre_choice_changes=sum(a!=b for a,b in zip(comparison['control']['choices'],comparison['pre']['choices'])),
                candidate_vs_pre_choice_changes=sum(a!=b for a,b in zip(comparison['candidate']['choices'],comparison['pre']['choices'])),
                candidate_vs_control_choice_changes=sum(a!=b for a,b in zip(comparison['candidate']['choices'],comparison['control']['choices'])),
                mean_raw_l2={k:v['mean_raw_l2'] for k,v in comparison.items()},bundles=fingerprints,
                candidate_metrics=metrics,new_sampling_training_episodes=0,original_optimizer_steps=0)
            write(out/'capture.json',record)
        finally:
            torch.nn.utils.clip_grad_norm_=original_clip;set_rng(w,after_all_rng)
        for role,a in self.agents.items():equal(agent_state(a),states[role])
        equal(sa.state_norm_state_dict(),norm);equal(rng(w),after_all_rng)


def capture(seed):
    p=verify();spec=next(s for s in p['source_windows'] if s['seed']==seed)
    # Reuse the frozen numerical replay loop with a separate globals dictionary;
    # no mutation of the original module's output paths or source is required.
    globals_copy=dict(old.replay.__globals__,STAGE=STAGE/'control_replay',Observer=TrialObserver,verify=verify)
    replay=FunctionType(old.replay.__code__,globals_copy,'trial_control_replay',old.replay.__defaults__,old.replay.__closure__)
    replay(spec)
    control=read(STAGE/'control_replay/replays/pickup_prefix'/f'seed_{seed}/late/results.json')
    assert control['numeric_replay_bitwise_equal']
    receipt=read(STAGE/'captures'/f'seed_{seed}/capture.json');assert receipt['status']=='captured'
    receipt.update(status='complete',original_control_window_numeric_endpoint_exact=True,recorded_training_episodes_replayed=10,recorded_validation_schedules_replayed=30)
    write(STAGE/'captures'/f'seed_{seed}/capture.json',receipt)


def lock():
    p=verify();models={}
    for seed in SEEDS:
        r=read(STAGE/'captures'/f'seed_{seed}/capture.json');assert r['status']=='complete' and r['original_control_window_numeric_endpoint_exact']
        for label,ref in r['bundles'].items():assert sha(ref['path'])==ref['sha256'];models[f'{seed}/{label}']=ref
    value=dict(status='locked',models=models,all_nine_bundles_locked_before_screening=True)
    target=STAGE/'bundle_lock.json'
    if target.exists():assert read(target)==value
    else:write(target,value)


def evaluate(seed,phase):
    p=verify();locks=read(STAGE/'bundle_lock.json');assert locks['all_nine_bundles_locked_before_screening']
    if phase=='confirmation':assert read(STAGE/'screen_gate.json')['passed']
    labels=LABELS if phase=='screen' else LABELS[:2]
    instances=p['screen_instance_seeds'] if phase=='screen' else p['confirmation_instance_seeds']
    import train_eatp_full_main_v25 as w
    from main_followup_common_v15 import norm_equal
    w.torch.set_num_threads(1);rows=[];dest=STAGE/'evaluation'/phase/f'seed_{seed}'
    for label in labels:
        ref=locks['models'][f'{seed}/{label}'];assert sha(ref['path'])==ref['sha256']
        payload=w.torch.load(ref['path'],map_location='cpu',weights_only=False);assert payload['plan_sha256']==sha(STAGE/'plan.json')
        w.prepare('pickup_prefix');w.configure('breakdown',p['cases'][0]);w.sa._NORMS.clear();dims=w.sa.get_state_dims();assert dims==payload['dims']
        agents={r:w.tm.PPOAgent(dims[r],w.sa.CAND_W_DIM[r],name=r) for r in old.ROLES}
        for role,a in agents.items():restore(a,payload['agents'][role]);a.actor.eval();a.critic.eval()
        w.sa.load_state_norm(payload['norm'],expected_dims=dims);w.sa.set_norm_training(False);before=w.initial_signatures(agents)
        for ci,case in enumerate(p['cases']):
            for instance in instances:
                path=dest/label/f'case_{ci}_seed_{instance}.json'
                if path.exists():row=read(path)
                else:
                    r=w.checked_episode(agents,case,instance);info=r[-1]
                    assert info['done'] and math.isfinite(r[0]) and abs(r[0]-info['independent_ttc'])<=1e-7
                    row=dict(seed=seed,label=label,phase=phase,case_index=ci,instance_seed=instance,ttc=r[0],done=True,
                        workload_fingerprint=info['workload_fingerprint'],bundle_sha256=ref['sha256'],plan_sha256=sha(STAGE/'plan.json'))
                    write(path,row)
                assert row['bundle_sha256']==ref['sha256'] and row['plan_sha256']==sha(STAGE/'plan.json')
                assert (row['seed'],row['label'],row['phase'],row['case_index'],row['instance_seed'])==(seed,label,phase,ci,instance)
                rows.append(row);write(dest/'progress.json',dict(status='running',completed=len(rows),total=len(labels)*12))
                print(phase,seed,label,len(rows),'/',len(labels)*12,flush=True)
        norm_equal(payload['norm'],w.sa.state_norm_state_dict(),w.np);assert before==w.initial_signatures(agents)
    write(dest/'results.json',dict(status='complete',rows=rows,parameters_and_RMS_unchanged=True))
    write(dest/'progress.json',dict(status='complete',completed=len(rows),total=len(rows)))


def comparison(phase):
    p=verify();rows=[]
    for seed in SEEDS:
        r=read(STAGE/'evaluation'/phase/f'seed_{seed}/results.json');assert r['status']=='complete' and r['parameters_and_RMS_unchanged'];rows+=r['rows']
    for ci in range(6):
        for instance in (p['screen_instance_seeds'] if phase=='screen' else p['confirmation_instance_seeds']):
            assert len({r['workload_fingerprint'] for r in rows if r['case_index']==ci and r['instance_seed']==instance})==1
    per_seed={};pairs=[]
    for seed in SEEDS:
        a={ (r['case_index'],r['instance_seed']):r['ttc'] for r in rows if r['seed']==seed and r['label']=='control_clip1'}
        b={ (r['case_index'],r['instance_seed']):r['ttc'] for r in rows if r['seed']==seed and r['label']=='candidate_clip2'}
        assert a.keys()==b.keys() and len(a)==12
        for key in a:pairs.append(dict(seed=seed,case_index=key[0],instance_seed=key[1],control=a[key],candidate=b[key]))
        per_seed[str(seed)]=dict(control=st.mean(a.values()),candidate=st.mean(b.values()),change_pct=(st.mean(b.values())/st.mean(a.values())-1)*100)
    base=st.mean(r['control'] for r in pairs);cand=st.mean(r['candidate'] for r in pairs)
    return dict(status='complete',rows=len(rows),control_mean_ttc=base,candidate_mean_ttc=cand,change_pct=(cand/base-1)*100,
        wins=sum(r['candidate']<r['control']-1e-7 for r in pairs),losses=sum(r['candidate']>r['control']+1e-7 for r in pairs),
        ties=sum(abs(r['candidate']-r['control'])<=1e-7 for r in pairs),per_seed=per_seed,
        label_mean_ttc={label:st.mean(r['ttc'] for r in rows if r['label']==label) for label in sorted({r['label'] for r in rows})})


def gate():
    p=verify();r=comparison('screen');g=p['gate']
    passed=r['change_pct']<=-g['mean_TTC_improvement_at_least_pct'] and all(v['change_pct']<=g['maximum_per_seed_regression_pct'] for v in r['per_seed'].values()) and sum(v['change_pct']<0 for v in r['per_seed'].values())>=g['minimum_improving_seeds']
    write(STAGE/'screen_results.json',r);write(STAGE/'screen_gate.json',dict(passed=passed,rule=g,screen_change_pct=r['change_pct'],all_three_seeds_retained=True))


def report():
    p=verify();screen=read(STAGE/'screen_results.json');g=read(STAGE/'screen_gate.json')
    confirm=comparison('confirmation') if g['passed'] else None
    captures=[read(STAGE/'captures'/f'seed_{seed}/capture.json') for seed in SEEDS]
    result=dict(status='complete',factor='machine actor gradient norm cap1vs2',screen=screen,screen_gate=g,confirmation=confirm,
        extra_offline_candidate_actor_steps=sum(x['extra_candidate_actor_steps'] for x in captures),
        extra_offline_candidate_critic_steps=sum(x['extra_candidate_critic_steps'] for x in captures),
        new_sampling_training_episodes=0,original_optimizer_steps=0,formal_models_and_v25_rankings_unchanged=True,
        author_confirmed_repair=False,full_retraining_done=False)
    write(STAGE/'results.json',result)
    text=['# 机器头单次更新：梯度范数阈值单因素验证（v29）','','本轮是未公开工程设置的本地敏感性试验，不是已确认的作者修复。仅在副本把机器actor梯度范数上限1改为2，PPO概率比裁剪0.2、critic及其他actor阈值、σ=1、MS=1、状态奖励与512×8全部不变。',
        '', '三个seed在各自末期窗口第一份真实MUC缓存上，从相同状态和Adam矩出发，使用相同随机小批量顺序。历史控制窗口终点须与原状态逐位一致。全部九个评估bundle锁定后才打开固定验证实例；no_machine_actor_step只是诊断参考，不用于筛选候选。',
        '', '|口径|control TTC|candidate TTC|candidate变化|胜/负/平|','|---|---:|---:|---:|---|',
        f'|筛选|{screen["control_mean_ttc"]:.2f}|{screen["candidate_mean_ttc"]:.2f}|{screen["change_pct"]:+.2f}%|{screen["wins"]}/{screen["losses"]}/{screen["ties"]}|']
    if confirm:text.append(f'|留出验证|{confirm["control_mean_ttc"]:.2f}|{confirm["candidate_mean_ttc"]:.2f}|{confirm["change_pct"]:+.2f}%|{confirm["wins"]}/{confirm["losses"]}/{confirm["ties"]}|')
    text+=['',f'预登记筛选门槛是否通过：{g["passed"]}。均值至少改善3%、每seed退化不超过2%、至少两seed改善。未通过时不打开后续验证、不追加正式训练，所有负结果保留。',
        '', '筛选使用83001/83002，条件留出验证使用83003/83004；均为原固定验证集，不能称全新独立排名测试。原v25测试与99001保留集未用于本候选选择。',
        '', '新采样训练回合0、原模型优化器步数0；副本有原历史更新重放及额外离线机器actor/critic更新，数量在results.json中单列，不称零训练计算。单次更新效果不能冒充完整2000回合重训或主方法超过Lei。']
    REPORT.write_text('\n'.join(text)+'\n',encoding='utf8')
    write(STAGE/'completion_audit.json',dict(status='passed',report=str(REPORT),sha256=sha(REPORT),screen_schedules=108,confirmation_schedules=72 if g['passed'] else 0))


def run():
    p=setup();logs=STAGE/'logs';logs.mkdir(exist_ok=True);state=dict(status='running',controller_pid=os.getpid(),started=time.time());wake=None
    def job(name,args,receipt):
        if receipt.exists() and read(receipt).get('status') in ('complete','locked'):return
        stamp=time.time_ns();out=logs/f'{name}_{stamp}.out.log';err=logs/f'{name}_{stamp}.err.log'
        with out.open('wb') as stdout,err.open('wb') as stderr:
            child=subprocess.Popen([sys.executable,'-X','utf8','-u',str(Path(__file__).resolve()),*args],cwd=ROOT,stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            state.update(job=name,child_pid=child.pid,stdout=str(out),stderr=str(err),updated=time.time());write(STAGE/'pipeline_status.json',state)
            while child.poll() is None:state.update(updated=time.time());write(STAGE/'pipeline_status.json',state);time.sleep(3)
        state.update(child_pid=None,exit_code=child.returncode);assert child.returncode==0,f'{name} failed; see {err}'
    try:
        if os.name=='nt':
            import ctypes
            wake=ctypes.WinDLL('kernel32',use_last_error=True).SetThreadExecutionState;wake.argtypes=[ctypes.c_uint32];wake.restype=ctypes.c_uint32;wake(0x80000001)
        write(STAGE/'pipeline_status.json',state)
        for seed in SEEDS:job(f'capture_{seed}',['capture','--seed',str(seed)],STAGE/'captures'/f'seed_{seed}/capture.json')
        lock()
        for seed in SEEDS:job(f'screen_{seed}',['evaluate','--seed',str(seed),'--phase','screen'],STAGE/'evaluation/screen'/f'seed_{seed}/results.json')
        gate()
        if read(STAGE/'screen_gate.json')['passed']:
            for seed in SEEDS:job(f'confirmation_{seed}',['evaluate','--seed',str(seed),'--phase','confirmation'],STAGE/'evaluation/confirmation'/f'seed_{seed}/results.json')
        report();state.update(status='complete',child_pid=None,finished=time.time());write(STAGE/'pipeline_status.json',state)
    except BaseException as error:state.update(status='failed',error=str(error),finished=time.time());write(STAGE/'pipeline_status.json',state);raise
    finally:
        if wake:wake(0x80000000)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['setup','capture','lock','evaluate','gate','report','run']);p.add_argument('--seed',type=int,choices=SEEDS);p.add_argument('--phase',choices=['screen','confirmation']);a=p.parse_args()
    if a.mode=='capture':capture(a.seed)
    elif a.mode=='evaluate':evaluate(a.seed,a.phase)
    else:globals()[a.mode]()
