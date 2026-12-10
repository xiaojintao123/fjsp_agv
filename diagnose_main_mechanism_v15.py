"""Frozen-model MS interventions and Lei reference; diagnostic inference only."""
import argparse
import copy
import math
from collections import Counter
from pathlib import Path
import main_followup_common_v15 as c


def main_setup(arm,seed,ms):
    import fault_full_budget_v14 as w
    w.verify();lock=c.model_lock(arm,seed);path=Path(lock['model_path'])
    assert c.sha(path/'checkpoint_manifest.json')==lock['manifest_sha256']
    agents=w.load_model(path,arm)
    base=w.legacy.prior.old
    if not hasattr(main_setup,'original_env'):main_setup.original_env=base.CheckedEnv
    original_env=main_setup.original_env
    class TrackedEnv(c.AccountingMixin,original_env):pass
    base.CheckedEnv=TrackedEnv
    def one(case,instance_seed):
        w.prepare(arm,agents);w.config.W_ADJ_VALUES=dict(task=5.,machine=float(ms),agv=5.)
        probes=[];counts=Counter();previous=w.legacy.prior.traced_act
        def trace(self,state,feats,deterministic=False,mask=None,critic_state=None):
            result=w.light_trace(self,state,feats,deterministic,mask,critic_state)
            if self.name!='machine':return result
            counts['choices']+=1
            f,m=self._feats_tensor(feats,mask);raw=w.torch.as_tensor(result[0])[None]
            with w.torch.no_grad():
                ix,scores,top=w.machine_choice(raw,f,m,self.logit_scale)
                counts['exact_top_ties']+=int(int(top.sum())>1)
                counts['tie_resolution_changed_first']+=int(int(ix.item())!=int(scores.argmax(-1).item()))
                if counts['choices']%50:return result
                saved=w.config.W_ADJ_VALUES
                try:
                    alternatives={}
                    for strength in (0,1):
                        w.config.W_ADJ_VALUES=dict(saved,machine=float(strength))
                        alternatives[str(strength)]=int(w.tm.select_candidate_indices('machine',raw,f,m,self.logit_scale).item())
                finally:w.config.W_ADJ_VALUES=saved
                generator=w.np.random.default_rng(instance_seed*100000+counts['choices'])
                samples=w.torch.as_tensor(result[0]+generator.normal(size=(64,3)),dtype=raw.dtype)
                sampled=w.tm.select_candidate_indices('machine',samples,f.expand(64,-1,-1),m.expand(64,-1),self.logit_scale)
                hist=w.torch.bincount(sampled,minlength=f.shape[1]).cpu().numpy()/64.
                positive=hist[hist>0]
                probes.append(dict(decision=counts['choices'],chosen=result[1],valid_candidates=int((m>0).sum()),
                    raw_weights=[float(v) for v in result[0]],weight_l2=float(raw.norm()),
                    normalized_state_at_clip_boundary=float(w.np.mean(w.np.abs(state)>=7.9999)),
                    selected_sdpt=float(f[0,result[1],1]),selected_sctm=float(f[0,result[1],2]),
                    ms0_choice=alternatives['0'],ms1_choice=alternatives['1'],
                    gaussian64_decoded_entropy=float(-(positive*w.np.log(positive)).sum()),
                    gaussian64_greedy_choice_probability=float(hist[result[1]])))
            return result
        w.legacy.prior.traced_act=trace
        before=copy.deepcopy(w.sa.state_norm_state_dict())
        try:result=w.checked_episode(agents,case,instance_seed)
        finally:w.legacy.prior.traced_act=previous
        env=base.CheckedEnv.last
        c.norm_equal(before,w.sa.state_norm_state_dict(),w.np)
        accounting=env.accounting(result[0])
        assert result[-1]['workload_fingerprint']==c.fingerprint(env.v15_initial)
        return dict(ttc=result[0],done=result[-1]['done'],decisions=result[1],
            independent_ttc=result[-1]['independent_ttc'],workload_fingerprint=result[-1]['workload_fingerprint'],
            accounting=accounting,machine_counts=dict(counts),machine_probes=probes)
    return one


def lei_setup():
    # Import in its own process: original frozen v8 adapter remains untouched.
    import evaluate_drl_comparison_v8 as ev
    d=ev.d
    assert Path(d.tm.__file__).resolve().is_relative_to((d.V8/'source_v8').resolve())
    model=Path(c.read(c.STAGE/'plan.json')['lei_model']['path'])
    d.configure('breakdown',dict(jnew=100,Ag=.025))
    adapter,agents,record=ev.load_ppo('Lei',model)
    assert record['EPISODES']==2000 and record['SEED']==50
    original_env=adapter.HoldingEnv
    class TrackedHolding(c.AccountingMixin,original_env):pass
    adapter.HoldingEnv=TrackedHolding
    def one(case,instance_seed):
        d.configure('breakdown',case);d.sa.set_norm_training(False)
        probes=[];counts=Counter();original=adapter.LeiAgent.act
        def trace(self,state,feats,deterministic=False,mask=None,critic_state=None):
            result=original(self,state,feats,deterministic,mask,critic_state)
            if self.name=='machine':
                counts['choices']+=1
                if counts['choices']%50==0:
                    f,m=self._feats_tensor(feats,mask)
                    with d.torch.no_grad():
                        raw=d.torch.as_tensor(result[0])[None]
                        scores=adapter.logits('machine',raw,f,m,self.logit_scale)
                        dist=d.torch.distributions.Categorical(logits=scores)
                        assert int(scores.argmax(-1).item())==result[1]
                        probes.append(dict(decision=counts['choices'],valid_candidates=int((m>0).sum()),
                            normalized_state_at_clip_boundary=float(d.np.mean(d.np.abs(state)>=7.9999)),
                            selected_sdpt=float(f[0,result[1],1]),selected_sctm=float(f[0,result[1],2]),
                            categorical_entropy=float(dist.entropy().item())))
            return result
        adapter.LeiAgent.act=trace;before=copy.deepcopy(d.sa.state_norm_state_dict())
        try:result=adapter.collect_episode(agents['task'],agents['machine'],agents['agv'],seed=instance_seed,training=False,collect=False)
        finally:adapter.LeiAgent.act=original
        env=d.TraceEnv.last;accounting=env.accounting(result[0])
        c.norm_equal(before,d.sa.state_norm_state_dict(),d.np)
        return dict(ttc=result[0],done=result[-1]['done'],decisions=result[1],independent_ttc=result[0],
            workload_fingerprint=c.fingerprint(env.v15_initial),accounting=accounting,
            machine_counts=dict(counts),machine_probes=probes,admission=result[-1]['admission'],
            holding_wait=result[-1]['holding_wait'],training_seed=50,local_Lei_definition=True)
    return one


def preflight_main():
    import fault_full_budget_v14 as w
    plan=c.read(c.STAGE/'plan.json');checks=[]
    for seed in (84,85,86):
        for arm in ('A','B'):
            one=main_setup(arm,seed,1)
            case=plan['cases'][0];row=one(case,69000)
            ref=w.read(w.STAGE/'evaluation/selected'/arm/f'seed_{seed}/case_0_seed_69000.json')
            assert abs(row['ttc']-ref['ttc'])<=1e-7 and row['workload_fingerprint']==ref['workload_fingerprint']
            checks.append(dict(arm=arm,seed=seed,observer_and_accounting_ttc_unchanged=True))
    one=main_setup('B',84,0);one(dict(jnew=100,Ag=.05),88070)
    c.verify();c.atomic(c.STAGE/'preflight_main.json',dict(status='passed',golden_replays=checks,
        schedules=7,intervention_only='MS=0 is diagnostic; it does not replace the paper MS=1 method'))


def preflight_lei():
    one=lei_setup();row=one(dict(jnew=100,Ag=.025),62001)
    saved=c.read(c.ROOT/'experiments/v8_followup_20261102/comparison_evaluation/Lei/breakdown/results.json')
    assert abs(row['ttc']-saved['ttc'][0][0])<=1e-7
    c.verify();c.atomic(c.STAGE/'preflight_lei.json',dict(status='passed',golden_replay_ttc_unchanged=True,
        schedules=1,normalizers_frozen=True,physical_and_cost_partitions_verified=True))


def evaluate(arm,seed,ms,lei=False):
    plan=c.read(c.STAGE/'plan.json');label='Lei_seed50' if lei else f'{arm}_{seed}_MS{ms}'
    folder=c.STAGE/'diagnosis'/label;folder.mkdir(parents=True,exist_ok=True)
    protocol=dict(label=label,cases=plan['cases'],seeds=plan['diagnostic_seeds'],plan_sha256=c.sha(c.STAGE/'plan.json'))
    if (folder/'protocol.json').exists():assert c.read(folder/'protocol.json')==protocol
    else:c.atomic(folder/'protocol.json',protocol)
    one=lei_setup() if lei else main_setup(arm,seed,ms);rows=[]
    for ci,case in enumerate(plan['cases']):
        for instance_seed in plan['diagnostic_seeds']:
            path=folder/f'case_{ci}_seed_{instance_seed}.json'
            if path.exists():row=c.read(path)
            else:
                row=dict(case_index=ci,case=case,instance_seed=instance_seed,**one(case,instance_seed));c.atomic(path,row)
            assert row['done'] and math.isfinite(row['ttc']) and abs(row['ttc']-row['independent_ttc'])<=1e-7
            rows.append(row);c.atomic(folder/'progress.json',dict(status='running',completed=len(rows),total=30))
            print(f'{label} diagnosis {len(rows)}/30',flush=True)
    c.verify();c.atomic(folder/'results.json',dict(status='complete',label=label,mean_ttc=sum(r['ttc'] for r in rows)/30,
        rows=rows,training_episodes_added=0,checkpoint_selection_changed=False))
    c.atomic(folder/'progress.json',dict(status='complete',completed=30,total=30))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['preflight-main','preflight-lei','evaluate'])
    p.add_argument('--arm',choices=['A','B']);p.add_argument('--seed',type=int,choices=[84,85,86])
    p.add_argument('--ms',type=int,choices=[0,1]);p.add_argument('--lei',action='store_true');a=p.parse_args()
    c.verify()
    assert c.read(c.PREVIOUS/'pipeline_status.json')['status']=='complete'
    assert c.read(c.PREVIOUS/'results.json')['status']=='complete'
    if a.mode=='preflight-main':preflight_main()
    elif a.mode=='preflight-lei':preflight_lei()
    else:
        assert c.read(c.STAGE/'preflight_main.json')['status']=='passed' and c.read(c.STAGE/'preflight_lei.json')['status']=='passed'
        assert a.lei or (a.arm is not None and a.seed is not None and a.ms is not None)
        evaluate(a.arm,a.seed,a.ms,a.lei)
