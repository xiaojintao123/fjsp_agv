"""Validate new orchestration without changing frozen MAPPO/simulator code."""
import copy
import json
from pathlib import Path
import fault_full_budget_v14 as w
from train_fault_full_budget_v14 import train,choose_refs
from check_fault_factorial_v11 import equal


def check():
    w.verify()
    records=[dict(episode=e,mean_ttc=v) for e,v in ((100,1.),(1400,.5),(1500,5.),(1600,5.),(2000,6.))]
    refs=choose_refs(records,1500,2000)
    assert refs['best_all']['episode']==1400 and refs['selected']['episode']==1500 and refs['final']['episode']==2000
    w.prepare('B');rng=w.np.random.default_rng(2026110514)
    for _ in range(200):
        n=int(rng.integers(2,6));f=w.torch.from_numpy(rng.random((1,n,4)).astype('float32'))
        raw=w.torch.from_numpy(rng.normal(size=(1,3)).astype('float32'));m=w.torch.ones(1,n)
        if n>2:m[0,-1]=-1
        expected=w.tm.select_candidate_indices('machine',raw,f,m,6.)
        actual,_,_=w.machine_choice(raw,f,m,6.)
        assert w.torch.equal(expected,actual)
    cases=[dict(jnew=100,Ag=.025),dict(jnew=100,Ag=.05)]
    options=dict(total=8,validation_every=4,selection_start=4,
        validation_cases=cases,validation_seeds=[88050,88051],scope='preflight_full_driver')
    paths={}
    for arm in ('A','B'):
        path=train(arm,88020,out=w.STAGE/'preflight/continuous',**options);paths[arm]=path
        first=w.torch.load(path/'runtime_previous.pth',map_location='cpu',weights_only=False)
        last=w.torch.load(path/'runtime_latest.pth',map_location='cpu',weights_only=False)
        assert first['episode']==4 and last['episode']==8 and last['updates']>0
        initial=w.read(path/'initial_parameters.json')['signatures']
        for role,state in last['agents'].items():
            for part in ('actor','critic'):assert w.tensor_signature(state[part])!=initial[f'{role}_{part}']
        # At least one update must have happened, all actors and critics finite.
        assert all(bool(w.torch.isfinite(t).all()) for s in last['agents'].values() for p in ('actor','critic') for t in s[p].values())
        assert last['norm']['machine']['count']==last['norm']['task']['count'] if arm=='A' else last['norm']['machine']['count']<last['norm']['task']['count']
    assert w.read(paths['A']/'initial_parameters.json')['signatures']==w.read(paths['B']/'initial_parameters.json')['signatures']
    train('B',88020,out=w.STAGE/'preflight/resumed',stop_after=4,**options)
    resumed=train('B',88020,out=w.STAGE/'preflight/resumed',**options)
    a=w.torch.load(paths['B']/'runtime_latest.pth',map_location='cpu',weights_only=False)
    b=w.torch.load(resumed/'runtime_latest.pth',map_location='cpu',weights_only=False)
    for key in ('record','dims','episode','updates','norm','buffers','agents','torch_rng','numpy_rng','python_rng',
                'initial_signatures','normalization_audit','validation_records'):equal(a[key],b[key])
    assert a['cycle']['rng'].getstate()==b['cycle']['rng'].getstate()
    # The old short driver uses the same 2000-horizon prefix in this reference.
    w.legacy.prior.traced_act=w.ORIGINAL_TRACE
    w.legacy.AUDIT_TOTALS.clear();w.legacy.AUDIT_TOTALS.update(active=0,inactive=0,skipped_updates=0)
    try:
        reference=w.legacy.driver_train('fix',88020,episodes=2000,stop_after=8,out=w.STAGE/'preflight/legacy_reference')
    finally:w.legacy.prior.traced_act=w.light_trace
    old=w.torch.load(reference/'runtime_latest.pth',map_location='cpu',weights_only=False)
    for key in ('dims','episode','updates','norm','buffers','agents','torch_rng','numpy_rng','python_rng'):equal(a[key],old[key])
    assert a['cycle']['rng'].getstate()==old['cycle']['rng'].getstate()
    density_checks=0
    for arm in ('A','B'):
        selected=w.read(paths[arm]/'selection.json')['refs']['selected']
        agents=w.load_model(paths[arm]/selected['path'],arm);w.prepare(arm,agents)
        result=w.checked_episode(agents,dict(jnew=100,Ag=.05),88052,training=True,collect=True)
        for role,buffer in zip(w.ex.ROLES,result[2:5]):
            for i in range(0,len(buffer),max(1,len(buffer)//24)):
                if not buffer.policy_masks[i]:continue
                with w.torch.no_grad():
                    mean,std=agents[role].actor(w.torch.as_tensor(buffer.states[i])[None])
                    raw=w.torch.as_tensor(buffer.actions[i])[None]
                    lp=w.torch.distributions.Normal(mean,std).log_prob(raw).sum(-1).item()
                    w.np.testing.assert_allclose(lp,buffer.log_probs[i],rtol=0,atol=1e-5)
                    f,m=agents[role]._feats_tensor(buffer.cands[i],buffer.cand_masks[i])
                    assert int(w.tm.select_candidate_indices(role,raw,f,m,agents[role].logit_scale).item())==buffer.act_idx[i]
                density_checks+=1
    w.verify();w.atomic(w.STAGE/'preflight_gate.json',dict(status='passed',training_episodes=32,
        validation_schedules=24,extra_density_schedules=2,driver_recovery_bitwise_equal=True,
        frozen_legacy_2000_horizon_prefix_bitwise_equal=True,paired_initialization_verified=True,
        normalization_population_verified=True,late_selection_and_tie_rule_verified=True,
        light_observer_equivalence_fixtures=200,density_reconstruction_checks=density_checks,
        full_budget_trial_allowed=True,plan_sha256=w.sha(w.STAGE/'plan.json')))


if __name__=='__main__':check()
