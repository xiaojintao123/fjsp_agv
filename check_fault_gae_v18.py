"""Check local GAE controls, old-prefix parity, and complete recovery."""
import fault_gae_credit_v18 as w
from check_fault_factorial_v11 import equal

def check():
    w.verify()
    r=w.np.array([1.,2.,3.,4.]);v=w.np.array([.2,.3,.4,.5]);done=[False,True,False,True]
    a,returns=w.tm.compute_gae(r,v,done,.99,1.)
    w.np.testing.assert_allclose(returns,[2.98,2.,6.96,4.],rtol=0,atol=1e-12)
    w.np.testing.assert_allclose(a,returns-v,rtol=0,atol=1e-12)
    for lam in (.95,.99):w.np.testing.assert_array_equal(w.tm.compute_gae(r,v,done,.99,lam)[1],returns)
    opts=dict(seed=88110,total=8,every=4,start=4,cases=[dict(jnew=100,Ag=.025),dict(jnew=100,Ag=.05)],seeds=[88111,88112])
    paths={};reference_init=None
    for cell in w.CELLS:
        path=w.train(cell,out=w.STAGE/'preflight/continuous',**opts);paths[cell]=path
        init=w.read(path/'initial_parameters.json')['signatures']
        if reference_init is None:reference_init=init
        else:assert init==reference_init
        last=w.torch.load(path/'runtime_latest.pth',map_location='cpu',weights_only=False)
        assert last['updates']>0 and last['episode']==8
        for role,state in last['agents'].items():
            for part in ('actor','critic'):assert w.base.tensor_signature(state[part])!=init[f'{role}_{part}']
        cal=w.read(path/w.read(path/'selection.json')['refs']['selected']['path']/'caliber.json')
        assert cal['GAE_LAMBDA']==w.CELLS[cell] and cal['GAE_LAMBDA_BY_ROLE']=={r:w.CELLS[cell] for r in w.ex.ROLES}
    w.train('g099',out=w.STAGE/'preflight/resumed',stop_after=4,**opts)
    path=w.train('g099',out=w.STAGE/'preflight/resumed',**opts)
    a=w.torch.load(paths['g099']/'runtime_latest.pth',map_location='cpu',weights_only=False)
    b=w.torch.load(path/'runtime_latest.pth',map_location='cpu',weights_only=False)
    for key in ('record','dims','episode','updates','initial_signatures','norm','agents','buffers','validation_records','torch_rng','numpy_rng','python_rng'):equal(a[key],b[key])
    assert a['cycle']['rng'].getstate()==b['cycle']['rng'].getstate()
    w.config.GAE_LAMBDA=.95;w.tm.GAE_LAMBDA=.95
    previous_trace=w.legacy.prior.traced_act;w.legacy.prior.traced_act=w.base.ORIGINAL_TRACE
    try:original=w.base.legacy.driver_train('control',88110,episodes=2000,stop_after=8,out=w.STAGE/'preflight/original_reference')
    finally:w.legacy.prior.traced_act=previous_trace
    old=w.torch.load(original/'runtime_latest.pth',map_location='cpu',weights_only=False)
    baseline=w.torch.load(paths['g095']/'runtime_latest.pth',map_location='cpu',weights_only=False)
    for key in ('dims','episode','updates','norm','agents','buffers','torch_rng','numpy_rng'):equal(baseline[key],old[key])
    assert baseline['cycle']['rng'].getstate()==old['cycle']['rng'].getstate()
    w.legacy.prior.traced_act=w.base.light_trace
    ref=w.read(paths['g099']/'selection.json')['refs']['selected'];agents=w.load_model(paths['g099']/ref['path'],'g099')
    result=w.checked_episode(agents,dict(jnew=100,Ag=.05),88113,training=True,collect=True);checks=0
    for role,buffer in zip(w.ex.ROLES,result[2:5]):
        assert agents[role].gae_lambda==.99
        for i in range(0,len(buffer),max(1,len(buffer)//25)):
            if not buffer.policy_masks[i]:continue
            with w.torch.no_grad():
                mean,std=agents[role].actor(w.torch.as_tensor(buffer.states[i])[None]);assert bool(w.torch.all(std==1))
                raw=w.torch.as_tensor(buffer.actions[i])[None]
                lp=w.torch.distributions.Normal(mean,std).log_prob(raw).sum(-1).item()
                w.np.testing.assert_allclose(lp,buffer.log_probs[i],rtol=0,atol=1e-5)
            checks+=1
    w.verify();w.atomic(w.STAGE/'preflight_gate.json',dict(status='passed',training_episodes=40,validation_schedules=32,
        extra_sampling_schedules=1,paired_initialization_verified=True,baseline_original_prefix_bitwise_equal=True,
        resume_bitwise_equal=True,all_networks_updated=True,GAE_returns_and_lambda1_identity_verified=True,
        configured_lambda_matches_all_agents=True,unit_sigma_density_checks=checks,formal_retraining_started=False))

if __name__=='__main__':check()
