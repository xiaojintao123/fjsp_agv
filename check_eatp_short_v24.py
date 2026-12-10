"""Fresh initialization, exact restart, old-control parity, semantic wiring."""
from types import SimpleNamespace
import eatp_short_v24 as w
from check_fault_factorial_v11 import equal


def check():
    w.verify();paths={};initial=None
    opts=dict(seed=88110,total=8,every=4,start=4,
              cases=[dict(jnew=100,Ag=.025),dict(jnew=100,Ag=.05)],seeds=[88521,88522])
    for cell in w.CELLS:
        path=w.train(cell,out=w.STAGE/'preflight/continuous',**opts);paths[cell]=path
        before=w.read(path/'initial_parameters.json')['signatures']
        if initial is None:initial=before
        else:assert initial==before
        state=w.torch.load(path/'runtime_latest.pth',map_location='cpu',weights_only=False)
        assert state['updates']>0 and state['episode']==8
        for role,part in state['agents'].items():
            for name in ('actor','critic'):
                assert w.base.tensor_signature(part[name])!=before[f'{role}_{name}']
        ref=w.read(path/'selection.json')['refs']['selected'];cal=w.read(path/ref['path']/'caliber.json')
        assert cal['EATP_SEMANTIC']==cell
        assert cal['EATP_INDEX_MODE']==('literal_eq6' if cell=='literal' else 'pickup_prefix')
        normal=w.torch.load(path/ref['path']/'state_norm.pth',map_location='cpu',weights_only=False)
        assert all(n['count']>0 for n in normal['norm'].values())
    w.train('pickup_prefix',out=w.STAGE/'preflight/resumed',stop_after=4,**opts)
    resumed=w.train('pickup_prefix',out=w.STAGE/'preflight/resumed',**opts)
    a=w.torch.load(paths['pickup_prefix']/'runtime_latest.pth',map_location='cpu',weights_only=False)
    b=w.torch.load(resumed/'runtime_latest.pth',map_location='cpu',weights_only=False)
    for key in ('record','dims','episode','updates','initial_signatures','norm','agents','buffers',
                'validation_records','torch_rng','numpy_rng','python_rng'):equal(a[key],b[key])
    assert a['cycle']['rng'].getstate()==b['cycle']['rng'].getstate()
    # The registered control must retain the exact old learner prefix.
    w.prepare('literal')
    previous=w.legacy.prior.traced_act;w.legacy.prior.traced_act=w.base.ORIGINAL_TRACE
    try:original=w.base.legacy.driver_train('control',88110,episodes=2000,stop_after=8,out=w.STAGE/'preflight/original_reference')
    finally:w.legacy.prior.traced_act=previous
    old=w.torch.load(original/'runtime_latest.pth',map_location='cpu',weights_only=False)
    literal=w.torch.load(paths['literal']/'runtime_latest.pth',map_location='cpu',weights_only=False)
    for key in ('dims','episode','updates','norm','agents','buffers','torch_rng','numpy_rng'):equal(literal[key],old[key])
    assert literal['cycle']['rng'].getstate()==old['cycle']['rng'].getstate()
    # Check both semantic definitions on a physically ready initial job.
    env=w.tm.ShopEnv.__new__(w.tm.ShopEnv);env.cfg=w.config;env.current_time=0.
    env.machines=[];env.agvs=[];env._attribute_cache={}
    job=SimpleNamespace(job_id=99999,completed=False,current_op_idx=0,deliveries_completed=0,
                        operations=[dict(processing_time=20.,machine_id=None)])
    tk=dict(type='to_machine',op_idx=0)
    w.prepare('literal');literal_eatp=w.sa._job_eatp(env,job,tk)
    w.prepare('pickup_prefix');prefix_eatp=w.sa._job_eatp(env,job,tk)
    assert env._task_ready(job,tk) and prefix_eatp==0 and abs(literal_eatp-(20+w.config.TLT_SEC/60))<1e-6
    ref=w.read(paths['pickup_prefix']/'selection.json')['refs']['selected']
    agents=w.load_model(paths['pickup_prefix']/ref['path'],'pickup_prefix')
    sample=w.checked_episode(agents,dict(jnew=100,Ag=.05),88523,training=True,collect=True)
    checks=0
    for role,buffer in zip(w.ex.ROLES,sample[2:5]):
        for i in range(0,len(buffer),max(1,len(buffer)//25)):
            if not buffer.policy_masks[i]:continue
            with w.torch.no_grad():
                mu,sigma=agents[role].actor(w.torch.as_tensor(buffer.states[i])[None])
                assert bool(w.torch.all(sigma==1))
                lp=w.torch.distributions.Normal(mu,sigma).log_prob(w.torch.as_tensor(buffer.actions[i])[None]).sum(-1).item()
            w.np.testing.assert_allclose(lp,buffer.log_probs[i],atol=1e-5,rtol=0);checks+=1
    w.verify()
    w.atomic(w.STAGE/'preflight_gate.json',dict(status='passed',training_episodes=32,validation_schedules=24,
        extra_sampling_schedules=1,paired_initialization_verified=True,resume_bitwise_equal=True,
        literal_old_training_prefix_bitwise_equal=True,all_actors_and_critics_updated=True,
        saved_caliber_semantic_correct=True,fresh_normalizers_trained_independently=True,
        semantic_boundary_check=dict(ready=True,literal=literal_eatp,prefix=prefix_eatp),
        unit_Gaussian_density_checks=checks,EATP_channel_checks=sample[-1]['EATP_channel_checks']))
    print('v24 preflight passed',flush=True)


if __name__=='__main__':check()
