"""Verify the learner is unchanged and rolling resume is exact."""
import hashlib
import paired_lei_common_v16 as c
import train_paired_lei_v16 as d

def equal(a,b):
    if isinstance(a,d.torch.Tensor):assert d.torch.equal(a,b);return
    if isinstance(a,d.np.ndarray):d.np.testing.assert_array_equal(a,b);return
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:equal(a[k],b[k])
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for x,y in zip(a,b):equal(x,y)
    else:assert a==b

def tensor_hash(state):
    h=hashlib.sha256()
    for name,t in state.items():h.update(name.encode());h.update(t.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def check():
    c.verify();cfg=d.config
    assert cfg.NET_HIDDEN==[128,64,64] and cfg.MEMORY_SIZE==6400 and cfg.BATCH_SIZE==512 and cfg.UPDATE_EPOCHS==8
    assert cfg.GAMMA==.99 and cfg.ALPHA_IDLE==10.
    fixture=[dict(episode=e,mean_ttc=v) for e,v in ((100,1.),(1500,2.),(1600,2.),(2000,3.))]
    refs=c.choose(fixture,1500,2000);assert refs['selected']['episode']==1500 and refs['final']['episode']==2000
    options=dict(seed=88072,total=8,every=4,start=4,cases=[dict(jnew=100,Ag=.025),dict(jnew=100,Ag=.05)],seeds=[88073,88074])
    path=d.train(out=c.STAGE/'preflight/continuous',**options)
    d.train(out=c.STAGE/'preflight/resumed',stop_after=4,**options)
    restored=d.train(out=c.STAGE/'preflight/resumed',**options)
    a=d.torch.load(path/'runtime_latest.pth',map_location='cpu',weights_only=False)
    b=d.torch.load(restored/'runtime_latest.pth',map_location='cpu',weights_only=False)
    for k in ('record','dims','episode','updates','initial_signatures','norm','agents','buffers','validation_records','torch_rng','numpy_rng','python_rng'):equal(a[k],b[k])
    assert a['cycle']['rng'].getstate()==b['cycle']['rng'].getstate()
    assert a['updates']>0 and a['episode']==8
    for role,s in a['agents'].items():
        for part in ('actor','critic'):
            changed=tensor_hash(s[part])!=a['initial_signatures'][f'{role}_{part}']
            assert changed if role!='agv' else not changed
    import v8_lei_train as legacy
    refbase=c.STAGE/'preflight/original_reference'
    legacy.train(88072,refbase,episodes=2000,validation_every=100,stop_after=8,family='breakdown')
    old=d.torch.load(refbase/'breakdown/seed_88072/runtime_latest.pth',map_location='cpu',weights_only=False)
    for k in ('dims','episode','updates','norm','agents','buffers','torch_rng','numpy_rng'):equal(a[k],old[k])
    assert a['cycle']['rng'].getstate()==old['cycle']['rng'].getstate()
    import evaluate_drl_comparison_v8 as ev
    ref=c.read(path/'selection.json')['refs']['selected'];folder=path/ref['path'];c.verify_bundle(folder)
    _,agents,_=ev.load_ppo('Lei',folder)
    result=d.episode(agents,dict(jnew=100,Ag=.05),88075,training=True,collect=True);checks=0
    for role,buffer in zip(d.ex.ROLES,result[2:6]):
        if role=='agv':continue
        for i in range(0,len(buffer),max(1,len(buffer)//25)):
            if not buffer.policy_masks[i]:continue
            with d.torch.no_grad():
                raw,_=agents[role].actor(d.torch.as_tensor(buffer.states[i])[None]);f,m=agents[role]._feats_tensor(buffer.cands[i],buffer.cand_masks[i])
                lp=d.torch.distributions.Categorical(logits=d.w.logits(role,raw,f,m,1.)).log_prob(d.torch.tensor([buffer.act_idx[i]])).item()
                d.np.testing.assert_allclose(lp,buffer.log_probs[i],rtol=0,atol=1e-5)
            checks+=1
    c.verify();c.atomic(c.STAGE/'preflight_gate.json',dict(status='passed',training_episodes=24,validation_schedules=16,
        extra_sampling_schedules=1,original_2000_horizon_prefix_bitwise_equal=True,resume_bitwise_equal=True,
        three_learned_actors_and_critics_updated=True,fixed_agv_unchanged=True,density_reconstruction_checks=checks,
        plan_sha256=c.sha(c.STAGE/'plan.json')))

if __name__=='__main__':check()
