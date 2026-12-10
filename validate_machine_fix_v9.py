"""Meaningful repair gates: decoder invariants, loading, density, actual updates and exact resume."""
from pathlib import Path
import argparse,copy,json,tempfile
import machine_fix_v9 as w
np,torch,sa,tm=w.np,w.torch,w.sa,w.tm

def identical(a,b):
    if isinstance(a,torch.Tensor):assert torch.equal(a,b);return
    if isinstance(a,np.ndarray):np.testing.assert_array_equal(a,b);return
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:identical(a[k],b[k])
        return
    if isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):identical(x,y)
        return
    assert a==b,(a,b)

def unit():
    w.verify();w.prepare('tie');w.configure('nominal',dict(jnew=100))
    rng=np.random.default_rng(2026110303)
    raw=torch.from_numpy(rng.normal(size=(10000,3)).astype(np.float32))
    f=torch.tensor([[[.5,0.,1.,1.],[.5,1.,0.,0.]]]);mask=torch.ones(10000,2)
    with torch.no_grad():
        old=tm.candidate_logits('machine',raw,f,mask,1.)
        selected=tm.select_candidate_indices('machine',raw,f,mask)
        perm=1-tm.select_candidate_indices('machine',raw,f.flip(1),mask)
        assert bool(torch.all(selected==perm))
        assert bool(torch.all(old.gather(1,selected[:,None])[:,0]==old.max(-1).values))
        assert len(set(selected.tolist()))==2
        general=torch.from_numpy(rng.random((1000,5,4)).astype(np.float32));general[:,:,3]=general[:,:,2]
        r=raw[:1000];m=torch.ones(1000,5);m[:,0]=-1
        full=tm.candidate_logits('machine',r,general,m,1.)
        choice=tm.select_candidate_indices('machine',r,general,m)
        assert bool(torch.all(choice!=0))
        unique=(full==full.max(-1,keepdim=True).values).sum(-1)==1
        assert torch.equal(choice[unique],full.argmax(-1)[unique])
        try:tm.select_candidate_indices('machine',r,general,torch.zeros_like(m))
        except ValueError:pass
        else:raise AssertionError('An empty valid candidate set was accepted')
    # Check actual NumPy API against the policy decoder on physical candidates.
    env=w.CheckedEnv(seed=88001);env.reset();env.step();task=env.task_pool[0]
    ids,features=sa.machine_candidate_features(env,task)
    for row in raw[:100]:
        with torch.no_grad():idx=tm.select_candidate_indices('machine',row[None],torch.tensor(features)[None],torch.ones(1,len(ids)))
        assert sa.decode_machine_action(row.numpy(),env,task)==ids[int(idx.item())]
    # Fixed override values previously diverged between Torch and NumPy scoring.
    for ms in (0.,.25,1.):
        w.config.W_ADJ_VALUES['machine']=ms
        for row in raw[:50].numpy():
            with torch.no_grad():t=tm.candidate_logits('machine',torch.tensor(row)[None],torch.tensor(features)[None],torch.ones(1,len(ids)),1.)[0].numpy()
            n=sa.candidate_final_scores(row,features,3,'machine')
            np.testing.assert_allclose(t,n,atol=2e-6,rtol=2e-6)
    w.config.W_ADJ_VALUES['machine']=1.
    # Loading before object construction, dimension errors, and transactional failure.
    payload={role:dict(mean=np.arange(dim,dtype=float),var=np.ones(dim),count=100.,clip=7.,eps=.002)
        for role,dim in dict(task=27,machine=20,agv=25).items()}
    sa._NORMS.clear();sa.load_state_norm(payload,expected_dims=dict(task=27,machine=20,agv=25))
    assert set(sa._NORMS)==set(payload)
    before=copy.deepcopy(sa.state_norm_state_dict())
    bad=copy.deepcopy(payload);bad['machine']['var'][0]=-1
    try:sa.load_state_norm(bad)
    except ValueError:pass
    else:raise AssertionError('Negative variance accepted')
    identical(before,sa.state_norm_state_dict())
    try:sa.load_state_norm(payload,expected_dims=dict(task=28,machine=20,agv=25))
    except ValueError:pass
    else:raise AssertionError('Dimension mismatch accepted')
    # The optional mean cap is part of Actor.forward, hence both sampling and PPO
    # log-probability reconstruction see the SAME mean. Unit sigma is preserved.
    actor=tm.Actor(20,3,hidden=(128,64,64),mean_l2_cap=1.)
    with torch.no_grad():actor.net[-1].weight.zero_();actor.net[-1].bias.copy_(torch.tensor([3.,4.,2.]))
    obs=torch.from_numpy(rng.normal(size=(16,20)).astype(np.float32))
    mu,sd=actor(obs);assert bool(torch.all(sd==1))
    assert bool(torch.all(torch.linalg.vector_norm(mu,dim=-1)<=1.000001))
    with torch.no_grad():actor.net[-1].bias.mul_(4)
    mu2,sd2=actor(obs);torch.testing.assert_close(mu,mu2,rtol=0,atol=1e-7)
    dist=torch.distributions.Normal(mu,sd);action=dist.sample();lp=dist.log_prob(action).sum(-1)
    mean_again,std_again=actor(obs)
    torch.testing.assert_close(lp,torch.distributions.Normal(mean_again,std_again).log_prob(action).sum(-1))
    loss=-(mean_again*torch.tensor([1.,-1.,.5])).sum();loss.backward()
    assert all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in actor.parameters())
    assert float(actor.net[-1].bias.grad.norm())>0
    # A new saved bundle must round-trip its contract; corrupt components fail loading.
    sa._NORMS.clear();dims=sa.get_state_dims();w.prepare('tie_scale')
    agents={r:tm.PPOAgent(dims[r],sa.CAND_W_DIM[r],name=r) for r in w.ex.ROLES}
    directory=w.STAGE/'unit_temporary';directory.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        folder=Path(tmp);assert folder.resolve().is_relative_to(w.STAGE.resolve())
        w.ex.save(agents,dims,folder,w.prepare('tie_scale',agents))
        loaded=w.load_model(folder)
        assert w.config.MACHINE_TIE_POLICY=='learned_pdr' and loaded['machine'].actor.mean_l2_cap==1.
        for role in agents:identical(agents[role].actor.state_dict(),loaded[role].actor.state_dict())
        normfile=folder/'state_norm.pth';normfile.write_bytes(normfile.read_bytes()+b'corruption')
        try:w.load_model(folder)
        except ValueError:pass
        else:raise AssertionError('Mixed/corrupt checkpoint bundle accepted')
    w.prepare('tie');w.verify()
    w.atomic(w.STAGE/'unit_validation.json',dict(status='passed',tie_weights=10000,
        fixture_permutation_equivariance=True,only_maximum_ties_changed=True,
        numpy_torch_machine_selection_checks=100,nondefault_adjustment_parity_checks=150,
        norm_create_and_atomic_validation=True,bundle_integrity_checked=True,
        cap_density_and_gradient_consistency=True,actor_std=1.,source='revised source_v9'))
    print('Machine repair unit gates passed',flush=True)

def smoke(family,variant):
    from train_machine_fix_v9 import train
    seed=88003
    # Fresh seed, same paper MUC/8 reuse/512 batch; preflight models only.
    folder=train(family,variant,seed,episodes=8,validation_every=100,
        out=w.STAGE/'preflight/continuous')
    state=torch.load(folder/'runtime_latest.pth',map_location='cpu',weights_only=False)
    assert state['episode']==8 and state['updates']>0
    # Prove every actor/critic differs from the original episode-zero state.
    # runtime_previous is the committed initial state for these 8-episode smokes.
    initial=torch.load(folder/'runtime_previous.pth',map_location='cpu',weights_only=False)
    assert initial['episode']==0
    changed={role:{part:any(not torch.equal(value,initial['agents'][role][part][key])
        for key,value in source[part].items()) for part in ('actor','critic')} for role,source in state['agents'].items()}
    assert all(all(x.values()) for x in changed.values())
    actors=w.load_model(folder/'best');w.verify_checkpoint_bundle(folder/'best')
    norms=w.sa.state_norm_state_dict();assert set(norms)=={'task','machine','agv'}
    w.atomic(w.STAGE/f'smoke_{variant}_{family}.json',dict(status='passed',episodes=8,
        variant=variant,family=family,updates=state['updates'],networks_changed=changed,
        gaussian_sigma=1.,bundle_loaded=True,formal_training_episodes=0))

def recovery(variant):
    from train_machine_fix_v9 import train
    family='nominal';seed=88003
    whole=w.STAGE/'preflight/continuous'/variant/family/f'seed_{seed}'
    assert (whole/'runtime_latest.pth').exists()
    out=w.STAGE/'preflight/resumed'
    train(family,variant,seed,8,100,4,out)
    folder=train(family,variant,seed,8,100,None,out)
    a=torch.load(whole/'runtime_latest.pth',map_location='cpu',weights_only=False)
    b=torch.load(folder/'runtime_latest.pth',map_location='cpu',weights_only=False)
    for key in ('record','dims','episode','updates','best','best_ep','norm','buffers','agents','torch_rng','numpy_rng','python_rng'):
        identical(a[key],b[key])
    assert a['cycle']['index']==b['cycle']['index'] and a['cycle']['rng'].getstate()==b['cycle']['rng'].getstate()
    assert (whole/'history.jsonl').read_bytes()==(folder/'history.jsonl').read_bytes()
    w.atomic(w.STAGE/f'recovery_{variant}.json',dict(status='passed',continuous_episodes=8,
        resumed_segments=[4,4],model_optimizer_buffers_norm_and_rng_bitwise_equal=True))
    print(f'{variant} exact recovery passed',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['unit','smoke','recovery'])
    p.add_argument('--family',choices=['nominal','breakdown','rework','transport'],default='nominal')
    p.add_argument('--variant',choices=['tie','tie_scale'],default='tie');a=p.parse_args()
    if a.mode=='unit':unit()
    elif a.mode=='smoke':smoke(a.family,a.variant)
    else:recovery(a.variant)
