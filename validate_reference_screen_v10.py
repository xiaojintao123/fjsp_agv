"""Short-screen correctness gates. All public reference code is read-only."""
from pathlib import Path
from types import SimpleNamespace
import argparse,copy,json,tempfile
import reference_screen_v10 as w
np,torch,tm,sa=w.np,w.torch,w.tm,w.sa

def equal(a,b):
    if isinstance(a,torch.Tensor):assert torch.equal(a,b);return
    if isinstance(a,np.ndarray):np.testing.assert_array_equal(a,b);return
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:equal(a[k],b[k])
        return
    if isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for x,y in zip(a,b):equal(x,y)
        return
    assert a==b

def build(profile,seed=88010):
    w.prepare(profile);w.configure('nominal',dict(jnew=100));sa._NORMS.clear();dims=sa.get_state_dims();agents={}
    for index,role in enumerate(w.ex.ROLES):
        torch.manual_seed(seed+104729*(index+1));agents[role]=tm.PPOAgent(dims[role],sa.CAND_W_DIM[role],name=role)
    return agents,dims

def unit():
    w.verify();models={};rng=np.random.default_rng(2026110304)
    for profile in w.VARIANTS:
        agents,dims=build(profile);models[profile]=agents
        for role in ('task','machine','agv'):
            obs=torch.from_numpy(rng.normal(size=(10,dims[role])).astype(np.float32))
            mean,std=agents[role].actor(obs);assert bool(torch.all(std==1))
            assert bool(torch.isfinite(mean).all())
            if role=='machine':
                assert agents[role].opt_actor.param_groups[0]['eps']==w.config.MACHINE_ADAM_EPS
                if profile!='baseline':
                    last=agents[role].actor.net[-1]
                    torch.testing.assert_close(last.weight@last.weight.T,torch.eye(3)*.0001,atol=1e-9,rtol=1e-4)
                    assert bool(torch.all(last.bias==0))
        if profile=='reference_tanh':assert sum(isinstance(x,torch.nn.Tanh) for x in agents['machine'].actor.net)==3
    for profile in w.VARIANTS:
        for role in ('task','agv'):
            equal(models[profile][role].actor.state_dict(),models['baseline'][role].actor.state_dict())
            equal(models[profile][role].critic.state_dict(),models['baseline'][role].critic.state_dict())
    # Same convention as official MAPPO: inactive observations cannot influence
    # the active machine actions' centering/scaling.
    mask=torch.tensor([1.,1.,0.,0.]);a=torch.tensor([2.,6.,-1000.,9000.]);b=a.clone();b[2:]=torch.tensor([1e8,-1e9])
    x=tm.standardize_advantages(a,mask,True);y=tm.standardize_advantages(b,mask,True)
    torch.testing.assert_close(x,y);assert bool(torch.all(x[2:]==0))
    expected=(np.array([2.,6.])-4)/(2+1e-5)
    np.testing.assert_allclose(x[:2].numpy(),expected,atol=1e-7)
    # Reject the suspected order bug: signed unavailable rows DO participate
    # in normalization under the already-correct after-priority convention.
    w.prepare('baseline');w.configure('nominal',dict(jnew=100))
    env=SimpleNamespace(task_pool=[{'id':i} for i in range(4)],cfg=SimpleNamespace(TASK_ASSIGN_ONE_INFLIGHT=False,DECODE_FILTER_ORDER='after_priority'),
        task_schedulable=lambda t:t['id']<2)
    signed=sa.task_candidate_mask(env);np.testing.assert_array_equal(signed,[1,1,-1,-1])
    feats=np.array([[.9]*5+[.85],[1.]*5+[.8],[0.]*5+[1.],[.5]*5+[0.]],dtype=np.float32)
    with torch.no_grad():scores=tm.candidate_logits('task',torch.zeros(1,5),torch.tensor(feats)[None],torch.tensor(signed)[None],1.)[0].numpy()
    assert int(scores.argmax())==0
    np.testing.assert_allclose(scores[:2],sa.candidate_final_scores(np.zeros(5),feats,5,'task')[:2],atol=1e-6)
    # Exact old-model baseline replays use the full original learned AGV.
    golden=[]
    for family in ('nominal','breakdown'):
        original=w.read(w.V8/'results'/family/'results.json');case=original['cases'][0];seed=original['test_seeds'][0]
        w.configure(family,case);agents=w.load_model(w.V8/'results'/family/'seed_50/best')
        r=w.checked_episode(agents,family,case,seed)
        expected=original['model_ttc_repeats'][0][0][0]
        np.testing.assert_allclose(r[0],expected,atol=1e-7,rtol=0);golden.append(dict(family=family,ttc=r[0]))
    # Check profile-specific activation, optim settings and mean-cap contracts survive saving/loading.
    tmpbase=w.STAGE/'unit_temporary';tmpbase.mkdir(exist_ok=True)
    for profile in w.VARIANTS:
        agents,dims=build(profile)
        with tempfile.TemporaryDirectory(dir=tmpbase) as tmp:
            folder=Path(tmp);assert folder.resolve().is_relative_to(w.STAGE.resolve())
            w.ex.save(agents,dims,folder,w.prepare(profile,agents));loaded=w.load_model(folder)
            assert w.config.OPT_PROFILE==profile
            for role in agents:
                obs=torch.from_numpy(rng.normal(size=(4,dims[role])).astype(np.float32))
                torch.testing.assert_close(agents[role].actor(obs)[0],loaded[role].actor(obs)[0],rtol=0,atol=0)
                equal(agents[role].critic.state_dict(),loaded[role].critic.state_dict())
    w.verify();w.atomic(w.STAGE/'unit_validation.json',dict(status='passed',profiles=list(w.VARIANTS),
        fixed_gaussian_sigma=1.,task_agv_initialization_paired=True,active_advantage_mask_reference_checked=True,
        signed_task_mask_order_already_correct=True,source9_parity_replays=golden,
        profile_contract_roundtrips=4,reference_training_code_executed=False))
    print('Reference screen unit validation passed',flush=True)

def smoke(profile,family):
    from train_reference_screen_v10 import train
    folder=train(family,profile,88010,episodes=8,validation_every=64,out=w.STAGE/'preflight/continuous')
    last=torch.load(folder/'runtime_latest.pth',map_location='cpu',weights_only=False)
    first=torch.load(folder/'runtime_previous.pth',map_location='cpu',weights_only=False)
    assert last['episode']==8 and first['episode']==0 and last['updates']>0
    changes={role:{part:any(not torch.equal(value,first['agents'][role][part][key]) for key,value in state[part].items())
        for part in ('actor','critic')} for role,state in last['agents'].items()}
    assert all(all(v.values()) for v in changes.values())
    agents=w.load_model(folder/'best');torch.manual_seed(88011);np.random.seed(88011)
    r=w.checked_episode(agents,family,dict(jnew=100),88011,training=True,collect=True);checks=0
    for role,b in zip(w.ex.ROLES,r[2:5]):
        for i in range(0,len(b),max(1,len(b)//32)):
            if not b.policy_masks[i]:continue
            with torch.no_grad():
                mean,std=agents[role].actor(torch.as_tensor(b.states[i])[None]);assert bool(torch.all(std==1))
                raw=torch.as_tensor(b.actions[i])[None]
                lp=torch.distributions.Normal(mean,std).log_prob(raw).sum(-1).item()
                np.testing.assert_allclose(lp,b.log_probs[i],rtol=0,atol=1e-5)
                f,m=agents[role]._feats_tensor(b.cands[i],b.cand_masks[i])
                assert int(tm.select_candidate_indices(role,raw,f,m).item())==b.act_idx[i]
            checks+=1
    w.verify();w.atomic(w.STAGE/f'smoke_{profile}_{family}.json',dict(status='passed',episodes=8,updates=last['updates'],
        all_networks_changed=changes,sampling_reconstruction_checks=checks,sampling_schedules=1,formal_training=False))

def recovery():
    from train_reference_screen_v10 import train
    profile='reference_explore';family='nominal';out=w.STAGE/'preflight/resumed'
    train(family,profile,88010,episodes=8,validation_every=64,stop_after=4,out=out)
    resumed=train(family,profile,88010,episodes=8,validation_every=64,out=out)
    continuous=w.STAGE/'preflight/continuous'/profile/family/'seed_88010'
    a=torch.load(continuous/'runtime_latest.pth',map_location='cpu',weights_only=False)
    b=torch.load(resumed/'runtime_latest.pth',map_location='cpu',weights_only=False)
    for key in ('record','dims','episode','updates','best','best_ep','norm','buffers','agents','torch_rng','numpy_rng','python_rng'):equal(a[key],b[key])
    assert a['cycle']['rng'].getstate()==b['cycle']['rng'].getstate()
    w.atomic(w.STAGE/'recovery_validation.json',dict(status='passed',continuous=8,resumed=[4,4],state_bitwise_equal=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['unit','smoke','recovery'])
    p.add_argument('--profile',choices=w.VARIANTS,default='reference_explore')
    p.add_argument('--family',choices=['nominal','breakdown'],default='nominal');a=p.parse_args()
    if a.mode=='unit':unit()
    elif a.mode=='smoke':smoke(a.profile,a.family)
    else:recovery()
