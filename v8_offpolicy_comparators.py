"""Explicit local Park/DDPG and Li/HDQN adaptations on the frozen v8 simulator."""
from pathlib import Path
import argparse,copy,hashlib,json,math,os,random,time
import numpy as np
import torch
from torch import nn
import diagnose_v8_breakdown_ms as d
from v8_published_gp import GP
from paper_v5_protocol import ProblemCycle,test_cases

ROOT=d.ROOT;STAGE=d.STAGE;ROLES=('task','machine','agv');DIMS=(27,20,25);ACTION_DIMS=(6,3,3)
SOURCE_HASH=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
DEFAULT=dict(capacity=100000,batch=512,warmup=6400,update_every=4,gamma=.99,tau=.005,
    reward_scale=1000.,actor_lr=1e-4,critic_lr=1e-3,q_lr=1e-4,noise=.1,per_alpha=.6,per_beta0=.4)

def ensure_norms(method):
    for role,dim in zip(ROLES,DIMS):
        if method=='Park' or role=='task':d.sa.get_norm(role,dim)

def restore_norms(values):
    # Frozen load_state_norm restores existing objects only.
    for role,state in values.items():d.sa.get_norm(role,len(state['mean']))
    d.sa.load_state_norm(values)

def mlp(inp,out,final=None):
    layers=[]
    for width in (128,64,64):layers.extend([nn.Linear(inp,width),nn.ReLU()]);inp=width
    layers.append(nn.Linear(inp,out))
    if final:layers.append(final())
    return nn.Sequential(*layers)

def soft_update(target,online,tau):
    with torch.no_grad():
        for t,p in zip(target.parameters(),online.parameters()):t.lerp_(p,tau)

def double_targets(rewards,dones,next_online,next_target,gamma):
    action=next_online.argmax(dim=-1,keepdim=True)
    return rewards+gamma*(1-dones)*next_target.gather(1,action).squeeze(1)

class Replay:
    def __init__(self,kind,cfg):
        self.kind=kind;self.capacity=cfg['capacity'];self.size=0;self.position=0
        shapes=({'obs':(72,),'next_obs':(72,),'action':(12,),'active':(3,), 'next_active':(3,)} if kind=='Park'
                else {'obs':(27,),'next_obs':(27,),'action':()})
        shapes.update(reward=(),done=())
        self.data={k:np.zeros((self.capacity,*shape),dtype=np.int64 if k=='action' and kind=='Li' else np.float32) for k,shape in shapes.items()}
        self.priorities=np.zeros(self.capacity,dtype=np.float64)
    def add(self,row):
        p=self.position
        for key,value in row.items():self.data[key][p]=value
        self.priorities[p]=max(float(self.priorities[:self.size].max()) if self.size else 1.,1e-6)
        self.position=(p+1)%self.capacity;self.size=min(self.size+1,self.capacity)
    def sample(self,rng,batch,alpha,beta):
        if self.kind=='Li':
            prob=np.maximum(self.priorities[:self.size],1e-6)**alpha;prob/=prob.sum()
            ids=rng.choice(self.size,batch,replace=True,p=prob)
            w=(self.size*prob[ids])**(-beta);w/=w.max()
        else:ids=rng.integers(self.size,size=batch);w=np.ones(batch)
        return {k:torch.from_numpy(v[ids]) for k,v in self.data.items()},ids,torch.tensor(w,dtype=torch.float32)
    def state(self):
        return dict(size=self.size,position=self.position,data={k:v[:self.size].copy() for k,v in self.data.items()},priorities=self.priorities[:self.size].copy())
    def load(self,state):
        self.size=state['size'];self.position=state['position']
        for k,v in state['data'].items():self.data[k][:self.size]=v
        self.priorities[:self.size]=state['priorities']

class Learner:
    def __init__(self,method,seed,cfg=None):
        self.method=method;self.cfg=dict(DEFAULT,**(cfg or {}));self.rng=np.random.default_rng(seed+98100)
        self.replay=Replay(method,self.cfg);self.steps=0;self.updates=0
        if method=='Park':
            self.actors=nn.ModuleList([mlp(o,a,nn.Sigmoid) for o,a in zip(DIMS,ACTION_DIMS)])
            self.target_actors=copy.deepcopy(self.actors);self.critic=mlp(39,1);self.target_critic=copy.deepcopy(self.critic)
            self.actor_opt=torch.optim.Adam(self.actors.parameters(),lr=self.cfg['actor_lr'])
            self.critic_opt=torch.optim.Adam(self.critic.parameters(),lr=self.cfg['critic_lr'])
        else:
            self.q=mlp(27,4);self.target_q=copy.deepcopy(self.q)
            self.q_opt=torch.optim.Adam(self.q.parameters(),lr=self.cfg['q_lr'])
    def infer(self,obs,training,progress=0.):
        if self.method=='Li':
            epsilon=max(.05,1.-.95*min(progress*2,1.))
            if training and self.rng.random()<epsilon:return int(self.rng.integers(4))
            with torch.no_grad():return int(self.q(torch.from_numpy(obs).unsqueeze(0)).argmax(-1).item())
        actions=[]
        with torch.no_grad():
            for actor,part in zip(self.actors,np.split(obs,np.cumsum(DIMS)[:-1])):
                query=actor(torch.from_numpy(part).unsqueeze(0))[0].numpy()
                if training:query=np.clip(query+self.rng.normal(0,self.cfg['noise'],query.shape),0,1)
                actions.append(query.astype(np.float32))
        return np.concatenate(actions)
    def remember(self,row,progress):
        self.replay.add(row);self.steps+=1
        if self.replay.size>=self.cfg['warmup'] and self.steps%self.cfg['update_every']==0:self.update(progress)
    def update(self,progress=0.):
        c=self.cfg;beta=c['per_beta0']+(1-c['per_beta0'])*min(progress,1.)
        b,ids,weights=self.replay.sample(self.rng,c['batch'],c['per_alpha'],beta)
        if self.method=='Li':
            with torch.no_grad():target=double_targets(b['reward'],b['done'],self.q(b['next_obs']),self.target_q(b['next_obs']),c['gamma'])
            prediction=self.q(b['obs']).gather(1,b['action'].unsqueeze(1)).squeeze(1)
            td=target-prediction;loss=(weights*nn.functional.smooth_l1_loss(prediction,target,reduction='none')).mean()
            self.q_opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(self.q.parameters(),1.);self.q_opt.step()
            # Repeated sampled indices use their largest observed TD error.
            priorities=np.abs(td.detach().numpy())+1e-6
            for i in np.unique(ids):self.replay.priorities[i]=float(priorities[ids==i].max())
            soft_update(self.target_q,self.q,c['tau'])
        else:
            next_parts=torch.split(b['next_obs'],DIMS,dim=1);parts=torch.split(b['obs'],DIMS,dim=1)
            with torch.no_grad():
                act=torch.cat([a(o)*b['next_active'][:,i:i+1] for i,(a,o) in enumerate(zip(self.target_actors,next_parts))],1)
                target=b['reward']+c['gamma']*(1-b['done'])*self.target_critic(torch.cat([next_parts[0],act],1)).squeeze(1)
            prediction=self.critic(torch.cat([parts[0],b['action']],1)).squeeze(1)
            loss=nn.functional.smooth_l1_loss(prediction,target)
            self.critic_opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(self.critic.parameters(),1.);self.critic_opt.step()
            for p in self.critic.parameters():p.requires_grad_(False)
            act=torch.cat([a(o)*b['active'][:,i:i+1] for i,(a,o) in enumerate(zip(self.actors,parts))],1)
            actor_loss=-self.critic(torch.cat([parts[0],act],1)).mean()
            self.actor_opt.zero_grad();actor_loss.backward();nn.utils.clip_grad_norm_(self.actors.parameters(),1.);self.actor_opt.step()
            for p in self.critic.parameters():p.requires_grad_(True)
            soft_update(self.target_actors,self.actors,c['tau']);soft_update(self.target_critic,self.critic,c['tau'])
        assert torch.isfinite(loss);self.updates+=1
    def state(self):
        names=(('actors','target_actors','critic','target_critic','actor_opt','critic_opt') if self.method=='Park' else ('q','target_q','q_opt'))
        return dict(modules={k:getattr(self,k).state_dict() for k in names},steps=self.steps,updates=self.updates,rng=self.rng.bit_generator.state)
    def load(self,state):
        for k,v in state['modules'].items():getattr(self,k).load_state_dict(v)
        self.steps=state['steps'];self.updates=state['updates'];self.rng.bit_generator.state=state['rng']

def nearest(query,features,mask=None):
    f=np.asarray(features);valid=np.ones(len(f),dtype=bool) if mask is None else np.asarray(mask)>0
    if not valid.any():raise RuntimeError('No available proto-action candidate')
    distance=np.square(f-np.asarray(query)).sum(axis=1)
    return int(np.argmin(np.where(valid,distance,np.inf)))

def park_action(learner,env,training,progress):
    gs=d.sa.get_global_state(env);ts=d.sa.build_task_state(env,gs)
    tc=d.sa.task_candidate_features(env);mask=d.sa.task_candidate_mask(env)
    with torch.no_grad():q0=learner.actors[0](torch.from_numpy(ts).unsqueeze(0))[0].numpy()
    if training:q0=np.clip(q0+learner.rng.normal(0,learner.cfg['noise'],6),0,1)
    ti=nearest(q0,tc,mask);task=env.task_pool[ti]
    ms=d.sa.build_machine_state(env,task,gs);active=task['type']=='to_machine';mid=None
    with torch.no_grad():q1=learner.actors[1](torch.from_numpy(ms).unsqueeze(0))[0].numpy()
    if active:
        if training:q1=np.clip(q1+learner.rng.normal(0,learner.cfg['noise'],3),0,1)
        mids,mc=d.sa.machine_candidate_features(env,task)
        mi=nearest(q1,mc[:,:3],[env.machine_available(i) for i in mids]);mid=mids[mi]
    else:q1=np.zeros(3,dtype=np.float32)
    avs=d.sa.build_agv_state(env,task,gs,machine_id=mid)
    with torch.no_grad():q2=learner.actors[2](torch.from_numpy(avs).unsqueeze(0))[0].numpy()
    if training:q2=np.clip(q2+learner.rng.normal(0,learner.cfg['noise'],3),0,1)
    aids,ac=d.sa.agv_candidate_features(env,task);ai=nearest(q2,ac[:,:3])
    return np.concatenate([ts,ms,avs]),np.concatenate([q0,q1,q2]).astype(np.float32),np.asarray([1.,float(active),1.],dtype=np.float32),(ti,mid,aids[ai])

def episode(learner,family,case,seed,training=False,progress=0.,repeat=0):
    d.configure(family,case);d.config.EVALUATION_FUZZY_SEED=seed+1000000*repeat
    ensure_norms(learner.method);d.sa.set_norm_training(training);env=d.TraceEnv(seed=seed);env.reset()
    prev_ewt=initial_ewt=d.tm.compute_ewt(env);prev_idle=env.cum_machine_idle_time
    env.step();previous=None;rewards=[];decisions=0
    while not env.done and decisions<20000:
        if not env._is_decision_point() or not env.task_pool:raise RuntimeError('Nonterminal simulation stall')
        if learner.method=='Park':obs,action,active,allocation=park_action(learner,env,training,progress)
        else:
            obs=d.sa.build_task_state(env);action=learner.infer(obs,training,progress)
            active=None;allocation=GP(family,action).get_action(env)
        if previous is not None and training:
            row=dict(previous,next_obs=obs.copy())
            if learner.method=='Park':row['next_active']=active.copy()
            learner.remember(row,progress)
        env.step(allocation);env.step();decisions+=1
        reward,prev_ewt,prev_idle=d.tm.compute_reward(env,prev_ewt,prev_idle);rewards.append(reward)
        previous=dict(obs=obs.copy(),action=np.array(action).copy(),reward=reward/learner.cfg['reward_scale'],done=float(env.done))
        if learner.method=='Park':previous['active']=active.copy()
        if env.done and training:
            row=dict(previous,next_obs=np.zeros_like(obs))
            if learner.method=='Park':row['next_active']=np.zeros(3,dtype=np.float32)
            learner.remember(row,progress)
    cost=env.finalize()
    assert env.done and all(j.completed and j.location=='finished' for j in env.jobs)
    independent=sum(j.weight*max(0.,j.completion_time-j.due_date) for j in env.jobs)
    np.testing.assert_allclose(cost,independent,rtol=0,atol=1e-7)
    expected=initial_ewt-d.tm.compute_ewt(env)-10*env.cum_machine_idle_time/len(env.machines)
    np.testing.assert_allclose(sum(rewards),expected,rtol=1e-8,atol=1e-5)
    return dict(ttc=cost,decisions=decisions,done=True,fingerprint=env.signature,stored_jobs=0,
        reward_total=float(sum(rewards)),reward_expected=expected)

def specification(method,family,seed,episodes,cfg):
    return dict(method=method,family=family,seed=seed,episodes=episodes,source_hash=SOURCE_HASH,
        v8_hash=d.runner.ex.core_hash(),parameters=cfg,local_definitions=True,
        state='v8 observations, running Z-score fitted on training only; normalized observations stored in replay',
        Park=dict(algorithm='three-actor cooperative DDPG, one centralized critic',proto_dims=ACTION_DIMS,
            task_candidates='5 normalized PDR priorities plus SEAT feature',machine_agv_candidates='3 normalized PDR priorities',
            decoding='nearest unweighted Euclidean candidate; no fixed 5/1/5 adjustment',critic='normalized task observation plus 12-dimensional joint proto-action',
            inactive_machine='zero proto-action, actor gradient masked; next local observations are those of the recorded sequential decision') if method=='Park' else None,
        Li=dict(algorithm='HDQN: Double Q targets, proportional prioritized replay, soft target updates',
            actions='four published GP expressions for the family, declared normalized priority terminal interpretation',
            resources='SCTM/SCTA',epsilon='1 to .05 linearly over first half of training') if method=='Li' else None,
        reward='same alpha=10 EWT difference and machine-idle penalty as v8, divided by fixed 1000 for numerical scale',
        problem_refresh='after >=6400 new transitions, at episode boundary',validation_every=100,test_used_for_selection=False)

def atomic_torch(path,value,rotate=False):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as stream:torch.save(value,stream);stream.flush();os.fsync(stream.fileno())
    if rotate and path.exists():os.replace(path,path.with_name('runtime_previous.pth'))
    os.replace(tmp,path)

def train(method,family,seed=50,episodes=2000,out=None,stop_after=None,cfg=None,validation_every=100):
    d.runner.ex.prepare();torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    c=dict(DEFAULT,**(cfg or {}));spec=specification(method,family,seed,episodes,c)
    dest=Path(out or STAGE/'comparison')/method/family/f'seed_{seed}';fresh=not dest.exists();dest.mkdir(parents=True,exist_ok=True)
    cycle=ProblemCycle(family,seed);learner=Learner(method,seed,c);d.sa._NORMS.clear()
    first=0;best=math.inf;best_ep=None;elapsed=0.;refresh_steps=0
    if not fresh:
        saved=None
        for p in (dest/'runtime_latest.pth',dest/'runtime_previous.pth'):
            try:saved=torch.load(p,map_location='cpu',weights_only=False);break
            except (OSError,EOFError,RuntimeError,ValueError):continue
        if saved is None:raise RuntimeError('No complete runtime state; refuse approximate resume')
        assert saved['spec']==spec
        first=saved['episode'];best=saved['best'];best_ep=saved['best_ep'];elapsed=saved['elapsed'];refresh_steps=saved['refresh_steps']
        learner.load(saved['learner']);learner.replay.load(saved['replay']);restore_norms(saved['norm'])
        cycle.__dict__.clear();cycle.__dict__.update(saved['cycle'])
        torch.set_rng_state(saved['torch_rng']);np.random.set_state(saved['numpy_rng']);random.setstate(saved['python_rng'])
        for name in ('history.jsonl','validation.jsonl'):
            p=dest/name
            if p.exists():p.write_text(''.join(line+'\n' for line in p.read_text(encoding='utf8').splitlines() if json.loads(line)['episode']<=first),encoding='utf8')
        if best_ep:
            saved_best=torch.load(dest/f'checkpoints/ep_{best_ep}.pth',map_location='cpu',weights_only=False)
            atomic_torch(dest/'best.pth',saved_best)
    else:d.atomic(dest/'protocol.json',spec)
    started=time.time()
    def snapshot(ep):
        atomic_torch(dest/'runtime_latest.pth',dict(spec=spec,episode=ep,best=best,best_ep=best_ep,
            elapsed=elapsed+time.time()-started,refresh_steps=refresh_steps,cycle=vars(cycle),learner=learner.state(),
            replay=learner.replay.state(),norm=d.sa.state_norm_state_dict(),torch_rng=torch.get_rng_state(),
            numpy_rng=np.random.get_state(),python_rng=random.getstate()),rotate=True)
    if fresh:snapshot(0)
    cases=([dict(jnew=j,DDTH=1.5,U=.9) for j in (100,150,200)] if family=='nominal' else test_cases(family))
    try:
        for ep in range(first,episodes):
            problem=dict(index=cycle.index,seed=cycle.problem_seed,case=dict(cycle.case))
            row=episode(learner,family,cycle.case,cycle.problem_seed,training=True,progress=ep/max(episodes-1,1))
            refresh_steps+=row['decisions']
            if refresh_steps>=6400:cycle.after_update();refresh_steps=0
            entry=dict(episode=ep+1,ttc=row['ttc'],decisions=row['decisions'],done=True,updates=learner.updates,problem=problem,seconds=elapsed+time.time()-started)
            with (dest/'history.jsonl').open('a',encoding='utf8') as stream:stream.write(json.dumps(entry)+'\n')
            if (ep+1)%validation_every==0 or ep+1==episodes:
                values=[[episode(learner,family,case,sd)['ttc'] for sd in range(61000,61005)] for case in cases]
                score=float(np.mean(values));vr=dict(episode=ep+1,mean_ttc=score,case_mean_ttc=np.mean(values,axis=1).tolist(),ttc=values,cases=cases)
                with (dest/'validation.jsonl').open('a',encoding='utf8') as stream:stream.write(json.dumps(vr)+'\n')
                checkpoint=dict(spec=spec,episode=ep+1,learner=learner.state(),norm=d.sa.state_norm_state_dict())
                atomic_torch(dest/f'checkpoints/ep_{ep+1}.pth',checkpoint)
                if score<best:best=score;best_ep=ep+1;atomic_torch(dest/'best.pth',checkpoint)
                print(f'{method} {family} ep={ep+1}/{episodes} val={score:.2f} best={best:.2f}',flush=True)
            elif (ep+1)%10==0:print(f'{method} {family} ep={ep+1}/{episodes} updates={learner.updates}',flush=True)
            if (ep+1)%10==0 or (ep+1)%validation_every==0 or ep+1==episodes or ep+1==stop_after:snapshot(ep+1)
            d.atomic(dest/'progress.json',dict(status='training',episode=ep+1,total=episodes,updates=learner.updates,best_episode=best_ep,best_validation_ttc=best if math.isfinite(best) else None,recoverable=True))
            if ep+1==stop_after and ep+1<episodes:return
        atomic_torch(dest/'last.pth',dict(spec=spec,episode=episodes,learner=learner.state(),norm=d.sa.state_norm_state_dict()))
        d.atomic(dest/'progress.json',dict(status='complete',episode=episodes,total=episodes,updates=learner.updates,best_episode=best_ep,best_validation_ttc=best,recoverable=True))
    except Exception as error:
        d.atomic(dest/'progress.json',dict(status='failed',episode=first,total=episodes,error=str(error),recoverable=True));raise

def preflight(method):
    d.runner.ex.prepare();torch.manual_seed(37);np.random.seed(37)
    assert nearest([.1,.2],[[.1,.2],[.2,.3]],[0,1])==1
    assert nearest([.5,.5],[[0,0],[1,1]])==0
    online=torch.tensor([[0.,4.],[3.,1.]]);target=torch.tensor([[99.,2.],[7.,20.]])
    actual=double_targets(torch.tensor([1.,2.]),torch.tensor([1.,0.]),online,target,.9)
    torch.testing.assert_close(actual,torch.tensor([1.,8.3]))
    t=nn.Linear(1,1);o=nn.Linear(1,1)
    with torch.no_grad():
        for p in t.parameters():p.zero_()
        for p in o.parameters():p.fill_(10)
    soft_update(t,o,.2);assert all(torch.allclose(p,torch.full_like(p,2.)) for p in t.parameters())
    cfg=dict(capacity=2000,batch=64,warmup=128,update_every=16)
    learner=Learner(method,37,cfg)
    before=copy.deepcopy(learner.state()['modules']);d.sa._NORMS.clear();rows=[]
    for family in ('nominal','breakdown','rework','transport'):
        row=episode(learner,family,dict(jnew=100),88111+len(rows),True,.1)
        rows.append(dict(family=family,ttc=row['ttc'],decisions=row['decisions'],done=True))
        print(f'{method} preflight {family} done, updates={learner.updates}',flush=True)
    changed={name:any(not torch.equal(v,before[name][k]) for k,v in module.items()) for name,module in learner.state()['modules'].items() if name in ('actors','critic','q','target_q','target_actors','target_critic')}
    assert all(changed.values()) and learner.updates>0
    if method=='Li':
        learner.replay.priorities[:learner.replay.size]=1.;learner.replay.priorities[0]=100.
        _,indices,weights=learner.replay.sample(np.random.default_rng(50),20000,.6,.4)
        assert (indices==0).sum()>70 and torch.isfinite(weights).all()
    d.atomic(STAGE/f'{method.lower()}_preflight.json',dict(status='passed',source_hash=SOURCE_HASH,
        four_complete_families=rows,updates=learner.updates,networks_changed=changed,
        nearest_invalid_and_tie_checks=True,double_q_terminal_target_check=True,soft_target_numeric_check=True,
        preflight_config_overrides=cfg,formal_default=DEFAULT))

def load(method,family,path):
    saved=torch.load(path,map_location='cpu',weights_only=False)
    assert saved['spec']['source_hash']==SOURCE_HASH and saved['spec']['method']==method and saved['spec']['family']==family
    learner=Learner(method,saved['spec']['seed'],saved['spec']['parameters']);learner.load(saved['learner'])
    restore_norms(saved['norm']);d.sa.set_norm_training(False)
    return learner,saved

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['preflight','train']);p.add_argument('--method',choices=['Park','Li'],required=True)
    p.add_argument('--family',choices=['nominal','breakdown','rework','transport'],default='nominal');p.add_argument('--seed',type=int,default=50)
    p.add_argument('--episodes',type=int,default=2000);p.add_argument('--out',type=Path);a=p.parse_args()
    if a.mode=='preflight':preflight(a.method)
    else:
        assert d.read(STAGE/f'{a.method.lower()}_preflight.json')['source_hash']==SOURCE_HASH
        assert d.read(STAGE/f'{a.method.lower()}_recovery_validation.json')['status']=='passed'
        train(a.method,a.family,a.seed,a.episodes,a.out)
