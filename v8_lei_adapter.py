"""Target-paper Lei structure: MAPPO admission controller + direct candidates.

Local choices: high decisions at joint dispatch points, release all stored jobs,
forced release when simulation has no other work, learned shared candidate
encoders, fixed SCTA AGVs, common alpha=10 reward and 31-feature critics.
"""
from pathlib import Path
import hashlib,math
import numpy as np
import torch
from torch import nn
import diagnose_v8_breakdown_ms as d
ex=d.runner.ex;tm=d.tm;sa=d.sa;config=d.config
BASE_AGENT=tm.PPOAgent
ADAPTER_HASH=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
AGENTS={}
DEFINITION=dict(high_actions=['store','release_all'],high_timing='one high action before each joint resource allocation',
    holding='only first tasks of newly arrived jobs; 20 initial jobs are released normally',
    forced_release='when no released unfinished job remains and stored jobs exist, including in failure scenarios',
    low_actions='categorical selection from every valid task/machine using learned candidate encoders',
    candidate_inputs=dict(task='five normalized priorities plus SEAT attribute',machine='three normalized PDR priorities'),
    agv='fixed SCTA',critic='31 normalized global features: SF1-SF4 plus holding count, mean EWT, mean/max holding age',
    reward='shared original alpha=10 reward for the entire high+low joint transition',
    categorical_temperature=1.,local_definitions=True)

class HoldingEnv(d.TraceEnv):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw);self.held=[];self.admission_wait=0.;self.stored_arrivals=0
    def _release_next_task(self,job):
        if job.job_id>=self.cfg.INITIAL_JOBS and job.tasks_released==0:
            if job not in self.held:self.held.append(job);self.stored_arrivals+=1
            return
        super()._release_next_task(job)
    def _is_decision_point(self):
        if super()._is_decision_point():return True
        # Idle-machine failure events can continue forever. Give the high-level
        # controller a forced release point instead of waiting for no event.
        return bool(getattr(self,'held',[])) and not any(
            not j.completed and j.tasks_released>0 for j in self.jobs)
    def release_held(self):
        jobs=self.held;self.held=[]
        for job in jobs:
            assert job.tasks_released==0 and not any(t['job'] is job for t in self.task_pool)
            self.admission_wait+=max(0.,self.current_time-job.arrival_time)
            super()._release_next_task(job)
        return len(jobs)

def high_state(env):
    raw=np.concatenate([sa.get_global_state(env),np.asarray(sa._job_pool_stats(env),dtype=np.float32)])
    waits=[max(0.,env.current_time-j.arrival_time) for j in env.held]
    ewt=[sa._job_ewt(env,j) for j in env.held]
    extra=[len(env.held),float(np.mean(ewt)) if ewt else 0.,float(np.mean(waits)) if waits else 0.,max(waits,default=0.)]
    state=np.concatenate([raw,np.asarray(extra,dtype=np.float32)])
    return sa.get_norm('high',31)(state)

class CandidateActor(nn.Module):
    def __init__(self,obs_dim,feat_dim):
        super().__init__();layers=[];n=obs_dim
        for width in (128,64,64):layers.extend([nn.Linear(n,width),nn.ReLU()]);n=width
        layers.append(nn.Linear(n,32));self.net=nn.Sequential(*layers)
        self.embed=nn.Sequential(nn.Linear(feat_dim,32),nn.Tanh(),nn.Linear(32,32))
    def forward(self,x):
        query=self.net(x);return query,torch.ones_like(query)

def logits(role,raw,feats,mask,scale):
    if role=='high':scores=raw
    else:scores=(AGENTS[role].actor.embed(feats)*raw.unsqueeze(1)).sum(-1)/math.sqrt(32)
    return (scores*scale).masked_fill(mask<=0,tm.MASKNEG)

class LeiAgent(BASE_AGENT):
    def __init__(self,state_dim,action_dim,device='cpu',name='task'):
        width=2 if name=='high' else 3 if name=='agv' else 32
        super().__init__(state_dim,width,device,name,critic_state_dim=31)
        self.action_dist='categorical';self.logit_scale=1.
        if name in ('task','machine'):
            self.actor=CandidateActor(state_dim,6 if name=='task' else 3).to(device)
            self.opt_actor=torch.optim.Adam(self.actor.parameters(),lr=tm.LR_ACTOR)
        AGENTS[name]=self
    def act(self,state,feats,deterministic=False,mask=None,critic_state=None):
        if self.name!='agv':return super().act(state,feats,deterministic,mask,critic_state)
        index=int(np.argmax(np.asarray(feats)[:,1]));action=np.array([0.,1.,0.],dtype=np.float32)
        return action,index,0.,self.value_only(critic_state)
    def update(self,buffer):
        if self.name=='agv':return dict(fixed_vehicle_rule='SCTA',actor_updated=False)
        return super().update(buffer)

def collect_episode(task_agent,machine_agent,agv_agent,seed=0,training=True,collect=True):
    agents=dict(task=task_agent,machine=machine_agent,agv=agv_agent,high=AGENTS['high'])
    env=HoldingEnv(seed=seed);env.reset();buffers={k:tm.RolloutBuffer() for k in agents}
    prev_ewt=initial_ewt=tm.compute_ewt(env);prev_idle=env.cum_machine_idle_time
    env.step();decisions=0;rewards=[];counts=dict(store=0,release=0,forced_release=0,high_active=0)
    weights={k:[] for k in agents}
    while not env.done and decisions<20000:
        force=not env._is_decision_point() or not env.task_pool
        if force and not env.held:raise RuntimeError('Nonterminal stall unrelated to admission control')
        hs=high_state(env);critic_state=hs.copy();pending=bool(env.held)
        hm=np.array([0.,1.] if force else [1.,1.] if pending else [1.,0.],dtype=np.float32)
        hc=np.eye(2,dtype=np.float32)
        hw,hi,hlp,hv=agents['high'].act(hs,hc,deterministic=not training,mask=hm,critic_state=critic_state)
        hactive=float(pending and not force);counts['high_active']+=int(hactive)
        if hi==1:
            assert pending
            env.release_held();counts['release']+=1;counts['forced_release']+=int(force)
            if force:env.step()
        elif pending:counts['store']+=1
        if env.done or not env._is_decision_point() or not env.task_pool:raise RuntimeError('Admission release failed to restore feasible work')
        gs=sa.get_global_state(env);ts=sa.build_task_state(env,gs)
        tc=sa.task_candidate_features(env);tmask=sa.task_candidate_mask(env)
        tw,ti,tlp,tv=task_agent.act(ts,tc,deterministic=not training,mask=tmask,critic_state=critic_state)
        task=env.task_pool[ti];ms=sa.build_machine_state(env,task,gs);active=task['type']=='to_machine'
        if active:
            mids,mc=sa.machine_candidate_features(env,task);mc=mc[:,:3]
            mm=np.asarray([1. if env.machine_available(mid) else -1. for mid in mids],dtype=np.float32)
            mw,mi,mlp,mv=machine_agent.act(ms,mc,deterministic=not training,mask=mm,critic_state=critic_state)
            mid=mids[mi]
        else:
            mc=np.zeros((1,3),dtype=np.float32);mm=np.ones(1,dtype=np.float32)
            mw=np.zeros(32,dtype=np.float32);mi=0;mlp=0.;mv=machine_agent.value_only(critic_state);mid=None
        avs=sa.build_agv_state(env,task,gs,machine_id=mid);aids,ac=sa.agv_candidate_features(env,task);ac=ac[:,:3]
        aw,ai,alp,av=agv_agent.act(avs,ac,deterministic=not training,critic_state=critic_state)
        env.step((ti,mid,aids[ai]));env.step();decisions+=1
        reward,prev_ewt,prev_idle=tm.compute_reward(env,prev_ewt,prev_idle);rewards.append(reward)
        rows=dict(task=(ts,tw,tlp,tv,ti,tc,tmask,1.),machine=(ms,mw,mlp,mv,mi,mc,mm,float(active)),
                  agv=(avs,aw,alp,av,ai,ac,None,0.),high=(hs,hw,hlp,hv,hi,hc,hm,hactive))
        for role,(state,action,lp,value,idx,cand,mask,policy_mask) in rows.items():
            weights[role].append(action)
            if collect:buffers[role].add(state,action,lp,reward,value,env.done,act_idx=idx,cand=cand,cand_mask=mask,
                critic_state=np.concatenate([critic_state,agents[role].noise]),policy_mask=policy_mask)
    cost=env.finalize();assert env.done and not env.held and all(j.completed and j.location=='finished' for j in env.jobs)
    np.testing.assert_allclose(cost,sum(j.weight*max(0.,j.completion_time-j.due_date) for j in env.jobs),rtol=0,atol=1e-7)
    expected=initial_ewt-tm.compute_ewt(env)-tm.ALPHA_IDLE*env.cum_machine_idle_time/len(env.machines)
    np.testing.assert_allclose(sum(rewards),expected,rtol=1e-8,atol=1e-5)
    info=dict(ttc=cost,done=True,completed_jobs=len(env.jobs),n_jobs=len(env.jobs),reward_total=sum(rewards),reward_expected=expected,
        weights=weights,admission=counts,holding_wait=env.admission_wait,stored_arrivals=env.stored_arrivals,fingerprint=env.signature)
    return cost,decisions,buffers['task'],buffers['machine'],buffers['agv'],buffers['high'],info

def install():
    sa.CAND_FEAT_DIM.update(task=6,machine=3,agv=3,high=2)
    sa.CAND_W_DIM.update(task=32,machine=32,agv=3,high=2)
    sa.CAND_PDR_K['high']=2
    def dimensions():
        dims=dict(task=27,machine=20,agv=25,high=31)
        for role,dim in dims.items():sa.get_norm(role,dim)
        return dims
    sa.get_state_dims=dimensions
    tm.PPOAgent=LeiAgent;tm.collect_episode=collect_episode;tm.candidate_logits=logits
    ex.ROLES=('task','machine','agv','high')

def make_agents(seed):
    torch.manual_seed(seed);np.random.seed(seed);sa._NORMS.clear();dims=sa.get_state_dims()
    return {r:LeiAgent(dims[r],sa.CAND_W_DIM[r],name=r) for r in ex.ROLES}

def preflight():
    install();ex.prepare();d.configure('nominal',dict(jnew=100))
    forced_rows=[]
    for forced_family in ('nominal','breakdown'):
        d.configure(forced_family,dict(jnew=100));forced=make_agents(17)
        with torch.no_grad():
            forced['high'].actor.net[-1].weight.zero_();forced['high'].actor.net[-1].bias.copy_(torch.tensor([100.,-100.]))
        r=collect_episode(forced['task'],forced['machine'],forced['agv'],seed=88999,training=False,collect=False)
        assert r[-1]['stored_arrivals']==100 and r[-1]['admission']['forced_release']>0 and r[-1]['holding_wait']>0
        forced_rows.append(dict(family=forced_family,done=True,admission=r[-1]['admission'],holding_wait=r[-1]['holding_wait']))
    agents=make_agents(50);before={role:{part:{k:v.clone() for k,v in getattr(a,part).state_dict().items()} for part in ('actor','critic')} for role,a in agents.items()}
    buffers={r:tm.RolloutBuffer() for r in ex.ROLES};rows=[];updates=0;lp_checks=0
    for family in ('nominal','breakdown','rework','transport'):
        for rep in range(2):
            d.configure(family,dict(jnew=100));sa.set_norm_training(True);tm.prepare_training_episode(agents,len(rows),8)
            result=collect_episode(agents['task'],agents['machine'],agents['agv'],seed=88301+len(rows))
            assert result[-1]['done'];rows.append(dict(family=family,ttc=result[0],admission=result[-1]['admission']))
            for role,b in zip(ex.ROLES,result[2:6]):buffers[role].extend(b)
            if len(buffers['task'])>=config.MEMORY_SIZE:
                for role in ('task','machine','high'):
                    b=buffers[role]
                    for i in range(0,len(b),max(1,len(b)//30)):
                        if not b.policy_masks[i]:continue
                        with torch.no_grad():
                            raw,_=agents[role].actor(torch.tensor(b.states[i]).unsqueeze(0));f,m=agents[role]._feats_tensor(b.cands[i],b.cand_masks[i])
                            lp=torch.distributions.Categorical(logits=logits(role,raw,f,m,1.)).log_prob(torch.tensor([b.act_idx[i]])).item()
                        np.testing.assert_allclose(lp,b.log_probs[i],rtol=0,atol=1e-5);lp_checks+=1
                for role,a in agents.items():a.update(buffers[role]);buffers[role].clear()
                updates+=1
            print(f'Lei preflight {len(rows)}/8 {family}, updates={updates}',flush=True)
    assert updates>0
    changes={role:{part:any(not torch.equal(v,before[role][part][k]) for k,v in getattr(a,part).state_dict().items()) for part in ('actor','critic')} for role,a in agents.items()}
    assert all(changes[r]['actor'] and changes[r]['critic'] for r in ('task','machine','high'))
    assert not changes['agv']['actor'] and not changes['agv']['critic']
    d.atomic(d.STAGE/'lei_preflight.json',dict(status='passed',adapter_hash=ADAPTER_HASH,episodes=rows,updates=updates,
        networks_changed=changes,categorical_log_probability_checks=lp_checks,
        forced_hold_tests=forced_rows,definition=DEFINITION))

if __name__=='__main__':preflight()
