"""Supplement E-3: categorical task/machine PDR agents, fixed SCPT vehicles.

Uses the published main method's MAPPO training settings as an explicit local
choice; the target paper does not disclose all comparator hyperparameters.
"""
from pathlib import Path
import hashlib
import diagnose_v8_breakdown_ms as d
import numpy as np
import torch
from torch.distributions import Categorical
ex=d.runner.ex;tm=d.tm;sa=d.sa;config=d.config
BASE_AGENT=tm.PPOAgent
BASE_FEATURES=tm.task_candidate_features
ADAPTER_HASH=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

def task_features(env):
    feats=BASE_FEATURES(env)
    if feats is None:return feats
    p=[]
    for task in env.task_pool:
        idx=int(task.get('op_idx',0));ops=task['job'].operations
        p.append(ops[idx]['processing_time'] if idx<len(ops) else 0.)
    return np.column_stack([feats[:,:5],sa._minmax(p,larger_better=False)]).astype(np.float32)

class RuleAgent(BASE_AGENT):
    def __init__(self,state_dim,action_dim,device='cpu',name='task'):
        k={'task':6,'machine':3,'agv':3}[name]
        super().__init__(state_dim,k,device,name)
        self.action_dist='categorical';self.fixed_rule=2 if name=='agv' else None
    def act(self,state,feats,deterministic=False,mask=None,critic_state=None):
        obs=torch.as_tensor(state,dtype=torch.float32,device=self.device).unsqueeze(0)
        with torch.no_grad():
            logits,_=self.actor(obs);dist=Categorical(logits=logits)
            rule=(self.fixed_rule if self.fixed_rule is not None else
                  int(logits.argmax(-1).item()) if deterministic else int(dist.sample().item()))
            lp=0. if self.fixed_rule is not None or deterministic else float(dist.log_prob(torch.tensor([rule],device=self.device)).item())
        candidates=np.asarray(feats)[:,rule]
        valid=np.ones(len(feats),dtype=bool) if mask is None else np.asarray(mask)>0
        if not valid.any():raise RuntimeError('PDR action has no available candidates')
        selected=int(np.argmax(np.where(valid,candidates,-np.inf)))
        action=np.eye(logits.shape[-1],dtype=np.float32)[rule]
        value=self.value_only(np.asarray(state if critic_state is None else critic_state,dtype=np.float32))
        return action,selected,lp,value
    def update(self,buffer):
        if self.fixed_rule is not None:return dict(fixed_vehicle_rule='SCPT',actor_updated=False)
        original=tm.candidate_logits;indices=buffer.act_idx
        def rule_logits(role,raw,feats,mask,scale):
            # Dummy machine delta0 rows do not influence actor entropy gradients.
            active=(feats.abs().sum(dim=(1,2))>0).to(raw.dtype).unsqueeze(-1)
            return raw*active+raw.detach()*(1-active)
        try:
            buffer.act_idx=[int(np.argmax(x)) for x in buffer.actions]
            tm.candidate_logits=rule_logits
            return super().update(buffer)
        finally:tm.candidate_logits=original;buffer.act_idx=indices

def install():
    tm.PPOAgent=RuleAgent;tm.task_candidate_features=task_features

def preflight():
    install();ex.prepare();d.configure('nominal',dict(jnew=100));torch.manual_seed(50);np.random.seed(50)
    sa._NORMS.clear();dims=sa.get_state_dims()
    agents={r:RuleAgent(dims[r],sa.CAND_W_DIM[r],name=r) for r in ex.ROLES}
    initial={r:{part:{k:v.clone() for k,v in getattr(a,part).state_dict().items()} for part in ('actor','critic')} for r,a in agents.items()}
    buffers={r:tm.RolloutBuffer() for r in ex.ROLES};tm.ShopEnv=d.TraceEnv;done=0;updates=0;lp_checks=0
    for ep in range(8):
        d.configure('nominal',dict(jnew=100));sa.set_norm_training(True);tm.prepare_training_episode(agents,ep,8)
        result=tm.collect_episode(agents['task'],agents['machine'],agents['agv'],seed=88001+ep)
        env=d.TraceEnv.last
        assert env.done and all(j.completed and j.location=='finished' for j in env.jobs)
        np.testing.assert_allclose(result[0],sum(j.weight*max(0.,j.completion_time-j.due_date) for j in env.jobs),rtol=0,atol=1e-7)
        for role,b in zip(ex.ROLES,result[2:5]):buffers[role].extend(b)
        done+=1
        if len(buffers['task'])>=config.MEMORY_SIZE:
            for role in ('task','machine'):
                b=buffers[role];sample=np.arange(0,len(b),max(1,len(b)//100))
                obs=torch.tensor(np.asarray(b.states)[sample],dtype=torch.float32)
                with torch.no_grad():logits,_=agents[role].actor(obs)
                rules=torch.tensor(np.asarray(b.actions)[sample].argmax(axis=1))
                actual=Categorical(logits=logits).log_prob(rules).detach().numpy()
                active=np.asarray(b.policy_masks)[sample]>0
                np.testing.assert_allclose(actual[active],np.asarray(b.log_probs)[sample][active],rtol=0,atol=1e-5)
                lp_checks+=int(active.sum())
            for role,a in agents.items():a.update(buffers[role]);buffers[role].clear()
            updates+=1
        print(f'Luo preflight {ep+1}/8 complete updates={updates}',flush=True)
    assert updates>0
    changes={}
    for role,a in agents.items():
        changes[role]={part:any(not torch.equal(v,initial[role][part][k]) for k,v in getattr(a,part).state_dict().items()) for part in ('actor','critic')}
    assert all(changes[r]['actor'] and changes[r]['critic'] for r in ('task','machine'))
    assert not changes['agv']['actor'] and not changes['agv']['critic']
    ex.atomic(d.STAGE/'luo_preflight.json',dict(status='passed',episodes=done,updates=updates,
        categorical_log_probability_checks=lp_checks,parameter_updates=changes,adapter_hash=ADAPTER_HASH,
        definition='6 discrete task rules / 3 discrete machine rules / fixed SCPT AGV; no PDR weighting or adjustment',
        local_choices='Same v8 observations, reward, MAPPO settings and train/validation/test split; comparator-specific author settings not disclosed'))

if __name__=='__main__':preflight()
