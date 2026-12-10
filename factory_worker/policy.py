"""Conditional task and crew actors with a shared value function.

This is a new factory extension, not an unchanged implementation of Li et al.
The executed task and complete crew are sampled and cached together. PPO uses
their joint conditional probability, with no resampling during an update.
"""
from dataclasses import dataclass
import torch
from torch import nn
from torch.distributions import Categorical


def mlp(n,output=1):
    return nn.Sequential(nn.Linear(n,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,output))


@dataclass
class Decision:
    global_state: list
    task_features: list
    crew_features: list
    task_index: int
    crew_index: int
    old_log_probability: float
    old_value: float
    task_id: str
    worker_ids: tuple


class WorkerCooperativePolicy(nn.Module):
    def __init__(self,task_dim=12,crew_dim=8,global_dim=10):
        super().__init__()
        self.task_actor=mlp(task_dim+global_dim)
        self.worker_actor=mlp(crew_dim+task_dim+global_dim)
        self.critic=mlp(global_dim)

    def _distributions(self,g,t,c,task_index=None,task_mask=None):
        logits=self.task_actor(torch.cat((t,g.expand(len(t),-1)),dim=1)).flatten()
        if task_mask is not None:
            mask=torch.as_tensor(task_mask,dtype=torch.bool,device=logits.device)
            if mask.shape!=logits.shape or not bool(mask.any()):raise ValueError('Invalid or empty task support')
            logits=logits.masked_fill(~mask,-1e9)
        task=Categorical(logits=logits)
        if task_index is None:
            return task
        chosen=t[task_index].expand(len(c),-1)
        crew=Categorical(logits=self.worker_actor(torch.cat((c,chosen,g.expand(len(c),-1)),dim=1)).flatten())
        return task,crew

    @torch.no_grad()
    def act(self,env,deterministic=False):
        ids=env.ready()
        if not ids:
            raise ValueError("advance environment before requesting a decision")
        global_state=env.global_features()
        tf=env.task_features(ids)
        g=torch.tensor(global_state,dtype=torch.float32)
        t=torch.tensor(tf,dtype=torch.float32)
        td=self._distributions(g,t,None)
        ti=int(td.logits.argmax()) if deterministic else int(td.sample())
        oid=ids[ti]
        crews=env.crew_options(oid)
        cf=env.crew_features(oid,crews)
        c=torch.tensor(cf,dtype=torch.float32)
        td,cd=self._distributions(g,t,c,ti)
        ci=int(cd.logits.argmax()) if deterministic else int(cd.sample())
        lp=td.log_prob(torch.tensor(ti))+cd.log_prob(torch.tensor(ci))
        return Decision(global_state,tf,cf,ti,ci,float(lp),float(self.critic(g).squeeze()),oid,crews[ci])

    def evaluate(self,d):
        g=torch.tensor(d.global_state,dtype=torch.float32)
        t=torch.tensor(d.task_features,dtype=torch.float32)
        c=torch.tensor(d.crew_features,dtype=torch.float32)
        mask=getattr(d,'task_mask',None)
        if mask is not None and not mask[d.task_index]:raise ValueError('Executed task outside cached support')
        td,cd=self._distributions(g,t,c,d.task_index,task_mask=mask)
        logp=td.log_prob(torch.tensor(d.task_index))+cd.log_prob(torch.tensor(d.crew_index))
        # State-conditional entropy, not an exhaustive joint entropy estimate.
        return logp,td.entropy()+cd.entropy(),self.critic(g).squeeze()


def ppo_update(model,optimizer,decisions,rewards,epochs=4,clip=0.2,lam=0.95):
    if len(decisions)!=len(rewards) or not decisions:
        raise ValueError("A complete nonempty episode is required")
    advantages=[];gae=0.0
    for i in reversed(range(len(decisions))):
        next_value=decisions[i+1].old_value if i+1<len(decisions) else 0.0
        delta=rewards[i]+next_value-decisions[i].old_value
        gae=delta+lam*gae
        advantages.append(gae)
    advantages=torch.tensor(list(reversed(advantages)),dtype=torch.float32)
    old_values=torch.tensor([d.old_value for d in decisions],dtype=torch.float32)
    returns=(advantages+old_values).detach()
    advantages=(advantages-advantages.mean())/advantages.std(unbiased=False).clamp_min(1e-6)
    old=torch.tensor([d.old_log_probability for d in decisions],dtype=torch.float32)
    stats={}
    for _ in range(epochs):
        rows=[model.evaluate(d) for d in decisions]
        logp=torch.stack([r[0] for r in rows])
        entropy=torch.stack([r[1] for r in rows])
        values=torch.stack([r[2] for r in rows])
        ratio=(logp-old).exp()
        policy_loss=-torch.minimum(ratio*advantages,ratio.clamp(1-clip,1+clip)*advantages).mean()
        value_loss=(values-returns).square().mean()
        loss=policy_loss+0.5*value_loss-0.01*entropy.mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite PPO loss")
        optimizer.zero_grad();loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),0.5)
        if not torch.isfinite(norm):
            raise FloatingPointError("Nonfinite PPO gradient")
        optimizer.step()
        stats={"loss":float(loss.detach()),"policy_loss":float(policy_loss.detach()),
               "value_loss":float(value_loss.detach()),"gradient_norm":float(norm)}
    return stats

