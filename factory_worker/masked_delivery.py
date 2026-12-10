"""Trainable candidate support, cached before sampling and reused by PPO."""
from dataclasses import dataclass
from .policy import Decision
from .order_environment import WAIT


@dataclass
class MaskedDecision(Decision):
    task_mask: tuple
    task_ids: tuple
    crew_ids: tuple
    version: str
    old_task_log_probability: float
    old_crew_log_probability: float


def eligibility(env,ids,version):
    if version=='original':return tuple(True for _ in ids)
    if version!='guided_gate':raise ValueError(version)
    available=[k for k in ids if k!=WAIT]
    if not available:raise ValueError('Advance the unchanged environment before sampling')
    due=lambda k:env.specs[env.operations[k]['order_id']]['due_minutes']
    earliest=min(due(k) for k in available)
    return tuple(k!=WAIT and due(k)==earliest for k in ids)


def sample_masked(model,env,deterministic=False,version='original'):
    import torch
    ids=tuple(env.action_ids())
    if not ids:raise ValueError('No available decision')
    mask=eligibility(env,ids,version)
    gf=list(env.global_features());tf=[list(r) for r in env.task_features(ids)]
    with torch.no_grad():
        g=torch.tensor(gf,dtype=torch.float32);t=torch.tensor(tf,dtype=torch.float32)
        td=model._distributions(g,t,None,task_mask=mask)
        if deterministic and version=='guided_gate':
            # Preserve the already validated full-candidate ordering. Legal-set
            # log-softmax can separate float32 ties (about1e-7) that the old
            # decoder treated as equal. Sampling/replay still use td's proper
            # masked probability; only deterministic tie handling is fixed.
            reference=model._distributions(g,t,None).logits
            ti=int(reference.masked_fill(~torch.tensor(mask,dtype=torch.bool),-1e9).argmax())
        else:ti=int(td.logits.argmax()) if deterministic else int(td.sample())
        oid=ids[ti];options=tuple(tuple(c) for c in env.crew_options_for_action(oid))
        cf=[list(r) for r in env.crew_features_for_action(oid,options)]
        td,cd=model._distributions(g,t,torch.tensor(cf,dtype=torch.float32),ti,task_mask=mask)
        ci=int(cd.logits.argmax()) if deterministic else int(cd.sample())
        tlp=td.log_prob(torch.tensor(ti));clp=cd.log_prob(torch.tensor(ci))
        return MaskedDecision(gf,tf,cf,ti,ci,float(tlp+clp),float(model.critic(g).squeeze()),oid,options[ci],
                              mask,ids,options,version,float(tlp),float(clp))


def sampler_for(version):
    def sample(model,env,deterministic=False):return sample_masked(model,env,deterministic,version)
    return sample


def cache_summary(decisions):
    return {'decisions':len(decisions),
            'effective_task_choices':sum(sum(d.task_mask)>1 for d in decisions),
            'effective_crew_choices':sum(len(d.crew_ids)>1 for d in decisions),
            'voluntary_waits':sum(d.task_id==WAIT for d in decisions),
            'forbidden_executed':sum(not d.task_mask[d.task_index] for d in decisions),
            'mean_legal_tasks':sum(sum(d.task_mask) for d in decisions)/max(1,len(decisions))}
