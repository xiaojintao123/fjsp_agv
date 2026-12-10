"""Frozen A/B fault comparison at the complete 2000-episode budget."""
from pathlib import Path
import hashlib
import json
import fault_active_norm_v13 as legacy

ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/fault_full_budget_20261105'
tm,sa,config,np,torch=legacy.tm,legacy.sa,legacy.config,legacy.np,legacy.torch
ex,configure,ProblemCycle=legacy.ex,legacy.configure,legacy.ProblemCycle
read,atomic,sha=legacy.read,legacy.atomic,legacy.sha
verify_checkpoint_bundle=legacy.verify_checkpoint_bundle
ORIGINAL_TRACE=legacy.prior.traced_act


def verify():
    legacy.verify()
    for name,value in read(STAGE/'implementation_hashes.json').items():assert sha(ROOT/name)==value,name
    assert sha(STAGE/'plan.json')==read(STAGE/'plan_lock.json')['sha256']


def prepare(arm,agents=None):
    assert arm in ('A','B')
    contract=legacy.prepare('control' if arm=='A' else 'fix',agents)
    config.OPT_PROFILE='fault_full_budget_v14_'+arm
    config.IMPLEMENTATION_REVISION='fault_full_budget_v14'
    contract.update(ARM=arm,OPT_PROFILE=config.OPT_PROFILE,IMPLEMENTATION_REVISION=config.IMPLEMENTATION_REVISION,
        PLAN_SHA256=sha(STAGE/'plan.json'),WRAPPER_MANIFEST_SHA256=sha(STAGE/'implementation_hashes.json'),
        RUN_PURPOSE='pre-registered full-budget fault A/B comparison; six models, no performance-based pruning')
    return contract


def machine_choice(raw,f,m,scale):
    scores=tm.candidate_logits('machine',raw,f,m,scale)
    top=(m>0)&(scores==scores.max(dim=-1,keepdim=True).values)
    secondary=(f[:,:,:3]*raw[:,:3].unsqueeze(1)).sum(-1)
    return secondary.masked_fill(~top,-torch.inf).argmax(-1),scores,top


def light_trace(self,state,feats,deterministic=False,mask=None,critic_state=None):
    result=legacy.prior.old.ORIGINAL_ACT(self,state,feats,deterministic,mask,critic_state)
    if self.name=='machine':
        assert self.actor.log_std is None and float(self.actor.std_value)==1. and self.actor.mean_l2_cap==0.
        assert config.MACHINE_TIE_POLICY=='learned_pdr' and config.SIGMOID_SCOPE=='task_only'
        f,m=self._feats_tensor(feats,mask)
        with torch.no_grad():expected,scores,top=machine_choice(torch.as_tensor(result[0])[None],f,m,self.logit_scale)
        assert int(expected.item())==result[1] and bool(m[0,result[1]]>0)
        env=legacy.prior.old.CheckedEnv.last
        env.machine_choices+=1;env.machine_ties+=int(int(top.sum())>1)
        env.tie_choices_changed+=int(result[1]!=int(scores.argmax(-1).item()))
    return result


legacy.prior.traced_act=light_trace


def checked_episode(agents,case,seed,training=False,collect=False):
    result=legacy.checked_episode(agents,'breakdown',case,seed,training=training,collect=collect)
    env=legacy.prior.old.CheckedEnv.last
    result[-1]['workload_fingerprint']=hashlib.sha256(json.dumps(env.initial,sort_keys=True).encode()).hexdigest()
    return result


def evaluate(agents,seeds,cases=None,callback=None):
    rows=[]
    for index,case in enumerate(cases or read(STAGE/'plan.json')['cases']):
        for seed in seeds:
            result=checked_episode(agents,case,seed)
            info=result[-1]
            rows.append(dict(case_index=index,case=case,seed=seed,ttc=result[0],decisions=result[1],
                **{k:info[k] for k in ('done','independent_ttc','original_instance_preserved','workload_fingerprint')}))
            if callback:callback(len(rows))
    return dict(mean_ttc=float(np.mean([r['ttc'] for r in rows])),rows=rows)


def load_model(path,arm):
    prepare(arm)
    agents=legacy.load_model(path,'control' if arm=='A' else 'fix')
    assert read(Path(path)/'caliber.json')['ARM']==arm
    return agents


def initial_signatures(agents):
    out={}
    for role,agent in agents.items():
        for part in ('actor','critic'):
            out[f'{role}_{part}']=tensor_signature(getattr(agent,part).state_dict())
    return out


def tensor_signature(state):
    digest=hashlib.sha256()
    for name,tensor in state.items():
        digest.update(name.encode());digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode());digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()
