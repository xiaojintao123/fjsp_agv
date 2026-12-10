"""Reconstruct an existing rollout and inspect gradients without optimizer.step."""
from dataclasses import asdict
import argparse
import gzip
import json
from pathlib import Path
import random
import shutil

from .atomic_io import atomic_json
from .paired_common import digest,fingerprint
from .runner import torch_runtime
from .delivery_learning import episode,update_joint
from .diagnose_delivery import compare_original


def adam_delta(parameter,gradient,state,group):
    import torch
    if group.get('weight_decay',0) or group.get('amsgrad',False) or group.get('maximize',False):
        raise ValueError('Static audit supports the registered plain Adam configuration only')
    b1,b2=group['betas'];step=state.get('step',0)
    step=int(step.item() if hasattr(step,'item') else step)+1
    m=state.get('exp_avg',torch.zeros_like(parameter))*b1+gradient*(1-b1)
    v=state.get('exp_avg_sq',torch.zeros_like(parameter))*b2+gradient.square()*(1-b2)
    return -group['lr']*(m/(1-b1**step))/((v/(1-b2**step)).sqrt()+group['eps'])


def cosine(a,b):
    import torch
    a=torch.cat([x.flatten() for x in a]);b=torch.cat([x.flatten() for x in b])
    den=float(a.norm()*b.norm())
    return float((a@b)/den) if den>1e-20 else None


def norm(values):
    import torch
    return float(torch.cat([x.flatten() for x in values]).norm()) if values else 0.


def audit_batch(model,optimizer,decisions,rewards):
    import torch
    from torch.distributions import Categorical
    n=len(decisions);oldv=torch.tensor([d.old_value for d in decisions]);adv=torch.zeros(n);gae=0.
    for i in reversed(range(n)):
        delta=rewards[i]+(float(oldv[i+1]) if i+1<n else 0.)-float(oldv[i])
        gae=delta+.95*gae;adv[i]=gae
    target=(adv+oldv).detach();normalized=(adv-adv.mean())/adv.std(unbiased=False).clamp_min(1e-6)
    monte_carlo=torch.tensor(rewards).flip(0).cumsum(0).flip(0)
    penalty=[i for i,r in enumerate(rewards) if r<=-1.]
    ids=torch.randperm(n)[:128]  # original first PPO minibatch after this rollout
    nt=max(len(d.task_features) for d in decisions);nc=max(len(d.crew_features) for d in decisions)
    task=torch.zeros(len(ids),nt,42);worker=torch.zeros(len(ids),nc,54)
    legal=torch.zeros(len(ids),nt,dtype=torch.bool);present=torch.zeros_like(legal);cm=torch.zeros(len(ids),nc,dtype=torch.bool)
    chosen_task=[];chosen_crew=[]
    for j,i in enumerate(ids.tolist()):
        d=decisions[i];a=len(d.task_features);b=len(d.crew_features)
        task[j,:a]=torch.tensor([t+d.global_state for t in d.task_features]);legal[j,:a]=torch.tensor(d.task_mask);present[j,:a]=True
        worker[j,:b]=torch.tensor([c+d.task_features[d.task_index]+d.global_state for c in d.crew_features]);cm[j,:b]=True
        chosen_task.append(d.task_index);chosen_crew.append(d.crew_index)
    g=torch.tensor([decisions[i].global_state for i in ids.tolist()]);old=torch.tensor([decisions[i].old_log_probability for i in ids.tolist()])
    ta=torch.tensor(chosen_task);ca=torch.tensor(chosen_crew)
    raw_t=model.task_actor(task).squeeze(-1);raw_c=model.worker_actor(worker).squeeze(-1)
    td=Categorical(logits=raw_t.masked_fill(~legal,-1e9));cd=Categorical(logits=raw_c.masked_fill(~cm,-1e9))
    ratio=(td.log_prob(ta)+cd.log_prob(ca)-old).exp()
    pl=-torch.minimum(ratio*normalized[ids],ratio.clamp(.8,1.2)*normalized[ids]).mean()
    entropy_loss=-.01*(td.entropy()+cd.entropy()).mean()
    value_loss=.5*(model.critic(g).squeeze(-1)-target[ids]).square().mean()
    named=list(model.named_parameters());actors=[(name,p) for name,p in named if name.startswith(('task_actor.','worker_actor.'))]
    policy_grads=torch.autograd.grad(pl,[p for _,p in actors],retain_graph=True,allow_unused=True)
    entropy_grads=torch.autograd.grad(entropy_loss,[p for _,p in actors],retain_graph=True,allow_unused=True)
    model.zero_grad();(pl+entropy_loss+value_loss).backward()
    unclipped_norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),.5))
    parameter_groups={p:group for group in optimizer.param_groups for p in group['params']}
    deltas={name:adam_delta(p,p.grad,optimizer.state.get(p,{}),parameter_groups[p]) for name,p in named if p.grad is not None}
    roles={}
    for prefix in ('task_actor.','worker_actor.','critic.'):
        entries=[(name,p) for name,p in named if name.startswith(prefix) and p.grad is not None]
        roles[prefix[:-1]]={'clipped_gradient_norm':norm([p.grad for _,p in entries]),
                          'proposed_delta_norm':norm([deltas[name] for name,_ in entries]),
                          'delta_cosine_with_negative_current_gradient':cosine([deltas[name] for name,_ in entries],[-p.grad for _,p in entries]),
                          'relative_proposed_change':norm([deltas[name] for name,_ in entries])/max(1e-20,norm([p.detach() for _,p in entries]))}
        if prefix!='critic.':
            indices=[i for i,(name,p) in enumerate(actors) if name.startswith(prefix)]
            roles[prefix[:-1]].update(policy_gradient_norm=norm([policy_grads[i] if policy_grads[i] is not None else torch.zeros_like(actors[i][1]) for i in indices]),
                                    entropy_gradient_norm=norm([entropy_grads[i] if entropy_grads[i] is not None else torch.zeros_like(actors[i][1]) for i in indices]))
    with torch.no_grad():
        def forecast(module,prefix,features):
            replacements={name:p+deltas[prefix+name] for name,p in module.named_parameters()}
            return torch.func.functional_call(module,replacements,(features,)).squeeze(-1)
        new_t=forecast(model.task_actor,'task_actor.',task);new_c=forecast(model.worker_actor,'worker_actor.',worker)
        # Deterministic candidate ranking normalizes the complete real support,
        # then applies eligibility; padding never enters that normalization.
        before_t=Categorical(logits=raw_t.masked_fill(~present,-1e9)).logits.masked_fill(~legal,-1e9)
        after_t=Categorical(logits=new_t.masked_fill(~present,-1e9)).logits.masked_fill(~legal,-1e9)
        before_c=Categorical(logits=raw_c.masked_fill(~cm,-1e9)).logits
        after_c=Categorical(logits=new_c.masked_fill(~cm,-1e9)).logits
        flips={}
        for name,before,after,mask in [('task',before_t,after_t,legal),('worker',before_c,after_c,cm)]:
            multi=mask.sum(1)>1
            top=before.topk(2,dim=1).values
            robust=multi & ((top[:,0]-top[:,1])>1e-6)
            changed=before.argmax(1)!=after.argmax(1)
            flips[name]={'minibatch_size':len(ids),'multiple_choice_states':int(multi.sum()),
                         'forecast_choice_flips':int((changed & multi).sum()),'robust_states':int(robust.sum()),
                         'robust_forecast_flips':int((changed & robust).sum())}
    n02=torch.tensor([d.task_id.startswith('N02/') for d in decisions]);worker_choice=torch.tensor([len(d.crew_ids)>1 for d in decisions])
    return {'decisions':n,'trajectory_value_residual':{'critic_minus_sampled_MC_mean':float((oldv-monte_carlo).mean()),
             'critic_minus_sampled_MC_rmse':float((oldv-monte_carlo).square().mean().sqrt()),'raw_GAE_std':float(adv.std(unbiased=False)),
             'n02_mean_normalized_advantage':float(normalized[n02].mean()) if bool(n02.any()) else None,
             'worker_choice_mean_normalized_advantage':float(normalized[worker_choice].mean()) if bool(worker_choice.any()) else None},
            'late_penalty_decision_indices':penalty,'lambda':.95,'direct_GAE_penalty_weight_at100_steps':.95**100,
            'first_minibatch':{'size':len(ids),'policy_loss':float(pl.detach()),'entropy_loss':float(entropy_loss.detach()),
                              'value_loss':float(value_loss.detach()),'unclipped_global_gradient_norm':unclipped_norm,
                              'roles':roles,'prospective_choice_changes':flips},
            'interpretation':'Sampled MC residual is not expected-value accuracy; first Adam step is a static proposal, not an executed update or proof of TTC improvement'}


def prepare(root):
    root=Path(root).resolve();dest=root/'credit';dest.mkdir(exist_ok=True)
    shutil.copytree(root/'source'/'factory_worker',dest/'source'/'factory_worker')
    shutil.copy2(__file__,dest/'source'/'factory_worker'/'audit_credit_readonly.py')
    atomic_json(dest/'source_manifest.json',{p.name:digest(p) for p in (dest/'source'/'factory_worker').glob('*.py')})
    plan=json.loads((root/'plan.json').read_text(encoding='utf-8'))
    parent=json.loads((Path(plan['parent'])/'protocol.json').read_text(encoding='utf-8'))
    launch="import sys\nfrom pathlib import Path\nsys.path.insert(0,str(Path(__file__).resolve().parent))\nsys.path.insert(1,"+repr(str(Path(parent['project_root'])/'_pylib'))+")\nfrom factory_worker.audit_credit_readonly import main\nmain()\n"
    (dest/'source'/'launch.py').write_text(launch,encoding='utf-8')


def run(root):
    root=Path(root);plan=json.loads((root/'plan.json').read_text(encoding='utf-8'));dest=root/'credit';torch=torch_runtime()
    from .policy import WorkerCooperativePolicy
    from .masked_delivery import sampler_for,cache_summary
    rows=[]
    for job in plan['credit_replays']:
        for path,key in [('checkpoint','checkpoint_sha256'),('case','case_sha256'),('expected_row','expected_row_sha256')]:
            if digest(job[path])!=job[key]:raise ValueError('Credit replay source changed')
        checkpoint=torch.load(job['checkpoint'],map_location='cpu',weights_only=False)
        model=WorkerCooperativePolicy(20,12,22);model.load_state_dict(checkpoint['state_dict']);model.train()
        optimizer=torch.optim.Adam(model.parameters(),lr=3e-4);optimizer.load_state_dict(checkpoint['optimizer'])
        before=(fingerprint(model.state_dict()),fingerprint(optimizer.state_dict()))
        torch.set_rng_state(checkpoint['torch_rng']);random.setstate(checkpoint['python_rng'])
        case=json.loads(Path(job['case']).read_text(encoding='utf-8'))
        ds,rewards,result,env=episode(case,model,collect=True,sampler=sampler_for('guided_gate'))
        expected=json.loads(Path(job['expected_row']).read_text(encoding='utf-8'));compare_original(result,expected)
        if cache_summary(ds)!=expected['cache']:raise RuntimeError('Reconstructed stochastic action counts differ')
        replay=update_joint(model,None,ds,rewards,epochs=0,minibatch=128)
        audit=audit_batch(model,optimizer,ds,rewards)
        if (fingerprint(model.state_dict()),fingerprint(optimizer.state_dict()))!=before:raise RuntimeError('Read-only credit audit updated parameters/state')
        row={'rng_seed':job['rng_seed'],'episode':11,'case':16010,'reconstructed_record_matches':True,
             'resource_valid':True,'optimizer_steps':0,'parameters_and_optimizer_unchanged':True,'probability_replay':replay,**audit}
        atomic_json(dest/f"seed_{job['rng_seed']}.json",row)
        with gzip.open(dest/f"seed_{job['rng_seed']}_cache.jsonl.gz",'wt',encoding='utf-8',compresslevel=1) as f:
            for d,r in zip(ds,rewards):f.write(json.dumps({'decision':asdict(d),'reward':r},ensure_ascii=False)+'\n')
        rows.append(row);print(json.dumps({'reconstructed_seed':job['rng_seed'],'episode':11,'new_updates':0,
                                         'value_residual':audit['trajectory_value_residual'],'first_batch':audit['first_minibatch']},ensure_ascii=False),flush=True)
    atomic_json(dest/'complete.json',{'reconstructed_existing_trajectories':len(rows),'all_matched':True,'optimizer_steps':0,'parameters_unchanged':True})


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','run']);p.add_argument('run_dir');a=p.parse_args()
    (prepare if a.command=='prepare' else run)(a.run_dir)


if __name__=='__main__':main()
