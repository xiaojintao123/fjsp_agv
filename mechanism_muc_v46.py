"""Exact historical MUC replay and isolated one-step clipping interventions."""
import copy
import inspect
import math

import mechanism_audit_v46 as c
import fit_conditional_baseline_v45 as f
import stage_credit_v43 as historical

torch,np=f.torch,f.np


def evaluate(actor,inputs,scale):
    states,features,masks=inputs
    with torch.no_grad():
        raw=actor(states)[0]
        logits=f.probe_logits(actor,raw,features,masks,scale)
        return torch.distributions.Categorical(logits=logits).probs.detach().clone()


def isolated_steps(agent,pregrads,postgrads,inputs):
    original=agent.actor
    initial={n:p.detach().clone() for n,p in original.named_parameters()}
    before_probs=evaluate(original,inputs,agent.logit_scale)
    old_optimizer=copy.deepcopy(agent.opt_actor.state_dict())
    groups=[0 if n.startswith('rule.') else 1 for n,_ in original.named_parameters()]
    block_norms=[math.sqrt(sum(float((g.double()*g.double()).sum()) for g,b in zip(pregrads,groups) if g is not None and b==k)) for k in [0,1]]
    variants=[]
    for arm in ['native','no_clip','block_clip','zero_rule_gradient']:
        actor=copy.deepcopy(original)
        optimizer=torch.optim.Adam(actor.parameters(),lr=agent.opt_actor.param_groups[0]['lr'])
        optimizer.load_state_dict(copy.deepcopy(old_optimizer))
        values=[]
        for p,g,after,block in zip(actor.parameters(),pregrads,postgrads,groups):
            if g is None:value=None
            elif arm=='native':value=after.clone()
            elif arm=='no_clip':value=g.clone()
            elif arm=='block_clip':value=g*min(1.,1./(block_norms[block]+1e-6))
            else:value=torch.zeros_like(g) if block==0 else g.clone()
            p.grad=value;values.append(value)
        if arm=='zero_rule_gradient':torch.nn.utils.clip_grad_norm_(actor.parameters(),1.)
        optimizer.step()
        after_probs=evaluate(actor,inputs,agent.logit_scale)
        delta=[math.sqrt(sum(float(((p.detach()-initial[n]).double()**2).sum()) for n,p in actor.named_parameters() if (n.startswith('rule.'))==(k==0))) for k in [0,1]]
        row=dict(arm=arm,rule_parameter_step_l2=delta[0],residual_parameter_step_l2=delta[1],
            choices_changed=int((after_probs.argmax(-1)!=before_probs.argmax(-1)).sum()),probes=len(before_probs),
            max_probability_change=float((after_probs-before_probs).abs().max()),optimizer_steps=1)
        variants.append((row,actor,optimizer))
    return variants


def replay(seed):
    c.verify();dest=c.STAGE/f'muc_seed_{seed}.json'
    if dest.exists():return c.read(dest)
    w,agents,*_=f.collection.context(seed)
    source=c.old.OLD/'capture'/f'seed_{seed}'
    muc=torch.load(source/'MUC_input.pth',map_location='cpu',weights_only=False)
    expected=torch.load(source/'historical_post_MUC.pth',map_location='cpu',weights_only=False)
    credit=torch.load(source/'actual_machine_credit.pth',map_location='cpu',weights_only=False)
    f.collection.driver.restore(w,agents,muc['model'])
    f.collection.driver.restore_rng(w,muc['rng'])
    buffers={r:w.tm.RolloutBuffer() for r in agents}
    for role,b in buffers.items():b.__dict__.update(copy.deepcopy(muc['buffers'][role]))
    machine=agents['machine'];named=list(machine.actor.named_parameters());params=[p for _,p in named]
    ids={id(p) for p in params}
    expected_steps=machine.update_epochs*math.ceil(len(buffers['machine'])/w.tm.BATCH_SIZE)
    selected_steps={1,(expected_steps+1)//2,expected_steps}
    records=[];interventions=[];pending={};counts={r:dict(actor=0,critic=0) for r in agents}
    original_clip=torch.nn.utils.clip_grad_norm_
    def clip(parameters,max_norm,*args,**kwargs):
        pp=list(parameters)
        is_machine={id(p) for p in pp}==ids
        if is_machine:
            frame=inspect.currentframe().f_back;loc=frame.f_locals
            assert loc['self'] is machine
            pre=[None if p.grad is None else p.grad.detach().clone() for p in params]
            energy=[sum(float((g.double()**2).sum()) for (name,_),g in zip(named,pre) if g is not None and name.startswith('rule.')==(k==0)) for k in [0,1]]
            step=len(records)+1
            if step==1:
                torch.testing.assert_close(loc['adv_t'],credit['standardized'],rtol=0,atol=0)
            before=original_clip(pp,max_norm,*args,**kwargs)
            norm=float(before)
            record=dict(step=step,gradient_norm=norm,rule_gradient_energy=energy[0],residual_gradient_energy=energy[1],
                rule_energy_fraction=energy[0]/max(sum(energy),1e-30),clip_factor=min(1.,float(max_norm)/(norm+1e-6)))
            records.append(record)
            if step in selected_steps:
                index=loc['mb'][:32]
                inputs=(loc['states'][index].detach().clone(),loc['feats_t'][index].detach().clone(),loc['mask_t'][index].detach().clone())
                post=[None if p.grad is None else p.grad.detach().clone() for p in params]
                rng=torch.get_rng_state().clone()
                variants=isolated_steps(machine,pre,post,inputs)
                assert torch.equal(rng,torch.get_rng_state())
                pending.update(step=step,variants=variants)
            del frame
            return before
        return original_clip(pp,max_norm,*args,**kwargs)
    old_steps={}
    for role,agent in agents.items():
        for part in ['actor','critic']:
            opt=getattr(agent,'opt_'+part);native=opt.step;old_steps[(role,part)]=native
            def instrument(*args,_role=role,_part=part,_native=native,_agent=agent,**kwargs):
                result=_native(*args,**kwargs);counts[_role][_part]+=1
                if _role=='machine' and _part=='actor' and pending:
                    variants=pending['variants'];row,actor,optimizer=variants[0]
                    f.collection.equal(actor.state_dict(),machine.actor.state_dict(),torch,np)
                    f.collection.equal(optimizer.state_dict(),machine.opt_actor.state_dict(),torch,np)
                    interventions.append(dict(step=pending['step'],native_copy_exact=True,variants=[x[0] for x in variants]))
                    pending.clear()
                return result
            opt.step=instrument
    torch.nn.utils.clip_grad_norm_=clip
    metrics={}
    try:
        for role,agent in agents.items():metrics[role]=agent.update(buffers[role])
    finally:
        torch.nn.utils.clip_grad_norm_=original_clip
        for (role,part),native in old_steps.items():getattr(agents[role],'opt_'+part).step=native
    assert not pending and len(records)==expected_steps and len(interventions)==3
    f.collection.equal(f.collection.driver.capture(w,agents),expected,torch,np)
    complete=c.read(source/'complete.json')
    assert counts==complete['copied_optimizer_steps']
    updates=historical.lines(historical.source(seed)/'updates.jsonl')
    reference=next(r for r in updates if r['episode']==muc['episode'])
    f.collection.equal(metrics,reference['metrics'],torch,np)
    total_rule=sum(r['rule_gradient_energy'] for r in records);total=sum(r['rule_gradient_energy']+r['residual_gradient_energy'] for r in records)
    result=dict(status='verified_complete',seed=seed,exact_historical_MUC_endpoint=True,exact_historical_advantages_and_metrics=True,
        copied_historical_optimizer_steps=counts,isolated_counterfactual_actor_steps=12,new_simulation_episodes=0,formal_optimizer_steps=0,
        actor_steps=expected_steps,clipped_steps=sum(r['clip_factor']<1 for r in records),pooled_rule_gradient_energy_share=total_rule/total,
        gradient_norm_median=float(np.median([r['gradient_norm'] for r in records])),
        gradient_norm_max=max(r['gradient_norm'] for r in records),clip_factor_median=float(np.median([r['clip_factor'] for r in records])),
        records=records,interventions=interventions)
    c.atomic(dest,result);c.verify();print('MUC',seed,'exact',expected_steps,'steps',flush=True)
    return result


def main():
    torch.set_num_threads(1)
    rows=[replay(seed) for seed in c.old.SEEDS]
    c.atomic(c.STAGE/'muc_summary.json',dict(status='verified_complete',sources=rows,
        isolated_counterfactual_actor_steps=36,new_simulation_episodes=0,formal_optimizer_steps=0))


if __name__=='__main__':main()
