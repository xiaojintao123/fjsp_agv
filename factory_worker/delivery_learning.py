"""Joint task/worker PPO with a bounded delivery-first reward and exact replay."""
import math
from .order_environment import OrderDeliveryEnv,WAIT,audit_order_schedule
from .delivery_objective import score_deliveries
from .order_data import choose_reference

MAX_ORDERS=8


def delivery_return(score,horizon):
    # For <=8 equal-weight orders completed within H, urgent flow <=8H.
    # Every on-time plan has return >=-1; a late plan has return <=-2.
    if score['released_orders']>MAX_ORDERS:raise ValueError('Reward bound requires <=8 registered orders')
    return -2.0*score['deadline_violation_count']-(score['weighted_tardiness_lower_bound']+score['expedite_response_lower_bound'])/(MAX_ORDERS*horizon)


def act_joint(model,env,deterministic=False):
    import torch
    from .policy import Decision
    ids=env.action_ids()
    if not ids:raise ValueError('No decision; advance the environment first')
    gf=env.global_features();tf=env.task_features(ids)
    with torch.no_grad():
        g=torch.tensor(gf,dtype=torch.float32);t=torch.tensor(tf,dtype=torch.float32)
        td=model._distributions(g,t,None)
        ti=int(td.logits.argmax()) if deterministic else int(td.sample())
        oid=ids[ti];crews=env.crew_options_for_action(oid);cf=env.crew_features_for_action(oid,crews)
        c=torch.tensor(cf,dtype=torch.float32);td,cd=model._distributions(g,t,c,ti)
        ci=int(cd.logits.argmax()) if deterministic else int(cd.sample())
        lp=td.log_prob(torch.tensor(ti))+cd.log_prob(torch.tensor(ci))
        return Decision(gf,tf,cf,ti,ci,float(lp),float(model.critic(g).squeeze()),oid,crews[ci])


def episode(case,model=None,deterministic=False,collect=False,rule='normal_first',progress=None,sampler=None):
    env=OrderDeliveryEnv(case['instance'],case['orders'])
    if len(case['orders'])>MAX_ORDERS or any(o.get('tardiness_weight',1)!=1 for o in case['orders']):
        raise ValueError('This bounded reward version requires <=8 equal-weight orders')
    decisions=[];rewards=[];before=0.0;steps=0
    while not env.done:
        env.advance()
        if env.done:break
        if model is None:oid,crew=choose_reference(env,rule)
        else:
            d=(sampler or act_joint)(model,env,deterministic)
            oid,crew=d.task_id,d.worker_ids
            if collect:decisions.append(d)
        if oid==WAIT:env.wait()
        else:env.start(oid,crew)
        env.advance()
        score=score_deliveries(case['orders'],env.receipts,env.t)
        after=delivery_return(score,env.horizon)
        if collect:rewards.append(after-before)
        before=after;steps+=1
        if progress and steps%250==0:progress(steps,env.t,len(env.receipts))
        if steps>50000:raise RuntimeError('Decision limit; raw run must be retained as failed')
    resource=audit_order_schedule(env)
    if not resource['valid']:raise RuntimeError(f"Independent resource check failed: {resource['errors']}")
    score=score_deliveries(case['orders'],env.receipts,env.t)
    if not score['all_registered_orders_complete']:raise RuntimeError('Incomplete order delivery')
    if collect and abs(sum(rewards)-delivery_return(score,env.horizon))>1e-6:
        raise RuntimeError('Delivery reward does not telescope to final objective')
    result={'data_seed':case['data_seed'],'scenario':case['scenario'],'decisions':steps,
            'resource_valid':True,'resource_errors':[], 'makespan_minutes':env.t,
            'return':delivery_return(score,env.horizon),'external_person_minutes':env.external_minutes,
            'delivery':score,'synthetic':True}
    return decisions,rewards,result,env


def update_joint(model,optimizer,decisions,rewards,epochs=4,minibatch=128):
    import torch
    from torch.distributions import Categorical
    n=len(decisions)
    if n!=len(rewards) or n==0:raise ValueError('A complete nonempty episode is required')
    nt=max(len(d.task_features) for d in decisions);nc=max(len(d.crew_features) for d in decisions)
    task=torch.zeros(n,nt,42);worker=torch.zeros(n,nc,54)
    tm=torch.zeros(n,nt,dtype=torch.bool);cm=torch.zeros(n,nc,dtype=torch.bool)
    gf=torch.tensor([d.global_state for d in decisions],dtype=torch.float32)
    for i,d in enumerate(decisions):
        a=len(d.task_features);b=len(d.crew_features)
        mask=getattr(d,'task_mask',[True]*a)
        if len(mask)!=a or not any(mask) or not 0<=d.task_index<a or not mask[d.task_index]:
            raise ValueError('Executed task outside cached support')
        if not 0<=d.crew_index<b:raise ValueError('Invalid cached crew index')
        if hasattr(d,'task_ids'):
            if len(d.task_ids)!=a or d.task_ids[d.task_index]!=d.task_id:raise ValueError('Cached task identity mismatch')
            if len(d.crew_ids)!=b or tuple(d.crew_ids[d.crew_index])!=tuple(d.worker_ids):raise ValueError('Cached crew identity mismatch')
        task[i,:a]=torch.tensor([t+d.global_state for t in d.task_features]);tm[i,:a]=torch.tensor(mask,dtype=torch.bool)
        worker[i,:b]=torch.tensor([c+d.task_features[d.task_index]+d.global_state for c in d.crew_features]);cm[i,:b]=True
    ta=torch.tensor([d.task_index for d in decisions]);ca=torch.tensor([d.crew_index for d in decisions])
    old=torch.tensor([d.old_log_probability for d in decisions]);oldv=torch.tensor([d.old_value for d in decisions])
    advantages=torch.zeros(n);gae=0.0
    for i in reversed(range(n)):
        delta=rewards[i]+(float(oldv[i+1]) if i+1<n else 0.0)-float(oldv[i])
        gae=delta+.95*gae;advantages[i]=gae
    targets=(advantages+oldv).detach()
    advantages=(advantages-advantages.mean())/advantages.std(unbiased=False).clamp_min(1e-6)
    with torch.no_grad():
        # Chunk replay to avoid materializing every actor activation at once.
        replay=[];task_replay=[];crew_replay=[]
        for ids in torch.arange(n).split(minibatch):
            td=Categorical(logits=model.task_actor(task[ids]).squeeze(-1).masked_fill(~tm[ids],-1e9))
            cd=Categorical(logits=model.worker_actor(worker[ids]).squeeze(-1).masked_fill(~cm[ids],-1e9))
            tlp=td.log_prob(ta[ids]);clp=cd.log_prob(ca[ids])
            replay.append(tlp+clp);task_replay.append(tlp);crew_replay.append(clp)
        error=float((torch.cat(replay)-old).abs().max())
    if error>3e-6:raise RuntimeError(f'Joint probability replay mismatch: {error}')
    stats={'probability_replay_error':error}
    if all(hasattr(d,'old_task_log_probability') for d in decisions):
        for role,values,field in [('task',task_replay,'old_task_log_probability'),('crew',crew_replay,'old_crew_log_probability')]:
            role_error=float((torch.cat(values)-torch.tensor([getattr(d,field) for d in decisions])).abs().max())
            if role_error>3e-6:raise RuntimeError(f'{role} probability replay mismatch: {role_error}')
            stats[role+'_probability_replay_error']=role_error
    for _ in range(epochs):
        for ids in torch.randperm(n).split(minibatch):
            td=Categorical(logits=model.task_actor(task[ids]).squeeze(-1).masked_fill(~tm[ids],-1e9))
            cd=Categorical(logits=model.worker_actor(worker[ids]).squeeze(-1).masked_fill(~cm[ids],-1e9))
            ratio=(td.log_prob(ta[ids])+cd.log_prob(ca[ids])-old[ids]).exp()
            pl=-torch.minimum(ratio*advantages[ids],ratio.clamp(.8,1.2)*advantages[ids]).mean()
            vl=(model.critic(gf[ids]).squeeze(-1)-targets[ids]).square().mean()
            loss=pl+.5*vl-.01*(td.entropy()+cd.entropy()).mean()
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite delivery PPO loss')
            optimizer.zero_grad();loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),.5)
            if not torch.isfinite(norm):raise FloatingPointError('Nonfinite delivery PPO gradient')
            optimizer.step()
            stats.update(loss=float(loss.detach()),gradient_norm=float(norm))
    return stats
