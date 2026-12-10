"""Gaussian machine weights plus conditional categorical residual policy.

This is an explicit improvement candidate, not the author's implementation.
Latent weights are augmented actions: PPO uses log N(w;mu,I)+log p(m|w,s).
Cached weights are fixed in the conditional term; no pathwise gradient is
silently mixed into the Gaussian score-function term. Conditional categorical
entropy is the declared regularizer; constant Gaussian entropy is omitted.
"""
import ast
import inspect
import textwrap
from types import MethodType

import candidate_policy_v32 as base
import train_candidate_v32 as driver

w,torch,np=base.w,base.torch,base.np
ARM='baseline'
GENERATED_UPDATE=''
ARMS=('baseline','gaussian_joint')


def statistics(agent,raw,features,mask,latent,indices):
    latent=latent.detach()
    prior=base.ORIGINAL_LOGITS('machine',latent,features,mask,agent.logit_scale)
    residual=agent.actor.residual(raw[:,3:],features,mask)
    valid=mask>0
    scores=(prior+residual).masked_fill(~valid,w.tm.MASKNEG)
    lp=torch.log_softmax(scores,-1)
    uniform=-valid.sum(-1,keepdim=True).to(raw.dtype).log()
    logits=torch.logaddexp(lp+__import__('math').log1p(-base.UNIFORM_MIX),uniform+__import__('math').log(base.UNIFORM_MIX)).masked_fill(~valid,w.tm.MASKNEG)
    conditional=torch.distributions.Categorical(logits=logits)
    nonforced=(valid.sum(-1)>1).to(raw.dtype)
    gaussian=torch.distributions.Normal(raw[:,:3],torch.ones_like(raw[:,:3]))
    joint=gaussian.log_prob(latent).sum(-1)*nonforced+conditional.log_prob(indices)
    return joint,conditional.entropy()


def logits(agent,raw,features,mask):
    prior=base.ORIGINAL_LOGITS('machine',raw[:,:3],features,mask,agent.logit_scale)
    residual=agent.actor.residual(raw[:,3:],features,mask)
    valid=mask>0;scores=(prior+residual).masked_fill(~valid,w.tm.MASKNEG)
    lp=torch.log_softmax(scores,-1)
    uniform=-valid.sum(-1,keepdim=True).to(raw.dtype).log()
    import math
    return torch.logaddexp(lp+math.log1p(-base.UNIFORM_MIX),uniform+math.log(base.UNIFORM_MIX)).masked_fill(~valid,w.tm.MASKNEG)


def act(agent,state,features,deterministic=False,mask=None,critic_state=None):
    state_t=torch.as_tensor(np.asarray(state,dtype=np.float32),device=agent.device)[None]
    with torch.no_grad():
        raw,_=agent.actor(state_t)
        f,m=agent._feats_tensor(features,mask)
        cs=np.asarray(state if critic_state is None else critic_state,dtype=np.float32)
        if cs.size!=agent.critic_state_dim:
            if not deterministic:raise ValueError('Training requires native shared critic input')
            cs=np.zeros(agent.critic_state_dim,dtype=np.float32)
        value=agent.critic(agent._critic_in(torch.as_tensor(cs,device=agent.device)[None]))
        if w.tm.POPART_ENABLED:value=value*agent.popart.rms.std+agent.popart.rms.mean
        nonforced=int((m>0).sum())>1
        latent=(torch.distributions.Normal(raw[:,:3],torch.ones_like(raw[:,:3])).sample()
                if not deterministic and nonforced else raw[:,:3])
        used=torch.cat((latent,raw[:,3:]),-1)
        conditional=torch.distributions.Categorical(logits=logits(agent,used,f,m))
        index=conditional.probs.argmax(-1) if deterministic else conditional.sample()
        lp=0. if deterministic else float(statistics(agent,raw,f,m,latent,index)[0].item())
    return used[0].cpu().numpy(),int(index.item()),lp,float(value.item())


def traced(agent,state,features,deterministic=False,mask=None,critic_state=None):
    if ARM!='gaussian_joint' or agent.name!='machine':
        return base.candidate_trace(agent,state,features,deterministic,mask,critic_state)
    result=act(agent,state,features,deterministic,mask,critic_state)
    f,m=agent._feats_tensor(features,mask);assert bool(m[0,result[1]]>0)
    env=w.legacy.prior.old.CheckedEnv.last
    if env is not None:
        with torch.no_grad():scores=logits(agent,torch.as_tensor(result[0],device=agent.device)[None],f,m)
        env.machine_choices+=1;env.machine_ties+=int(((scores==scores.max())&(m>0)).sum()>1)
        if deterministic:assert result[1]==int(scores.argmax(-1))
    return result


def compile_update():
    """Keep the production GAE/PopArt/critic/Adam loop; replace policy density only."""
    global GENERATED_UPDATE
    original=base.BASE_AGENT.update
    tree=ast.parse(textwrap.dedent(inspect.getsource(original)))
    function=tree.body[0];function.name='joint_machine_update'
    replacements=0
    class Replace(ast.NodeTransformer):
        def visit_If(self,node):
            nonlocal replacements
            self.generic_visit(node)
            if isinstance(node.test,ast.Name) and node.test.id=='use_cat' and any(
                isinstance(v,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='logits' for t in v.targets) for v in node.body):
                replacements+=1
                node.body=ast.parse('log_probs, conditional_entropy = joint_statistics(self, mean, feats_t[mb], mask_t[mb], latent_actions[mb], act_idx[mb])\nentropy = conditional_entropy.mean()').body
            return node
    function=Replace().visit(function)
    assert replacements==1,'Production update density block changed'
    insertion=next(i for i,node in enumerate(function.body) if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='N' for t in node.targets))
    function.body[insertion:insertion]=ast.parse('latent_actions = torch.as_tensor(np.asarray([np.asarray(a, dtype=np.float32)[:3] for a in buffer.actions], dtype=np.float32), device=self.device)').body
    module=ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[]))
    GENERATED_UPDATE=ast.unparse(module)+'\n'
    namespace=dict(original.__globals__,joint_statistics=statistics)
    exec(compile(module,'<joint_machine_update_v41>','exec'),namespace)
    return namespace['joint_machine_update']


def activate(arm,agents):
    global ARM
    assert arm in ARMS;ARM=arm
    base.MODE='attention';base.AGENTS.clear();base.AGENTS.update(agents)
    w.old.base.light_trace=traced


def setup(arm,seed):
    assert arm in ARMS
    model,agents,cycle,episode,prepare=driver.setup('attention',seed)
    # The same existing residual-off AGV baseline on both arms; machine residual stays trainable.
    actor=agents['agv'].actor
    actor.residual=lambda query,features,mask:torch.zeros(features.shape[:2],device=features.device,dtype=features.dtype)
    if arm=='gaussian_joint':agents['machine'].update=MethodType(compile_update(),agents['machine'])
    for agent in agents.values():agent.act=MethodType(model.old.trace,agent)
    activate(arm,agents)
    def prepared():
        prepare();activate(arm,agents)
        assert model.config.W_ADJ_VALUES==dict(task=5.,machine=1.,agv=5.)
        assert model.tm.GAMMA==.99 and model.tm.GAE_LAMBDA==.95
        assert model.config.DECODE_FILTER_ORDER=='after_priority'
        assert float(agents['machine'].actor.rule.std_value)==1. and agents['machine'].actor.rule.log_std is None
    prepared()
    return model,agents,cycle,episode,prepared
