"""Dedicated cached joint-PPO update with the original delivery PPO settings."""
import math
import torch
from .work_features import WORK_SCHEMA
from .task_work_cache import pack_task_work, replay_task_work_batch, task_work_distributions
from .task_work_optimizer import validate_task_work_optimizer


def advantages_and_targets(batch, rewards):
    n = len(batch['old_value'])
    if n != len(rewards) or n == 0 or any(not math.isfinite(float(r)) for r in rewards):
        raise ValueError('Complete finite rewards must match the cached decisions')
    oldv = batch['old_value']; advantages = torch.zeros(n); gae = 0.
    for i in reversed(range(n)):
        delta = rewards[i]+(float(oldv[i+1]) if i+1 < n else 0.)-float(oldv[i])
        gae = delta+.95*gae; advantages[i] = gae
    targets = (advantages+oldv).detach()
    normalized = (advantages-advantages.mean())/advantages.std(unbiased=False).clamp_min(1e-6)
    return normalized, targets


def _apply_minibatch(model, optimizer, batch, advantages, targets, indices):
    td, cd = task_work_distributions(model, batch, indices)
    logp = td.log_prob(batch['task_index'][indices])+cd.log_prob(batch['crew_index'][indices])
    ratio = (logp-batch['old_joint'][indices]).exp()
    pl = -torch.minimum(ratio*advantages[indices], ratio.clamp(.8, 1.2)*advantages[indices]).mean()
    vl = (model.critic(batch['global'][indices]).squeeze(-1)-targets[indices]).square().mean()
    loss = pl+.5*vl-.01*(td.entropy()+cd.entropy()).mean()
    if not bool(torch.isfinite(loss)): raise FloatingPointError('Nonfinite task-work PPO loss')
    optimizer.zero_grad(); loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), .5)
    if not bool(torch.isfinite(norm)):
        optimizer.zero_grad(); raise FloatingPointError('Nonfinite task-work PPO gradient')
    optimizer.step()
    return {'loss': float(loss.detach()), 'gradient_norm': float(norm)}


def update_task_work(model, optimizer, decisions, rewards, epochs=4, minibatch=128):
    if getattr(model, 'schema', None) != WORK_SCHEMA: raise ValueError('Task-work policy required')
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 0 or minibatch <= 0:
        raise ValueError('Nonnegative integer epochs and positive minibatch required')
    batch = pack_task_work(decisions)
    advantages, targets = advantages_and_targets(batch, rewards)
    stats = replay_task_work_batch(model, batch, minibatch)
    if epochs:
        if optimizer is None: raise ValueError('A migrated optimizer is required for updates')
        validate_task_work_optimizer(model, optimizer)
    steps = 0
    for _ in range(epochs):
        for indices in torch.randperm(len(decisions)).split(minibatch):
            stats.update(_apply_minibatch(model, optimizer, batch, advantages, targets, indices))
            steps += 1
    stats['optimizer_steps'] = steps
    return stats
