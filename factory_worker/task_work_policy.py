"""Task-only work-input candidate. No optimizer or training entry point.

The old first affine operation is retained exactly; a parallel zero-initialised
column adds the new input before its existing tanh. At zero, legacy matmul
shapes and deterministic float32 tie handling are preserved.
"""
from copy import deepcopy
import torch
from torch import nn
from torch.distributions import Categorical
from .work_features import WORK_SCHEMA


class TaskWorkActor(nn.Module):
    def __init__(self, old_actor):
        super().__init__()
        self.base = deepcopy(old_actor)
        self.work_weight = nn.Parameter(torch.zeros(self.base[0].out_features, 1,
                                                    dtype=self.base[0].weight.dtype,
                                                    device=self.base[0].weight.device))

    def forward(self, base_inputs, work_inputs=None):
        if work_inputs is None:
            raise ValueError('Task-work actor requires cached extra input; legacy batch path is unsupported')
        if base_inputs.shape[:-1] != work_inputs.shape[:-1] or work_inputs.shape[-1] != 1:
            raise ValueError('Task-work input shape mismatch')
        hidden = self.base[0](base_inputs)+nn.functional.linear(work_inputs, self.work_weight)
        for layer in list(self.base.children())[1:]:
            hidden = layer(hidden)
        return hidden


class TaskWorkPolicy(nn.Module):
    schema = WORK_SCHEMA

    def __init__(self, legacy):
        super().__init__()
        if (legacy.task_actor[0].in_features != 42 or legacy.worker_actor[0].in_features != 54
                or legacy.critic[0].in_features != 22):
            raise ValueError('Expected order-delivery legacy dimensions20/12/22')
        self.task_actor = TaskWorkActor(legacy.task_actor)
        self.worker_actor = deepcopy(legacy.worker_actor)
        self.critic = deepcopy(legacy.critic)

    def _distributions(self, g, t, c, task_index=None, task_mask=None, *, task_extra=None):
        if task_extra is None:
            raise ValueError('Task-work policy requires cached extra input')
        if g.shape != (22,) or t.ndim != 2 or t.shape[1] != 20 or task_extra.shape != (len(t), 1):
            raise ValueError('Task-work policy input schema mismatch')
        x = torch.cat((t, g.expand(len(t), -1)), dim=1)
        logits = self.task_actor(x, task_extra).flatten()
        if task_mask is not None:
            mask = torch.as_tensor(task_mask, dtype=torch.bool, device=logits.device)
            if mask.shape != logits.shape or not bool(mask.any()):
                raise ValueError('Invalid or empty task support')
            logits = logits.masked_fill(~mask, -1e9)
        td = Categorical(logits=logits)
        if task_index is None:
            return td
        # The crew head still receives exactly12+20+22 original inputs.
        chosen = t[task_index].expand(len(c), -1)
        cd = Categorical(logits=self.worker_actor(torch.cat((c, chosen, g.expand(len(c), -1)), dim=1)).flatten())
        return td, cd

    def evaluate(self, decision):
        from .task_work_cache import validate_cache
        validate_cache(decision)
        g = torch.tensor(decision.global_state, dtype=torch.float32)
        t = torch.tensor(decision.task_features, dtype=torch.float32)
        c = torch.tensor(decision.crew_features, dtype=torch.float32)
        e = torch.tensor(decision.task_extra_features, dtype=torch.float32)
        td, cd = self._distributions(g, t, c, decision.task_index, decision.task_mask, task_extra=e)
        logp = td.log_prob(torch.tensor(decision.task_index))+cd.log_prob(torch.tensor(decision.crew_index))
        return logp, td.entropy()+cd.entropy(), self.critic(g).squeeze()


def migrate_legacy(legacy):
    # deepcopy + zero Parameter creation consume no sampler randomness.
    state = torch.get_rng_state()
    new = TaskWorkPolicy(legacy)
    if not torch.equal(state, torch.get_rng_state()):
        raise RuntimeError('Migration changed the sampler RNG')
    if not torch.equal(new.task_actor.work_weight, torch.zeros_like(new.task_actor.work_weight)):
        raise RuntimeError('New work input must start neutral')
    return new
