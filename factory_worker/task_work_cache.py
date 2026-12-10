"""Sampling and cached probability checks for the task-only work candidate."""
from dataclasses import dataclass
import math
from .masked_delivery import MaskedDecision, eligibility
from .work_features import WORK_SCHEMA, work_snapshot


@dataclass
class TaskWorkDecision(MaskedDecision):
    task_work_minutes: list
    task_extra_features: list
    work_scale_minutes: float
    work_schema: str


def validate_cache(d):
    if getattr(d, 'work_schema', None) != WORK_SCHEMA:
        raise ValueError('Missing or incompatible task-work cache schema')
    n = len(d.task_ids); nc = len(d.crew_ids)
    if (len(d.task_features) != n or len(d.task_mask) != n or len(d.task_work_minutes) != n
            or len(d.task_extra_features) != n or len(d.global_state) != 22
            or len(d.crew_features) != nc or not n or not nc):
        raise ValueError('Task-work cache dimensions mismatch')
    if any(len(r) != 20 for r in d.task_features) or any(len(r) != 12 for r in d.crew_features):
        raise ValueError('Worker conditioning must retain original task20/crew12 inputs')
    if not 0 <= d.task_index < n or not d.task_mask[d.task_index] or d.task_ids[d.task_index] != d.task_id:
        raise ValueError('Executed task outside cached support or identity mismatch')
    if not 0 <= d.crew_index < nc or tuple(d.crew_ids[d.crew_index]) != tuple(d.worker_ids):
        raise ValueError('Executed crew identity mismatch')
    if not math.isfinite(d.work_scale_minutes) or d.work_scale_minutes <= 0:
        raise ValueError('Invalid work scale')
    if any(not math.isfinite(x) for x in (d.old_log_probability, d.old_task_log_probability,
                                          d.old_crew_log_probability, d.old_value)):
        raise ValueError('Nonfinite cached probability/value')
    for raw, extra in zip(d.task_work_minutes, d.task_extra_features):
        if not math.isfinite(raw) or raw < 0 or len(extra) != 1 or not math.isfinite(extra[0]):
            raise ValueError('Invalid cached work feature')
        if not math.isclose(extra[0], raw/d.work_scale_minutes, abs_tol=1e-12, rel_tol=1e-12):
            raise ValueError('Cached work scaling mismatch')
    for value in [*d.global_state, *(x for row in d.task_features for x in row),
                  *(x for row in d.crew_features for x in row)]:
        if not math.isfinite(value):
            raise ValueError('Nonfinite base input')


def sample_task_work(model, env, deterministic=False, version='guided_gate'):
    import torch
    if getattr(model, 'schema', None) != WORK_SCHEMA:
        raise ValueError('Use the explicit task-work policy for this sampler')
    ids = tuple(env.action_ids())
    if not ids:
        raise ValueError('Advance to a legal decision before sampling')
    mask = eligibility(env, ids, version)
    gf = list(env.global_features()); tf = [list(row) for row in env.task_features(ids)]
    raw, extra, scale = work_snapshot(env, ids)
    with torch.no_grad():
        g = torch.tensor(gf, dtype=torch.float32); t = torch.tensor(tf, dtype=torch.float32)
        e = torch.tensor(extra, dtype=torch.float32)
        td = model._distributions(g, t, None, task_mask=mask, task_extra=e)
        if deterministic and version == 'guided_gate':
            reference = model._distributions(g, t, None, task_extra=e).logits
            ti = int(reference.masked_fill(~torch.tensor(mask, dtype=torch.bool), -1e9).argmax())
        else:
            ti = int(td.logits.argmax()) if deterministic else int(td.sample())
        oid = ids[ti]; crews = tuple(tuple(c) for c in env.crew_options_for_action(oid))
        cf = [list(row) for row in env.crew_features_for_action(oid, crews)]
        td, cd = model._distributions(g, t, torch.tensor(cf, dtype=torch.float32), ti,
                                      task_mask=mask, task_extra=e)
        ci = int(cd.logits.argmax()) if deterministic else int(cd.sample())
        tlp = td.log_prob(torch.tensor(ti)); clp = cd.log_prob(torch.tensor(ci))
        d = TaskWorkDecision(gf, tf, cf, ti, ci, float(tlp+clp), float(model.critic(g).squeeze()),
                             oid, crews[ci], mask, ids, crews, version, float(tlp), float(clp),
                             raw, extra, scale, WORK_SCHEMA)
    validate_cache(d)
    return d


def pack_task_work(decisions):
    """Shared immutable snapshot packing for replay and the dedicated update."""
    import torch
    if not decisions:
        raise ValueError('Nonempty caches required')
    for d in decisions:
        validate_cache(d)
    n = len(decisions); nt = max(len(d.task_ids) for d in decisions); nc = max(len(d.crew_ids) for d in decisions)
    x = torch.zeros(n, nt, 42); extra = torch.zeros(n, nt, 1); worker = torch.zeros(n, nc, 54)
    tm = torch.zeros(n, nt, dtype=torch.bool); cm = torch.zeros(n, nc, dtype=torch.bool)
    for i, d in enumerate(decisions):
        a, b = len(d.task_ids), len(d.crew_ids)
        x[i, :a] = torch.tensor([r+d.global_state for r in d.task_features], dtype=torch.float32)
        extra[i, :a] = torch.tensor(d.task_extra_features, dtype=torch.float32)
        worker[i, :b] = torch.tensor([r+d.task_features[d.task_index]+d.global_state for r in d.crew_features], dtype=torch.float32)
        tm[i, :a] = torch.tensor(d.task_mask); cm[i, :b] = True
    return {'task': x, 'extra': extra, 'worker': worker, 'task_mask': tm, 'crew_mask': cm,
            'task_index': torch.tensor([d.task_index for d in decisions]),
            'crew_index': torch.tensor([d.crew_index for d in decisions]),
            'global': torch.tensor([d.global_state for d in decisions], dtype=torch.float32),
            'old_value': torch.tensor([d.old_value for d in decisions], dtype=torch.float32),
            'old_task': torch.tensor([d.old_task_log_probability for d in decisions]),
            'old_crew': torch.tensor([d.old_crew_log_probability for d in decisions]),
            'old_joint': torch.tensor([d.old_log_probability for d in decisions])}


def task_work_distributions(model, batch, indices):
    from torch.distributions import Categorical
    td = Categorical(logits=model.task_actor(batch['task'][indices], batch['extra'][indices]).squeeze(-1)
                     .masked_fill(~batch['task_mask'][indices], -1e9))
    cd = Categorical(logits=model.worker_actor(batch['worker'][indices]).squeeze(-1)
                     .masked_fill(~batch['crew_mask'][indices], -1e9))
    return td, cd


def replay_task_work_batch(model, batch, minibatch=128):
    import torch
    if minibatch <= 0:
        raise ValueError('Positive minibatch required')
    n = len(batch['old_joint'])
    role_logs = [[], []]
    with torch.no_grad():
        for ix in torch.arange(n).split(minibatch):
            td, cd = task_work_distributions(model, batch, ix)
            role_logs[0].append(td.log_prob(batch['task_index'][ix]))
            role_logs[1].append(cd.log_prob(batch['crew_index'][ix]))
    task_log = torch.cat(role_logs[0]); crew_log = torch.cat(role_logs[1])
    errors = {'task_probability_replay_error': float((task_log-batch['old_task']).abs().max()),
              'crew_probability_replay_error': float((crew_log-batch['old_crew']).abs().max()),
              'joint_probability_replay_error': float((task_log+crew_log-batch['old_joint']).abs().max())}
    for role, value in errors.items():
        if not math.isfinite(value) or value > 3e-6:
            raise RuntimeError(f'{role} exceeds tolerance: {value}')
    return {'decisions': n, **errors, 'optimizer_steps': 0}


def replay_task_work(model, decisions, minibatch=128):
    """Padded role/joint probability check without an optimizer."""
    return replay_task_work_batch(model, pack_task_work(decisions), minibatch)
