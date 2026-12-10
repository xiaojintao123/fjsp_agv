"""Named plain-Adam migration and strict task-work checkpoint restoration."""
from copy import deepcopy
import math
import random
import torch

from .work_features import WORK_SCHEMA
from .task_work_policy import migrate_legacy

OPTIMIZER_SCHEMA = 'named_adam_task_work_v1'
LEGACY_ORDER = 'factory_order_20_12_22_parameters_v1'
LEGACY_NAMES = tuple(f'{role}.{layer}.{part}' for role in ('task_actor', 'worker_actor', 'critic')
                     for layer in (0, 2, 4) for part in ('weight', 'bias'))


def _plain_adam_group(group):
    if any(group.get(k, False) for k in ('amsgrad', 'maximize', 'capturable', 'differentiable', 'fused')) or group.get('weight_decay', 0) != 0:
        raise ValueError('Only the registered plain Adam configuration is supported')
    if not math.isfinite(float(group['lr'])) or group['lr'] <= 0:
        raise ValueError('Invalid Adam learning rate')
    if (len(group['betas']) != 2 or any(not math.isfinite(float(v)) or not 0 <= v < 1 for v in group['betas'])
            or not math.isfinite(float(group['eps'])) or group['eps'] <= 0):
        raise ValueError('Invalid Adam betas/epsilon')


def _validate_state(param, state):
    if not state: return
    if set(state) != {'step', 'exp_avg', 'exp_avg_sq'}:
        raise ValueError('Unsupported Adam state fields')
    value = float(state['step'])
    if not math.isfinite(value) or value < 0 or int(value) != value:
        raise ValueError('Invalid Adam step counter')
    for key in ('exp_avg', 'exp_avg_sq'):
        v = state[key]
        if v.shape != param.shape or v.dtype != param.dtype or not bool(torch.isfinite(v).all()):
            raise ValueError('Adam moment shape/dtype/value mismatch')
    if bool((state['exp_avg_sq'] < 0).any()):
        raise ValueError('Negative Adam second moment')


def _restore_named(model, saved, names_by_group):
    named = dict(model.named_parameters()); groups = saved['param_groups']
    if len(groups) != len(names_by_group): raise ValueError('Adam group/name count mismatch')
    flat = [n for names in names_by_group for n in names]
    if len(flat) != len(set(flat)) or set(flat) != set(named):
        raise ValueError('Optimizer names must cover each model parameter exactly once')
    ids = [i for g in groups for i in g['params']]
    if len(ids) != len(set(ids)) or not set(saved['state']).issubset(ids):
        raise ValueError('Duplicate or unknown optimizer parameter IDs')
    actual_groups = []
    for group, names in zip(groups, names_by_group):
        _plain_adam_group(group)
        if len(group['params']) != len(names): raise ValueError('Adam parameter/name count mismatch')
        if 'param_names' in group and list(group['param_names']) != list(names):
            raise ValueError('Stored optimizer name metadata disagrees')
        for pid, name in zip(group['params'], names): _validate_state(named[name], saved['state'].get(pid, {}))
        meta = {k: deepcopy(v) for k, v in group.items() if k not in ('params', 'param_names')}
        actual_groups.append({**meta, 'params': [named[name] for name in names]})
    optimizer = torch.optim.Adam(actual_groups, lr=groups[0]['lr'])
    optimizer.load_state_dict(deepcopy(saved))
    for group, names in zip(optimizer.param_groups, names_by_group):
        for param in group['params']: _validate_state(param, optimizer.state.get(param, {}))
    return optimizer


def restore_legacy_adam(model, checkpoint, *, certified_order=None):
    if tuple(dict(model.named_parameters())) != LEGACY_NAMES:
        raise ValueError('Unrecognised legacy model layout')
    saved = checkpoint['optimizer']
    names = checkpoint.get('optimizer_param_names')
    if names is None:
        if certified_order != LEGACY_ORDER or len(saved['param_groups']) != 1:
            raise ValueError('Legacy optimizer has no names; certified source order is required')
        if saved['param_groups'][0]['params'] != list(range(len(LEGACY_NAMES))):
            raise ValueError('Unrecognised positional IDs in unnamed legacy optimizer')
        names = [list(LEGACY_NAMES)]
    return _restore_named(model, saved, names)


def optimizer_by_name(model, optimizer):
    by_id = {id(p): name for name, p in model.named_parameters()}
    groups = []; state = {}; seen = set()
    for group in optimizer.param_groups:
        names = []
        for p in group['params']:
            if id(p) not in by_id or id(p) in seen: raise ValueError('Optimizer/model parameter identity mismatch')
            seen.add(id(p)); name = by_id[id(p)]; names.append(name)
            _validate_state(p, optimizer.state.get(p, {}))
            state[name] = deepcopy(optimizer.state.get(p, {}))
        groups.append({**{k: deepcopy(v) for k, v in group.items() if k not in ('params', 'param_names')}, 'param_names': names})
    if seen != set(by_id): raise ValueError('Optimizer misses a model parameter')
    return {'groups': groups, 'state': state}


def mapped_name(name):
    return 'task_actor.base.'+name[len('task_actor.'):] if name.startswith('task_actor.') else name


def migrate_adam(legacy, old_optimizer, model):
    if getattr(model, 'schema', None) != WORK_SCHEMA: raise ValueError('Task-work schema required')
    old_named = dict(legacy.named_parameters()); new_named = dict(model.named_parameters())
    old_view = optimizer_by_name(legacy, old_optimizer)
    if set(new_named) != {mapped_name(n) for n in old_named} | {'task_actor.work_weight'}:
        raise ValueError('Unexpected new model parameter layout')
    for name, p in old_named.items():
        if not torch.equal(p, new_named[mapped_name(name)]): raise ValueError('Model weights must migrate before optimizer state')
    if bool(model.task_actor.work_weight.count_nonzero()): raise ValueError('Warm migration requires a neutral work column')
    groups = []
    for g in old_view['groups']:
        names = [mapped_name(n) for n in g['param_names']]
        meta = {k: deepcopy(v) for k, v in g.items() if k != 'param_names'}
        groups.append({**meta, 'params': [new_named[n] for n in names], 'param_names': names})
    task_groups = [g for g in old_view['groups'] if 'task_actor.0.weight' in g['param_names']]
    if len(task_groups) != 1: raise ValueError('Ambiguous task optimizer hyperparameters')
    meta = {k: deepcopy(v) for k, v in task_groups[0].items() if k != 'param_names'}
    groups.append({**meta, 'params': [model.task_actor.work_weight], 'param_names': ['task_actor.work_weight']})
    optimizer = torch.optim.Adam(groups, **deepcopy(old_optimizer.defaults))
    for name, state in old_view['state'].items():
        if state: optimizer.state[new_named[mapped_name(name)]] = deepcopy(state)
    # Lazy empty state gives a real counter0/zero moments without imposing a
    # torch-version-dependent step tensor dtype. Its first active update is1.
    validate_task_work_optimizer(model, optimizer)
    return optimizer


def validate_task_work_optimizer(model, optimizer):
    view = optimizer_by_name(model, optimizer)
    for group, meta in zip(optimizer.param_groups, view['groups']):
        _plain_adam_group(group)
        if list(group.get('param_names', ())) != meta['param_names']:
            raise ValueError('Use a named task-work optimizer; positional optimizer loading is unsafe')
    return view


def make_task_work_checkpoint(model, optimizer, *, source=None, torch_rng=None, python_rng=None,
                              kind='warm_migrated_untrained', adapter_training_episodes=0):
    if kind not in ('warm_migrated_untrained', 'technical_update_fixture', 'training_boundary'):
        raise ValueError('Unrecognised checkpoint kind')
    if isinstance(adapter_training_episodes, bool) or not isinstance(adapter_training_episodes, int) or adapter_training_episodes < 0:
        raise ValueError('Invalid adapter training episode count')
    view = validate_task_work_optimizer(model, optimizer)
    return {'schema': WORK_SCHEMA, 'optimizer_schema': OPTIMIZER_SCHEMA,
            'state_dict': deepcopy(model.state_dict()), 'optimizer': deepcopy(optimizer.state_dict()),
            'optimizer_param_names': [g['param_names'] for g in view['groups']],
            'torch_rng': (torch.get_rng_state() if torch_rng is None else torch_rng).clone(),
            'python_rng': deepcopy(random.getstate() if python_rng is None else python_rng),
            'source': deepcopy(source), 'kind': kind, 'adapter_training_episodes': adapter_training_episodes,
            'optimizer_migrated': True}


def load_task_work_checkpoint(payload, *, restore_rng=False, allow_technical_fixture=False):
    if payload.get('schema') != WORK_SCHEMA or payload.get('optimizer_schema') != OPTIMIZER_SCHEMA:
        raise ValueError('Incompatible model/optimizer checkpoint schema')
    if payload.get('kind') not in ('warm_migrated_untrained', 'technical_update_fixture', 'training_boundary'):
        raise ValueError('Unrecognised checkpoint kind')
    if payload.get('kind') == 'technical_update_fixture' and not allow_technical_fixture:
        raise ValueError('A technical update fixture is not a training checkpoint')
    from .policy import WorkerCooperativePolicy
    with torch.random.fork_rng(devices=[]):
        model = migrate_legacy(WorkerCooperativePolicy(20, 12, 22))
        model.load_state_dict(payload['state_dict'])
    optimizer = _restore_named(model, payload['optimizer'], payload['optimizer_param_names'])
    validate_task_work_optimizer(model, optimizer)
    if restore_rng:
        torch.set_rng_state(payload['torch_rng']); random.setstate(payload['python_rng'])
    return model, optimizer
