"""One observable absolute-work feature, independent of the worker inputs."""
from collections import defaultdict
import math
from .order_environment import WAIT

WORK_SCHEMA = 'task_only_absolute_work_v1'


def absolute_work_minutes(env, ids):
    """Unstarted nominal work plus observed nominal residual of running units.

    Only finish reservations of already running jobs are read. Future order
    releases, promises, urgency events and witness schedules are not features.
    """
    active = defaultdict(float)
    for when, _, kind, record in env.events:
        if kind != 'finish':
            continue
        factor = max(env.workers[w].get('duration_factor', 1.) for w in record['workers'])
        active[record['operation']] += max(0., when-env.t)/factor
    result = []
    for oid in ids:
        if oid == WAIT:
            result.append(0.)
            continue
        if oid not in env.operations or env.operations[oid]['order_id'] not in env.released_ids:
            raise ValueError('Absolute-work feature requires a released task')
        op = env.operations[oid]
        work = max(0, op['quantity']-env.committed[oid])*op['cycle_minutes']+active[oid]
        if not math.isfinite(work) or work < 0:
            raise ValueError('Invalid absolute remaining work')
        result.append(float(work))
    return result


def work_snapshot(env, ids):
    scale = float(env.day_minutes)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('Positive fixed workday scale required')
    raw = absolute_work_minutes(env, ids)
    # Fixed units conversion, without clipping, batch Min-Max or a running norm.
    return raw, [[v/scale] for v in raw], scale
