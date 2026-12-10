"""Released-operation value inputs; no actor, future queue or outcome inputs."""
from copy import deepcopy

from .aligned_value_features import features as resource_features


ORDERS = ('N01', 'N02', 'U01')


def operation_names(families):
    return ([f'{order}.{family}.{field}' for order in ORDERS for family in families
             for field in ('completed_fraction', 'WIP_fraction')]
            + [f'{family}.{field}' for family in families
               for field in ('daily_used_fraction', 'active_fraction')])


def features(env, teams, families):
    g, resource = resource_features(env, teams)
    counts = {}
    for oid, op in env.operations.items():
        order = op['order_id']
        if order not in env.released_ids:
            raise ValueError('Unreleased operation in visible environment')
        key = order, op['family']
        qty, completed, active = counts.get(key, (0., 0., 0.))
        counts[key] = (qty+op['quantity'], completed+env.completed[oid],
                       active+env.committed[oid]-env.completed[oid])
    operation = []
    for order in ORDERS:
        for family in families:
            qty, done, wip = counts.get((order, family), (0., 0., 0.))
            operation.extend((done/max(1., qty), wip/max(1., qty)))
    for family in families:
        template = env.templates[family]
        operation.extend((env.family_daily.get((env.day, family), 0)/max(1, template['daily_cap']),
                          env.family_active.get(family, 0)/max(1, env.max_parallel)))
    if any(not -1e-9 <= x <= 1+1e-9 for x in operation):
        raise RuntimeError('Operation fractions outside known physical bounds')
    return g, resource+operation


def blindness_check(env, teams, families):
    before = features(env, teams, families)
    other = deepcopy(env)
    changed = 0
    for order in list(other.specs.values())+other._original_orders:
        if order['id'] not in other.released_ids:
            order['quantity'] += 7
            order['due_minutes'] += 12345.
            order['release_minutes'] += 321.
            changed += 1
        if order['urgent'] and order['expedite_request_minutes'] > other.t:
            order['expedite_request_minutes'] = max(order['release_minutes'], order['expedite_request_minutes']+123.)
            order['rush_due_minutes'] = (order.get('rush_due_minutes') or order['due_minutes'])-77.
    if features(other, teams, families) != before:
        raise RuntimeError('Hidden order or unannounced expedite leaked into value inputs')
    return {'features_identical': True, 'unreleased_records_perturbed': changed}
