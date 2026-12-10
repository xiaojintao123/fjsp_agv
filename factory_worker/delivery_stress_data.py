"""Construct feasible deadline stress cases from one declared rule witness.

No learned policy, task-information priority or per-order portfolio minimum is
used to set promises. Absence/no-absence pairs retain identical promises.
"""
from copy import deepcopy
import heapq
from .order_environment import OrderDeliveryEnv, audit_order_schedule
from .order_data import reference_rollout
from .delivery_objective import score_deliveries
from .worker_scenarios import make_scenario


def promises_from_receipts(orders, receipts, end, slack):
    if slack < 0:
        raise ValueError('Witness slack must be nonnegative')
    score = score_deliveries(orders, receipts, end)
    if not score['all_registered_orders_complete']:
        raise ValueError('One complete joint witness is required')
    completion = {r['id']: r['completion_minutes'] for r in score['orders']}
    result = deepcopy(orders)
    for o in result:
        o['due_minutes'] = completion[o['id']]+slack
    return result


def replay_witness(instance, orders, records, terminal='GX165'):
    """Reconstruct from stored starts and crews; validate every start normally.

    Waiting until a recorded start is allowed. This matters when the same S2
    witness is replayed in S0, which may have additional earlier opportunities.
    No resource, stock, quantity or release is set from a certificate directly.
    """
    env = OrderDeliveryEnv(instance, orders, terminal=terminal)

    def clock_to(target):
        if target < env.t-1e-8:
            raise ValueError('Witness clock moves backwards')
        while env.events and env.events[0][0] <= target:
            at, _, kind, value = heapq.heappop(env.events)
            env.t = at
            env.handle_event(kind, value)
        env.t = target
        env._cache_token = None

    for r in records:
        clock_to(r['start'])
        env.start(r['operation'], tuple(r['workers']))
        if abs(env.records[-1]['end']-r['end']) > 1e-8:
            raise ValueError('Witness processing duration changed')
    clock_to(max((r['end'] for r in records), default=0.))
    audit = audit_order_schedule(env)
    score = score_deliveries(orders, env.receipts, env.t)
    if not env.done or not audit['valid'] or not score['all_registered_orders_complete']:
        raise ValueError('Stored witness failed resource/completion replay')
    if score['deadline_violation_count']:
        raise ValueError('Stored witness misses an assigned promise')
    return env, {'resource_audit': audit, 'delivery': score, 'replayed_from_starts': True}


def make_profile(bundle, profile):
    scenario = make_scenario(bundle, 'S2', profile['profile_seed'], demand_base=1)
    instance = scenario['instance']; day = instance['day_minutes']; horizon = instance['horizon']
    q = profile['normal_order_quantity']
    arrival = float(profile.get('urgent_release_minutes', day*profile['urgent_arrival_day']))
    orders = [
        {'id': 'N01', 'quantity': q, 'release_minutes': 0., 'due_minutes': horizon*.25,
         'urgent': True, 'expedite_request_minutes': day, 'tardiness_weight': 1.},
        {'id': 'N02', 'quantity': q, 'release_minutes': 0., 'due_minutes': horizon*.5,
         'urgent': False, 'tardiness_weight': 1.},
        {'id': 'U01', 'quantity': 1, 'release_minutes': arrival,
         'due_minutes': horizon*.75, 'urgent': True,
         'expedite_request_minutes': arrival,
         'tardiness_weight': 1., 'new_urgent': True},
    ]
    env, _ = reference_rollout(instance, orders, rule='edd')
    return {'profile': profile, 'instance': instance, 'provisional_orders': orders,
            'records': env.records, 'receipts': env.receipts, 'end': env.t,
            'assumptions': scenario['assumptions']}


def make_case(bundle, witness, scenario, slack, data_seed):
    instance = deepcopy(witness['instance'])
    if scenario == 'S0':
        for w in instance['workers']:
            w['unavailable'] = []
    elif scenario != 'S2':
        raise ValueError('Only paired S2/S0 stress cases are registered')
    orders = promises_from_receipts(witness['provisional_orders'], witness['receipts'], witness['end'], slack)
    env, check = replay_witness(instance, orders, witness['records'])
    case = {'data_seed': data_seed, 'scenario': scenario, 'synthetic': True,
            'profile_seed': witness['profile']['profile_seed'], 'witness_slack_minutes': slack,
            'instance': instance, 'orders': orders, 'source': bundle['source'],
            'assumptions': {**witness['assumptions'],
                'due_dates': 'Synthetic promises = completion of one S2 EDD/fastest joint witness + registered slack; no learned policy used',
                'absence_pair': 'S0 removes only absences; same orders, due dates, releases, materials, equipment and worker factors',
                'witness_scope': 'Feasibility certificate, not an optimality claim or a scored deployed algorithm'},
            'feasible_witness': check}
    return case, env
