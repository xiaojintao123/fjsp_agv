"""Delivery-first evaluation for promised deadlines and expedite response.

Requires explicit order-labelled delivery receipts. It never assigns finished
units to orders after the fact via EDD, and it never treats unfinished orders
as on-time completions. Timestamps are productive minutes in one common epoch.
"""
from collections import defaultdict
from math import isfinite


# Match the simulator's absolute clock-comparison precision. This is 0.6us,
# not an operational extension of a promised deadline; no timestamps change.
DEADLINE_ABS_TOL_MINUTES = 1e-8


def deadline_delay(stop, due):
    gap = stop-due
    return gap if gap > DEADLINE_ABS_TOL_MINUTES else 0.0


def _number(value,name):
    value=float(value)
    if not isfinite(value):raise ValueError(f"{name} must be finite")
    return value


def validate_orders(orders):
    result={}
    for item in orders:
        oid=str(item['id'])
        if oid in result:raise ValueError('Duplicate order ID')
        qty=item['quantity']
        if isinstance(qty,bool) or not isinstance(qty,int) or qty<=0:raise ValueError('Positive integer order quantity required')
        release=_number(item['release_minutes'],'release')
        if release<0:raise ValueError('Negative release time')
        due=_number(item['due_minutes'],'due')
        urgent=item.get('urgent',False)
        if not isinstance(urgent,bool):raise ValueError('urgent must be Boolean')
        requested=_number(item.get('expedite_request_minutes',release),'expedite request') if urgent else None
        if urgent and requested<release:raise ValueError('Expedite request precedes order release')
        weight=_number(item.get('tardiness_weight',1.0),'weight')
        if weight<=0:raise ValueError('Positive tardiness weight required')
        rush_due=item.get('rush_due_minutes')
        if rush_due is not None:
            rush_due=_number(rush_due,'rush due')
            if not urgent or rush_due>due:raise ValueError('An earlier rush due requires an urgent order')
        result[oid]={**item,'id':oid,'quantity':qty,'release_minutes':release,'due_minutes':due,
                     'urgent':urgent,'expedite_request_minutes':requested,
                     'tardiness_weight':weight,'rush_due_minutes':rush_due}
    return result


def visible_orders(orders,now):
    """Filter future orders and future expedite announcements from observations."""
    now=_number(now,'now');result=[]
    for o in validate_orders(orders).values():
        if o['release_minutes']>now:continue
        urgent=o['urgent'] and o['expedite_request_minutes']<=now
        result.append({**o,'urgent':urgent,
                       'expedite_request_minutes':o['expedite_request_minutes'] if urgent else None,
                       'rush_due_minutes':o['rush_due_minutes'] if urgent else None})
    return result


def score_deliveries(orders,receipts,as_of):
    """Return exact completed-order costs and lower bounds for unfinished work.

    Each receipt needs receipt_id, order_id, time and quantity. Future receipts
    are ignored at a historical cutoff; their completion times do not leak into
    the state or the accrued-cost calculation.
    """
    now=_number(as_of,'as_of');specs=validate_orders(orders)
    if now<0:raise ValueError('Negative evaluation cutoff')
    events=defaultdict(list);seen=set()
    for receipt in receipts:
        when=_number(receipt['time'],'receipt time')
        if when>now:continue
        if 'order_id' not in receipt or 'receipt_id' not in receipt:
            raise ValueError('Explicit order_id and receipt_id required; no EDD attribution fallback')
        oid=str(receipt['order_id']);rid=str(receipt['receipt_id'])
        if oid not in specs or rid in seen:raise ValueError('Unknown order or duplicate receipt')
        n=receipt.get('quantity',1)
        if isinstance(n,bool) or not isinstance(n,int) or n<=0:raise ValueError('Positive integer receipt quantity required')
        if when<specs[oid]['release_minutes']:raise ValueError('Receipt precedes order release')
        seen.add(rid);events[oid].append((when,n))
    rows=[]
    for oid,o in specs.items():
        if o['release_minutes']>now:continue
        delivered=0;completion=None
        for when,n in sorted(events[oid]):
            delivered+=n
            if delivered>o['quantity']:raise ValueError('Delivered quantity exceeds order target')
            if delivered==o['quantity']:completion=when
        urgent=o['urgent'] and o['expedite_request_minutes']<=now
        due=o['rush_due_minutes'] if urgent and o['rush_due_minutes'] is not None else o['due_minutes']
        stop=completion if completion is not None else now
        delay=deadline_delay(stop,due)
        response=max(0.0,stop-o['expedite_request_minutes']) if urgent else 0.0
        rows.append({'id':oid,'urgent':urgent,'quantity':o['quantity'],'delivered':delivered,
                     'complete':completion is not None,'completion_minutes':completion,
                     'effective_due_minutes':due,'on_time':delay==0.0 if completion is not None else None,
                     'tardiness_minutes':delay if completion is not None else None,
                     'weighted_tardiness_lower_bound':delay*o['tardiness_weight'],
                     'overdue':delay>0.0,'expedite_response_lower_bound':response,
                     'expedite_response_minutes':response if completion is not None and urgent else None,
                     'release_after_due':deadline_delay(o['release_minutes'],due)>0.0})
    all_complete=all(r['complete'] for r in rows)
    tardiness=sum(r['weighted_tardiness_lower_bound'] for r in rows)
    response=sum(r['expedite_response_lower_bound'] for r in rows)
    return {'as_of':now,'released_orders':len(rows),'unreleased_orders':len(specs)-len(rows),
            'all_released_orders_complete':all_complete,
            'all_registered_orders_complete':all_complete and len(rows)==len(specs),
            'on_time_rate':sum(r['on_time'] is True for r in rows)/len(rows) if rows and all_complete else None,
            'deadline_violation_count':sum(r['overdue'] for r in rows),
            'weighted_tardiness_minutes':tardiness if all_complete else None,
            'weighted_tardiness_lower_bound':tardiness,
            'expedite_response_minutes':response if all_complete else None,
            'expedite_response_lower_bound':response,
            'requires_resource_or_deadline_review':any(r['overdue'] or r['release_after_due'] for r in rows),
            'makespan_minutes':max((r['completion_minutes'] for r in rows if r['complete']),default=0) if all_complete else None,
            'orders':rows}


def delivery_rank(score):
    """Lexicographic diagnostic: promised delivery first, expedite response next.

    Any nonzero deadline-violation result still requires explicit escalation;
    this ranking does not authorize a production plan that misses promises.
    """
    if not score['all_registered_orders_complete']:
        raise ValueError('Cannot rank an unfinished plan as a completed delivery solution')
    return (score['deadline_violation_count'],score['weighted_tardiness_minutes'],
            score['expedite_response_minutes'],score['makespan_minutes'])


def accrued_delivery_cost_increment(orders,receipts,start,end):
    if end<start:raise ValueError('Time must be monotone')
    before=score_deliveries(orders,receipts,start)
    after=score_deliveries(orders,receipts,end)
    delay=after['weighted_tardiness_lower_bound']-before['weighted_tardiness_lower_bound']
    response=after['expedite_response_lower_bound']-before['expedite_response_lower_bound']
    if delay<-1e-8 or response<-1e-8:raise ValueError('Nonmonotone receipt history or deadline update')
    # Return separate costs. Do not silently scalarize deadline protection and
    # rush speed with an arbitrary penalty coefficient.
    return {'deadline_delay_cost':max(0.0,delay),'expedite_wait_cost':max(0.0,response)}

