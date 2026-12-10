"""Observable task information probes; no changes to the trained policy.

Work is a nominal processing-minute proxy, not an exact makespan bound.
Roster slack uses internal staff only, excludes already reserved staff time,
and ignores equipment, daily caps, future competition and external substitution.
It must never be interpreted as a feasibility certificate.
"""
from collections import defaultdict
import math


def available_minutes(worker, start, end, ignore_absence=False):
    """Union absences before integration, including overlapping intervals."""
    if end <= start:
        return 0.0
    if ignore_absence:
        return end - start
    intervals = sorted((max(start, a), min(end, b))
                       for a, b in worker.get('unavailable', []) if a < end and b > start)
    merged = []
    for a, b in intervals:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return end - start - sum(b-a for a, b in merged)


class TaskInformation:
    def __init__(self, env):
        import numpy as np
        self.day_minutes = env.day_minutes
        child = {k: set() for k in env.templates}
        for p, c in env.template_edges:
            child[p].add(c)
        self.descendants = {}

        def visit(k, stack):
            if k in self.descendants:
                return self.descendants[k]
            if k in stack:
                raise ValueError('Cyclic route')
            result = set()
            for c in child[k]:
                result.add(c)
                result.update(visit(c, stack | {k}))
            self.descendants[k] = frozenset(result)
            return result

        for k in child:
            visit(k, set())
        self.families = sorted(child)
        self.index = {f: i for i, f in enumerate(self.families)}
        self.teams = sorted({team for o in env.templates.values() for team in o['crews']})
        self.desc_matrix = np.array([[float(b in self.descendants[a]) for b in self.families]
                                     for a in self.families])
        self.cone_matrix = self.desc_matrix+np.eye(len(self.families))
        self.crew_matrix = np.array([[env.templates[f]['crews'].get(t, 0) for t in self.teams]
                                     for f in self.families])
        self.external_cone = {f: any(env.templates[k].get('external_cap', 0) > 0
                                    or env._source_instance.get('external_per_operation', {}).get(k, 0) > 0
                                    for k in self.descendants[f] | {f}) for f in self.families}

    def rows(self, env, ids, calendar=True):
        """Only released operations, current reservations and known rosters.

        No future releases/urgency announcements, realised completions, returns
        or feasibility-witness schedules are read.
        """
        import numpy as np
        active_work = defaultdict(float)
        busy_until = {}
        for when, _, kind, record in env.events:
            if kind != 'finish':
                continue
            oid = record['operation']
            factor = max(env.workers[w].get('duration_factor', 1.) for w in record['workers'])
            active_work[oid] += max(0., when-env.t)/factor
            for w in record['workers']:
                busy_until[w] = max(busy_until.get(w, env.t), when)
        unstarted = {k: max(0, o['quantity']-env.committed[k])*o['cycle_minutes']
                     for k, o in env.operations.items()}
        work = {k: unstarted[k]+active_work[k] for k in env.operations}
        capacity_cache = {}

        def capacity(due, ignore):
            key = (due, ignore)
            if key not in capacity_cache:
                end = min(env.horizon, max(env.t, due))
                result = defaultdict(float)
                sizes = defaultdict(int)
                for w, spec in env.workers.items():
                    if spec.get('external'):
                        continue
                    team = spec['team']
                    sizes[team] += 1
                    # A running job is already reserved, so the work below
                    # counts only unstarted units to avoid double subtraction.
                    start = max(env.t, busy_until.get(w, env.t))
                    result[team] += available_minutes(spec, start, end, ignore)
                capacity_cache[key] = (dict(result), dict(sizes))
            return capacity_cache[key]

        out = {}
        unit_cache = {}
        for oid in ids:
            o = env.operations[oid]
            order = env.specs[o['order_id']]
            if o['order_id'] not in env.released_ids:
                raise ValueError('Unreleased order in task probe')
            # The existing decoder uses promised due, with no hidden rush due.
            due = order['due_minutes']
            if (order['urgent'] and order['expedite_request_minutes'] <= env.t
                    and order.get('rush_due_minutes') is not None):
                due = order['rush_due_minutes']
            prefix = oid.rsplit('/', 1)[0]+'/'
            if prefix not in unit_cache:
                w = np.array([work[prefix+f] for f in self.families])
                u = np.array([unstarted[prefix+f] for f in self.families])
                # Explicit einsum avoids launching a large BLAS thread pool for
                # the small per-unit route matrices. Shared descendants occur once.
                down = np.einsum('ij,j->i', self.desc_matrix, w, optimize=False)
                counts = np.einsum('ij,j->i', self.desc_matrix, w > 1e-8, optimize=False)
                demand_matrix = (np.einsum('ij,jt->it', self.cone_matrix,
                                          u[:, None]*self.crew_matrix, optimize=False)
                                 if calendar else None)
                unit_cache[prefix] = down, counts, demand_matrix
            down, counts, demand_matrix = unit_cache[prefix]
            idx = self.index[o['family']]
            demand = ({team: float(v) for team, v in zip(self.teams, demand_matrix[idx]) if v > 0}
                      if calendar else {})
            margins = {}
            for ignore in ((False, True) if calendar else ()):
                cap, sizes = capacity(due, ignore)
                per_team = {team: (cap.get(team, 0.)-v)/max(1, sizes.get(team, 0))
                            for team, v in demand.items() if v > 0}
                margins[ignore] = min(per_team.values(), default=due-env.t)
            values = {
                'remaining_work_minutes': work[oid],
                'downstream_work_minutes': float(down[idx]),
                'downstream_unfinished_families': int(counts[idx]),
                'internal_roster_slack_minutes': margins.get(False),
                'ignore_absence_slack_minutes': margins.get(True),
                'absence_slack_loss_minutes': margins[True]-margins[False] if calendar else None,
                'unstarted_cone_team_person_minutes': dict(demand),
                'cone_has_external_option': self.external_cone[o['family']],
            }
            if any(values[k] is not None and not math.isfinite(values[k]) for k in (
                    'remaining_work_minutes', 'downstream_work_minutes',
                    'internal_roster_slack_minutes', 'ignore_absence_slack_minutes')):
                raise ValueError('Nonfinite observable feature')
            out[oid] = values
        return out


MODES = ('frozen', 'remaining', 'downstream', 'calendar', 'ignore_absence')


def probe_selection(ids, allowed, logits, rows, mode):
    """One diagnostic priority at a time; original actor resolves exact ties."""
    legal = [i for i, ok in enumerate(allowed) if ok]
    if not legal:
        raise ValueError('Empty eligibility')
    if mode == 'frozen':
        return max(legal, key=lambda i: float(logits[i]))
    field, sign = {
        'remaining': ('remaining_work_minutes', 1),
        'downstream': ('downstream_work_minutes', 1),
        'calendar': ('internal_roster_slack_minutes', -1),
        'ignore_absence': ('ignore_absence_slack_minutes', -1),
    }[mode]
    return max(legal, key=lambda i: (round(sign*rows[ids[i]][field], 8), float(logits[i])))
