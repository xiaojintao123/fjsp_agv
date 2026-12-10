"""Compile the six-sheet factory workbook into a runnable unit-flow instance.

Design decisions are explicit and printed with the bundle:

* operation targets are independent demands (no BOM explosion);
* every source precedence edge is a non-consuming progress link with ratio 1
  (child unit k needs at least k completed parent units);
* the ten operations that list material demand consume it per produced unit
  (``material_mode="per_unit"``); the header "first input" is read as the point
  where a material first enters the route, not as a one-off withdrawal;
* daily output limit is the workbook's maximum capacity column;
* equipment is a pool of identical units, no alternative-machine choice;
* external staff are a universal-substitute pool capped by the per-operation
  column and the daily limit in the parameter sheet.

Nothing here invents AGV, machine alternatives or worker proficiency.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from fractions import Fraction
from pathlib import Path

from .environment import WorkCalendar
from .workbook import import_factory

EPOCH = datetime(1899, 12, 30)


def serial_date(value):
    if value in (None, ""):
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return (EPOCH + timedelta(days=float(value))).date().isoformat()
    return str(value)


def _split(text):
    return [x.strip() for x in str(text or "").replace("，", ",").split(",") if x.strip()]


def build_bundle(workbook_path, external_pool=30, external_daily_limit=30):
    data = import_factory(workbook_path)
    params = data["parameters"]
    start = serial_date(params.get("开始日期"))
    end = serial_date(params.get("结束日期"))
    shift = str(params.get("班次时段", "09:00-17:00")).replace("－", "-")
    holidays = _split(params.get("法定节假日", ""))
    overtime = _split(params.get("节假日加班日", ""))
    calendar = WorkCalendar(start, end, shift=shift, holidays=holidays, overtime=overtime)

    operations, edges = [], []
    for o in data["operations"]:
        crews = {k: int(v) for k, v in o["crews"].items()}
        equipment = {k: int(v) for k, v in o["equipment"].items()}
        materials = {k: int(v) for k, v in o["materials"].items()}
        operation = {
            "id": o["id"], "name": o["name"], "quantity": int(o["quantity"]),
            "completed": int(o["completed"]), "cycle_minutes": float(o["cycle_minutes"]),
            "daily_cap": int(o["maximum_capacity_raw"]),
            "suggested_daily": int(o["suggested_capacity_raw"]),
            "crews": crews, "equipment": equipment, "materials": materials,
            "material_mode": "per_unit",
            "external_cap": int(o["external_workers_raw"] or 0),
            "release": calendar.productive(o["earliest"]) if o["earliest"] else 0,
            "due": calendar.productive(o["due"]) if o["due"] else None,
            "flag": o["flag_raw"],
        }
        operations.append(operation)
        for p in o["predecessors"]:
            edges.append({"parent": p, "child": o["id"], "ratio": 1, "type": "progress"})

    # A zero-output breakpoint is an explicit release restriction, not a
    # disruption to be silently skipped in newly compiled training instances.
    by_id={o['id']:o for o in operations}
    for point in data.get('breakpoints',[]):
        if point['completed_threshold']!=0:
            raise ValueError('Nonzero-output breakpoint needs a split operation model')
        op=by_id[point['operation']]
        op['release']=max(op['release'],calendar.productive(point['resume']))

    workers = [{"id": w["id"], "team": w["team"]} for w in data["workers"]]
    if external_pool:
        workers += [{"id": f"EXT{i:03d}", "team": None, "external": True,
                     "universal_substitute": True} for i in range(1, external_pool + 1)]

    equipment = {e["id"]: int(e["available"]) for e in data["equipment"]}
    materials = {m["id"]: int(m["stock_raw"] or 0) for m in data["materials"]}

    orders = []
    for o in data["orders"]:
        orders.append({"id": o["id"], "name": o["name"], "quantity": int(o["quantity"]),
                       "due": serial_date(o["due"]), "allowance_days": int(o["allowance_days"]),
                       "due_minutes": calendar.productive(serial_date(o["due"]))})

    bundle = {
        "source": data["source"],
        "instance": {
            "operations": operations, "workers": workers, "equipment": equipment,
            "edges": edges, "materials": materials, "material_arrivals": [],
            "day_minutes": calendar.minutes, "horizon": calendar.horizon,
            "max_parallel": int(params.get("单工序最大并行组", 12)),
            "external_per_operation": {o["id"]: o["external_cap"] for o in operations},
            "external_daily_limit": external_daily_limit,
        },
        "orders": orders,
        "calendar": {"start": start, "end": end, "shift": shift,
                     "working_days": len(calendar.days), "day_minutes": calendar.minutes,
                     "horizon": calendar.horizon},
        "assumptions": {
            "precedence": "all 157 source edges progress, ratio 1, non-consuming",
            "material": "per-unit consumption at the ten listed entry operations",
            "capacity": "daily limit = maximum capacity column; suggested capacity kept as metadata",
            "equipment": "pool of identical units; no alternative machine choice",
            "orders": "12 targets share the route and finish at GX165; TTC uses EDD allocation",
            "breakpoints": "zero-output breakpoints compiled into release restrictions; old saved runs retained",
        },
    }
    return bundle, calendar, data


def downstream_work(operations, edges):
    """Longest downstream work content (worker-minutes) used by the baseline rule."""
    load = {o["id"]: float(o["quantity"]) * float(o["cycle_minutes"]) * sum(o["crews"].values())
            for o in operations}
    succ = {o["id"]: [] for o in operations}
    for e in edges:
        succ[e["parent"]].append(e["child"])
    memo = {}

    def walk(oid):
        if oid in memo:
            return memo[oid]
        memo[oid] = load[oid] + max((walk(c) for c in succ[oid]), default=0.0)
        return memo[oid]

    return {o["id"]: walk(o["id"]) for o in operations}


def order_ttc(records, orders, op_id="GX165"):
    """Allocate finished units to orders by earliest due date and compute TTC."""
    finishes = sorted((r for r in records if r["operation"] == op_id), key=lambda r: (r["end"], r["unit"]))
    ordered = sorted(orders, key=lambda o: (o["due_minutes"], o["id"]))
    rows, cumulative = [], 0
    for order in ordered:
        cumulative += order["quantity"]
        if cumulative > len(finishes):
            rows.append({**order, "completion_minutes": None, "ttc_minutes": None, "late": None})
            continue
        completion = finishes[cumulative - 1]["end"]
        lateness = completion - order["due_minutes"]
        rows.append({**order, "completion_minutes": completion,
                     "lateness_minutes": lateness, "earliness_minutes": max(0.0,-lateness),
                     "ttc_minutes": max(0.0,lateness), "late": lateness > 0})
    return rows
