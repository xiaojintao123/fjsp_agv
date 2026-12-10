"""Reproducible simulated worker profiles derived from the unchanged template.

S0/S1/S2/S3 form an efficiency x planned-absence factorial. S4 adds a
separately labelled physical outsourcing-capacity change. No variant routing,
transport, energy or observational factory measurements are invented here.
"""
from copy import deepcopy
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import json
import random

SCENARIOS={
    "S0":{"efficiency":False,"absence":False,"expand_outsourcing":False},
    "S1":{"efficiency":True,"absence":False,"expand_outsourcing":False},
    "S2":{"efficiency":False,"absence":True,"expand_outsourcing":False},
    "S3":{"efficiency":True,"absence":True,"expand_outsourcing":False},
    "S4":{"efficiency":True,"absence":True,"expand_outsourcing":True},
}


def make_scenario(bundle,name,seed,demand_base=None):
    if name not in SCENARIOS:raise ValueError(name)
    settings=SCENARIOS[name];rng=random.Random(seed)
    instance=deepcopy(bundle["instance"])
    if demand_base is not None:
        base=sum(o["quantity"] for o in bundle["orders"])
        for op in instance["operations"]:
            if op["quantity"]%base:raise ValueError("Demand scaling must preserve integer template multipliers")
            op["quantity"]=op["quantity"]//base*demand_base
    teams=defaultdict(list)
    for worker in instance["workers"]:
        if not worker.get("external"):teams[worker["team"]].append(worker)
        worker["duration_factor"]=1.0
        worker["unavailable"]=[]
        worker["profile_source"]="constructed simulation; not measured worker performance"
    for team,workers in sorted(teams.items()):
        workers.sort(key=lambda w:w["id"])
        factors=[0.8+0.4*i/max(1,len(workers)-1) for i in range(len(workers))]
        rng.shuffle(factors)
        absent_id=rng.randrange(len(workers))
        first_day=rng.randint(2,7);length=rng.randint(1,2)
        for i,w in enumerate(workers):
            w["duration_factor"]=round(factors[i],8) if settings["efficiency"] else 1.0
            if settings["absence"] and i==absent_id:
                w["unavailable"]=[[first_day*instance["day_minutes"],(first_day+length)*instance["day_minutes"]]]
    if settings["expand_outsourcing"]:
        for op in instance["operations"]:
            if set(op["crews"]) & {"002","003"}:
                instance["external_per_operation"][op["id"]]=3
    return {"scenario":name,"data_seed":seed,"demand_base":demand_base or sum(o["quantity"] for o in bundle["orders"]),
            "synthetic":True,"settings":settings,"source":bundle["source"],"instance":instance,
            "assumptions":{**bundle["assumptions"],
              "processing_duration":"base unit time multiplied by slowest assigned worker factor; all required workers occupied for that duration",
              "efficiency":"within each team factors 0.8..1.2, mean 1, permuted by data seed; no empirical claim",
              "absence":"planned, known at scheduling time; no new unit may overlap a worker absence",
              "scope":"processing and workforce study; no transport/energy/variant-route simulation"}}


def register_protocol(out,source_hashes):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    protocol={
      "study":"worker selection identifiability and bounded pilot",
      "synthetic":True,"source_hashes":source_hashes,
      "scenario_design":SCENARIOS,
      "primary_metric":"productive makespan; order TTC also reported using explicitly assumed GX165 EDD mapping",
      "control":"fixed downstream-work task rule; only crew selection is learned",
      "baselines":["least_load","earliest_finish","availability_aware"],
      "training_seeds":[610,611,612],"episodes_per_seed":6,
      "training_data_seeds":[9000,9001,9002,9003,9004,9005],"training_scenarios":["S1","S3"],
      "training_demand_base":2,
      "validation_data_seeds":[9100,9101],"validation_demand_base":3,
      "test_data_seeds":[9200,9201],"test_demand_base":3,
      "full_scale_confirmation":{"scenario":"S3","data_seed":9300,"demand_base":21},
      "model_selection":"no test selection; report final episode 6 only",
      "decision_gate":"retain prototype if pilot finishes with valid schedules and exact probability replay; no claim of dominance from pilot",
      "reporting":"all scenarios/seeds retained; failures and infeasible results separate from ranking",
    }
    target=out/"protocol.json"
    encoded=json.dumps(protocol,ensure_ascii=False,indent=2).encode()
    if target.exists() and target.read_bytes()!=encoded:raise ValueError("Protocol already exists; use a new run directory")
    target.write_bytes(encoded)
    (out/"protocol.sha256").write_text(sha256(encoded).hexdigest(),encoding="utf-8")
    return protocol

