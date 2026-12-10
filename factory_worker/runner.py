"""Bounded technical verification and explicit-model training utilities."""
from pathlib import Path
import json
import random
import sys

from .environment import UnitFlowEnv, check_schedule, DefinitionRequired


def torch_runtime():
    try:
        import torch
    except ModuleNotFoundError:
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"_pylib"))
        import torch
    torch.set_num_threads(1)
    return torch


def technical_instance():
    """Small synthetic test only; never a substitute for factory data."""
    return {
      "operations":[
        {"id":"part_a","quantity":8,"daily_cap":4,"cycle_minutes":8,"crews":{"assembly":2},"equipment":{"press":1}},
        {"id":"part_b","quantity":4,"daily_cap":4,"cycle_minutes":12,"crews":{"assembly":2},"equipment":{"press":1}},
        {"id":"join","quantity":4,"daily_cap":3,"cycle_minutes":10,"crews":{"assembly":2,"crane":1},"equipment":{"bench":1}}],
      "workers":[{"id":f"w{i}","team":"assembly"} for i in range(4)]+[{"id":"crane1","team":"crane"}],
      "equipment":{"press":2,"bench":1},
      "edges":[{"parent":"part_a","child":"join","ratio":2,"type":"consume"},
               {"parent":"part_b","child":"join","ratio":1,"type":"consume"}],
      "day_minutes":60,"horizon":600,
    }


def rollout(env,policy=None,deterministic=False,baseline="shortest",limit=100000):
    decisions=[];rewards=[]
    while not env.done:
        env.advance()
        if env.done:
            break
        ready=env.ready()
        if policy is not None:
            d=policy.act(env,deterministic=deterministic)
            decisions.append(d)
            oid,crew=d.task_id,d.worker_ids
        else:
            if baseline=="shortest":
                oid=min(ready,key=lambda k:(env.operations[k]["cycle_minutes"],k))
            elif baseline=="due_date":
                oid=min(ready,key=lambda k:(env.operations[k].get("due",float("inf")),k))
            elif baseline=="random":
                oid=random.choice(ready)
            else:
                raise ValueError("Unknown baseline")
            crew=env.crew_options(oid)[0]
        before=env.t
        env.start(oid,crew)
        dt=env.advance()
        rewards.append(-(env.t-before)/env.horizon)
        if len(rewards)>limit:
            raise RuntimeError("Decision limit; no training update performed")
    audit=check_schedule(env)
    if not audit["valid"]:
        raise RuntimeError(f"Independent schedule check failed: {audit['errors']}")
    return decisions,rewards,audit


def smoke(out_dir,episodes=3,seed=7):
    torch=torch_runtime()
    from .policy import WorkerCooperativePolicy,ppo_update
    torch.manual_seed(seed);random.seed(seed)
    model=WorkerCooperativePolicy()
    optimizer=torch.optim.Adam(model.parameters(),lr=3e-4)
    initial={k:v.detach().clone() for k,v in model.state_dict().items()}
    rows=[]
    for ep in range(episodes):
        env=UnitFlowEnv(**technical_instance())
        decisions,rewards,audit=rollout(env,model)
        errors=[abs(float(model.evaluate(d)[0].detach())-d.old_log_probability) for d in decisions]
        max_error=max(errors,default=0)
        if max_error>1e-6:
            raise RuntimeError("Sample/cache/update probability mismatch")
        stats=ppo_update(model,optimizer,decisions,rewards)
        rows.append({"episode":ep+1,**audit,"max_log_probability_replay_error":max_error,**stats})
    role_changed={name:any(not torch.equal(initial[k],v) for k,v in model.state_dict().items() if k.startswith(name))
                  for name in ("task_actor","worker_actor","critic")}
    if not all(role_changed.values()):
        raise RuntimeError(f"A policy role did not update: {role_changed}")
    baseline={}
    for name in ("shortest","due_date","random"):
        _,_,audit=rollout(UnitFlowEnv(**technical_instance()),baseline=name)
        baseline[name]=audit
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    result={"scope":"synthetic technical smoke only; no factory optimization or independent generalization claim",
            "episodes":rows,"role_parameters_changed":role_changed,"baseline_checks":baseline}
    (out/"technical_smoke.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    torch.save(model.state_dict(),out/"technical_smoke.pt")
    return result


def train_explicit_model(path,out_dir,episodes,seed):
    """Training requires a complete reviewed model, not just an imported workbook."""
    bundle=json.loads(Path(path).read_text(encoding="utf-8"))
    from .model_admission import require_reviewed_bundle
    require_reviewed_bundle(bundle)
    torch=torch_runtime()
    from .policy import WorkerCooperativePolicy,ppo_update
    torch.manual_seed(seed);random.seed(seed)
    model=WorkerCooperativePolicy();optimizer=torch.optim.Adam(model.parameters(),lr=3e-4)
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    if (out/"training.jsonl").exists():
        raise ValueError("Use a new run directory; previous results are retained")
    (out/"protocol.json").write_text(json.dumps(bundle,ensure_ascii=False,indent=2),encoding="utf-8")
    for ep in range(episodes):
        env=UnitFlowEnv(**bundle["instance"])
        decisions,rewards,audit=rollout(env,model)
        stats=ppo_update(model,optimizer,decisions,rewards)
        with (out/"training.jsonl").open("a",encoding="utf-8") as f:
            f.write(json.dumps({"episode":ep+1,"seed":seed,**audit,**stats})+"\n")
        print(json.dumps({"episode":ep+1,**audit}),flush=True)
    torch.save(model.state_dict(),out/"final.pt")
    return {"episodes":episodes,"seed":seed,"checkpoint":str(out/"final.pt"),"independent_evaluation":False}

