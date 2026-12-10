"""Bounded worker-only learning pilot with fixed task selection and held-out data."""
from collections import defaultdict
from pathlib import Path
from time import perf_counter
import argparse
import json
import math
import random

from .factory_instance import build_bundle,downstream_work,order_ttc
from .worker_scenarios import make_scenario,register_protocol
from .worker_environment import WorkerScenarioEnv,check_worker_schedule
from .runner import torch_runtime


class ScheduleAuditError(RuntimeError):
    def __init__(self,env,scenario,audit):
        super().__init__(f"Schedule check failed: {audit['errors']}")
        self.evidence={"scenario":scenario["scenario"],"data_seed":scenario["data_seed"],
                       "audit":audit,"records":env.records,"instance":scenario["instance"]}


def task_priority(env,rank):
    return min(env.ready(),key=lambda oid:(-rank[oid],env.operations[oid].get("due") or env.horizon,oid))


def rule_crew(env,oid,rule):
    options=env.crew_options(oid)
    if rule=="earliest_finish":
        return min(options,key=lambda c:(env.processing_duration(oid,c),sum(env.worker_load[w] for w in c),c))
    if rule=="least_load":
        return min(options,key=lambda c:(sum(env.worker_load[w] for w in c),c))
    if rule=="availability_aware":
        # Finishes quickly; the tie-break consumes near-leave capacity first.
        def score(c):
            until=min((a-env.t for w in c for a,b in env.workers[w].get("unavailable",[]) if a>=env.t),default=env.horizon)
            return (env.processing_duration(oid,c),until,sum(env.worker_load[w] for w in c),c)
        return min(options,key=score)
    raise ValueError(rule)


def learned_decision(model,env,oid,deterministic):
    import torch
    from .policy import Decision
    # The task is a fixed rule, hence a one-element task distribution with log p=0.
    # It is never logged as a sample from the unused learned task distribution.
    gf=env.global_features();tf=env.task_features([oid]);options=env.crew_options(oid)
    cf=env.crew_features(oid,options)
    with torch.no_grad():
        g=torch.tensor(gf,dtype=torch.float32);t=torch.tensor(tf,dtype=torch.float32);c=torch.tensor(cf,dtype=torch.float32)
        td,cd=model._distributions(g,t,c,0)
        ci=int(cd.logits.argmax()) if deterministic else int(cd.sample())
        return Decision(gf,tf,cf,0,ci,float(cd.log_prob(torch.tensor(ci))),float(model.critic(g).squeeze()),oid,options[ci])


def metrics(env,bundle,scenario):
    audit=check_worker_schedule(env)
    if not audit["valid"]:raise ScheduleAuditError(env,scenario,audit)
    endings=defaultdict(list)
    for r in env.records:endings[r["operation"]].append(r["end"])
    full_scale=scenario["demand_base"]==sum(o["quantity"] for o in bundle["orders"])
    orders=order_ttc(env.records,bundle["orders"]) if full_scale else []
    dated=[(oid,env.finish_times.get(oid,0)-o["due"]) for oid,o in env.operations.items() if o.get("due") is not None]
    out={**audit,"scenario":scenario["scenario"],"data_seed":scenario["data_seed"],
         "demand_base":scenario["demand_base"],"synthetic":True,
         "makespan_working_days":env.t/env.day_minutes,
         "operation_due_misses":sum(lateness>1e-7 for _,lateness in dated),
         "operation_total_tardiness_minutes":sum(max(0,x) for _,x in dated),
         "order_ttc_minutes":sum(o["ttc_minutes"] for o in orders) if orders else None,
         "order_metric_scope":"GX165 shared-route EDD allocation assumption" if orders else "not applicable: scaled training/test demand",
         "orders":orders}
    return out


def run_episode(bundle,scenario,model=None,rule="earliest_finish",deterministic=False,collect=False):
    env=WorkerScenarioEnv(**scenario["instance"])
    rank=downstream_work(scenario["instance"]["operations"],scenario["instance"]["edges"])
    decisions=[];rewards=[];choice_states=0;duration_ranges=[];last_time=0.0
    started=perf_counter()
    while not env.done:
        env.advance()
        if env.done:break
        oid=task_priority(env,rank)
        options=env.crew_options(oid)
        if len(options)>1:
            choice_states+=1
            durations=[env.processing_duration(oid,c) for c in options]
            duration_ranges.append(max(durations)-min(durations))
        if model is None:crew=rule_crew(env,oid,rule)
        else:
            d=learned_decision(model,env,oid,deterministic)
            crew=d.worker_ids
            if collect:decisions.append(d)
        env.start(oid,crew)
        env.advance()
        if collect:
            rewards.append(-(env.t-last_time)/env.day_minutes)
            last_time=env.t
    result=metrics(env,bundle,scenario)
    result.update({"elapsed_seconds":perf_counter()-started,"worker_choice_states":choice_states,
                   "different_duration_states":sum(x>1e-8 for x in duration_ranges),
                   "mean_candidate_duration_range_minutes":sum(duration_ranges)/max(1,len(duration_ranges))})
    return decisions,rewards,result


def update_worker(model,optimizer,decisions,rewards,epochs=4,minibatch=256):
    import torch
    from torch.distributions import Categorical
    n=len(decisions);k=max(len(d.crew_features) for d in decisions)
    features=torch.zeros(n,k,38);mask=torch.zeros(n,k,dtype=torch.bool)
    global_state=torch.tensor([d.global_state for d in decisions],dtype=torch.float32)
    for i,d in enumerate(decisions):
        m=len(d.crew_features)
        features[i,:m]=torch.tensor([c+d.task_features[0]+d.global_state for c in d.crew_features])
        mask[i,:m]=True
    actions=torch.tensor([d.crew_index for d in decisions]);old=torch.tensor([d.old_log_probability for d in decisions])
    values=torch.tensor([d.old_value for d in decisions]);advantages=torch.zeros(n)
    gae=0.0
    for i in reversed(range(n)):
        delta=rewards[i]+(float(values[i+1]) if i+1<n else 0)-float(values[i])
        gae=delta+0.95*gae;advantages[i]=gae
    targets=(advantages+values).detach()
    advantages=(advantages-advantages.mean())/advantages.std(unbiased=False).clamp_min(1e-6)
    with torch.no_grad():
        logits=model.worker_actor(features).squeeze(-1).masked_fill(~mask,-1e9)
        replay=Categorical(logits=logits).log_prob(actions)
        error=float((replay-old).abs().max())
    if error>2e-6:raise RuntimeError(f"Probability replay mismatch: {error}")
    stats={}
    for _ in range(epochs):
        for ids in torch.randperm(n).split(minibatch):
            distribution=Categorical(logits=model.worker_actor(features[ids]).squeeze(-1).masked_fill(~mask[ids],-1e9))
            ratio=(distribution.log_prob(actions[ids])-old[ids]).exp()
            actor_loss=-torch.minimum(ratio*advantages[ids],ratio.clamp(.8,1.2)*advantages[ids]).mean()
            critic_loss=(model.critic(global_state[ids]).squeeze(-1)-targets[ids]).square().mean()
            loss=actor_loss+.5*critic_loss-.01*distribution.entropy().mean()
            if not torch.isfinite(loss):raise FloatingPointError("Nonfinite pilot loss")
            optimizer.zero_grad();loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),.5)
            if not torch.isfinite(norm):raise FloatingPointError("Nonfinite pilot gradient")
            optimizer.step()
            stats={"loss":float(loss.detach()),"gradient_norm":float(norm),"probability_replay_error":error}
    return stats


def run_pilot(workbook,case,out):
    from hashlib import sha256
    out=Path(out)
    hashes={str(p):sha256(Path(p).read_bytes()).hexdigest() for p in (workbook,case)}
    protocol=register_protocol(out,hashes)
    if (out/"complete.json").exists():raise ValueError("Completed run exists; preserve it and use a new directory")
    bundle,calendar,data=build_bundle(workbook)
    (out/"base_bundle.json").write_text(json.dumps(bundle,ensure_ascii=False,indent=2),encoding="utf-8")
    examples={name:make_scenario(bundle,name,9200,3) for name in protocol["scenario_design"]}
    (out/"scenario_examples.json").write_text(json.dumps(examples,ensure_ascii=False,indent=2),encoding="utf-8")
    torch=torch_runtime()
    from .policy import WorkerCooperativePolicy
    models=[]
    for seed in protocol["training_seeds"]:
        torch.manual_seed(seed);random.seed(seed)
        model=WorkerCooperativePolicy(task_dim=12,crew_dim=12,global_dim=14)
        for p in model.task_actor.parameters():p.requires_grad_(False)
        optimizer=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=3e-4)
        for ep in range(protocol["episodes_per_seed"]):
            name=protocol["training_scenarios"][ep%2]
            sc=make_scenario(bundle,name,protocol["training_data_seeds"][ep],protocol["training_demand_base"])
            decisions,rewards,result=run_episode(bundle,sc,model,collect=True)
            stats=update_worker(model,optimizer,decisions,rewards)
            row={"phase":"train","training_seed":seed,"episode":ep+1,**result,**stats}
            with (out/"training.jsonl").open("a",encoding="utf-8") as f:f.write(json.dumps(row,ensure_ascii=False)+"\n")
            print(json.dumps({k:row[k] for k in ("phase","training_seed","episode","makespan_working_days","elapsed_seconds","probability_replay_error")}),flush=True)
        torch.save({"state_dict":model.state_dict(),"dims":[12,12,14],"training_seed":seed},out/f"final_seed_{seed}.pt")
        models.append((seed,model))
    cases=[]
    for seed in protocol["validation_data_seeds"]:cases.append(("validation",make_scenario(bundle,"S3",seed,3)))
    for seed in protocol["test_data_seeds"]:
        for name in protocol["scenario_design"]:cases.append(("test",make_scenario(bundle,name,seed,3)))
    full=protocol["full_scale_confirmation"]
    cases.append(("full_scale",make_scenario(bundle,full["scenario"],full["data_seed"],full["demand_base"])))
    for phase,sc in cases:
        for rule in protocol["baselines"]:
            _,_,result=run_episode(bundle,sc,rule=rule)
            row={"phase":phase,"method":rule,**result}
            with (out/"evaluation.jsonl").open("a",encoding="utf-8") as f:f.write(json.dumps(row,ensure_ascii=False)+"\n")
            print(json.dumps({"phase":phase,"scenario":sc["scenario"],"data_seed":sc["data_seed"],"method":rule,"days":result["makespan_working_days"],"seconds":result["elapsed_seconds"]}),flush=True)
        for seed,model in models:
            _,_,result=run_episode(bundle,sc,model,deterministic=True)
            row={"phase":phase,"method":"worker_ppo","training_seed":seed,**result}
            with (out/"evaluation.jsonl").open("a",encoding="utf-8") as f:f.write(json.dumps(row,ensure_ascii=False)+"\n")
            print(json.dumps({"phase":phase,"scenario":sc["scenario"],"data_seed":sc["data_seed"],"method":"worker_ppo","training_seed":seed,"days":result["makespan_working_days"],"seconds":result["elapsed_seconds"]}),flush=True)
    current={str(p):sha256(Path(p).read_bytes()).hexdigest() for p in (workbook,case)}
    if hashes!=current:raise RuntimeError("Source workbook changed during run")
    (out/"complete.json").write_text(json.dumps({"training_seeds":3,"training_episodes":18,"evaluation_rows":len(cases)*6,
             "source_unchanged":True,"scope":"synthetic worker-extension pilot; not industrial validation"},indent=2),encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--workbook",required=True);p.add_argument("--case",required=True);p.add_argument("--out",required=True)
    args=p.parse_args();run_pilot(args.workbook,args.case,args.out)

