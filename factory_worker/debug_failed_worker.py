from pathlib import Path
import json
import random
from .runner import torch_runtime
from .factory_instance import build_bundle
from .worker_scenarios import make_scenario
from .worker_pilot import run_episode,update_worker,ScheduleAuditError


if __name__=="__main__":
    torch=torch_runtime()
    from .policy import WorkerCooperativePolicy
    torch.manual_seed(611);random.seed(611)
    model=WorkerCooperativePolicy(12,12,14)
    for p in model.task_actor.parameters():p.requires_grad_(False)
    optimizer=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=3e-4)
    bundle,_,_=build_bundle(r"C:\Users\15971\Desktop\模板.xlsx")
    for ep in range(6):
        s=make_scenario(bundle,("S1","S3")[ep%2],9000+ep,2)
        try:decisions,rewards,result=run_episode(bundle,s,model,collect=True)
        except ScheduleAuditError as exc:
            path=Path("experiments/worker_extension_pilot_20261123/failed_schedule_seed611_ep6.json")
            path.write_text(json.dumps(exc.evidence,ensure_ascii=False,indent=2),encoding="utf-8")
            events=[]
            for r in exc.evidence["records"]:
                n=r["equipment"].get("设备12",0)
                if n:events.extend([(r["start"],1,n,r["operation"],r["unit"]),(r["end"],0,-n,r["operation"],r["unit"])])
            events.sort();used=0
            for i,e in enumerate(events):
                used+=e[2]
                if used>2:
                    print(json.dumps({"episode":ep+1,"used":used,"nearby":events[max(0,i-3):i+4]},ensure_ascii=False),flush=True)
                    break
            break
        update_worker(model,optimizer,decisions,rewards)
        print(json.dumps({"episode":ep+1,"valid":True}),flush=True)
