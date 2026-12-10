from pathlib import Path
import json
from .runner import torch_runtime
from .factory_instance import build_bundle
from .order_data import make_delivery_case
from .delivery_learning import episode,update_joint


if __name__=='__main__':
    torch=torch_runtime()
    from .policy import WorkerCooperativePolicy
    torch.manual_seed(619)
    bundle,_,_=build_bundle(r'C:\Users\15971\Desktop\模板.xlsx')
    case=make_delivery_case(bundle,12000)
    model=WorkerCooperativePolicy(20,12,22)
    optimizer=torch.optim.Adam(model.parameters(),lr=3e-4)
    initial={k:v.detach().clone() for k,v in model.state_dict().items()}
    decisions,rewards,result,env=episode(case,model,collect=True)
    stats=update_joint(model,optimizer,decisions,rewards)
    changes={role:any(not torch.equal(initial[k],v) for k,v in model.state_dict().items() if k.startswith(role))
             for role in ('task_actor','worker_actor','critic')}
    if not all(changes.values()):raise RuntimeError(changes)
    out=Path('experiments/order_delivery_preflight_20261123');out.mkdir(parents=True,exist_ok=True)
    (out/'result.json').write_text(json.dumps({'scope':'one technical preflight, not part of 90 training episodes',
                'role_parameters_changed':changes,'update':stats,'result':result,'receipts':env.receipts},ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'case.json').write_text(json.dumps(case,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'role_parameters_changed':changes,'update':stats,'decisions':len(decisions),
                      'resource_valid':result['resource_valid'],'on_time_rate':result['delivery']['on_time_rate']},ensure_ascii=False),flush=True)
