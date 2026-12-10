"""Verify preflight actually changes finite actor/critic parameters, not just counters."""
from pathlib import Path
import hashlib,json,sys
ROOT=Path(__file__).resolve().parent;STAGE=ROOT/'experiments/paper_execution_fix_20261029';SOURCE=STAGE/'source_v6'
sys.path.insert(0,str(SOURCE))
import torch,numpy as np
import train_mappo as tm,agent.state_action as sa
from paper_v5_protocol import configure,ProblemCycle
from paper_v5_experiment import prepare,core_hash

def main():
    prepare();rows=[]
    for family in ['nominal','transport','breakdown','rework']:
        cycle=ProblemCycle(family,48);configure(family,cycle.case)
        torch.manual_seed(48);np.random.seed(48);sa._NORMS.clear();dims=sa.get_state_dims()
        agents={k:tm.PPOAgent(dims[k],sa.CAND_W_DIM[k],name=k) for k in ['task','machine','agv']}
        folder=STAGE/'preflight'/family/'seed_48/checkpoints/ep_8'
        assert json.loads((folder/'caliber.json').read_text(encoding='utf8'))['SOURCE_HASH']==core_hash()
        for role,a in agents.items():
            differences={}
            for kind in ['actor','critic']:
                initial=getattr(a,kind).state_dict();saved=torch.load(folder/f'{role}_{kind}.pth',map_location='cpu',weights_only=True)
                assert all(torch.isfinite(v).all() for v in saved.values())
                delta=sum(float(torch.sum((saved[k]-v)**2)) for k,v in initial.items() if k.startswith('net.'))
                assert delta>0,(family,role,kind,'parameters did not change')
                differences[kind+'_net_l2_change']=float(delta**.5)
            rows.append(dict(family=family,role=role,**differences))
        norm=torch.load(folder/'state_norm.pth',map_location='cpu',weights_only=False)['norm']
        assert all(v['count']>16 and np.isfinite(v['mean']).all() and np.isfinite(v['var']).all() for v in norm.values())
    value=dict(status='passed',source_hash=core_hash(),checks=rows,state_norm_finite_and_updated=True,scope='32 preflight episodes only; not formal performance')
    (STAGE/'parameter_update_validation.json').write_text(json.dumps(value,indent=2),encoding='utf8')
    print(json.dumps(value,indent=2))

if __name__=='__main__':main()
