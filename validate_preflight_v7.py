"""Check actual finite parameter changes and saved v7 execution definitions."""
from pathlib import Path
import argparse, json
import numpy as np
import torch
import config, train_mappo as tm, agent.state_action as sa
from paper_v7_protocol import configure, ProblemCycle
from paper_v5_experiment import prepare, atomic


def main(stage):
    stage=Path(stage); prepare(); rows=[]
    for family in ('nominal','transport','breakdown','rework'):
        cycle=ProblemCycle(family,48); configure(family,cycle.case)
        torch.manual_seed(48); np.random.seed(48); sa._NORMS.clear(); dims=sa.get_state_dims()
        agents={k:tm.PPOAgent(dims[k],sa.CAND_W_DIM[k],name=k) for k in ('task','machine','agv')}
        folder=stage/'preflight'/family/'seed_48'; progress=json.loads((folder/'progress.json').read_text(encoding='utf8'))
        assert progress['status']=='complete' and progress['episode']==8 and progress['updates']>0
        checkpoint=folder/'checkpoints/ep_8'; saved=json.loads((checkpoint/'caliber.json').read_text(encoding='utf8'))
        assert saved['METHOD_VERSION']==7 and saved['MACHINE_QUEUE_MODE']=='arrival_fcfs'
        assert saved['DECODE_FILTER_ORDER']=='after_priority'
        for role,agent in agents.items():
            row=dict(family=family,role=role)
            for kind in ('actor','critic'):
                initial=getattr(agent,kind).state_dict()
                trained=torch.load(checkpoint/f'{role}_{kind}.pth',map_location='cpu',weights_only=True)
                assert all(torch.isfinite(x).all() for x in trained.values())
                delta=sum(float(torch.sum((trained[k]-v)**2)) for k,v in initial.items() if k.startswith('net.'))**.5
                assert delta>0; row[kind+'_l2_change']=delta
            rows.append(row)
        norm=torch.load(checkpoint/'state_norm.pth',map_location='cpu',weights_only=False)['norm']
        assert all(v['count']>16 and np.isfinite(v['mean']).all() and np.isfinite(v['var']).all() for v in norm.values())
    atomic(stage/'preflight_validation.json',dict(status='passed',episodes=32,checks=rows,
        finite_updated_normalization=True,formal_results=False))
    print('preflight: passed; 12 actors/critics pairs updated',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',required=True);main(p.parse_args().stage)
