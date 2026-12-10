"""Exercise best-bundle recovery after a simulated interrupted write, without more training."""
import torch
import machine_fix_v9 as w
from train_machine_fix_v9 import train

def main():
    rows=[]
    for variant in ('tie','tie_scale'):
        assert w.read(w.STAGE/f'recovery_{variant}.json')['status']=='passed'
        out=w.STAGE/'preflight/resumed'
        folder=out/variant/'nominal/seed_88003'
        assert folder.resolve().is_relative_to(w.STAGE.resolve())
        history=w.sha(folder/'history.jsonl');runtime=w.sha(folder/'runtime_latest.pth')
        norm=folder/'best/state_norm.pth';norm.write_bytes(norm.read_bytes()+b'simulated_interrupted_best')
        try:w.verify_checkpoint_bundle(folder/'best')
        except ValueError:pass
        else:raise AssertionError('Damaged preflight bundle accepted')
        # Completed run: restoration executes, but the episode loop is empty.
        train('nominal',variant,88003,8,100,out=out)
        w.verify_checkpoint_bundle(folder/'best')
        agents=w.load_model(folder/'best')
        saved=torch.load(folder/'runtime_latest.pth',map_location='cpu',weights_only=False)
        for role,a in agents.items():
            for key,value in a.actor.state_dict().items():assert torch.equal(value,saved['agents'][role]['actor'][key])
        assert w.sha(folder/'history.jsonl')==history and w.sha(folder/'runtime_latest.pth')==runtime
        rows.append(dict(variant=variant,committed_best_restored=True,history_and_runtime_unchanged=True,new_episodes=0))
    w.verify();w.atomic(w.STAGE/'best_bundle_recovery.json',dict(status='passed',rows=rows,new_training_episodes=0))
    print('Interrupted best-bundle recovery passed with no extra episodes',flush=True)

if __name__=='__main__':main()
