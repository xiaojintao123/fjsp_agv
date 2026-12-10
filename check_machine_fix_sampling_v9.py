"""Replay real rollout latent densities and decoded indices, without optimizer updates."""
import numpy as np
import torch
import machine_fix_v9 as w

def main():
    rows=[]
    for variant,families in [('tie',('nominal','breakdown','rework','transport')),('tie_scale',('nominal','breakdown'))]:
        for family in families:
            assert w.read(w.STAGE/f'smoke_{variant}_{family}.json')['status']=='passed'
            folder=w.STAGE/'preflight/continuous'/variant/family/'seed_88003/best'
            agents=w.load_model(folder)
            torch.manual_seed(88004);np.random.seed(88004)
            result=w.checked_episode(agents,family,dict(jnew=100),seed=88004,training=True,collect=True)
            checks=0
            for role,buffer in zip(w.ex.ROLES,result[2:5]):
                agent=agents[role]
                for i in range(0,len(buffer),max(1,len(buffer)//64)):
                    if not buffer.policy_masks[i]:continue
                    with torch.no_grad():
                        mean,std=agent.actor(torch.as_tensor(buffer.states[i])[None])
                        assert bool(torch.all(std==1))
                        actions=torch.as_tensor(buffer.actions[i])[None]
                        lp=torch.distributions.Normal(mean,std).log_prob(actions).sum(-1).item()
                        np.testing.assert_allclose(lp,buffer.log_probs[i],atol=1e-5,rtol=0)
                        f,m=agent._feats_tensor(buffer.cands[i],buffer.cand_masks[i])
                        idx=w.tm.select_candidate_indices(role,actions,f,m)
                        assert int(idx.item())==buffer.act_idx[i]
                    checks+=1
            rows.append(dict(variant=variant,family=family,density_and_index_checks=checks,
                gaussian_sigma=1.,optimizer_updates=0,done=result[-1]['done']))
            print(f'{variant} {family} actual sampling reconstruction passed: {checks}',flush=True)
    w.verify();w.atomic(w.STAGE/'sampling_reconstruction.json',dict(status='passed',schedules=len(rows),
        checks=sum(r['density_and_index_checks'] for r in rows),rows=rows,optimizer_updates=0,
        source_hash=w.sha(__file__)))

if __name__=='__main__':main()
