"""Check the original Gaussian replica's MS=1 / learned-PDR tie interaction."""
import json
import subprocess

import mechanism_audit_v46 as c
import fit_conditional_baseline_v45 as f

torch,np=f.torch,f.np
OLD=c.ROOT/'experiments/long_training_diagnosis_20261116'


def main():
    c.verify();torch.set_num_threads(1)
    target=c.STAGE/'formal_machine_geometry_plan.json'
    refs={}
    for seed in [90,91,92]:
        p=OLD/'diagnosis/main/pickup_prefix'/f'seed_{seed}'/'snapshots.json';refs[str(p)]=c.sha(p)
    refs[str(OLD/'rank_probe_results.json')]=c.sha(OLD/'rank_probe_results.json')
    plan=dict(purpose='check formal Gaussian mean decoding, not categorical learning gradients',
        hypothesis='with two normalized candidates, hard MinMax maps weighted preference to0/1; MS1 either reinforces that preference or produces an exact tie, which learned-PDR secondary ranking resolves to the original weighted preference',
        all_saved_machine_snapshots=True,epochs=[300,2000],sources=[90,91,92],
        verify='reconstruct actual saved early/late choices using original prior formula and exact weighted-PDR tie rule; retain all failures',
        source_sha256=c.sha(__file__),frozen_refs=refs,new_rollouts=0,optimizer_steps=0,
        boundary='describes fixed decoder geometry; no claim tie change improves TTC or uniquely explains paper gap')
    if target.exists():assert c.read(target)==plan
    else:
        c.atomic(target,plan);folder=c.STAGE/'formal_geometry_source';folder.mkdir()
        (folder/'check_formal_machine_geometry_v46.py').write_bytes(c.ROOT.joinpath('check_formal_machine_geometry_v46.py').read_bytes())
        subprocess.run(['git','-C',str(c.STAGE),'add','formal_machine_geometry_plan.json','formal_geometry_source'],check=True)
        subprocess.run(['git','-C',str(c.STAGE),'commit','--quiet','-m','research(protocol): original Gaussian MS and tie-rule interaction'],check=True)
    w,agents,*_=f.collection.context(410)
    assert w.config.W_ADJ_VALUES['machine']==1. and w.config.SCORE_AGG=='minmax'
    rows=[]
    reference=c.read(OLD/'rank_probe_results.json')['rows']
    for seed in [90,91,92]:
        snaps=c.read(OLD/'diagnosis/main/pickup_prefix'/f'seed_{seed}'/'snapshots.json')['rows']
        filtered=[s for s in snaps if s['role'] in ['task','machine']]
        rank=[r for r in reference if r['seed']==seed]
        assert len(filtered)==len(rank)
        for snap,stored in zip(filtered,rank):
            assert snap['role']==stored['role']
            if snap['role']!='machine':continue
            features=torch.tensor(snap['features'],dtype=torch.float32)[None];mask=torch.tensor(snap['mask'],dtype=torch.float32)[None]
            for prefix in ['early','late']:
                weights=torch.tensor(stored[prefix+'_effective_weights'],dtype=torch.float32)[None]
                scores=f.collection.policy.base.ORIGINAL_LOGITS('machine',weights,features,mask,1.)
                x=(features[:,:,:3]*weights[:,None,:]).sum(-1);valid=mask>0
                tied=valid & (scores==scores.max(-1,keepdim=True).values)
                choice=int(x.masked_fill(~tied,-torch.inf).argmax(-1))
                expected=stored[prefix+'_choice'];assert choice==expected,(seed,prefix,choice,expected)
                raw_choice=int(x.masked_fill(~valid,-torch.inf).argmax(-1))
                rows.append(dict(seed=seed,epoch=300 if prefix=='early' else 2000,
                    feasible=int(valid.sum()),normalized=int((mask!=0).sum()),exact_total_tie=int(tied.sum())>1,
                    final_choice=choice,weighted_PDR_choice=raw_choice,MS_changes_choice=choice!=raw_choice))
    summary=[]
    for epoch in [300,2000]:
        for n in [2,3]:
            rr=[r for r in rows if r['epoch']==epoch and r['normalized']==n]
            summary.append(dict(epoch=epoch,normalized=n,states=len(rr),MS_changes=sum(r['MS_changes_choice'] for r in rr),
                exact_ties=sum(r['exact_total_tie'] for r in rr),raw_preference_agreement=float(np.mean([not r['MS_changes_choice'] for r in rr]))))
    for p,digest in refs.items():assert c.sha(p)==digest
    c.atomic(c.STAGE/'formal_machine_geometry.json',dict(status='verified_complete',saved_choice_reproductions=len(rows),
        summary=summary,rows=rows,new_simulation_episodes=0,optimizer_steps=0))
    print(json.dumps(summary,ensure_ascii=False))


if __name__=='__main__':main()
