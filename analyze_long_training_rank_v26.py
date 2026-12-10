"""Post-hoc radial-output probe on v26's frozen snapshots; no shop runs."""
from pathlib import Path
import copy
import json
import math
import statistics as st

import diagnose_long_training_v26 as d


def main():
    d.verify()
    registration=dict(purpose='separate output magnitude, direction and rule ranking on saved main-policy states',
        post_hoc_after_v26_results=True,new_shop_schedules=0,new_training_episodes=0,optimizer_steps=0,
        method='main',semantic='pickup_prefix',seeds=[90,91,92],epochs=[300,2000],
        roles=['task','machine'],gaussian_MC_samples=128,common_random_numbers=True,
        machine_counterfactuals=['early_native','late_native','early_direction_late_magnitude','late_direction_early_magnitude'],
        templates='machine one-hot/uniform PDR weights decoded with original MS=1 and learned-PDR ties',
        inference_only=True,causal_TTC_claim=False,script_sha256=d.c.sha(__file__))
    target=d.STAGE/'rank_probe_plan.json'
    if target.exists():assert d.read(target)==registration
    else:
        d.write(target,registration)
        (d.STAGE/'source'/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    import train_eatp_full_main_v25 as w
    np,torch,sa,tm=w.np,w.torch,w.sa,w.tm
    torch.set_num_threads(1);rows=[]
    for seed in registration['seeds']:
        agents={};norms={};signatures={}
        for ep in (300,2000):
            agents[ep]=w.load_model(d.c.folder('main','pickup_prefix',seed)/f'checkpoints/ep_{ep}','pickup_prefix')
            norms[ep]=copy.deepcopy(sa.state_norm_state_dict());signatures[ep]=w.initial_signatures(agents[ep])
        snapshots=d.read(d.STAGE/'diagnosis/main/pickup_prefix'/f'seed_{seed}/snapshots.json')['rows']
        for si,snap in enumerate(snapshots):
            role=snap['role']
            if role not in ('task','machine'):continue
            f=torch.tensor(snap['features'],dtype=torch.float32)[None];m=torch.tensor(snap['mask'],dtype=torch.float32)[None]
            means={};choices={};effective={}
            with torch.no_grad():
                for ep in (300,2000):
                    sa.load_state_norm(norms[ep]);sa.set_norm_training(False)
                    state=sa.get_norm(role,len(snap['raw_state']))(np.asarray(snap['raw_state'],dtype=np.float32))
                    raw,_=agents[ep][role].actor(torch.as_tensor(state)[None]);means[ep]=raw
                    effective[ep]=torch.sigmoid(raw) if role=='task' else raw
                    choices[ep]=int(tm.select_candidate_indices(role,raw,f,m,agents[ep][role].logit_scale))
                    if ep==snap['origin_epoch']:assert choices[ep]==snap['choice']
                a,b=effective[300].flatten(),effective[2000].flatten()
                row=dict(seed=seed,role=role,origin_epoch=snap['origin_epoch'],case_index=snap['case_index'],
                    early_choice=choices[300],late_choice=choices[2000],choice_changed=choices[300]!=choices[2000],
                    early_raw_l2=float(means[300].norm()),late_raw_l2=float(means[2000].norm()),
                    effective_weight_direction_cosine=float(torch.dot(a,b)/(a.norm()*b.norm())),
                    early_effective_weights=effective[300].flatten().tolist(),late_effective_weights=effective[2000].flatten().tolist())
                if role=='task':
                    row.update(early_weight_CV=float(a.std(unbiased=False)/a.mean()),late_weight_CV=float(b.std(unbiased=False)/b.mean()))
                else:
                    old,new=means[300],means[2000]
                    counter=dict(early_native=old,late_native=new,
                        early_direction_late_magnitude=old*new.norm()/old.norm(),
                        late_direction_early_magnitude=new*old.norm()/new.norm())
                    generator=torch.Generator().manual_seed(2660000+seed*1000+si)
                    eps=torch.randn(128,3,generator=generator);probes={}
                    for name,mean in counter.items():
                        selected=tm.select_candidate_indices(role,mean+eps,f.expand(128,-1,-1),m.expand(128,-1),agents[300][role].logit_scale)
                        pp=torch.bincount(selected,minlength=f.shape[1]).float()/128
                        pp=pp[m[0]>0];h=float(-(pp[pp>0]*pp[pp>0].log()).sum())/math.log(int((m>0).sum()))
                        probes[name]=dict(choice=int(tm.select_candidate_indices(role,mean,f,m,agents[300][role].logit_scale)),entropy=h)
                    templates={}
                    for name,weights in dict(SURM=[1.,0.,0.],SDPT=[0.,1.,0.],SCTM=[0.,0.,1.],uniform=[1.,1.,1.]).items():
                        templates[name]=int(tm.select_candidate_indices(role,torch.tensor(weights)[None],f,m,agents[300][role].logit_scale))
                    row.update(radial_counterfactuals=probes,template_choices=templates)
                rows.append(row)
        for ep in (300,2000):assert w.initial_signatures(agents[ep])==signatures[ep]
    summaries=[]
    for role in ('task','machine'):
        rr=[r for r in rows if r['role']==role]
        out=dict(role=role,snapshots=len(rr),choice_change_rate=st.mean(r['choice_changed'] for r in rr),
            mean_effective_direction_cosine=st.mean(r['effective_weight_direction_cosine'] for r in rr),
            early_raw_l2=st.mean(r['early_raw_l2'] for r in rr),late_raw_l2=st.mean(r['late_raw_l2'] for r in rr))
        if role=='task':out.update(early_weight_CV=st.mean(r['early_weight_CV'] for r in rr),late_weight_CV=st.mean(r['late_weight_CV'] for r in rr))
        else:
            out['counterfactual_mean_entropy']={name:st.mean(r['radial_counterfactuals'][name]['entropy'] for r in rr)
                for name in ('early_native','late_native','early_direction_late_magnitude','late_direction_early_magnitude')}
            out['radial_mean_choice_change_rate']=st.mean(r['radial_counterfactuals']['early_native']['choice']!=r['radial_counterfactuals']['early_direction_late_magnitude']['choice'] or r['radial_counterfactuals']['late_native']['choice']!=r['radial_counterfactuals']['late_direction_early_magnitude']['choice'] for r in rr)
            out['early_template_agreement']={name:st.mean(r['early_choice']==r['template_choices'][name] for r in rr) for name in ('SURM','SDPT','SCTM','uniform')}
            out['late_template_agreement']={name:st.mean(r['late_choice']==r['template_choices'][name] for r in rr) for name in ('SURM','SDPT','SCTM','uniform')}
        summaries.append(out)
    d.verify();assert d.c.sha(__file__)==registration['script_sha256']==d.c.sha(d.STAGE/'source'/Path(__file__).name)
    result=dict(status='complete',summaries=summaries,rows=rows,new_shop_schedules=0,optimizer_steps=0,model_parameters_unchanged=True,
        limitation='Frozen sampled-state action-distribution counterfactuals, not a full-trajectory or retraining intervention')
    d.write(d.STAGE/'rank_probe_results.json',result)
    print(json.dumps(summaries,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
