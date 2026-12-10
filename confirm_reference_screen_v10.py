"""New confirmation VALIDATION after checkpoint lock; reserved final tests untouched."""
import argparse
import reference_screen_v10 as w

def confirm(profile,family,seed):
    selection=w.read(w.STAGE/'selection.json');plan=w.read(w.STAGE/'screening_plan.json')
    assert selection['screen_passed'] and profile in ('baseline',selection['selected_profile'])
    assert w.sha(w.STAGE/'screening_plan.json')==selection['plan_sha256']
    folder=w.STAGE/'pilot'/profile/family/f'seed_{seed}/best'
    locked=selection['locked_checkpoints'][f'{profile}/{family}/{seed}']
    assert w.sha(folder/'checkpoint_manifest.json')==locked['checkpoint_manifest_sha256']
    agents=w.load_model(folder);cases=w.test_cases(family);rows=[]
    dest=w.STAGE/'confirmation'/profile/family/f'seed_{seed}';dest.mkdir(parents=True,exist_ok=True)
    for ci,case in enumerate(cases):
        for instance in plan['confirmation_validation_seeds']:
            path=dest/f'case_{ci:02d}_seed_{instance}.json'
            if path.exists():row=w.read(path)
            else:
                r=w.checked_episode(agents,family,case,instance)
                row=dict(profile=profile,family=family,training_seed=seed,case=case,case_index=ci,instance_seed=instance,
                    ttc=r[0],done=r[-1]['done'],independent_ttc=r[-1]['independent_ttc'],original_instance_preserved=True)
                w.atomic(path,row)
            rows.append(row)
            w.atomic(dest/'progress.json',dict(status='running',completed=len(rows),total=len(cases)*5))
    w.verify();w.atomic(dest/'results.json',dict(status='complete',mean_ttc=float(w.np.mean([r['ttc'] for r in rows])),
        rows=rows,locked_checkpoint=locked,role='confirmation validation; not the reserved final test'))
    w.atomic(dest/'progress.json',dict(status='complete',completed=len(rows),total=len(rows)))
    print(f'{profile} {family} training seed {seed} fresh confirmation complete',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--profile',required=True);p.add_argument('--family',required=True)
    p.add_argument('--seed',type=int,required=True);a=p.parse_args();confirm(a.profile,a.family,a.seed)
