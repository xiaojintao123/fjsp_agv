"""Post-hoc development-only AGV residual removal; no training or new selection."""
import copy
import candidate_common_v32 as c
import train_candidate_v32 as driver


def main():
    plan=c.verify()
    cases=[dict(jnew=100,Ag=.025),dict(jnew=100,Ag=.05)]
    seeds=plan['training_seeds']
    inputs={str(seed):c.read(c.folder('attention',seed)/'selection.json')['refs']['selected'] for seed in seeds}
    dest=c.STAGE/'diagnostics/failure_audit'
    c.atomic(dest/'agv_probe_protocol.json',dict(exploratory_after_failed_pilot=True,
        training_seeds=seeds,cases=cases,instance_seed=93001,checkpoints=inputs,
        intervention='Only AGV attention residual replaced by zero; retain its learned PDR weights and fixed AS=5, all task/machine policies, frozen RMS, environment and reward.',
        original_replay_gate='TTC, full reward, workload fingerprint match recorded selected validation rows.',
        independent_efficacy_claim=False,new_training_episodes=0,script_sha256=c.sha(__file__)))
    rows=[]
    for seed in seeds:
        model,agents,cycle,episode,prepare=driver.setup('attention',seed)
        folder=c.folder('attention',seed)
        ref=inputs[str(seed)]
        checkpoint=folder/ref['path']
        for name,digest in c.read(checkpoint/'checkpoint_manifest.json')['files'].items():assert c.sha(checkpoint/name)==digest
        saved=model.torch.load(checkpoint/'model.pth',weights_only=False,map_location='cpu')
        driver.restore(model,agents,saved)
        from check_candidate_v32 import equal
        params_before=copy.deepcopy(driver.capture(model,agents))
        validation=[__import__('json').loads(s) for s in (folder/'validation.jsonl').read_text().splitlines()]
        expected=next(r for r in validation if r['episode']==ref['episode'])['rows']
        for case in cases:
            original=driver.evaluate(model,agents,episode,[case],[93001])['rows'][0]
            prior=next(r for r in expected if r['case']==case and r['seed']==93001)
            assert abs(original['ttc']-prior['ttc'])<1e-7
            assert abs(original['reward']-prior['reward'])<1e-5
            assert original['workload_fingerprint']==prior['workload_fingerprint']
            actor=agents['agv'].actor
            actor.residual=lambda query,features,mask:model.torch.zeros(features.shape[:2],dtype=features.dtype,device=features.device)
            try:
                altered=driver.evaluate(model,agents,episode,[case],[93001])['rows'][0]
            finally:del actor.residual
            assert altered['workload_fingerprint']==original['workload_fingerprint']
            equal(params_before,driver.capture(model,agents),model.torch,model.np)
            row=dict(training_seed=seed,checkpoint_episode=ref['episode'],case=case,instance_seed=93001,
                original_ttc=original['ttc'],agv_residual_zero_ttc=altered['ttc'],
                ttc_change_pct=(altered['ttc']/original['ttc']-1)*100,
                original_reward=original['reward'],agv_residual_zero_reward=altered['reward'],
                original_replay_passed=True,numerical_models_and_RMS_unchanged=True)
            rows.append(row)
            c.atomic(dest/'agv_probe_progress.json',dict(completed=len(rows),total=6,rows=rows))
            print(f'seed{seed} {case}: {original["ttc"]:.2f} -> {altered["ttc"]:.2f} ({row["ttc_change_pct"]:+.2f}%)',flush=True)
    before=sum(r['original_ttc'] for r in rows)/len(rows)
    after=sum(r['agv_residual_zero_ttc'] for r in rows)/len(rows)
    c.verify()
    c.atomic(dest/'agv_probe.json',dict(status='complete',exploratory=True,rows=rows,
        original_mean_ttc=before,altered_mean_ttc=after,change_pct=(after/before-1)*100,
        wins=sum(r['agv_residual_zero_ttc']<r['original_ttc'] for r in rows),pairs=len(rows),
        new_rollouts=12,new_training_episodes=0,optimizer_steps=0,
        limitation='Post-hoc mechanism probe on only Jnew=100, both fault levels, one previously used development instance, three training seeds. No new independent validation or trained fix.'))


if __name__=='__main__':main()
