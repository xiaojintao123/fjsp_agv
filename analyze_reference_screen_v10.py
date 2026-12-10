"""Lock selection using registered validation only; never pick on test results."""
from pathlib import Path
import hashlib,json,math,statistics
ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/reference_optimization_20261103'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    plan=read(STAGE/'screening_plan.json');profiles=list(plan['profiles']);values={};rows=[]
    assert read(STAGE/'screen_preflight_gate.json')['plan_sha256']==sha(STAGE/'screening_plan.json'),'Registered plan changed during screening'
    for profile in profiles:
        values[profile]={}
        for family in plan['families']:
            values[profile][family]={}
            for seed in plan['training_seeds']:
                folder=STAGE/'pilot'/profile/family/f'seed_{seed}'
                progress=read(folder/'progress.json');assert progress['episode']==plan['episodes_per_model']
                assert math.isfinite(progress['best_validation_ttc'])
                assert read(folder/'protocol.json')['RUN_SCOPE']=='short_learning_screen'
                assert all(json.loads(line)['done'] for line in (folder/'history.jsonl').read_text(encoding='utf8').splitlines())
                values[profile][family][str(seed)]=progress['best_validation_ttc']
                rows.append(dict(profile=profile,family=family,seed=seed,best_episode=progress['best_episode'],
                    mean_ttc=progress['best_validation_ttc'],updates=progress['updates']))
    comparison={};eligible=[]
    for profile in profiles:
        if profile=='baseline':continue
        effects={}
        for family in plan['families']:
            base=values['baseline'][family];new=values[profile][family]
            effects[family]=dict(mean_ttc=statistics.mean(new.values()),baseline_ttc=statistics.mean(base.values()),
                change_pct=(statistics.mean(new.values())/statistics.mean(base.values())-1)*100,
                seed_changes_pct={seed:(new[seed]/base[seed]-1)*100 for seed in base})
        passed=all(v['change_pct']<=-5 and max(v['seed_changes_pct'].values())<=5 for v in effects.values())
        comparison[profile]=dict(effects=effects,screen_passed=passed)
        if passed:eligible.append(profile)
    selected=min(eligible,key=lambda p:(statistics.mean(v['change_pct'] for v in comparison[p]['effects'].values()),p)) if eligible else None
    lock={}
    if selected:
        for profile in ('baseline',selected):
            for family in plan['families']:
                for seed in plan['training_seeds']:
                    path=STAGE/'pilot'/profile/family/f'seed_{seed}/best'
                    lock[f'{profile}/{family}/{seed}']=dict(checkpoint_manifest_sha256=sha(path/'checkpoint_manifest.json'),
                        best_episode=read(path/'caliber.json')['BEST_EPISODE'])
    result=dict(status='complete',selected_profile=selected,screen_passed=bool(selected),comparison=comparison,
        values=values,rows=rows,locked_checkpoints=lock,plan_sha256=sha(STAGE/'screening_plan.json'),
        selection_uses_fixed_validation_only=True,confirmation_started=False,formal_retraining_started=False,
        formal_test_started=False,episodes_per_model=plan['episodes_per_model'],total_screen_episodes=2048,
        reason=('candidate locked before fresh confirmation' if selected else 'No profile met the pre-registered two-family improvement and seed-stability thresholds'))
    target=STAGE/'selection.json'
    if target.exists():assert read(target)==result,'Selection already locked; refusing reinterpretation'
    else:target.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(dict(selected=selected,comparison=comparison),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
