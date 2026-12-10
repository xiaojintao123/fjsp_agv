"""Pre-register the bounded frozen-model factorial and independent candidates."""
import json
import shutil
import time
import agv_common_v33 as c


def main():
    assert not (c.STAGE/'plan.json').exists()
    old=c.old.verify()
    fresh=list(range(97011,97016))
    def seeds(value,key=''):
        if isinstance(value,dict):
            for k,v in value.items():yield from seeds(v,k)
        elif isinstance(value,list):
            for v in value:yield from seeds(v,key)
        elif 'seed' in key.lower() and isinstance(value,int):yield value
    for path in (c.ROOT/'experiments').rglob('plan.json'):
        assert not set(seeds(c.read(path))).intersection(fresh),path
    names=['agv_common_v33.py','agv_factorial_v33.py','analyze_agv_v33.py','run_agv_v33.py','live_agv_v33.py','register_agv_v33.py']
    (c.STAGE/'source').mkdir(parents=True);c.RESEARCH.mkdir()
    for name in names:shutil.copy2(c.ROOT/name,c.STAGE/'source'/name)
    refs={}
    for arm in ('attention','original','Lei'):
        for seed in old['training_seeds']:
            folder=c.old.folder(arm,seed);ref=c.read(folder/'selection.json')['refs']['selected']
            refs[arm+f'/{seed}']=dict(ref,path=(folder/ref['path']).relative_to(c.ROOT).as_posix())
    plan=dict(client_date='2026-11-18',registered_at=time.time(),purpose='Separate frozen AGV residual and execution sampling effects, then validate predeclared candidates on fresh scenarios.',
        training_seeds=old['training_seeds'],cases=old['cases'],development_seeds=old['validation_seeds'],
        stochastic_repeats=2,confirmation_seeds=fresh,checkpoints=refs,
        factors=dict(residual=['on','off'],sampling=list(c.SAMPLERS)),
        execution=dict(other_roles='task and machine remain deterministic greedy',normalization='all RMS frozen',
            learning='no optimizer steps or new training',greedy='exact frozen v32 path with original uniform-mixed logits',
            softmax='categorical from rule prior + active residual, temperature 1, no uniform mixture',
            mix5='categorical from the exact v32 95% softmax + 5% valid-uniform distribution',
            gaussian='independent N(0,1) noise on only the three AGV PDR weights, mean state-query/residual fixed; argmax decode. Execution probe only, not a new paper baseline.'),
        randomization='Private numpy SeedSequence([133,training_seed,case_index,instance_seed,repeat]), one four-uniform block per AGV decision. Same keyed blocks across residuals and samplers; inverse normal CDF for Gaussian weights. Environment RNG never consumed.',
        candidates=dict(zero='AGV attention residual=0, learned AGV PDR prior and AS=5 unchanged; greedy',
            bounded='AGV residual=.25*tanh(residual - valid-candidate mean residual), span at most .5; greedy'),
        candidate_selection='Choose one primary by pooled development TTC; zero wins exact ties. Lock before fresh confirmation; report both candidates and all controls.',
        confirmation_arms=list(c.CONFIRM_ARMS),development_rollouts=540,confirmation_rollouts=450,total_rollouts=990,
        preflight='Pure mixture formula/mask/rank/limit/CRN checks, then one original development anchor with all 15 schedules reused in the full factorial. Original greedy TTC/reward/fingerprint replay must match v32.',
        short_training_candidate_gate=dict(reduction_from_failed_attention_at_least_pct=90,
            mean_TTC_worse_than_original_at_most_pct=5,training_seed_results_within_5pct_at_least=2,
            worst_case_worse_than_original_at_most_pct=10,mean_TTC_worse_than_Lei_at_most_pct=5,
            automatic_training=False,meaning='Only eligibility for a NEW paired short-training study, never proof of superiority.'),
        source_sha256={name:c.sha(c.ROOT/name) for name in names},
        old_plan_sha256=c.sha(c.old.STAGE/'plan.json'),limits=['Execution interventions cannot identify how sampling affected historical learning.',
            'Two stochastic repetitions are descriptive, not independent training seeds.',
            'Selected checkpoints come from existing 300-episode v32 pilot, not original 2000-episode models.',
            'Original and local Lei remain unchanged; no ranking-based pruning or hidden result selection.'])
    c.atomic(c.STAGE/'plan.json',plan);c.atomic(c.STAGE/'plan_lock.json',dict(sha256=c.sha(c.STAGE/'plan.json')))
    (c.RESEARCH/'protocol.md').write_text('''# v33: AGV residual and sampling separation

Three frozen training-source seeds 310/311/312, six fixed fault conditions, two already used development instances 93001/93002. Residual on/off crossed with greedy, softmax, softmax+5% valid-uniform, and sigma=1 Gaussian PDR-weight execution. All other agents remain greedy, and all networks, optimizer states and RMS values remain frozen.

Random modes use two keyed common-random-number repeats per anchor. There are 504 factorial schedules and 36 bounded-residual candidate schedules (540 development). Greedy replay must reproduce recorded validation TTC, cumulative paper reward and workload fingerprint. The unit tests verify that uniform mixing cannot change a greedy ranking. The Gaussian density is a latent-weight density, not an exact probability for the decoded discrete candidate.

Two fixed deterministic candidates: remove only AGV residual, or bound the centered AGV residual to +/-0.25 through tanh. No coefficient sweep. Select one primary by pooled development TTC (zero wins exact ties), lock it before fresh outcomes, and report both candidates. New confirmation uses seeds 97011..97015 on all six cases, three training-source checkpoints and five methods: failed v32 attention, zero, bounded, unchanged original, unchanged local Lei. Total 450 confirmation schedules, 990 schedules overall. The 15-schedule integration preflight is reused, not an extra outcome budget.

The predeclared short-training eligibility gate applies to the locked primary only: at least 90% TTC reduction from failed attention; at most 5% worse pooled original TTC and at least two training seeds within 5%; no condition worse than original by over 10%; at most 5% worse pooled Lei TTC. This identifies candidates worth a new short-training study, not superiority. This queue does not start training automatically.

The frozen execution experiment does NOT identify how epsilon mixing or weight noise affected learning of the original failed actor. Such a claim requires separately paired training with consistent rollout/update likelihoods. All secondary and negative outcomes are retained, and no parameters are changed in response to confirmation ranking. Confirmation instances cannot be reused as unseen tests afterward.

Continuity is a finite persistent serial local controller with exact per-row resume and a read-only localhost dashboard. This adapts the autoresearch continuity requirement to the available desktop runtime; no task-monitoring app automation is used. No subagents. At most one model-computation worker at a time.
''',encoding='utf-8')
    (c.RESEARCH/'research-state.yaml').write_text('phase: preflight\ntraining_started: false\nprogress_source: ../queue.json\n',encoding='utf-8')
    (c.RESEARCH/'research-log.md').write_text('# v33 research log\n\n- 2026-11-18: Protocol locked before outcome generation. Frozen execution factorial and fresh candidate confirmation; no training.\n',encoding='utf-8')
    (c.RESEARCH/'findings.md').write_text('# Current understanding\n\nV32 AGV residuals override its rule prior. A small post-hoc six-pair probe improved after removing the residual but did not exceed unchanged controls. Current questions: residual versus execution distribution effects, their interaction, and generalization of two predeclared inference candidates. Historical learning effects remain untested.\n',encoding='utf-8')
    (c.STAGE/'.gitignore').write_text('*\n!/.gitignore\n!/plan.json\n!/plan_lock.json\n!/source/\n!/source/**\n!/research/\n!/research/**\n',encoding='utf-8')
    print(c.STAGE,flush=True)


if __name__=='__main__':main()
