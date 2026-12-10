"""Independent readback of v46 sums, source lineage, and formal geometry."""
import json
import math
import subprocess

import mechanism_audit_v46 as c
import fit_conditional_baseline_v45 as f

np=f.np


def variance(first,second,n):
    return (float(second)-sum(float(x)*float(x) for x in first)/n)/(n-1)


def main():
    c.verify();summary=c.read(c.STAGE/'summary.json')
    native=[];learned=[];rule_delta=[];residual_delta=[]
    total_states=0
    for seed in c.old.SEEDS:
        result=c.read(c.STAGE/f'probes_seed_{seed}.json');rows=result['rows'];s=result['summary']
        with np.load(c.STAGE/f'probe_statistics_seed_{seed}.npz') as saved:
            a={k:saved[k].copy() for k in saved.files}
        n=int(a['n']);assert n==len(rows)==768
        v=[variance(a['first'][i],a['second'][i],n) for i in range(6)]
        b={name:[variance(a['first_'+name][i],a['second_'+name][i],n) for i in range(6)] for name in ['rule','residual']}
        np.testing.assert_allclose(v,s['variances'],rtol=1e-10,atol=1e-6)
        np.testing.assert_allclose(np.array(b['rule'])+np.array(b['residual']),v,rtol=1e-10,atol=1e-6)
        for k,name in enumerate(['rule','residual']):
            norm=np.array([r[name+'_score_norm2'] for r in rows])
            np.testing.assert_allclose(np.sum(norm[:,None]*a['z']**2,axis=0),a['second_'+name],rtol=1e-10,atol=1e-5)
        z=np.array([r['native_z'] for r in rows]);offset=np.array([r['offset'] for r in rows]);norm=np.array([r['score_norm2'] for r in rows])
        direct=float(np.dot(norm,offset**2-2*z*offset))
        np.testing.assert_allclose(direct,a['second'][1]-a['second'][0],rtol=1e-10,atol=1e-5)
        np.testing.assert_allclose((direct-(sum(a['first'][1]**2)-sum(a['first'][0]**2))/n)/(n-1),v[1]-v[0],rtol=1e-10,atol=1e-6)
        native.append(v[0]);learned.append(v[1]);rule_delta.append(b['rule'][1]-b['rule'][0]);residual_delta.append(b['residual'][1]-b['residual'][0])
        total_states+=n
        muc=c.read(c.STAGE/f'muc_seed_{seed}.json')
        original=c.read(c.old.OLD/'capture'/f'seed_{seed}'/'complete.json')
        assert muc['copied_historical_optimizer_steps']==original['copied_optimizer_steps']
        assert muc['actor_steps']==len(muc['records'])
        assert muc['clipped_steps']==sum(r['clip_factor']<1 for r in muc['records'])
        for step in muc['interventions']:
            assert step['native_copy_exact'] and len(step['variants'])==4
            assert {r['arm'] for r in step['variants']}=={'native','no_clip','block_clip','zero_rule_gradient'}
    np.testing.assert_allclose(sum(learned)/sum(native),summary['variance_ratio'],rtol=1e-12)
    np.testing.assert_allclose(sum(rule_delta)/(sum(learned)-sum(native)),summary['rule_share_of_increment'],rtol=1e-12)
    epsilon=c.read(c.STAGE/'supplement_results.json');assert epsilon['status']=='verified_complete'
    assert epsilon['epsilon_derivative_checks']==2304*3 and epsilon['max_epsilon_exact_error']<1e-6
    assert not summary['interpretation_checks']['minmax_analytic_and_scale_checks']
    assert epsilon['strict_zero_epsilon_inverse_scale_check_remains_failed']
    geometry=c.read(c.STAGE/'formal_machine_geometry.json')
    assert geometry['saved_choice_reproductions']==576
    for row in geometry['summary']:
        rr=[r for r in geometry['rows'] if r['epoch']==row['epoch'] and r['normalized']==row['normalized']]
        assert len(rr)==row['states'] and sum(r['MS_changes_choice'] for r in rr)==row['MS_changes']
        if row['normalized']==2:assert row['MS_changes']==0 and row['states']==150
    for sourceplan in ['supplement_plan.json','formal_machine_geometry_plan.json']:
        p=c.read(c.STAGE/sourceplan)
        for name,digest in p['frozen_refs'].items():assert c.sha(name)==digest,name
    review=dict(status='verified_complete',probe_states=total_states,epsilon_exact_checks=epsilon['epsilon_derivative_checks'],
        exact_score_component_and_variance_difference_reaggregation=True,old_model_and_source_hashes_unchanged=True,
        all_original_MUC_endpoints_and_native_Adam_copies_exact=True,
        ideal_inverse_scaling_failure_retained_and_explained_by_actual_epsilon=True,
        formal_Gaussian_saved_choices_reproduced=576,formal_two_candidate_MS_effects=0,
        recomputed_variance_ratio=sum(learned)/sum(native),recomputed_rule_share_increment=sum(rule_delta)/(sum(learned)-sum(native)),
        source_sha256=c.sha(__file__),new_simulation_episodes=0,optimizer_steps=0)
    c.atomic(c.STAGE/'independent_review.json',review)
    print(json.dumps(review,ensure_ascii=False))


if __name__=='__main__':main()
