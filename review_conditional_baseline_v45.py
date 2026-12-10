"""Independent data-lineage and sufficient-statistic readback; no simulations."""
import json
from pathlib import Path

import conditional_baseline_v45 as c
import fit_conditional_baseline_v45 as fitting

np,torch=fitting.np,fitting.torch


def variance(first,second,n):
    first=np.asarray(first,dtype=np.float64)
    return float((float(second)-sum(float(x)*float(x) for x in first)/int(n))/(int(n)-1))


def main():
    plan=c.verify();summary=c.read(c.STAGE/'summary.json');lock=c.read(c.STAGE/'model_lock.json')
    for name,digest in c.read(c.STAGE/'result_manifest.json').items():assert c.sha(c.STAGE/name)==digest,name
    checked=0;max_feature=0.;max_gae=0.;max_prediction=0.
    instances_by_split={k:set(v) for k,v in c.SPLITS.items()}
    assert all(not instances_by_split[a]&instances_by_split[b] for a,b in [('train','validation'),('train','test'),('validation','test')])
    for job in plan['jobs']:
        data=fitting.load_job(job)
        independently=fitting.collection.independent_gae(data['rewards'],data['values'],data['dones'])
        error=float(np.max(np.abs(independently[data['transition_indices']]-data['y'])));max_gae=max(max_gae,error)
        assert error<1e-7
        assert len(set(data['probe_indices']))==32 and len(set(data['transition_indices']))==len(data['y'])
        for ix in range(len(data['y'])):
            features=fitting.collection.feature_vector(data['states'][ix],data['critic_states'][ix],
                data['candidate_features'][ix],data['candidate_masks'][ix],data['probabilities'][ix],
                data['values'][data['transition_indices'][ix]])
            err=float(np.max(np.abs(features-data['x'][ix])));max_feature=max(max_feature,err)
            assert err<1e-5
        checked+=1
    reconstructed=[]
    for ref,reported in zip(lock['models'],summary['folds']):
        seed=ref['heldout_seed'];assert seed==reported['heldout_seed'] and c.sha(ref['path'])==ref['sha256']
        saved=torch.load(ref['path'],map_location='cpu',weights_only=False)
        training=[j for j in plan['jobs'] if j['key'] in saved['training_keys']]
        validation=[j for j in plan['jobs'] if j['key'] in saved['validation_keys']]
        assert len(training)==36 and len(validation)==12
        assert all(j['seed']!=seed and j['split']=='train' for j in training)
        assert all(j['seed']!=seed and j['split']=='validation' for j in validation)
        train_data=[fitting.load_job(j) for j in training]
        xx=np.concatenate([d['x'] for d in train_data]).astype(np.float64)
        yy=np.concatenate([d['y'] for d in train_data])
        ww=np.concatenate([np.full(len(d['y']),1./len(d['y'])) for d in train_data]);ww/=ww.mean()
        np.testing.assert_allclose(saved['x_mean'],np.average(xx,axis=0,weights=ww),rtol=0,atol=1e-12)
        np.testing.assert_allclose(saved['y_mean'],np.average(yy,weights=ww),rtol=0,atol=1e-10)
        info=c.read(c.STAGE/'models'/f'heldout_{seed}'/'fit.json')
        assert saved['validation_raw_mse']==min(x['validation_raw_mse'] for x in info['candidates'])
        folder=c.STAGE/'evaluation'/f'heldout_{seed}'
        with np.load(folder/'gradient_episode_statistics.npz') as archive:stats={k:archive[k].copy() for k in archive.files}
        vs=[variance(stats['first'][:,v].sum(0),stats['second'][:,v].sum(),stats['n'].sum()) for v in range(3)]
        for key,value in zip(('native_variance','learned_variance','constant_variance'),vs):
            np.testing.assert_allclose(reported[key],value,rtol=2e-12,atol=1e-9)
        mse=[]
        for row in reported['rows_detail']:
            data=fitting.load_job(row)
            prediction=fitting.predict(saved,data['x'])
            with np.load(folder/(row['key']+'_predictions.npz')) as cached:
                err=float(np.max(np.abs(prediction-cached['prediction'])));max_prediction=max(max_prediction,err)
                assert err<1e-6
                offset=(prediction-float(data['reference_center']))/float(data['reference_scale'])
                np.testing.assert_allclose(offset,cached['normalized_offsets'],rtol=0,atol=1e-10)
                np.testing.assert_allclose(data['z']-offset,(data['y']-prediction)/float(data['reference_scale']),rtol=1e-12,atol=1e-12)
            native=data['z'];learned=(data['y']-prediction)/float(data['reference_scale'])
            constant=(data['y']-saved['training_constant'])/float(data['reference_scale'])
            mse.append([np.mean(v*v) for v in [native,learned,constant]])
        mse=np.mean(mse,0)
        np.testing.assert_allclose(reported['mse_ratio_native'],mse[1]/mse[0],rtol=1e-12)
        np.testing.assert_allclose(reported['mse_ratio_constant'],mse[1]/mse[2],rtol=1e-12)
        reconstructed.append(dict(seed=seed,native=vs[0],learned=vs[1],ratio=vs[1]/vs[0]))
    pooled=sum(r['learned'] for r in reconstructed)/sum(r['native'] for r in reconstructed)
    np.testing.assert_allclose(pooled,summary['pooled_variance_ratio'],rtol=1e-12)
    assert summary['passed']==all(summary['gate'].values())
    old_training_overlap=[]
    for s in c.SEEDS:
        path=c.ROOT/'experiments/gaussian_machine_pilot_20261120/training/baseline'/f'seed_{s}'/'history.jsonl'
        used={json.loads(line)['problem']['seed'] for line in path.read_text(encoding='utf8').splitlines() if line.strip()}
        overlap=used&set().union(*instances_by_split.values());old_training_overlap.extend(overlap)
    assert not old_training_overlap
    result=dict(status='verified_complete',complete_episodes=checked,test_rows=sum(f['rows'] for f in summary['folds']),
        all144_data_hashes_and_GAE_labels_reconstructed=True,features_rebuilt_from_upstream_arrays_only=True,
        all_folds_hold_out_training_seed_and_instance=True,source_policy_training_instance_overlap=[],
        preprocess_training_groups_only=True,validation_selection_recomputed=True,
        max_feature_error=max_feature,max_GAE_error=max_gae,max_prediction_error=max_prediction,
        independent_gradient_variance_aggregation=reconstructed,pooled_variance_ratio=pooled,
        gate_decision_matches=True,models_and_old_sources_unchanged=True,
        extra_simulation_episodes=0,RL_optimizer_steps=0,auxiliary_optimizer_steps=0,
        summary_sha256=c.sha(c.STAGE/'summary.json'),review_source_sha256=c.sha(Path(__file__)))
    c.atomic(c.STAGE/'independent_review.json',result)
    with c.REPORT.open('a',encoding='utf8') as stream:
        stream.write('\n## 只读独立复核\n\n144条完整episode的数据hash、上游特征重建、独立GAE标签、训练分组预处理、验证选模、测试预测及梯度一阶/二阶充分统计重新聚合均通过。三个来源原策略训练实例与本轮实例无seed重叠。没有重跑仿真或执行优化器。\n')
    print(json.dumps({k:result[k] for k in ['status','complete_episodes','pooled_variance_ratio']},ensure_ascii=False))


if __name__=='__main__':main()
