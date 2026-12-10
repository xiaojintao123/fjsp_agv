"""Train on other policies/instances; lock every model before test evaluation."""
import copy
import json
import math
import subprocess
from pathlib import Path

import conditional_baseline_v45 as c
import collect_conditional_baseline_v45 as collection

torch,np=collection.torch,collection.np


def load_job(job):
    path=c.STAGE/'data'/f'seed_{job["seed"]}'/(job['key']+'.npz')
    meta=c.read(path.with_suffix('.json'))
    assert c.sha(path)==meta['data_sha256'] and meta['plan_sha256']==c.sha(c.STAGE/'plan.json')
    with np.load(path) as z:
        return {k:z[k].copy() for k in z.files}


def network():
    return torch.nn.Sequential(torch.nn.Linear(87,64),torch.nn.ReLU(),torch.nn.Linear(64,32),torch.nn.ReLU(),torch.nn.Linear(32,1))


def predict(saved,x):
    xx=(np.asarray(x,dtype=np.float64)-saved['x_mean'])/saved['x_scale']
    if saved['kind']=='ridge': yy=xx@saved['coef']+saved['intercept']
    else:
        model=network();model.load_state_dict(saved['state_dict']);model.eval()
        with torch.no_grad(): yy=model(torch.as_tensor(xx,dtype=torch.float32)).numpy().ravel()
    return saved['y_mean']+saved['y_scale']*np.asarray(yy,dtype=np.float64)


def episode_mse(saved,data):
    return float(np.mean([np.mean((a['y']-predict(saved,a['x']))**2) for a in data]))


def fit_fold(heldout,plan):
    training=[j for j in plan['jobs'] if j['seed']!=heldout and j['split']=='train']
    validation=[j for j in plan['jobs'] if j['seed']!=heldout and j['split']=='validation']
    assert len(training)==36 and len(validation)==12
    assert heldout not in {j['seed'] for j in training+validation}
    assert not set(j['instance'] for j in training)&set(j['instance'] for j in validation)
    train=[load_job(j) for j in training];valid=[load_job(j) for j in validation]
    x=np.concatenate([a['x'] for a in train]).astype(np.float64)
    y=np.concatenate([a['y'] for a in train]).astype(np.float64)
    # Equal episode weights; every current episode has exactly the locked cap.
    weight=np.concatenate([np.full(len(a['y']),1./len(a['y'])) for a in train]);weight/=weight.mean()
    xm=np.average(x,axis=0,weights=weight)
    xs=np.maximum(np.sqrt(np.average((x-xm)**2,axis=0,weights=weight)),1e-5)
    ym=float(np.average(y,weights=weight));ys=max(float(np.sqrt(np.average((y-ym)**2,weights=weight))),1e-5)
    xx=(x-xm)/xs;yy=(y-ym)/ys
    template=dict(x_mean=xm,x_scale=xs,y_mean=ym,y_scale=ys,training_constant=ym,
        heldout_seed=heldout,training_keys=[j['key'] for j in training],validation_keys=[j['key'] for j in validation])
    candidates=[];best=None
    design=np.column_stack([np.ones(len(xx)),xx]);gram=design.T@(design*weight[:,None]);rhs=design.T@(yy*weight)
    for lam in [1.,100.]:
        penalty=np.eye(design.shape[1])*lam;penalty[0,0]=0
        coeff=np.linalg.solve(gram+penalty,rhs)
        saved=dict(template,kind='ridge',lambda_value=lam,intercept=float(coeff[0]),coef=coeff[1:])
        mse=episode_mse(saved,valid)
        candidates.append(dict(kind='ridge',lambda_value=lam,validation_raw_mse=mse))
        if best is None or mse<best[0]:best=(mse,copy.deepcopy(saved))
    torch.manual_seed(450000+heldout)
    net=network();optimizer=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=.001)
    xt=torch.as_tensor(xx,dtype=torch.float32);yt=torch.as_tensor(yy,dtype=torch.float32);wt=torch.as_tensor(weight,dtype=torch.float32)
    steps=0;history=[]
    for epoch in range(1,41):
        order=torch.randperm(len(xt))
        for start in range(0,len(xt),1024):
            ix=order[start:start+1024]
            loss=(((net(xt[ix]).squeeze(-1)-yt[ix])**2)*wt[ix]).mean()
            assert bool(torch.isfinite(loss));optimizer.zero_grad();loss.backward();optimizer.step();steps+=1
        if epoch%5==0:
            saved=dict(template,kind='mlp',epoch=epoch,state_dict=copy.deepcopy(net.state_dict()))
            mse=episode_mse(saved,valid)
            history.append(dict(epoch=epoch,validation_raw_mse=mse,training_normalized_mse=float(loss)))
            candidates.append(dict(kind='mlp',epoch=epoch,validation_raw_mse=mse))
            if mse<best[0]:best=(mse,copy.deepcopy(saved))
    chosen=best[1];chosen['validation_raw_mse']=best[0]
    folder=c.STAGE/'models'/f'heldout_{heldout}';folder.mkdir(parents=True,exist_ok=True)
    path=folder/'predictor.pth';torch.save(chosen,path)
    reopened=torch.load(path,map_location='cpu',weights_only=False)
    np.testing.assert_array_equal(predict(chosen,train[0]['x']),predict(reopened,train[0]['x']))
    c.atomic(folder/'fit.json',dict(status='complete',heldout_seed=heldout,selected={k:v for k,v in chosen.items() if k in ('kind','lambda_value','epoch','validation_raw_mse')},
        candidates=candidates,history=history,train_episodes=len(train),validation_episodes=len(valid),train_rows=len(y),
        train_input_statistics_only=True,auxiliary_optimizer_steps=steps,RL_optimizer_steps=0,
        model_sha256=c.sha(path),training_keys=chosen['training_keys'],validation_keys=chosen['validation_keys']))
    return dict(heldout_seed=heldout,path=str(path),sha256=c.sha(path),auxiliary_optimizer_steps=steps)


def trace_variance(first,second,n):
    # Sample trace covariance; fixed source policy parameters share coordinates.
    assert n>1
    return max(0.,float((second-np.dot(first,first)/n)/(n-1)))


def fold_variances(stats,selection=None,multipliers=None):
    first,second,n=stats['first'],stats['second'],stats['n']
    if selection is None:selection=np.ones(len(n),dtype=bool)
    weight=np.ones(len(n)) if multipliers is None else multipliers
    weight=weight*np.asarray(selection,dtype=float)
    total=int(np.round(weight@n))
    return [trace_variance(np.einsum('e,ep->p',weight,first[:,v]),float(weight@second[:,v]),total) for v in range(3)]


def probe_logits(actor,raw,f,m,scale):
    # Same native attention-mixture formula, parameterized by a diagnostic copy.
    base=collection.policy.base
    prior=base.ORIGINAL_LOGITS('machine',raw[:,:3],f,m,scale)
    scores=prior+actor.residual(raw[:,3:],f,m)
    valid=m>0
    lp=torch.log_softmax(scores.masked_fill(~valid,base.tm.MASKNEG),-1)
    lu=-valid.sum(-1,keepdim=True).to(scores.dtype).log()
    return torch.logaddexp(lp+math.log1p(-base.UNIFORM_MIX),lu+math.log(base.UNIFORM_MIX)).masked_fill(~valid,base.tm.MASKNEG)


def score_row(agent,probe_actor,state,features,mask,index):
    f,m=agent._feats_tensor(features,mask)
    with torch.no_grad():
        native_raw=agent.actor(torch.as_tensor(state,dtype=torch.float32)[None])[0]
        native_logits=collection.policy.base.logits('machine',native_raw,f,m,agent.logit_scale)
        torch.testing.assert_close(probe_logits(agent.actor,native_raw,f,m,agent.logit_scale),native_logits,rtol=0,atol=1e-7)
    params=tuple(probe_actor.parameters())
    raw=probe_actor(torch.as_tensor(state,dtype=torch.float64)[None])[0]
    dist=torch.distributions.Categorical(logits=probe_logits(probe_actor,raw,f.double(),m.double(),agent.logit_scale))
    valid=np.flatnonzero(np.asarray(mask)>0);scores=[]
    for k,action in enumerate(valid):
        grad=torch.autograd.grad(dist.log_prob(torch.tensor([int(action)])).sum(),params,
            retain_graph=k<len(valid)-1,allow_unused=True)
        scores.append(torch.cat([torch.zeros_like(p).ravel() if g is None else g.ravel() for p,g in zip(params,grad)]).detach().double().numpy())
    scores=np.stack(scores);pi=dist.probs[0,valid].detach().double().numpy();pi/=pi.sum()
    relative=float(np.linalg.norm(pi@scores)/max(1e-20,np.sqrt(pi@np.sum(scores*scores,axis=1))))
    assert relative<1e-5,relative
    score=scores[list(valid).index(int(index))]
    return score,float(dist.log_prob(torch.tensor([int(index)])).detach()),relative


def evaluate_fold(ref,plan):
    seed=ref['heldout_seed'];assert c.sha(ref['path'])==ref['sha256']
    saved=torch.load(ref['path'],map_location='cpu',weights_only=False)
    w,agents,_,_,_=collection.context(seed);agent=agents['machine']
    before=copy.deepcopy(collection.driver.capture(w,agents))
    probe_actor=copy.deepcopy(agent.actor).double()
    jobs=[j for j in plan['jobs'] if j['seed']==seed and j['split']=='test']
    assert len(jobs)==24 and not set(j['key'] for j in jobs)&set(saved['training_keys']+saved['validation_keys'])
    folder=c.STAGE/'evaluation'/f'heldout_{seed}';folder.mkdir(parents=True,exist_ok=True)
    all_first=[];all_second=[];counts=[];rows=[];max_identity=0.;max_logp=0.
    for j in jobs:
        data=load_job(j);prediction=predict(saved,data['x']);y=data['y']
        scale=float(data['reference_scale']);center=float(data['reference_center'])
        native=(y-center)/scale;learned=(y-prediction)/scale;constant=(y-saved['training_constant'])/scale
        # Explicit affine conversion and detached scalar control-variate invariant.
        offset=(prediction-center)/scale
        np.testing.assert_allclose(native-offset,learned,rtol=1e-12,atol=1e-12)
        z=np.stack([native,learned,constant],axis=1)
        first=None;second=np.zeros(3);nn=len(data['probe_indices'])
        for ix in data['probe_indices']:
            g,logp,identity=score_row(agent,probe_actor,data['states'][ix],data['candidate_features'][ix],data['candidate_masks'][ix],data['action_indices'][ix])
            if first is None:first=np.zeros((3,len(g)))
            max_identity=max(max_identity,identity);max_logp=max(max_logp,abs(logp-data['log_probs'][ix]))
            first+=z[ix,:,None]*g[None,:]
            second+=z[ix]**2*np.dot(g,g)
        assert max_logp<=1e-4
        all_first.append(first);all_second.append(second);counts.append(nn)
        mse=np.mean(z*z,axis=0)
        rows.append(dict(**j,rows=len(y),score_probes=nn,native_normalized_mse=float(mse[0]),
            learned_normalized_mse=float(mse[1]),constant_normalized_mse=float(mse[2]),
            prediction_raw_mean=float(prediction.mean()),target_raw_mean=float(y.mean())))
        np.savez_compressed(folder/(j['key']+'_predictions.npz'),prediction=prediction,raw_target=y,normalized_offsets=offset)
        print('score',seed,len(rows),'/24',flush=True)
    stats=dict(first=np.stack(all_first),second=np.stack(all_second),n=np.array(counts),
        instance=np.array([j['instance'] for j in jobs]),case_index=np.array([j['case_index'] for j in jobs]))
    np.savez_compressed(folder/'gradient_episode_statistics.npz',**stats)
    v=fold_variances(stats)
    blocks=[]
    for ids in [(145201,145202),(145203,145204)]:
        vv=fold_variances(stats,np.isin(stats['instance'],ids))
        blocks.append(dict(instances=list(ids),native_variance=vv[0],learned_variance=vv[1],constant_variance=vv[2],ratio=vv[1]/vv[0]))
    per_case=[]
    for ci in range(6):
        vv=fold_variances(stats,stats['case_index']==ci)
        per_case.append(dict(case_index=ci,**c.CASES[ci],native_variance=vv[0],learned_variance=vv[1],ratio=vv[1]/vv[0]))
    mse=np.mean([[r[k] for k in ('native_normalized_mse','learned_normalized_mse','constant_normalized_mse')] for r in rows],axis=0)
    collection.equal(before,collection.driver.capture(w,agents),torch,np)
    assert all(p.grad is None for p in agent.actor.parameters())
    result=dict(heldout_seed=seed,selected_model={k:saved[k] for k in ('kind','lambda_value','epoch') if k in saved},
        episodes=len(rows),rows=sum(r['rows'] for r in rows),score_probes=sum(counts),
        native_variance=v[0],learned_variance=v[1],constant_variance=v[2],variance_ratio=v[1]/v[0],
        second_moment_ratio=float(stats['second'][:,1].sum()/stats['second'][:,0].sum()),
        native_normalized_mse=float(mse[0]),learned_normalized_mse=float(mse[1]),constant_normalized_mse=float(mse[2]),
        mse_ratio_native=float(mse[1]/mse[0]),mse_ratio_constant=float(mse[1]/mse[2]),blocks=blocks,per_case=per_case,
        max_weighted_score_identity_relative_error=max_identity,max_cached_logp_error=max_logp,
        score_precision='float64 diagnostic actor copy; native float32 scoring formula equality and cached-logp tolerance verified per probe',
        rows_detail=rows,model_sha256=ref['sha256'],models_and_optimizer_unchanged=True,RL_optimizer_steps=0)
    c.atomic(folder/'summary.json',result)
    return result,stats


def main():
    plan=c.verify();torch.set_num_threads(1)
    assert c.read(c.STAGE/'observer_control.json')['status']=='passed'
    for s in c.SEEDS:assert c.read(c.STAGE/'data'/f'seed_{s}'/'complete.json')['episodes']==48
    if (c.STAGE/'model_lock.json').exists():
        # A numerical-only restart must not refit, reselect, or replace models.
        refs=c.read(c.STAGE/'model_lock.json')['models']
        assert [r['heldout_seed'] for r in refs]==list(c.SEEDS)
        for ref in refs:assert c.sha(ref['path'])==ref['sha256']
    else:
        refs=[fit_fold(s,plan) for s in c.SEEDS]
        c.atomic(c.STAGE/'model_lock.json',dict(status='locked_before_test_loading',models=refs,
            test_instances=list(c.SPLITS['test']),all_models_locked_before_first_test_evaluation=True))
    evaluations=[evaluate_fold(r,plan) for r in refs]
    folds=[a for a,_ in evaluations];stats=[b for _,b in evaluations]
    native=sum(f['native_variance'] for f in folds);learned=sum(f['learned_variance'] for f in folds)
    pooled=learned/native;macro=float(np.mean([f['variance_ratio'] for f in folds]))
    blocks=[sum(f['blocks'][b]['learned_variance'] for f in folds)/sum(f['blocks'][b]['native_variance'] for f in folds) for b in range(2)]
    mse_native=sum(f['native_normalized_mse'] for f in folds);mse_learned=sum(f['learned_normalized_mse'] for f in folds)
    mse_constant=sum(f['constant_normalized_mse'] for f in folds)
    rng=np.random.default_rng(450045);bootstrap=[]
    for _ in range(2000):
        sampled=rng.choice(c.SPLITS['test'],size=4,replace=True)
        vv=[fold_variances(st,multipliers=np.array([sum(sampled==i) for i in st['instance']])) for st in stats]
        bootstrap.append(sum(v[1] for v in vv)/sum(v[0] for v in vv))
    gate=dict(pooled_variance_ratio_le_point8=pooled<=.8,macro_variance_ratio_le_point8=macro<=.8,
        both_test_blocks_le_point8=all(b<=.8 for b in blocks),two_seed_groups_reduce20pct=sum(f['variance_ratio']<=.8 for f in folds)>=2,
        worst_seed_ratio_le_1point05=max(f['variance_ratio'] for f in folds)<=1.05,
        pooled_mse_native_le_point9=mse_learned/mse_native<=.9,pooled_mse_constant_le_point95=mse_learned/mse_constant<=.95,
        every_seed_mse_native_le_1point05=all(f['mse_ratio_native']<=1.05 for f in folds),correctness_checks_passed=True)
    passed=all(gate.values())
    summary=dict(status='complete',folds=folds,pooled_variance_ratio=pooled,macro_variance_ratio=macro,
        fixed_test_block_ratios=blocks,pooled_mse_ratio_native=mse_learned/mse_native,pooled_mse_ratio_constant=mse_learned/mse_constant,
        descriptive_instance_bootstrap95=np.quantile(bootstrap,[.025,.975]).tolist(),gate=gate,passed=passed,
        offline_full_episodes=144,extra_observer_control_episodes=1,auxiliary_optimizer_steps=sum(r['auxiliary_optimizer_steps'] for r in refs),
        new_RL_training_episodes=0,RL_optimizer_steps=0,short_training_started=False,formal_models_replaced=False,
        scope='heldout policy-seed and unseen instance offline score-estimator diagnostic; not clipped PPO or TTC improvement',
        next_direction='lock_single_factor_equal_budget_pilot' if passed else 'do_not_admit_this_predictor_to_PPO_training',
        limitations=['only three existing frozen policies; four heldout instance clusters',
                    'one sampled future/action per visited state; no true conditional-Q labels or repeated-state conditional-mean error',
                    'historical frozen PopArt/advantage affine coordinates, not a newly executed MUC update',
                    'fixed-root v44 oracle variance and across-trajectory heldout variance are different estimands'])
    c.atomic(c.STAGE/'summary.json',summary)
    manifest={str(p.relative_to(c.STAGE)):c.sha(p) for sub in ['data','models','evaluation'] for p in (c.STAGE/sub).rglob('*') if p.is_file()}
    c.atomic(c.STAGE/'result_manifest.json',manifest)
    c.atomic(c.STAGE/'training_admission.json',dict(status='passed' if passed else 'failed',gate=gate,
        decision=summary['next_direction'],summary_sha256=c.sha(c.STAGE/'summary.json'),short_training_started=False))
    table='\n'.join(f'|{f["heldout_seed"]}|{f["selected_model"]}|{f["variance_ratio"]:.4f}|{f["mse_ratio_native"]:.4f}|{f["mse_ratio_constant"]:.4f}|' for f in folds)
    text=f'''# 可观测条件基线离线泛化验证 v45

完成144个冻结策略完整episode和1个观察器裸运行对照。三折均留出完整训练seed及新实例，模型/预处理先锁定再读test。辅助模型优化器共{summary['auxiliary_optimizer_steps']}步，RL优化器0步，正式模型未改。

| 留出来源seed | 验证选出的预测器 | score梯度方差比 | MSE/native | MSE/训练常数 |
|---|---|---:|---:|---:|
{table}

总体方差比{pooled:.4f}，seed宏平均比{macro:.4f}；两个固定test块{blocks[0]:.4f}/{blocks[1]:.4f}。等episode MSE总体相对native为{mse_learned/mse_native:.4f}，相对训练常数为{mse_learned/mse_constant:.4f}。四实例簇bootstrap描述区间{summary['descriptive_instance_bootstrap95']}，样本有限，不作为总体覆盖保证。

准入门槛通过：{passed}。逐项门槛：{json.dumps(gate,ensure_ascii=False)}。

输入仅为选机前白名单数组、完整候选池摘要/策略统计和已有critic值。标签为原gamma/lambda下raw GAE；不使用当前选择、下游AGV、未来故障、TTC或oracle输入。动作无关标量经原PopArt/活动优势仿射坐标转换，actor停止梯度。全部采样概率、GAE独立递推、源模型不变与特征排列不变检查通过。

本轮总体方差是新完整轨迹上score估计器的经验trace方差，与v44固定根状态oracle方差不是同一估计量。没有重复根状态的真实条件均值标签；测试MSE含未来随机噪声，不能叫做条件均值真值误差。没有验证PPO更新或TTC改善，没有新增Lei排名。

下一方向：{summary['next_direction']}。失败时不调门槛、不换seed或盲目短训。完整模型选择轨迹、每工况/每实例结果及可重新聚合的梯度一阶/二阶充分统计见实验目录。

理论动机：[Greensmith等 JMLR2004](https://www.jmlr.org/papers/v5/greensmith04a.html)，[GAE原论文](https://arxiv.org/abs/1506.02438)。文献只支持控制变量与GAE定义，不代表本项目TTC收益。
'''
    c.REPORT.write_text(text,encoding='utf8')
    research=c.STAGE/'research'
    (research/'findings.md').write_text(text,encoding='utf8')
    (research/'research-state.yaml').write_text(f'phase: offline_validation_complete\nadmission_passed: {str(passed).lower()}\nshort_training_started: false\n',encoding='utf8')
    with (research/'research-log.md').open('a',encoding='utf8') as f:f.write(f'\nCompleted grouped offline validation. Passed={passed}; pooled variance ratio={pooled:.6f}.\n')
    c.verify()
    subprocess.run(['git','-C',str(c.STAGE),'add','model_lock.json','summary.json','result_manifest.json','training_admission.json','research'],check=True)
    subprocess.run(['git','-C',str(c.STAGE),'commit','--quiet','-m','research(results): heldout conditional baseline learnability'],check=True)
    print(json.dumps({k:summary[k] for k in ['passed','pooled_variance_ratio','macro_variance_ratio','next_direction']}),flush=True)


if __name__=='__main__':main()
