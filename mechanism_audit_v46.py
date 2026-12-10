"""Localize the v45 negative result without modifying any trained model."""
from pathlib import Path
import argparse
import copy
import json
import math
import subprocess
import sys

import conditional_baseline_v45 as old

ROOT=old.ROOT
STAGE=ROOT/'experiments/machine_mechanism_audit_20261121'
REPORT=ROOT.parent/'output/底层设置与梯度机制核查-v46-2026-11-21.md'
read,sha,atomic=old.read,old.sha,old.atomic

PROTOCOL='''# 底层设置与梯度机制核查 v46

目标是定位v45负结果对应的具体计算环节。复用已暴露的v45数据、冻结预测器和来源策略；这是事后机制诊断，不能把旧test重新称作独立确认。0新仿真episode、0辅助预测器拟合、0正式模型更新。重放历史MUC和Adam反事实副本时如实统计优化器步数。

H1：硬Min-Max和小加权极差使三候选状态的规则score主导v45方差；两候选则梯度接近零。重算全部2304个原test探针，按rule.net与剩余参数正交分块精确分解native/learned方差，并独立核对v45一阶/二阶统计。记录候选结构、加权极差、规则/残差score范数、原生与预测残差、raw输出梯度。按候选结构、score范数固定前1/5/10%、加权极差固定后10%描述贡献，不按效果选子集。

分析公式：Y_i=(x_i-min(x))/(max(x)-min(x)+1e-12)。用完整解析Jacobian逐点核对raw规则输出autograd。固定候选、残差query和选中动作，把规则权重作为独立叶子乘0.1/1/10，检验概率近似不变而对新叶子的梯度约按1/c变化。该局部重参数化不等于整个actor参数更新必然同比变化。使用与v45一致的float64诊断副本，逐点校验native float32概率。

H2：普通MSE的均匀状态权重与score梯度二阶矩不一致。逐探针核算 ||g||^2*(c^2-2*z*c)，分开二阶矩增量与均值梯度平方修正，不能把二阶矩增量直接当作全部方差变化。检验native与learned的变化是否主要来自rule块及少数高score状态。

H3：输入预处理与历史优势参考坐标导致表观差异。重算每折训练统计，记录train常数维、留出输入的标准化范围。固定预测器作三个单因素敏感性：train常数维置0、所有标准化输入裁到[-5,5]、已有critic值那一维置训练均值；不重新拟合。另以该来源自身train实例的raw GAE均值替换历史native中心，仅作参照敏感性，不作为v45训练准入或可部署策略。actor优势原仿射坐标恒等式必须保持。

H4：整个actor共享范数1裁剪是否改变真实Adam更新。逐来源重放v43完整一轮历史三角色MUC，终点actor/critic/Adam/PopArt/noise须与原历史post-MUC逐位一致；记录每个机器actor小批量的裁剪前总范数、规则与残差块范数及裁剪比例。固定每来源第1/中间/最后actor步，在隔离副本比较原生裁剪、完全不裁剪、两块各自裁剪1、规则梯度置零后共享裁剪。每支仅一个Adam步，保留历史动量。原生副本必须逐位复现真实actor一步；比较参数块步长和同输入选择/概率。不能由步长变大推断TTC改善。

预先解释标准：若规则块解释至少90%的正方差增量且解析/缩放检查成立，定位到硬归一化规则通道的数值敏感性；若输入或中心敏感性消除原负结果，也保留该替代解释。真实MUC若规则梯度能量高且共享裁剪明显，结合Adam单步对照报告实际局部作用。所有阴性结果保留。固定源状态下的因果计算证据不能替代独立重训/TTC对照，不能外推为正式Gaussian复现版唯一根因。

理论来源：Greensmith等JMLR2004基线控制变量；PyTorch clip_grad_norm_的共享范数定义。原Gaussian权重策略的logp梯度不经过候选解码导数，作为机制适用边界；不修改公开状态、奖励、gamma/lambda、MS/sigma或Lei。
'''


def register():
    old.verify()
    assert read(old.STAGE/'independent_review.json')['status']=='verified_complete'
    assert not read(old.STAGE/'summary.json')['passed']
    assert not (STAGE/'plan.json').exists()
    (STAGE/'source').mkdir(parents=True)
    names=['mechanism_audit_v46.py','mechanism_muc_v46.py']
    for name in names:(STAGE/'source'/name).write_bytes((ROOT/name).read_bytes())
    refs={str(old.STAGE/p):sha(old.STAGE/p) for p in ['plan.json','summary.json','model_lock.json','result_manifest.json','technical_amendments.json','independent_review.json']}
    for seed in old.SEEDS:
        for name in ['MUC_input.pth','historical_post_MUC.pth','actual_machine_credit.pth','complete.json']:
            path=old.OLD/'capture'/f'seed_{seed}'/name;refs[str(path)]=sha(path)
    p=dict(client_date='2026-11-21',protocol=PROTOCOL,source_inputs=refs,
        source_sha256={n:sha(ROOT/n) for n in names},old_model_sha256=read(old.STAGE/'model_lock.json')['models'],
        exposed_test_reuse=True,new_simulation_episodes=0,new_predictor_optimizer_steps=0,formal_optimizer_steps=0)
    atomic(STAGE/'plan.json',p);atomic(STAGE/'plan_lock.json',dict(sha256=sha(STAGE/'plan.json')))
    research=STAGE/'research';research.mkdir()
    for name,text in {'protocol.md':PROTOCOL,'findings.md':'# Findings\n\nPending exact score decomposition and historical update diagnosis.\n',
        'research-log.md':'# Log\n\nLocked post-hoc mechanism analyses before computing breakdowns.\n',
        'research-state.yaml':'phase: preregistered\nnew_training_started: false\n'}.items():(research/name).write_text(text,encoding='utf8')
    (ROOT.parent/'output/底层设置与梯度机制核查方案-v46-2026-11-21.md').write_text(PROTOCOL,encoding='utf8')
    subprocess.run(['git','init','--quiet',str(STAGE)],check=True)
    subprocess.run(['git','-C',str(STAGE),'add','plan.json','plan_lock.json','source','research'],check=True)
    subprocess.run(['git','-C',str(STAGE),'commit','--quiet','-m','research(protocol): isolate hard normalization clipping and prediction errors'],check=True)
    print('registered',sha(STAGE/'plan.json'),flush=True)


def verify():
    old.verify();p=read(STAGE/'plan.json')
    assert sha(STAGE/'plan.json')==read(STAGE/'plan_lock.json')['sha256']
    for n,d in p['source_sha256'].items():assert sha(ROOT/n)==sha(STAGE/'source'/n)==d,n
    for n,d in p['source_inputs'].items():assert sha(n)==d,n
    return p


def fit_predictor(saved,x,mode):
    import fit_conditional_baseline_v45 as f
    np,torch=f.np,f.torch
    xx=(np.asarray(x,dtype=float)-saved['x_mean'])/saved['x_scale']
    if mode=='constant_zero':xx[:,saved['x_scale']<=1.000001e-5]=0.
    elif mode=='clip5':xx=np.clip(xx,-5,5)
    elif mode=='critic_mean':xx[:,-1]=0.
    elif mode!='native':raise ValueError(mode)
    if saved['kind']=='ridge':yy=xx@saved['coef']+saved['intercept']
    else:
        net=f.network();net.load_state_dict(saved['state_dict']);net.eval()
        with torch.no_grad():yy=net(torch.as_tensor(xx,dtype=torch.float32)).numpy().ravel()
    return saved['y_mean']+saved['y_scale']*np.asarray(yy,dtype=float)


def selected_score(actor,agent,data,ix):
    import fit_conditional_baseline_v45 as f
    torch,np=f.torch,f.np
    state=torch.as_tensor(data['states'][ix],dtype=torch.float64)[None]
    raw=actor(state)[0]
    features=torch.as_tensor(data['candidate_features'][ix],dtype=torch.float64)[None]
    mask=torch.as_tensor(data['candidate_masks'][ix],dtype=torch.float64)[None]
    logits=f.probe_logits(actor,raw,features,mask,agent.logit_scale)
    dist=torch.distributions.Categorical(logits=logits)
    index=int(data['action_indices'][ix]);lp=dist.log_prob(torch.tensor([index])).sum()
    params=tuple(actor.parameters())
    gradients=torch.autograd.grad(lp,(raw,*params),allow_unused=True)
    rawgrad=gradients[0][0].detach().numpy()
    g=np.concatenate([np.zeros(p.numel()) if d is None else d.detach().numpy().ravel() for p,d in zip(params,gradients[1:])])
    w=raw[0,:3].detach().numpy();feats=data['candidate_features'][ix,:,:3].astype(float);mm=data['candidate_masks'][ix]
    valid=mm!=0;x=feats@w;ids=np.flatnonzero(valid)
    lo=int(ids[np.argmin(x[valid])]);hi=int(ids[np.argmax(x[valid])]);span=float(x[hi]-x[lo]);jac=np.zeros_like(feats)
    if span>=1e-6:
        jac=((feats-feats[lo])*(span+1e-12)-(x-x[lo])[:,None]*(feats[hi]-feats[lo]))/(span+1e-12)**2
    # Compare the analytic Min-Max derivative to autograd before categorical mixing.
    leaf=torch.tensor(w,dtype=torch.float64,requires_grad=True)
    xx=features[0,:,:3]@leaf;norm=mask[0]!=0
    mn=xx[norm].min();mx=xx[norm].max()
    yy=(xx-mn)/(mx-mn+1e-12) if span>=1e-6 else xx*0+1./norm.sum()
    numeric=torch.stack([torch.autograd.grad(yy[k],leaf,retain_graph=True)[0] for k in range(len(xx))]).detach().numpy()
    np.testing.assert_allclose(jac,numeric,rtol=1e-5,atol=1e-5)
    scales=[]
    for factor in [.1,1.,10.]:
        leafraw=raw.detach().clone();leafraw[:,:3]*=factor;leafraw.requires_grad_(True)
        dd=torch.distributions.Categorical(logits=f.probe_logits(actor,leafraw,features,mask,agent.logit_scale))
        grad=torch.autograd.grad(dd.log_prob(torch.tensor([index])).sum(),leafraw)[0][0,:3].detach().numpy()
        scales.append(dict(factor=factor,logp=float(dd.log_prob(torch.tensor([index])).detach()),gradient=grad))
    logp=float(lp.detach());assert abs(logp-float(data['log_probs'][ix]))<1e-4
    return g,rawgrad,w,span,jac,scales,logp


def probes():
    p=verify()
    import fit_conditional_baseline_v45 as f
    np,torch=f.np,f.torch;torch.set_num_threads(1)
    plan=read(old.STAGE/'plan.json');results=[];state_records=[]
    for ref in p['old_model_sha256']:
        seed=ref['heldout_seed'];saved=torch.load(ref['path'],map_location='cpu',weights_only=False)
        w,agents,*_=f.collection.context(seed);agent=agents['machine'];actor=copy.deepcopy(agent.actor).double()
        before=copy.deepcopy(f.collection.driver.capture(w,agents))
        names=[n for n,_ in actor.named_parameters()]
        sizes=[v.numel() for v in actor.parameters()]
        block=np.concatenate([np.full(n,0 if name.startswith('rule.') else 1,dtype=int) for name,n in zip(names,sizes)])
        rows=[];gs=[];zlist=[];variant_names=['native','learned','constant_zero','clip5','critic_mean','own_train_center']
        train=[f.load_job(j) for j in plan['jobs'] if j['seed']==seed and j['split']=='train']
        owncenter=float(np.mean([d['y'].mean() for d in train]))
        for j in [j for j in plan['jobs'] if j['seed']==seed and j['split']=='test']:
            d=f.load_job(j);pred={mode:fit_predictor(saved,d['x'],mode) for mode in ['native','constant_zero','clip5','critic_mean']}
            with np.load(old.STAGE/'evaluation'/f'heldout_{seed}'/(j['key']+'_predictions.npz')) as original:
                np.testing.assert_allclose(pred['native'],original['prediction'],rtol=0,atol=1e-6)
            standardized=(d['x'].astype(float)-saved['x_mean'])/saved['x_scale']
            for ix in d['probe_indices']:
                g,rgrad,weights,span,jac,scales,lp=selected_score(actor,agent,d,int(ix))
                a=float(d['y'][ix]);center=float(d['reference_center']);scale=float(d['reference_scale'])
                zz=np.array([(a-center)/scale,(a-pred['native'][ix])/scale,(a-pred['constant_zero'][ix])/scale,
                    (a-pred['clip5'][ix])/scale,(a-pred['critic_mean'][ix])/scale,(a-owncenter)/scale])
                norms=[float(np.dot(g[block==b],g[block==b])) for b in [0,1]]
                cval=(float(pred['native'][ix])-center)/scale
                rawbase=scales[1]['gradient'];base_norm=float(np.linalg.norm(rawbase));scaling=[]
                for s in scales:
                    deviation=float(np.linalg.norm(s['gradient']*s['factor']-rawbase)/max(1.,base_norm))
                    scaling.append(dict(factor=s['factor'],logp_delta=s['logp']-scales[1]['logp'],relative_chain_error=deviation))
                mm=d['candidate_masks'][ix];stratum=f'{int((mm>0).sum())}/{int((mm!=0).sum())}'
                rec=dict(seed=seed,job=j['key'],case_index=j['case_index'],instance=j['instance'],probe_index=int(ix),
                    stratum=stratum,weighted_span=span,weight_l2=float(np.linalg.norm(weights)),
                    rule_score_norm2=norms[0],residual_score_norm2=norms[1],score_norm2=sum(norms),raw_rule_gradient_l2=base_norm,
                    analytic_jacobian_norm=float(np.linalg.norm(jac)),native_z=float(zz[0]),learned_z=float(zz[1]),offset=cval,
                    second_delta_rule=norms[0]*(cval*cval-2*zz[0]*cval),second_delta_residual=norms[1]*(cval*cval-2*zz[0]*cval),
                    standardized_input_absmax=float(np.abs(standardized[ix]).max()),scaling=scaling)
                rows.append(rec);gs.append(g);zlist.append(zz)
            print('probe',seed,len(rows),'/768',flush=True)
        g=np.stack(gs);z=np.stack(zlist);n=len(g)
        first=z.T@g;second=np.einsum('np,nv->v',g*g,z*z)
        variance=(second-np.sum(first*first,axis=1)/n)/(n-1)
        native_old=next(r for r in read(old.STAGE/'summary.json')['folds'] if r['heldout_seed']==seed)
        np.testing.assert_allclose(variance[:2],[native_old['native_variance'],native_old['learned_variance']],rtol=1e-10,atol=1e-6)
        blockvar=[]
        for b in [0,1]:
            gb=g[:,block==b];fb=z.T@gb;sb=np.einsum('np,nv->v',gb*gb,z*z)
            blockvar.append((sb-np.sum(fb*fb,axis=1)/n)/(n-1))
        np.testing.assert_allclose(np.sum(blockvar,axis=0),variance,rtol=1e-10,atol=1e-6)
        delta_second=float(second[1]-second[0]);direct=sum(r['second_delta_rule']+r['second_delta_residual'] for r in rows)
        np.testing.assert_allclose(delta_second,direct,rtol=1e-10,atol=1e-5)
        summary=dict(seed=seed,rows=n,variant_names=variant_names,variances=variance.tolist(),variance_ratios=(variance/variance[0]).tolist(),
            rule_variances=blockvar[0].tolist(),residual_variances=blockvar[1].tolist(),
            delta_second=delta_second,delta_mean_squared=float(np.sum(first[1]**2)/n-np.sum(first[0]**2)/n),
            feature_constant_dimensions=np.flatnonzero(saved['x_scale']<=1.000001e-5).tolist(),
            old_reference_center=float(d['reference_center']),own_train_center=owncenter)
        for stratum in ['2/2','2/3','3/3']:
            subset=[r for r in rows if r['stratum']==stratum]
            summary.setdefault('strata',[]).append(dict(stratum=stratum,n=len(subset),
                rule_score_sum=sum(r['rule_score_norm2'] for r in subset),residual_score_sum=sum(r['residual_score_norm2'] for r in subset),
                delta_second=sum(r['second_delta_rule']+r['second_delta_residual'] for r in subset),
                raw_rule_gradient_median=float(np.median([r['raw_rule_gradient_l2'] for r in subset])) if subset else None,
                weighted_span_median=float(np.median([r['weighted_span'] for r in subset])) if subset else None))
        order=sorted(rows,key=lambda r:r['score_norm2'],reverse=True)
        summary['top_score_contributions']=[dict(fraction=q,count=math.ceil(q*n),
            delta_second=sum(r['second_delta_rule']+r['second_delta_residual'] for r in order[:math.ceil(q*n)]),
            score_energy_fraction=sum(r['score_norm2'] for r in order[:math.ceil(q*n)])/sum(r['score_norm2'] for r in rows)) for q in [.01,.05,.1]]
        f.collection.equal(before,f.collection.driver.capture(w,agents),torch,np)
        atomic(STAGE/f'probes_seed_{seed}.json',dict(summary=summary,rows=rows))
        # Enough statistics for independent component/variant recomputation.
        np.savez_compressed(STAGE/f'probe_statistics_seed_{seed}.npz',first=first,second=second,n=np.array(n),
            first_rule=z.T@g[:,block==0],first_residual=z.T@g[:,block==1],
            second_rule=np.einsum('np,nv->v',g[:,block==0]**2,z*z),second_residual=np.einsum('np,nv->v',g[:,block==1]**2,z*z),
            block_variances=np.stack(blockvar),z=z,score_norm2=np.sum(g*g,axis=1),
            rule_norm2=np.sum(g[:,block==0]**2,axis=1),residual_norm2=np.sum(g[:,block==1]**2,axis=1))
        results.append(summary);state_records.extend(rows)
    atomic(STAGE/'probe_summary.json',dict(status='complete',sources=results,new_simulation_episodes=0,optimizer_steps=0))
    verify()


def run():
    verify()
    if not (STAGE/'probe_summary.json').exists():probes()
    subprocess.run([sys.executable,'-X','utf8','mechanism_muc_v46.py'],cwd=ROOT,check=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['register','verify','probes','run'])
    args=parser.parse_args();globals()[args.command]()
