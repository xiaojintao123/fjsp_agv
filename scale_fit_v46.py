"""Paired auxiliary fits: exact replay, precise scale statistics, zero scale."""
import argparse
import copy
import math
import numpy as np
import torch
import scale_baseline_v46 as c
import baseline_fit_v45 as oldfit

torch.set_num_threads(1)


def transform(x,norm,arm):
    z=np.clip((x-norm['x_mean'])/norm['x_std'],-10,10).astype(np.float32)
    if arm=='scale_precise':
        z[:,-1]=np.clip((x[:,-1].astype(np.float64)-norm['scale_mean64'])/norm['scale_std64'],-10,10).astype(np.float32)
    elif arm=='scale_zero':z[:,-1]=0.
    else:assert arm=='full_replay'
    return z


def predict(head,x,norm,arm):
    with torch.no_grad():
        return head(torch.as_tensor(transform(x,norm,arm),dtype=torch.float32)).double().numpy()*norm['y_std']+norm['y_mean']


def equal_state(a,b):
    assert a.keys()==b.keys()
    for k in a:assert torch.equal(a[k],b[k]),k


def load_head(path):
    saved=torch.load(path,map_location='cpu',weights_only=False)
    head=oldfit.Head(len(saved['norm']['x_mean']));head.load_state_dict(saved['state']);head.eval()
    for p in head.parameters():p.requires_grad_(False)
    return head,saved


def fit():
    plan=c.verify();oldplan=c.read(c.OLD_STAGE/'plan.json');original=c.read(c.OLD_STAGE/'head_selection_lock.json')
    data={j['path']:oldfit.load(j) for j in oldplan['jobs'] if j['split']!='test'}
    selections={};replay_checks=[];steps_total=0
    for arm in c.ARMS:
        for fi,family in enumerate(c.FAMILIES):
            for seed in c.SEEDS:
                name=f'{arm}_{family}_{seed}';folder=c.STAGE/'heads'/name;folder.mkdir(exist_ok=True)
                if (folder/'selection.json').exists():
                    selection=c.read(folder/'selection.json');selections[name]=selection;steps_total+=selection['auxiliary_optimizer_steps'];continue
                allowed=[seed] if family=='per_source' else [s for s in c.SEEDS if s!=seed]
                train=[data[j['path']] for j in oldplan['jobs'] if j['split']=='train' and j['seed'] in allowed]
                validation=[data[j['path']] for j in oldplan['jobs'] if j['split']=='validation' and j['seed'] in allowed]
                x,y,weights=oldfit.concatenate(train)
                norm=dict(x_mean=x.mean(0),x_std=np.maximum(x.std(0),1e-5),y_mean=float(y.mean()),y_std=max(float(y.std()),1e-5),
                    scale_mean64=float(x[:,-1].astype(np.float64).mean()),scale_std64=max(float(x[:,-1].astype(np.float64).std()),1e-5))
                z=transform(x,norm,arm)
                np.testing.assert_array_equal(z[:,:-1],transform(x,norm,'full_replay')[:,:-1])
                if family=='per_source' and arm!='full_replay':assert np.count_nonzero(z[:,-1])==0
                xt=torch.as_tensor(z,dtype=torch.float32);yt=torch.as_tensor((y-norm['y_mean'])/norm['y_std'],dtype=torch.float32);wt=torch.as_tensor(weights,dtype=torch.float32)
                torch.manual_seed(450045+1000*fi+seed)
                head=oldfit.Head(x.shape[1]);opt=torch.optim.Adam(head.parameters(),lr=.001)
                generator=torch.Generator().manual_seed(450145+1000*fi+seed)
                curve=[];steps=0;best=None
                def score(groups):
                    return float(np.mean([np.mean((predict(head,g['x'],norm,arm)-g['y'])**2) for g in groups]))
                old_selection=original[f'{family}_{seed}'];old_folder=c.OLD_STAGE/'heads'/f'{family}_{seed}'
                for epoch in range(31):
                    if epoch:
                        order=torch.randperm(len(x),generator=generator)
                        for begin in range(0,len(x),512):
                            idx=order[begin:begin+512];loss=((head(xt[idx])-yt[idx]).square()*wt[idx]).mean()
                            assert torch.isfinite(loss);opt.zero_grad();loss.backward();opt.step();steps+=1
                    if epoch%5==0:
                        record=dict(epoch=epoch,validation_equal_instance_MSE=score(validation),training_equal_instance_MSE=score(train),auxiliary_optimizer_steps=steps)
                        curve.append(record)
                        payload=dict(state=copy.deepcopy(head.state_dict()),norm=norm,record=record,arm=arm,family=family,heldout_seed=seed)
                        torch.save(payload,folder/f'epoch_{epoch}.pth')
                        if best is None or record['validation_equal_instance_MSE']<best['validation_equal_instance_MSE']:best=record
                        if arm=='full_replay':
                            expected=torch.load(old_folder/f'epoch_{epoch}.pth',map_location='cpu',weights_only=False)
                            equal_state(payload['state'],expected['state']);assert record==expected['record']
                            for k in ('x_mean','x_std'):np.testing.assert_array_equal(norm[k],expected['norm'][k])
                            for k in ('y_mean','y_std'):assert norm[k]==expected['norm'][k]
                        if arm=='scale_zero' and family=='per_source':
                            precise=torch.load(c.STAGE/'heads'/f'scale_precise_{family}_{seed}'/f'epoch_{epoch}.pth',map_location='cpu',weights_only=False)
                            equal_state(payload['state'],precise['state']);assert record==precise['record']
                        c.atomic(folder/'curve.json',curve)
                        print(name,epoch,round(record['validation_equal_instance_MSE'],7),flush=True)
                selection=dict(arm=arm,family=family,seed=seed,selected_epoch=best['epoch'],
                    selected_path=str(folder/f"epoch_{best['epoch']}.pth"),final_path=str(folder/'epoch_30.pth'),
                    selected_sha256=c.sha(folder/f"epoch_{best['epoch']}.pth"),final_sha256=c.sha(folder/'epoch_30.pth'),
                    auxiliary_optimizer_steps=steps,training_instances=[g['job'] for g in train],validation_instances=[g['job'] for g in validation],
                    new_test_used=False,plan_sha256=c.sha(c.STAGE/'plan.json'))
                if arm=='full_replay':assert selection['selected_epoch']==old_selection['selected_epoch']
                c.atomic(folder/'selection.json',selection);selections[name]=selection;steps_total+=steps
                replay_checks.append(dict(arm=arm,family=family,seed=seed,all7_checkpoints_verified=True))
    assert len(selections)==18
    c.atomic(c.STAGE/'head_selection_lock.json',selections)
    c.atomic(c.STAGE/'fit_gate.json',dict(status='passed',full_replay6_heads_all7_checkpoints_bitwise=True,
        scale_precise_vs_zero3_per_source_heads_all7_checkpoints_bitwise=True,
        other_input_coordinates_bitwise_unchanged=True,heads=18,auxiliary_optimizer_steps=steps_total,
        selections_sha256=c.sha(c.STAGE/'head_selection_lock.json'),new_test_collection_started=False,PPO_optimizer_steps=0))
    c.verify()


def predict_tests():
    plan=c.verify();gate=c.read(c.STAGE/'fit_gate.json');assert gate['status']=='passed'
    assert c.sha(c.STAGE/'head_selection_lock.json')==gate['selections_sha256']
    selections=c.read(c.STAGE/'head_selection_lock.json')
    train_ids={j['instance_seed'] for s in selections.values() for j in s['training_instances']}
    val_ids={j['instance_seed'] for s in selections.values() for j in s['validation_instances']}
    assert {j['instance_seed'] for j in plan['jobs']}.isdisjoint(train_ids|val_ids)
    data={}
    for job in plan['jobs']:
        g=torch.load(job['path'],map_location='cpu',weights_only=False)
        receipt=c.read(c.prior.Path(job['path']).with_suffix('.json'))
        assert receipt['data_sha256']==c.sha(job['path']) and g['plan_sha256']==c.sha(c.STAGE/'plan.json') and g['job']==job
        data[job['path']]=g
    results=[];heads={}
    for name,selection in selections.items():
        folder=c.STAGE/'heads'/name;heads[name]={}
        for endpoint in ('selected','final'):
            path=selection[f'{endpoint}_path'];assert c.sha(path)==selection[f'{endpoint}_sha256']
            head,saved=load_head(path);norm=saved['norm'];arm=selection['arm'];heads[name][endpoint]=(head,norm)
            for job in [j for j in plan['jobs'] if j['seed']==selection['seed']]:
                g=data[job['path']];a=g['affine'];target=g['raw_gae']
                prediction=predict(head,g['x'],norm,arm)*a['popart_scale']
                native=float(np.mean((target-a['mu_raw'])**2));learned=float(np.mean((target-prediction)**2))
                results.append(dict(arm=arm,family=selection['family'],seed=selection['seed'],case_index=job['case_index'],instance_index=job['index'],
                    endpoint=endpoint,native_MSE=native,learned_MSE=learned,ratio=learned/max(native,1e-20),rows=len(target)))
                np.savez_compressed(folder/f"test_case{job['case_index']}_i{job['index']}_{endpoint}.npz",prediction_raw=prediction,target_raw=target)
    c.atomic(c.STAGE/'predictive_results.json',results)
    import stage_credit_worker_v43 as physical
    roots={};budget=0
    for seed in c.SEEDS:
        for ci in range(6):
            name=c.prior.key(seed,ci);root=c.STAGE/'roots'/name;snapshot=physical.load(root/'snapshot.pkl');d=c.read(root/'descriptor.json');a=d['affine']
            predictions={}
            for arm in c.ARMS:
                predictions[arm]={}
                for family in c.FAMILIES:
                    predictions[arm][family]={}
                    for endpoint in ('selected','final'):
                        head,norm=heads[f'{arm}_{family}_{seed}'][endpoint]
                        raw=float(predict(head,snapshot['x'][None],norm,arm)[0]*a['popart_scale'])
                        predictions[arm][family][endpoint]=dict(raw=raw,offset=(raw-a['mu_raw'])/a['sd_raw'])
            c.atomic(root/'predictions.json',predictions)
            roots[name]={f:c.sha(root/f) for f in ('snapshot.pkl','descriptor.json','scores.npz','predictions.json')}
            budget+=8*len(d['machine_ids'])
    c.atomic(c.STAGE/'prediction_lock.json',dict(roots=roots,continuation_budget=budget,
        head_selection_sha256=c.sha(c.STAGE/'head_selection_lock.json'),predictive_sha256=c.sha(c.STAGE/'predictive_results.json'),
        all_predictions_locked_before_fresh_continuations=True,PPO_optimizer_steps=0,plan_sha256=c.sha(c.STAGE/'plan.json')))
    c.verify();print('predictions locked; fixed continuation budget',budget,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['fit','predict']);a=p.parse_args()
    fit() if a.command=='fit' else predict_tests()
