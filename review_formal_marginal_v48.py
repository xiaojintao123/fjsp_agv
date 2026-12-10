"""Independent readback, trajectory-prefix and numerical-integral audit."""
import gzip
import json
import statistics as st
import subprocess
from collections import Counter,defaultdict

import formal_marginal_v48 as c
import train_eatp_full_main_v25 as w

torch,np=w.torch,w.np


def independent(raw,f,m):
    valid=m>0;normal=m!=0
    x=(f[:,:,:3]*raw[:,None,:]).sum(-1)
    a=x.masked_fill(~normal,torch.inf).min(1,keepdim=True).values
    b=x.masked_fill(~normal,-torch.inf).max(1,keepdim=True).values
    y=(x-a)/(b-a+1e-12)
    y=torch.where(b-a<1e-6,normal.sum(1,keepdim=True).clamp_min(1).float().reciprocal(),y)
    score=(y+f[:,:,3]).masked_fill(~valid,-1e9)
    ties=valid&(score==score.max(1,keepdim=True).values)
    return x.masked_fill(~ties,-torch.inf).argmax(1)


def distribution(r,z):
    raw=torch.tensor([r['mean']],dtype=torch.float32)
    f=torch.tensor([r['features']],dtype=torch.float32);m=torch.tensor([r['mask']],dtype=torch.float32)
    ids=independent(raw+z,f.expand(len(z),-1,-1),m.expand(len(z),-1))
    p=torch.bincount(ids,minlength=f.shape[1]).float()/len(z)
    return p


def choice(p,mean):return mean if bool(p[mean]==p.max()) else int(p.argmax())


def trace(row):
    path=c.STAGE/row['trace'];assert c.sha(path)==row['trace_sha256']
    with gzip.open(path,'rt',encoding='utf8') as f:return json.load(f)


def prefix(a,b):
    for j,(x,y) in enumerate(zip(a,b)):
        assert x['role']==y['role']
        assert all(x[k]==y[k] for k in ['input_sha256','clock','raw','value']),('unexplained prefix difference',j,x['role'])
        if x['index']!=y['index']:
            assert x['role']=='machine'
            assert x['mean']==y['mean'] and x['features']==y['features'] and x['mask']==y['mask']
            assert x['index']==x['mean_choice'] and y['index']==y['mode512_choice']
            return dict(first_difference_position=j,first_difference_role='machine',clock=x['clock'],complete_actions_equal=False)
    assert len(a)==len(b)
    return dict(first_difference_position=None,first_difference_role=None,complete_actions_equal=True)


def main():
    c.verify();c.prior.verify();w.verify();torch.set_num_threads(1)
    plan=c.read(c.STAGE/'plan.json');summary=c.read(c.STAGE/'summary.json')
    zdata=c.read(c.STAGE/'noise_banks.json');z=torch.tensor(zdata['z512'],dtype=torch.float32);zz=torch.tensor(zdata['z4096'],dtype=torch.float32)
    attempts=0;allrows=[];prefixes=[];numerical=[];checks=0;actor_checks=0;max_actor_error=0.
    for seed in c.SEEDS:
        for epoch in c.EPOCHS:
            folder=c.dest(seed,epoch);reference=plan['models'][f'{seed}/{epoch}']
            agents=w.load_model(reference['path'],'pickup_prefix');w.sa.set_norm_training(False)
            assert all(a.action_dist=='gaussian' and float(a.actor.std_value)==1. and a.actor.log_std is None for a in agents.values())
            regression=c.read(folder/'regression.json');old=c.read(reference['regression'])
            assert regression['row']['ttc']==old['ttc'] and regression['row']['reward']==old['reward_total']
            assert regression['row']['workload_fingerprint']==old['workload_fingerprint']
            aa=[json.loads(x) for x in (folder/'attempts.jsonl').read_text(encoding='utf8').splitlines() if x.strip()]
            assert len(aa)==(25 if epoch==300 else 49);attempts+=len(aa)
            rows=[c.read(p) for p in sorted(folder.glob('c*_i*.json'))]
            assert len(rows)==(24 if epoch==300 else 48)
            allrows+=rows;bykey={(r['case_index'],r['instance'],r['mode'],r['rep']):r for r in rows}
            saved=defaultdict(list)
            for ci in range(6):
                for instance in c.INSTANCES:
                    a=trace(bykey[(ci,instance,'mean',0)]);b=trace(bykey[(ci,instance,'mode512',0)])
                    prefixes.append(dict(seed=seed,epoch=epoch,case_index=ci,instance=instance,**prefix(a,b)))
                    for r in a:
                        if r['role']=='machine':saved[r['stratum']].append(r)
            for row in rows:
                records=trace(row);machines=[r for r in records if r['role']=='machine']
                calls=Counter(r['stratum'] for r in machines)
                changes=Counter();shadow=Counter()
                for r in machines:
                    assert r['mask'][r['index']]>0
                    changes[r['stratum']]+=int(r['index']!=r['mean_choice'])
                    if row['mode']!='sample':
                        p=torch.tensor(r['probabilities'])
                        assert float(p.sum())==1. and bool(torch.isfinite(p).all())
                        assert all(p[j]==0 for j,v in enumerate(r['mask']) if v<=0)
                        assert choice(p,r['mean_choice'])==r['mode512_choice']
                        assert r['index']==r['mean_choice'] if row['mode']=='mean' else r['index']==r['mode512_choice']
                        shadow[r['stratum']]+=int(r['mode512_choice']!=r['mean_choice'])
                assert dict(calls)==row['machine_calls'] and dict(changes)==row['machine_changes_vs_mean']
                assert dict(shadow)==row['shadow_mode512_changes']
                chosen=sorted(set([0,len(machines)//2,len(machines)-1]))
                for j in chosen:
                    r=machines[j];raw=torch.tensor([r['mean']],dtype=torch.float32)
                    with torch.no_grad():
                        got=agents['machine'].actor(torch.tensor([r['state']],dtype=torch.float32))[0]
                    error=float((got-raw).abs().max());max_actor_error=max(max_actor_error,error)
                    assert error==0.;actor_checks+=1
                    f=torch.tensor([r['features']],dtype=torch.float32);m=torch.tensor([r['mask']],dtype=torch.float32)
                    assert int(independent(raw,f,m))==r['mean_choice']
                    if row['mode']=='sample':
                        used=raw+torch.tensor([r['sample_z']],dtype=torch.float32)
                        np.testing.assert_array_equal(used.numpy()[0],np.asarray(r['raw'],dtype=np.float32))
                        assert int(independent(used,f,m))==r['index']
                    else:
                        p=distribution(r,z)
                        torch.testing.assert_close(p,torch.tensor(r['probabilities']),rtol=0,atol=0)
                        checks+=512
            for stratum,states in saved.items():
                for j in sorted(set([0,len(states)//2,len(states)-1])):
                    r=states[j];p=distribution(r,z);q=distribution(r,zz)
                    numerical.append(dict(seed=seed,epoch=epoch,stratum=stratum,
                        mode512=choice(p,r['mean_choice']),mode4096=choice(q,r['mean_choice']),
                        mode_changed=choice(p,r['mean_choice'])!=choice(q,r['mean_choice']),
                        max_probability_error=float((p-q).abs().max()),
                        top_probability_gap512=float(p.topk(min(2,len(p))).values[0]-p.topk(min(2,len(p))).values[-1]) if len(p)>1 else 1.))
    assert attempts==222 and len(allrows)==216 and len(prefixes)==72
    assert all(r['done'] and r['numeric_state_and_RNG_unchanged'] for r in allrows)
    for mode in ['mean','mode512']:
        for ep in c.EPOCHS:
            value=st.mean(r['ttc'] for r in allrows if r['mode']==mode and r['epoch']==ep)
            assert abs(value-summary['values'][mode][str(ep)])<1e-8
    b0=summary['values']['mean']['300'];b1=summary['values']['mean']['2000']
    a0=summary['values']['mode512']['300'];a1=summary['values']['mode512']['2000']
    assert abs((a1/b1-1)*100-summary['overall']['final_change_pct'])<1e-10
    assert abs((a1-a0)-(b1-b0)-summary['overall']['learning_DID'])<1e-8
    assert summary['mode_passes']==all(summary['mode_gate'].values())
    sample_mean=st.mean(r['ttc'] for r in allrows if r['mode']=='sample')
    assert abs(sample_mean-summary['sampling']['mean_ttc'])<1e-8
    assert summary['sampling']['passes']==all(summary['sampling']['gate'].values())
    for path,digest in summary['raw_result_hashes'].items():assert c.sha(c.STAGE/path)==digest
    c.atomic(c.STAGE/'prefix_checks.json',dict(status='passed',pairs=prefixes))
    c.atomic(c.STAGE/'integration_sensitivity.json',dict(status='complete',rows=numerical,states=len(numerical),
        mode_disagreements=sum(r['mode_changed'] for r in numerical),mean_probability_error=st.mean(r['max_probability_error'] for r in numerical),
        max_probability_error=max(r['max_probability_error'] for r in numerical),additional_schedules=0,optimizer_steps=0))
    review=dict(status='verified_complete',physical_schedule_attempts=attempts,new_training_episodes=0,optimizer_steps=0,
        source_checkpoint_actor_checks=actor_checks,max_actor_error=max_actor_error,independent512_selector_checks=checks,
        shared_prefix_pairs_verified=72,first_divergence_recorded=True,formal_models_replaced=False,
        summary_sha256=c.sha(c.STAGE/'summary.json'),source_sha256=c.sha(__file__))
    c.atomic(c.STAGE/'independent_review.json',review)
    appendix=f'''\n## 独立复核与有限积分误差\n\n222次实际排程尝试与216条新实例结果数量一致，六条历史回归TTC、reward和实例指纹精确复现。72个mean/mode配对的共享前缀与首次分歧均通过检查，首次分歧位置已保存在prefix_checks.json。独立重算{checks}个512积分点选择，并从源checkpoint重算{actor_checks}条状态的actor均值，最大误差{max_actor_error:.3g}。全部动作可行，保存概率、选机频率众数与执行一致。\n\n每模型、每候选结构的首/中/末mean状态，共{len(numerical)}条；用独立4096点重算时，众数改变{sum(r['mode_changed'] for r in numerical)}条。最大坐标概率差的平均为{st.mean(r['max_probability_error'] for r in numerical):.4f}，最大为{max(r['max_probability_error'] for r in numerical):.4f}。这是积分样本敏感性，4096也不是精确值；没有按这些结果改动512表或重新评价排程。完整结果在integration_sensitivity.json。\n\n原模型/输入/冻结源文件哈希和输出结果哈希均通过。参数与全局RNG在每条排程前后检查不变。0新增训练、0优化器步，未替换正式模型。\n'''
    with c.REPORT.open('a',encoding='utf8') as f:f.write(appendix)
    (c.STAGE/'final_report.md').write_bytes(c.REPORT.read_bytes())
    (c.STAGE/'research/findings.md').write_bytes(c.REPORT.read_bytes())
    (c.STAGE/'research/research-state.yaml').write_text('phase: verified_complete\nnew_training_episodes: 0\nphysical_schedules: 222\n',encoding='utf8')
    with (c.STAGE/'research/research-log.md').open('a',encoding='utf8') as f:f.write('\nCompleted all222 frozen schedules and independent prefix, checkpoint, probability and integration review. No model/seed/stream selection.\n')
    c.atomic(c.STAGE/'queue.json',dict(status='verified_complete',report=str(c.REPORT)))
    c.verify();c.prior.verify()
    files={str(p.relative_to(c.STAGE)).replace('\\','/'):c.sha(p) for p in sorted(c.STAGE.rglob('*'))
        if p.is_file() and '.git' not in p.relative_to(c.STAGE).parts and p.name not in ['manifest.json','completion_review.json']}
    c.atomic(c.STAGE/'manifest.json',dict(files=files,report_sha256=c.sha(c.REPORT)))
    c.atomic(c.STAGE/'completion_review.json',dict(status='verified_complete',physical_schedules=222,new_training_episodes=0,optimizer_steps=0,
        plan_sha256=c.sha(c.STAGE/'plan.json'),manifest_sha256=c.sha(c.STAGE/'manifest.json'),report_sha256=c.sha(c.REPORT),
        independent_review_sha256=c.sha(c.STAGE/'independent_review.json'),formal_models_replaced=False))
    paths=[str(p.relative_to(c.STAGE)) for p in c.STAGE.rglob('*') if p.is_file() and '.git' not in p.relative_to(c.STAGE).parts and p.suffix in ['.py','.json','.jsonl','.md','.yaml']]
    subprocess.run(['git','-C',str(c.STAGE),'add','--',*paths],check=True)
    subprocess.run(['git','-C',str(c.STAGE),'commit','--quiet','-m','research(results): reviewed original Gaussian decoding and sampling'],check=True)
    print(json.dumps(review,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
