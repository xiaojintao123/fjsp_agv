"""Ten-seed, twenty-instance removal of the four Table III decoding strategies."""
from pathlib import Path
import argparse,hashlib,json,os,sys
ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/table_iii_v8_20261031'
SOURCE=STAGE/'source_v8'
sys.path.insert(0,str(SOURCE))
os.environ['FJSP_V8_OUT']=str(STAGE/'results')
import paper_v8_experiment as runner
ex=runner.ex
import numpy as np
import torch
import config,train_mappo as tm,agent.state_action as sa
from paper_v8_protocol import configure
from _eval_kit import load_agents
from env.shop_env import ShopEnv
CONDS=[('X',()),('Sigmoid',('sigmoid',)),('TS',('ts',)),('MS',('ms',)),('AS',('as',))]
def read(p):return json.loads(p.read_text(encoding='utf8'))
def model_path(seed):
    if seed==50:return ROOT/'experiments/paper_state_fix_20261030/results/nominal/seed_50/best'
    return STAGE/f'results/nominal/seed_{seed}/best'

class AuditEnv(ShopEnv):
    last=None
    def reset(self):
        result=super().reset()
        self.fingerprint=hashlib.sha256(json.dumps([[j.job_id,j.arrival_time,j.due_date,j.weight,j.operations]
            for j in list(self.jobs)+list(self.future_jobs)],sort_keys=True).encode()).hexdigest()
        AuditEnv.last=self
        return result

def one(agents,item,flags):
    configure('nominal',item['case']);sa.set_ablations(flags)
    try:
        r=tm.collect_episode(agents['task'],agents['machine'],agents['agv'],seed=item['seed'],training=False,collect=False)
        env=AuditEnv.last
        assert r[-1]['done'] and all(j.completed and j.location=='finished' for j in env.jobs)
        cost=sum(j.weight*max(0.,j.completion_time-j.due_date) for j in env.jobs)
        assert np.isclose(cost,r[0],rtol=0,atol=1e-7) and np.isfinite(cost)
        return dict(ttc=cost,done=True,fingerprint=env.fingerprint,decisions=r[1])
    finally:sa.set_ablations(())

def formula_checks():
    rng=np.random.default_rng(343)
    rows=[]
    for role,k in sa.CAND_PDR_K.items():
        raw=rng.normal(size=k);feats=rng.uniform(size=(6,k+1));mask=np.ones((1,6),dtype=np.float32)
        for name,flags in CONDS:
            sa.set_ablations(flags)
            weights=1/(1+np.exp(-raw)) if role=='task' and name!='Sigmoid' else raw.copy()
            x=feats[:,:k]@weights
            norm=(x-x.min())/(x.max()-x.min())
            adj={'task':5.,'machine':1.,'agv':5.}[role]
            if name=={'task':'TS','machine':'MS','agv':'AS'}[role]:adj=0.
            expected=norm+adj*feats[:,k]
            actual=tm.candidate_logits(role,torch.tensor(raw[None],dtype=torch.float64),
                torch.tensor(feats[None],dtype=torch.float64),torch.tensor(mask),1.)[0].numpy()
            np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-7)
            numpy_scores=sa.candidate_final_scores(raw,feats,k,role=role)
            np.testing.assert_allclose(numpy_scores,expected,rtol=0,atol=1e-7)
            rows.append(dict(role=role,condition=name,passed=True))
    sa.set_ablations(())
    return rows

def preflight():
    ex.prepare();configure('nominal',dict(jnew=100))
    checks=formula_checks();tm.ShopEnv=AuditEnv
    items=read(STAGE/'test_instances.json')
    agents=load_agents(str(model_path(50)))[0]
    rows={name:one(agents,items[0],flags) for name,flags in CONDS}
    assert len({x['fingerprint'] for x in rows.values()})==1
    assert rows['X']['ttc']>0
    ex.atomic(STAGE/'preflight_validation.json',dict(status='passed',formula_checks=checks,
        complete_schedules=5,conditions=rows,scope='decoder equations and one real instance; no new training',
        inherited_training_preflight=str(ROOT/'experiments/paper_state_fix_20261030/preflight_validation.json')))

def evaluate(seed):
    dest=STAGE/'evaluation'/f'seed_{seed}.json'
    if dest.exists():raise RuntimeError('Completed evaluation exists; refuse overwrite')
    ex.prepare();tm.ShopEnv=AuditEnv;items=read(STAGE/'test_instances.json')
    path=model_path(seed);cal=read(path/'caliber.json')
    assert cal['SOURCE_HASH']==ex.core_hash() and cal['ALPHA_IDLE']==10
    assert cal['SEED']==seed and cal['EPISODES']==2000 and cal['MACHINE_STATE_SF5_PAPER']
    configure('nominal',items[0]['case']);agents=load_agents(str(path))[0]
    results={name:[] for name,_ in CONDS};fingerprints=[]
    for i,item in enumerate(items):
        for name,flags in CONDS:
            row=one(agents,item,flags);results[name].append(row)
            assert row['fingerprint']==results['X'][i]['fingerprint']
        fingerprints.append(results['X'][i]['fingerprint'])
        ex.atomic(STAGE/'evaluation'/f'progress_{seed}.json',dict(status='evaluating',seed=seed,completed=(i+1)*5,total=100))
        print(f'seed={seed} case={i+1}/20 all five conditions finished',flush=True)
    x=np.array([r['ttc'] for r in results['X']]);assert (x>0).all()
    summary={}
    for name,_ in CONDS[1:]:
        y=np.array([r['ttc'] for r in results[name]]);sp=(y-x)/x*100
        summary[name]=dict(sp=sp.tolist(),mean=float(sp.mean()),std=float(sp.std()),positive_instances=int((sp>0).sum()))
    ex.atomic(dest,dict(status='complete',seed=seed,model_path=str(path),best_episode=cal['BEST_EPISODE'],
        source_hash=ex.core_hash(),results=results,summary=summary,instance_fingerprints=fingerprints,
        independent_ttc_checked=True,all_done=True))
    ex.atomic(STAGE/'evaluation'/f'progress_{seed}.json',dict(status='complete',seed=seed,completed=100,total=100))

def summarize():
    allrows=[read(STAGE/'evaluation'/f'seed_{s}.json') for s in range(50,60)]
    reference=allrows[0]['instance_fingerprints'];table=[]
    for row in allrows:
        assert row['status']=='complete' and row['all_done'] and row['instance_fingerprints']==reference
        x=np.array([r['ttc'] for r in row['results']['X']]);assert len(x)==20
        item=dict(seed=row['seed'],best_episode=row['best_episode'])
        for name,_ in CONDS[1:]:
            y=np.array([r['ttc'] for r in row['results'][name]])
            sp=(y-x)/x*100;np.testing.assert_allclose(sp,row['summary'][name]['sp'],rtol=0,atol=1e-8)
            assert all(r['done'] and r['fingerprint']==fp for r,fp in zip(row['results'][name],reference))
            item[name]=dict(mean=float(sp.mean()),std=float(sp.std()))
        table.append(item)
    overall={name:dict(mean=float(np.mean([r['summary'][name]['sp'] for r in allrows])),
        std=float(np.std([r['summary'][name]['sp'] for r in allrows]))) for name,_ in CONDS[1:]}
    result=dict(status='complete',models=10,instances=20,conditions=5,complete_schedules=1000,table=table,
        overall=overall,scope='Ten independently trained full models; same-checkpoint decoder-removal evaluation, not variant retraining',
        author_model_generation_details_unknown=True,all_instances_paired=True,independent_ttc_checked=True)
    ex.atomic(STAGE/'table_iii_results.json',result)
    lines=['# Table III 四项解码消融（v8）','', '10个不同种子的完整模型，每个在同一20实例上比较完整解码与分别关闭Sigmoid、TS、MS、AS。单元格为20实例SP的均值/标准差。',
        '', '论文没有披露10模型的完整生成/训练方式。本轮使用独立训练的完整模型，并在同权重下关闭一项解码策略；不声称论文要求40个消融分支分别重训。',
        '', '| seed | Sigmoid | TS | MS | AS |','|---:|---:|---:|---:|---:|']
    for r in table:lines.append('|'+str(r['seed'])+'|'+'|'.join(f'{r[n]["mean"]:.4f}/{r[n]["std"]:.4f}' for n,_ in CONDS[1:])+'|')
    lines += ['', 'SP=(TTC关闭策略−TTC完整)/TTC完整×100%；正值表示完整解码更好。正负结果全部保留；该表测量移除策略的影响，不等同于对移除策略后重新训练模型的比较。',
        '', '每个训练模型2000回合，α=10；测试与验证独立，测试不用于选模型。seed50复用已完成的v8完整奖励模型，seed51..59从头训练。20个测试实例按公开参数本地生成，非作者原始实例。']
    (ROOT.parent/'output/TableIII四项解码消融-v8结果.md').write_text('\n'.join(lines)+'\n',encoding='utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['preflight','train','evaluate','summarize']);p.add_argument('--seed',type=int,default=50);a=p.parse_args()
    if a.mode=='preflight':preflight()
    elif a.mode=='train':
        assert 51<=a.seed<=59
        ex.train('nominal',a.seed,2000,100)
    elif a.mode=='evaluate':evaluate(a.seed)
    else:summarize()
