"""Paper Fig.6 worker, using identical frozen v8 training code for both rewards."""
from pathlib import Path
import argparse,hashlib,json,os,sys
ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/fig6_reward_v8_20261031'
SOURCE=STAGE/'source_v8'
sys.path.insert(0,str(SOURCE))
os.environ['FJSP_V8_OUT']=str(STAGE/'results')
import paper_v8_experiment as runner
ex=runner.ex
import numpy as np
import torch
import config,train_mappo as tm,agent.state_action as sa
from paper_v8_protocol import configure,ProblemCycle
from _eval_kit import load_agents
from env.shop_env import ShopEnv
ORIGINAL_PREPARE=ex.prepare
FULL=ROOT/'experiments/paper_state_fix_20261030/results/nominal/seed_50/best'

def read(p):return json.loads(p.read_text(encoding='utf8'))
def prepare_zero():
    ORIGINAL_PREPARE()
    config.ALPHA_IDLE=tm.ALPHA_IDLE=0.
    assert config.ALPHA_IDLE==tm.ALPHA_IDLE==0.

def train(preflight=False):
    ex.prepare=prepare_zero
    original_collect=tm.collect_episode
    def collect_zero(*args,**kwargs):
        assert config.ALPHA_IDLE==tm.ALPHA_IDLE==0., 'Reward coefficient was overwritten'
        return original_collect(*args,**kwargs)
    tm.collect_episode=collect_zero
    if preflight:ex.OUT=STAGE/'preflight'
    ex.train('nominal',48 if preflight else 50,8 if preflight else 2000,8 if preflight else 100)

def validate_preflight():
    prepare_zero();cycle=ProblemCycle('nominal',48);configure('nominal',cycle.case)
    torch.manual_seed(48);np.random.seed(48);sa._NORMS.clear();dims=sa.get_state_dims()
    agents={k:tm.PPOAgent(dims[k],sa.CAND_W_DIM[k],name=k) for k in ex.ROLES}
    folder=STAGE/'preflight/nominal/seed_48'
    cal=read(folder/'best/caliber.json');progress=read(folder/'progress.json')
    assert cal['ALPHA_IDLE']==0 and cal['SOURCE_HASH']==read(FULL/'caliber.json')['SOURCE_HASH']
    assert cal['MACHINE_STATE_SF5_PAPER'] and progress['updates']>0
    changes=[]
    for role,a in agents.items():
        row=dict(role=role)
        for kind in ('actor','critic'):
            initial=getattr(a,kind).state_dict()
            saved=torch.load(folder/f'best/{role}_{kind}.pth',map_location='cpu',weights_only=True)
            assert all(torch.isfinite(v).all() for v in saved.values())
            delta=sum(float(torch.sum((saved[k]-v)**2)) for k,v in initial.items() if k.startswith('net.'))**.5
            assert delta>0;row[kind+'_l2_change']=delta
        changes.append(row)
    # The unchanged policy before its first update must generate identical TTCs.
    old=ROOT/'experiments/paper_state_fix_20261030/preflight/nominal/seed_48/history.jsonl'
    previous=[json.loads(l) for l in old.read_text().splitlines()]
    current=[json.loads(l) for l in (folder/'history.jsonl').read_text().splitlines()]
    matched=0
    for a,b in zip(previous,current):
        assert a['problem']==b['problem'] and a['ttc']==b['ttc']
        matched+=1
        if a['updated']:break
    # Verify the alpha switch in the actual reward calculation, not just metadata.
    class Tiny: cum_machine_idle_time=40.;machines=[0,1]
    original=tm.compute_ewt
    try:
        tm.compute_ewt=lambda env:3.
        tm.ALPHA_IDLE=0.;zero=tm.compute_reward(Tiny(),11.,20.)[0]
        tm.ALPHA_IDLE=10.;full=tm.compute_reward(Tiny(),11.,20.)[0]
        assert zero==8. and full==-92.
    finally:tm.compute_ewt=original;prepare_zero()
    ex.atomic(STAGE/'preflight_validation.json',dict(status='passed',episodes=8,alpha=0,
        actual_parameter_changes=changes,identical_before_first_update_episodes=matched,
        reward_switch_verified=True,core_source_same_as_full_reward=True))

class AuditEnv(ShopEnv):
    last=None
    def reset(self):
        result=super().reset()
        jobs=list(self.jobs)+list(self.future_jobs)
        self.fingerprint=hashlib.sha256(json.dumps([[j.job_id,j.arrival_time,j.due_date,j.weight,j.operations]
            for j in jobs],sort_keys=True).encode()).hexdigest()
        AuditEnv.last=self
        return result

def evaluate():
    ORIGINAL_PREPARE();tm.ShopEnv=AuditEnv
    manifest=read(STAGE/'test_instances.json');rows={}
    paths={'10':FULL,'0':STAGE/'results/nominal/seed_50/best'}
    for alpha,path in paths.items():
        saved=read(path/'caliber.json')
        assert saved['ALPHA_IDLE']==float(alpha) and saved['SOURCE_HASH']==ex.core_hash()
        configure('nominal',manifest[0]['case']);agents=load_agents(str(path))[0]
        values=[]
        for i,item in enumerate(manifest):
            configure('nominal',item['case']);config.ALPHA_IDLE=tm.ALPHA_IDLE=float(alpha)
            r=tm.collect_episode(agents['task'],agents['machine'],agents['agv'],seed=item['seed'],training=False,collect=False)
            env=AuditEnv.last
            assert r[-1]['done'] and all(j.completed and j.location=='finished' for j in env.jobs)
            cost=sum(j.weight*max(0.,j.completion_time-j.due_date) for j in env.jobs)
            assert np.isclose(cost,r[0],rtol=0,atol=1e-7) and cost>0
            values.append(dict(instance=i+1,ttc=cost,done=True,fingerprint=env.fingerprint,decisions=r[1]))
            ex.atomic(STAGE/'evaluation_progress.json',dict(status='evaluating',completed=(30 if alpha=='0' else 0)+i+1,total=60))
        rows[alpha]=values
    assert all(a['fingerprint']==b['fingerprint'] for a,b in zip(rows['10'],rows['0']))
    x=np.array([r['ttc'] for r in rows['10']]);y=np.array([r['ttc'] for r in rows['0']]);sp=(y-x)/x*100
    result=dict(status='complete',cases=manifest,results=rows,sp=sp.tolist(),mean_sp=float(sp.mean()),
        std_sp=float(sp.std()),median_sp=float(np.median(sp)),positive_instances=int((sp>0).sum()),instances=30,
        model_paths={k:str(v) for k,v in paths.items()},best_episodes={k:read(v/'caliber.json')['BEST_EPISODE'] for k,v in paths.items()},
        scope='One independently trained model per reward, 30 paired test instances; existing alpha10 training reused',
        independent_ttc_check=True,paired_instance_fingerprints_equal=True)
    ex.atomic(STAGE/'results_fig6.json',result)
    ex.atomic(STAGE/'evaluation_progress.json',dict(status='complete',completed=60,total=60))
    export(result)

def export(result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    vals=np.array(result['sp']);fig,axes=plt.subplots(1,2,figsize=(11,4),gridspec_kw={'width_ratios':[4,1]})
    axes[0].bar(np.arange(1,31),vals,color=np.where(vals>=0,'#377ab8','#c85c54'))
    axes[0].axhline(0,color='black',linewidth=.7);axes[0].set(xlabel='Test instance',ylabel='SP (%)',title='Reward ablation: idle penalty vs EWT difference only')
    axes[1].boxplot(vals);axes[1].axhline(0,color='black',linewidth=.7);axes[1].set(xticks=[1],xticklabels=['30 instances'],ylabel='SP (%)')
    fig.tight_layout();out=ROOT.parent/'output'
    for ext in ('png','svg'):fig.savefig(out/f'Fig6-v8-reward-ablation.{ext}',dpi=180)
    plt.close(fig)
    lines=['# Fig.6 奖励消融结果','', '完整奖励α=10与仅EWT差分α=0分别训练，各2000回合，按固定验证集选检查点；在同一30实例上测试。完整组复用本项目v8已完成训练。',
        '',f'完整奖励胜出：{result["positive_instances"]}/30；平均SP={result["mean_sp"]:.4f}%；标准差={result["std_sp"]:.4f}%；中位数={result["median_sp"]:.4f}%。',
        '', 'SP=(TTCα0−TTCα10)/TTCα10×100%。数值照实报告，不以论文成绩为通过门槛。两组实例指纹一致，TTC已独立逐工件重算。',
        '', '本实验每种奖励只有一个训练种子；30实例用于配对评估，不代表30次独立训练。测试实例为根据公开参数新生成的本地实例，非作者原始实例。',
        '', '|实例|α10 TTC|α0 TTC|SP %|','|---:|---:|---:|---:|']
    lines += [f'|{i+1}|{a["ttc"]:.6f}|{b["ttc"]:.6f}|{p:.6f}|' for i,(a,b,p) in enumerate(zip(result['results']['10'],result['results']['0'],vals))]
    (out/'Fig6奖励消融-v8结果.md').write_text('\n'.join(lines)+'\n',encoding='utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['train','preflight','validate','evaluate']);a=p.parse_args()
    if a.mode=='validate':validate_preflight()
    elif a.mode=='evaluate':evaluate()
    else:train(a.mode=='preflight')
