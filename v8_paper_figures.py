"""Fresh Fig.5/Fig.9/latency measurements using frozen v8 checkpoints."""
from pathlib import Path
import argparse,json,time,platform,os
import diagnose_v8_breakdown_ms as d
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
STAGE=d.STAGE
OUT=d.ROOT.parent/'output'
ROLES=dict(task=['BEWT','LWKR','CR','EDD','S/RT'],machine=['SURM','SDPT','SCTM'],agv=['SPUT','SCTA','SCPT'])

def checked(agents,case,seed):
    d.configure('nominal',case);d.sa.set_ablations(())
    d.tm.ShopEnv=d.TraceEnv
    r=d.tm.collect_episode(agents['task'],agents['machine'],agents['agv'],seed=seed,training=False,collect=False)
    e=d.TraceEnv.last
    assert r[-1]['done'] and all(j.completed and j.location=='finished' for j in e.jobs)
    cost=sum(j.weight*max(0.,j.completion_time-j.due_date) for j in e.jobs)
    assert np.isclose(cost,r[0],rtol=0,atol=1e-7)
    return r,e

def convergence(parity):
    d.runner.ex.prepare();folder=STAGE/'convergence';folder.mkdir(parents=True,exist_ok=True)
    modelroot=d.V8/'results/nominal/seed_50'
    existing={x['episode']:x for x in [json.loads(t) for t in (modelroot/'validation.jsonl').read_text().splitlines()]}
    for ep in range(100,2001,100):
        if (ep//100)%2!=parity:continue
        dest=folder/f'ep_{ep}.json'
        if dest.exists():continue
        d.configure('nominal',dict(jnew=100));agents,_=d.load_agents(str(modelroot/f'checkpoints/ep_{ep}'))
        rows=[]
        for j in (100,150,200):
            case=dict(jnew=j,DDTH=1.5,U=.9);costs=[]
            for seed in range(61000,61005):
                r,e=checked(agents,case,seed);costs.append(r[0])
            mean=float(np.mean(costs));half=float(2.13184678632665*np.std(costs,ddof=1)/np.sqrt(5))
            np.testing.assert_allclose(mean,existing[ep]['case_mean_ttc'][len(rows)],rtol=0,atol=1e-7)
            rows.append(dict(case=case,seeds=list(range(61000,61005)),ttc=costs,mean=mean,ci90_half=half))
        d.atomic(dest,dict(episode=ep,settings=rows,validation_mean_matched=True))
        print(f'Fig5 checkpoint {ep}/2000: 15 complete schedules, saved validation matched',flush=True)

def plot_convergence():
    rows=[d.read(STAGE/'convergence'/f'ep_{ep}.json') for ep in range(100,2001,100)]
    fig,axs=plt.subplots(1,3,figsize=(13,3.6),sharex=True)
    for k,ax in enumerate(axs):
        x=np.array([r['episode'] for r in rows]);m=np.array([r['settings'][k]['mean'] for r in rows]);ci=np.array([r['settings'][k]['ci90_half'] for r in rows])
        ax.fill_between(x,m-ci,m+ci,color='#d95555',alpha=.18,label='90% t CI across 5 instances')
        ax.plot(x,m,'o-',color='#23609c',ms=3,label='Fixed-instance mean TTC')
        ax.set(title=f'Jnew={100+50*k}, DDTH=1.5, U=0.9',xlabel='Training episode',ylabel='TTC');ax.grid(alpha=.2)
    axs[0].legend(fontsize=7);fig.tight_layout()
    for ext in ('png','svg'):fig.savefig(OUT/f'Fig5-v8-convergence.{ext}',dpi=180)
    plt.close(fig)
    d.atomic(STAGE/'fig5_results.json',dict(status='complete',checkpoints=20,schedules=300,training_seeds=1,
        ci='Two-sided 90% Student t interval, df=4, across five fixed validation instances; not training-seed uncertainty',rows=rows))

def heatmap():
    d.runner.ex.prepare();d.configure('nominal',dict(jnew=100))
    agents,_=d.load_agents(str(d.V8/'results/nominal/seed_50/best'))
    original=d.tm.PPOAgent.act;rows=[]
    for total_jobs in (100,150,200):
        j=total_jobs-int(d.config.INITIAL_JOBS)
        weights={role:[] for role in ROLES};step=[-1]
        def wrapped(self,*a,**kw):
            result=original(self,*a,**kw)
            if self.name=='task':step[0]+=1
            raw=result[0];eff=d.sa.decode_weights(raw,d.sa.CAND_PDR_K[self.name],role=self.name)[0]
            weights[self.name].append(dict(decision=step[0],raw=raw.tolist(),effective=eff.tolist()))
            return result
        d.tm.PPOAgent.act=wrapped
        try:r,e=checked(agents,dict(jnew=j,DDTH=1.5,U=.9),85000+total_jobs)
        finally:d.tm.PPOAgent.act=original
        assert e.n_total_jobs==total_jobs
        rows.append(dict(total_jobs=total_jobs,jnew=j,seed=85000+total_jobs,ttc=r[0],decisions=r[1],weights=weights))
        print(f'Fig9 total jobs={total_jobs} Jnew={j}: completed; machine delta0 excluded',flush=True)
    fig,axs=plt.subplots(3,3,figsize=(14,8))
    for ri,(role,names) in enumerate(ROLES.items()):
        values=np.concatenate([np.asarray([x['effective'] for x in row['weights'][role]]) for row in rows])
        lim=max(abs(values.min()),abs(values.max()),1e-6)
        for ci,row in enumerate(rows):
            mat=np.full((len(names),100),np.nan)
            for b in range(100):
                vals=[x['effective'] for x in row['weights'][role] if b<=x['decision']/row['decisions']*100<b+1]
                if vals:mat[:,b]=np.mean(vals,axis=0)
            im=axs[ri,ci].imshow(mat,aspect='auto',extent=[0,100,len(names)-.5,-.5],
                cmap='viridis' if role=='task' else 'RdBu_r',vmin=0 if role=='task' else -lim,vmax=1 if role=='task' else lim)
            axs[ri,ci].set(yticks=range(len(names)),yticklabels=names,xlabel='Joint decision progress (%)',title=f'{role}, jobs={row["total_jobs"]} (Jnew={row["jnew"]})')
            fig.colorbar(im,ax=axs[ri,ci],fraction=.035,pad=.025)
    fig.tight_layout()
    for ext in ('png','svg'):fig.savefig(OUT/f'Fig9-v8-action-weights.{ext}',dpi=180)
    plt.close(fig)
    d.atomic(STAGE/'fig9_results.json',dict(status='complete',schedules=3,model='v8 nominal seed50 best ep1600',
        task_weights='sigmoid(actor output)',machine_agv_weights='raw actor output; signed; no additional normalization',
        machine_delta0_excluded=True,job_count='100/150/200 total jobs, including 20 initial jobs; Jnew=80/130/180',rows=rows))

def latency():
    d.runner.ex.prepare();d.configure('nominal',dict(jnew=100))
    agents,_=d.load_agents(str(d.V8/'results/nominal/seed_50/best'))
    # Check that actor-only inference produces exactly the same schedule.
    reference,_=checked(agents,dict(jnew=100,DDTH=1.5,U=.9),86999)
    original=d.tm.PPOAgent.act;acc={role:[] for role in ROLES};state=[]
    def actor_only(self,obs,feats,deterministic=False,mask=None,critic_state=None):
        assert deterministic
        start=time.perf_counter_ns()
        with torch.no_grad():
            mean,_=self.actor(torch.as_tensor(obs,dtype=torch.float32,device=self.device).unsqueeze(0))
            f,m=self._feats_tensor(feats,mask)
            logits=d.tm.candidate_logits(self.name,mean,f,m,self.logit_scale)
            chosen=int(torch.argmax(logits,dim=-1).item())
            raw=mean.squeeze(0).cpu().numpy()
        acc[self.name].append((time.perf_counter_ns()-start)/1e9)
        return raw,chosen,0.,0.
    d.tm.PPOAgent.act=actor_only
    wrapped={}
    for name in ('get_global_state','build_task_state','build_machine_state','build_agv_state',
                 'task_candidate_features','machine_candidate_features','agv_candidate_features'):
        fn=getattr(d.tm,name);wrapped[name]=fn
        def timed(*a,_fn=fn,**kw):
            start=time.perf_counter_ns();result=_fn(*a,**kw)
            state.append((time.perf_counter_ns()-start)/1e9);return result
        setattr(d.tm,name,timed)
    rows=[]
    try:
        warm,_=checked(agents,dict(jnew=100,DDTH=1.5,U=.9),86999)
        np.testing.assert_allclose(reference[0],warm[0],rtol=0,atol=1e-7)
        for i in range(30):
            for role in acc:acc[role].clear()
            state.clear();j=(100,150,200)[i//10];ddth=(1.5,2.)[i%2];u=(.9,.95)[(i//2)%2]
            start=time.perf_counter();r,e=checked(agents,dict(jnew=j,DDTH=ddth,U=u),86001+i)
            calls={role:len(v) for role,v in acc.items()}
            assert calls['task']==calls['agv']==r[1] and calls['machine']<=r[1]
            total=sum(sum(v) for v in acc.values())
            # Joint decision includes delta0: no machine NN inference is necessary there.
            rows.append(dict(instance=i+1,seed=86001+i,case=dict(jnew=j,DDTH=ddth,U=u),ttc=r[0],
                decisions=r[1],actor_calls=calls,response_s=total/r[1],
                state_construction_s=sum(state)/r[1],wall_s=time.perf_counter()-start,all_done=True))
            d.atomic(STAGE/'latency_progress.json',dict(status='running',completed=i+1,total=30))
            print(f'latency {i+1}/30 response={total/r[1]*1000:.3f}ms',flush=True)
    finally:
        d.tm.PPOAgent.act=original
        for name,fn in wrapped.items():setattr(d.tm,name,fn)
    result=dict(status='complete',instances=30,mean_response_s=float(np.mean([r['response_s'] for r in rows])),
        median_response_s=float(np.median([r['response_s'] for r in rows])),
        instance_p95_response_s=float(np.percentile([r['response_s'] for r in rows],95)),
        mean_state_construction_s=float(np.mean([r['state_construction_s'] for r in rows])),
        inference_scope='three actors plus action decoding, CPU, one torch thread; excludes critics, simulation and state construction',
        actor_only_schedule_equivalence=True,environment=dict(platform=platform.platform(),processor=platform.processor(),
        torch=torch.__version__,numpy=np.__version__,torch_threads=torch.get_num_threads(),cpu_count=os.cpu_count()),rows=rows)
    d.atomic(STAGE/'latency_results.json',result)
    lines=['# v8 实时性测试','',f'30个实例平均响应时间：{result["mean_response_s"]*1000:.4f} ms。',
        '', '响应时间为三个actor及动作解码耗时之和，再除以联合决策点数，最后对30实例取均值。机器δ0不调用actor。',
        '不包含critic推理、仿真推进、状态构造；状态构造另报。CPU单线程，模型预热后串行测量，不能将不同硬件结果当算法优劣。',
        '',f'状态构造平均耗时：{result["mean_state_construction_s"]*1000:.4f} ms/决策。',
        '', '已验证去掉critic前向不会改变预热实例的TTC，全部30实例实际完工并独立核算TTC。']
    (OUT/'TableSVII-v8实时性测试.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    d.atomic(STAGE/'latency_progress.json',dict(status='complete',completed=30,total=30))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['convergence','plot_convergence','heatmap','latency']);p.add_argument('--parity',type=int,choices=[0,1],default=0);a=p.parse_args()
    STAGE.mkdir(parents=True,exist_ok=True)
    if a.mode=='convergence':convergence(a.parity)
    else:globals()[a.mode]()
