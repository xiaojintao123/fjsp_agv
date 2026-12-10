"""Read-only decoder/candidate audit. No optimizer steps, no comparator changes."""
from pathlib import Path
import argparse,ast,copy,hashlib,json,math,os,statistics as st,time

ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/rule_guidance_audit_20261110'
PAIRED=ROOT/'experiments/paired_lei_20261108'
ROLES=('task','machine','agv')

def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix(p.suffix+'.tmp')
    temp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');os.replace(temp,p)

def init():
    import paired_lei_common_v16 as c
    c.verify()
    models={k:v for k,v in read(PAIRED/'evaluation_lock.json')['models'].items() if k.endswith('/selected')}
    functions=('score_pdr_tasks','score_pdr_machines','score_pdr_agvs','task_candidate_features',
        'machine_candidate_features','agv_candidate_features','task_candidate_mask','_job_rt','_job_eatp',
        '_job_ewt','build_task_state','build_machine_state','build_agv_state','_job_pool_stats','get_global_state')
    files={}
    trees=[]
    for label,path in [('main',ROOT/'experiments/reference_optimization_20261103/source_v10/agent/state_action.py'),
                       ('Lei',ROOT/'experiments/paper_state_fix_20261030/source_v8/agent/state_action.py')]:
        files[label]=dict(path=str(path),sha256=sha(path))
        trees.append({n.name:ast.dump(n,include_attributes=False) for n in ast.parse(path.read_text(encoding='utf8')).body if isinstance(n,ast.FunctionDef)})
    same={name:trees[0][name]==trees[1][name] for name in functions}
    plan=dict(purpose='read-only audit of paper rule guidance and locally completed candidate inputs',
        new_training_episodes=0,optimizer_steps=0,change_Lei_definition=False,models=models,
        cached_states_per_role=240,cache_scope='selected frozen actor on uniformly spaced states from latest nonempty pending training cache; not a policy performance estimate',
        live_models=['A/84/selected','Lei/84/selected'],cases=read(PAIRED/'plan.json')['cases'],
        diagnostic_instance_seed=78000,golden_instance_seed=73000,
        live_schedules=14,live_scope='one representative training seed, six fault cases per method plus two observer golden replays; no model selection or ranking claims',
        candidate_source_files=files,shared_function_ast_equal=same,
        model_selection_changed=False,registered_before_measurement=True,
        score_atol=5e-5,feature_atol=2e-6,script_sha256=sha(__file__))
    STAGE.mkdir(parents=True,exist_ok=True)
    if (STAGE/'plan.json').exists():assert read(STAGE/'plan.json')==plan
    else:write(STAGE/'plan.json',plan);write(STAGE/'plan_lock.json',dict(sha256=sha(STAGE/'plan.json')))
    write(STAGE/'static_contract.json',dict(shared_feature_functions_ast_equal=same,
        input_definitions=dict(main=dict(actor_observations=[27,20,25],actor_outputs=[5,3,3],
            candidate_decoder_features=[6,4,4],critic_before_noise=27),
            Lei=dict(actor_observations=[27,20,25],candidate_task_embedding_features=6,
                candidate_machine_embedding_features=3,query_width=32,critic_before_noise=31,
                extra_critic_features=['holding_count','mean_held_EWT','mean_held_age','max_held_age'],
                high_actions=['store','release_all'],fixed_AGV='SCTA')),
        authors_Lei_candidate_encoding_disclosed=False,
        original_source_preserved=True))
    print('v19 plan registered; 0 training episodes',flush=True)

def verify():
    assert sha(STAGE/'plan.json')==read(STAGE/'plan_lock.json')['sha256']
    plan=read(STAGE/'plan.json');assert plan['script_sha256']==sha(__file__)
    import paired_lei_common_v16 as c
    c.verify()
    for f in plan['candidate_source_files'].values():assert sha(f['path'])==f['sha256']
    return plan

def setup(method,seed):
    plan=verify();lock=plan['models'][f'{method}/{seed}/selected'];path=Path(lock['model_path'])
    import paired_lei_common_v16 as c
    c.verify_bundle(path);assert sha(path/'checkpoint_manifest.json')==lock['manifest_sha256']
    if method=='Lei':
        import train_paired_lei_v16 as d
        import evaluate_drl_comparison_v8 as ev
        adapter,agents,record=ev.load_ppo('Lei',path)
        tm,sa,np,torch,config=d.tm,d.sa,d.np,d.torch,d.config
        def one(case,s):return d.episode(agents,case,s)
        def env():return adapter.d.TraceEnv.last
        original=adapter.LeiAgent.act
        def install(observer):
            def trace(self,state,feats,deterministic=False,mask=None,critic_state=None):
                result=original(self,state,feats,deterministic,mask,critic_state)
                if self.name in ROLES:observer(self,state,feats,mask,result,env())
                return result
            adapter.LeiAgent.act=trace
    else:
        import fault_full_budget_v14 as w
        w.verify();agents=w.load_model(path,method)
        tm,sa,np,torch,config=w.tm,w.sa,w.np,w.torch,w.config
        def one(case,s):return w.checked_episode(agents,case,s)
        def env():return w.legacy.prior.old.CheckedEnv.last
        def install(observer):
            def trace(self,state,feats,deterministic=False,mask=None,critic_state=None):
                result=w.light_trace(self,state,feats,deterministic,mask,critic_state)
                observer(self,state,feats,mask,result,env());return result
            w.legacy.prior.traced_act=trace
        adapter=None
    torch.set_num_threads(1)
    return dict(agents=agents,tm=tm,sa=sa,np=np,torch=torch,config=config,one=one,env=env,
                install=install,adapter=adapter,path=path,record=read(path/'caliber.json'))

def signature(agents):
    h=hashlib.sha256()
    for role,a in agents.items():
        for part in ('actor','critic'):
            for key,tensor in getattr(a,part).state_dict().items():
                h.update((role+part+key).encode());h.update(tensor.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def reference_decode(raw,f,m,role,np,strength=None):
    # Independent NumPy translation of Algorithm 1, including the explicitly
    # documented equal-range fallback and local learned-PDR machine tie choice.
    k=5 if role=='task' else 3
    w=np.asarray(raw,dtype=np.float32)
    if role=='task':w=(1/(1+np.exp(-np.clip(w,-80,80)))).astype(np.float32)
    x=(f[:,:k]*w).sum(-1,dtype=np.float32)
    normal=m!=0 # Algorithm 1 removes failed candidates after priority calculation.
    mn,mx=x[normal].min(),x[normal].max()
    y=np.full(len(f),1/int(normal.sum()),dtype=np.float32) if mx-mn<1e-6 else (x-mn)/(mx-mn+1e-12)
    adj=float(dict(task=5,machine=1,agv=5)[role] if strength is None else strength)
    out=y+adj*f[:,k]
    out=np.where(m>0,out,-np.inf)
    top=(m>0)&(out==out.max())
    idx=int(np.where(top,x,-np.inf).argmax()) if role=='machine' else int(out.argmax())
    return out,idx,x,top

def probe(ctx,role,state,feats,mask,raw,chosen,method):
    np,torch,tm=ctx['np'],ctx['torch'],ctx['tm'];a=ctx['agents'][role]
    f,m=a._feats_tensor(feats,mask);ff,mm=f[0].numpy(),m[0].numpy()
    valid=mm>0;n=int(valid.sum());r=torch.as_tensor(raw,dtype=torch.float32)[None]
    with torch.no_grad():
        if method=='Lei':
            if role=='agv':scores=f[0,:,1];expected=int(scores.argmax())
            else:scores=ctx['adapter'].logits(role,r,f,m,1.)[0];expected=int(scores.argmax())
            assert chosen==expected
            return dict(valid_candidates=n,real_candidates=int((mm!=0).sum()),choice=chosen,
                feature_shape=list(ff.shape),state_dim=len(state),fixed_SCTA=(role=='agv'),
                candidate_features_finite=bool(np.isfinite(ff).all()))
        assert ctx['config'].SCORE_AGG=='minmax' and ctx['config'].SIGMOID_SCOPE=='task_only'
        assert dict(ctx['config'].W_ADJ_VALUES)==dict(task=5.,machine=1.,agv=5.)
        scores=tm.candidate_logits(role,r,f,m,a.logit_scale)[0]
        expected=int(tm.select_candidate_indices(role,r,f,m,a.logit_scale).item());assert expected==chosen
        ref,ref_choice,weighted,top=reference_decode(raw,ff,mm,role,np)
        error=float(np.max(np.abs(scores.numpy()[valid]/a.logit_scale-ref[valid])))
        assert error<=read(STAGE/'plan.json')['score_atol'],(role,error)
        # Measure counterfactuals with the actual implementation and float32 tie
        # semantics, never substitute these decisions into the running shop.
        previous=dict(ctx['config'].W_ADJ_VALUES)
        try:
            ctx['config'].W_ADJ_VALUES=dict(previous,**{role:0.})
            no_adjust=int(tm.select_candidate_indices(role,r,f,m,a.logit_scale).item())
        finally:ctx['config'].W_ADJ_VALUES=previous
        pure=f[0,:,-1].masked_fill(m[0]<=0,-torch.inf)
        best_adj=float(pure.max());pure_choice=int(pure.argmax())
        actual=scores.numpy();actualtop=valid&(actual==actual[valid].max())
        policy_x=weighted
        return dict(valid_candidates=n,real_candidates=int((mm!=0).sum()),choice=chosen,
            feature_shape=list(ff.shape),state_dim=len(state),score_reference_max_error=error,
            reference_choice_disagrees=ref_choice!=chosen,
            reference_gap=float(ref[valid].max()-ref[chosen]),
            adjustment_changes_choice=no_adjust!=chosen,
            actor_changes_first_pure_rule_choice=pure_choice!=chosen,
            actor_selects_strictly_worse_adjustment=bool(float(pure[chosen])<best_adj-1e-7),
            adjustment_regret=best_adj-float(pure[chosen]),
            exact_final_tie=int(actualtop.sum())>1,
            tie_resolved_away_from_first=chosen!=int(scores.argmax()),
            tie_has_distinct_SCT=bool(np.ptp(ff[actualtop,-1])>1e-7),
            pure_adjustment_tie=int((valid&(ff[:,-1]==best_adj)).sum())>1,
            two_real_two_valid=bool(n==2 and (mm!=0).sum()==2),
            raw_weight_norm=float(np.linalg.norm(raw)),
            raw_weights=[float(x) for x in raw],
            chosen_adjustment=float(pure[chosen]),
            minmax_weighted_range=float(policy_x[mm!=0].max()-policy_x[mm!=0].min()))

def summarize(rows):
    if not rows:return dict(n=0)
    out=dict(n=len(rows),valid_candidate_histogram={str(k):sum(r['valid_candidates']==k for r in rows) for k in sorted(set(r['valid_candidates'] for r in rows))})
    for key in ('adjustment_changes_choice','actor_changes_first_pure_rule_choice','actor_selects_strictly_worse_adjustment',
                'exact_final_tie','tie_resolved_away_from_first','tie_has_distinct_SCT','pure_adjustment_tie',
                'reference_choice_disagrees'):
        if key in rows[0]:out[key]=dict(count=sum(bool(r[key]) for r in rows),rate=st.mean(bool(r[key]) for r in rows))
    for key in ('score_reference_max_error','reference_gap','raw_weight_norm','adjustment_regret'):
        if key in rows[0]:out[key]=dict(mean=st.mean(r[key] for r in rows),maximum=max(r[key] for r in rows))
    two=[r for r in rows if r.get('two_real_two_valid')]
    if two:out['two_real_two_valid']=dict(n=len(two),adjustment_changes=sum(r['adjustment_changes_choice'] for r in two),
        exact_ties=sum(r['exact_final_tie'] for r in two),actor_beats_pure_SCT=sum(r['actor_selects_strictly_worse_adjustment'] for r in two))
    return out

def cache(method):
    plan=verify();allrows=[]
    methods=('A','B') if method=='main' else ('Lei',)
    for mth in methods:
        for seed in (84,85,86):
            ctx=setup(mth,seed);torch,np=ctx['torch'],ctx['np'];before=signature(ctx['agents'])
            folder=(ROOT/'experiments/fault_full_budget_20261105/training'/mth/f'seed_{seed}' if mth!='Lei' else PAIRED/'training'/f'seed_{seed}')
            latest=torch.load(folder/'runtime_latest.pth',map_location='cpu',weights_only=False)
            previous=None;summary={}
            for role in ROLES:
                runtime=latest;b=runtime['buffers'][role]
                indices=[i for i,p in enumerate(b['policy_masks']) if p]
                if not indices and role!='agv':
                    if previous is None:previous=torch.load(folder/'runtime_previous.pth',map_location='cpu',weights_only=False)
                    runtime=previous;b=runtime['buffers'][role];indices=[i for i,p in enumerate(b['policy_masks']) if p]
                if not indices and mth=='Lei' and role=='agv':indices=list(range(len(b['states'])))
                total=len(indices);limit=plan['cached_states_per_role']
                if len(indices)>limit:indices=[indices[int(x)] for x in np.linspace(0,len(indices)-1,limit)]
                rows=[]
                for i in indices:
                    state=b['states'][i];feats=np.asarray(b['cands'][i],dtype=np.float32);mask=b['cand_masks'][i]
                    a=ctx['agents'][role]
                    with torch.no_grad():
                        raw,_=a.actor(torch.as_tensor(state,dtype=torch.float32)[None]);raw=raw[0].numpy()
                        f,mt=a._feats_tensor(feats,mask)
                        if mth=='Lei':
                            chosen=int(feats[:,1].argmax()) if role=='agv' else int(ctx['adapter'].logits(role,torch.as_tensor(raw)[None],f,mt,1.).argmax())
                        else:chosen=int(ctx['tm'].select_candidate_indices(role,torch.as_tensor(raw)[None],f,mt,a.logit_scale))
                    rows.append(probe(ctx,role,state,feats,mask,raw,chosen,mth))
                summary[role]=dict(summary=summarize(rows),cache_episode=runtime['episode'],active_cache_population=total,rows=rows)
            assert signature(ctx['agents'])==before
            row=dict(method=mth,training_seed=seed,checkpoint=str(ctx['path']),roles=summary,
                parameters_unchanged=True,new_episodes=0,optimizer_steps=0)
            write(STAGE/'cache'/f'{mth}_{seed}.json',row);allrows.append(row)
            print('cached audit',mth,seed,flush=True)
    verify();write(STAGE/f'cache_{method}.json',dict(status='complete',models=len(allrows),new_episodes=0))

def normalize_columns(a,np,larger=()):
    a=np.asarray(a,dtype=np.float32);out=np.zeros_like(a)
    for j in range(a.shape[1]):
        mn,mx=a[:,j].min(),a[:,j].max()
        out[:,j]=.5 if mx-mn<1e-6 else ((a[:,j]-mn) if j in larger else (mx-a[:,j]))/(mx-mn)
    return out

def physical_features(ctx,env,role,feats):
    # Rebuild candidate attributes independently. Remaining-work ledgers and AGV
    # forecasts are audited as shared simulator primitives, not author ground truth.
    np=ctx['np'];now=env.current_time
    if role=='task':
        attrs=[];eatps=[]
        for task in env.task_pool:
            j=task['job'];rt=env.remaining_processing(j)+env.remaining_delivery(j)
            processing=env.remaining_processing(j)
            attrs.append([max(0.,now+rt-j.due_date)*j.weight,rt,
                (j.due_date-now)/processing if processing>0 else 10.,j.due_date,
                (j.due_date-now-rt)/rt if rt>0 else 10.])
            end=len(j.operations) if task['type']=='to_finished' else int(task['op_idx'])
            end=min(end+1,len(j.operations)+1)
            eatps.append(env.remaining_processing(j,end)+env.remaining_delivery(j,end))
        pdr=normalize_columns(attrs,np,larger=(0,));e=np.asarray(eatps,dtype=np.float64)
        seat=np.full(len(e),1/len(e)) if np.ptp(e)<1e-6 else (e.max()-e)/np.ptp(e)
        ref=np.column_stack([pdr,seat]).astype(np.float32)
    elif role=='machine':
        task=env.task_pool[ctx['current_task_index']];idx=int(task['op_idx']);op=task['job'].operations[idx]
        machines=[m for m in env.machines if m.machine_type==task['machine_type']]
        attrs=[]
        for m in machines:
            pt=(op.get('processing_times') or {}).get(m.machine_id,op['processing_time'])
            dpt=pt+env.leg_transport(task.get('from') or task['job'].location,f'machine_{m.machine_id}')
            work=max(now,m.busy_until)
            for j in m.input_buffer:
                qi=m.queue_operations.get(j.job_id,j.current_op_idx)
                if qi<len(j.operations):
                    qop=j.operations[qi];work+=(qop.get('processing_times') or {}).get(m.machine_id,qop['processing_time'])
            attrs.append([m.utilization(now),dpt,work])
        pdr=normalize_columns(attrs,np);ref=pdr if ctx['adapter'] else np.column_stack([pdr,pdr[:,2]])
    else:
        task=env.task_pool[ctx['current_task_index']];src=task.get('from') or task['job'].location;attrs=[]
        for a in env.agvs:
            put=env.leg_transport(env._agv_projected_location(a),src)
            cta=env._agv_projected_free_time(a);attrs.append([put,cta,cta+put])
        pdr=normalize_columns(attrs,np);ref=pdr if ctx['adapter'] else np.column_stack([pdr,pdr[:,1]])
    assert ref.shape==np.asarray(feats).shape,(role,ref.shape,np.asarray(feats).shape)
    error=float(np.max(np.abs(ref-np.asarray(feats))))
    assert error<=read(STAGE/'plan.json')['feature_atol'],(role,error)
    return error

def live(method):
    plan=verify();mth='A' if method=='main' else 'Lei';ctx=setup(mth,84)
    rows={role:[] for role in ROLES};feature_errors={role:[] for role in ROLES};examples=[]
    def observer(agent,state,feats,mask,result,env):
        role=agent.name
        if role=='task':ctx['current_task_index']=result[1]
        row=probe(ctx,role,state,feats,mask,result[0],result[1],mth)
        error=physical_features(ctx,env,role,feats);feature_errors[role].append(error)
        row.update(time=float(env.current_time),feature_reference_max_error=error)
        if role=='machine' and mth=='A' and row['exact_final_tie'] and row['tie_has_distinct_SCT'] and len(examples)<12:
            row_example=dict(row,feats=ctx['np'].asarray(feats).tolist(),mask=list(map(float,mask)),
                case=dict(ctx['current_case']),instance_seed=ctx['current_instance_seed'])
            examples.append(row_example)
        rows[role].append(row)
    ctx['install'](observer);before=signature(ctx['agents']);norm=copy.deepcopy(ctx['sa'].state_norm_state_dict())
    from main_followup_common_v15 import norm_equal
    schedules=[]
    tasks=[('golden',0,plan['cases'][0],plan['golden_instance_seed'])]+[('diagnostic',i,case,plan['diagnostic_instance_seed']) for i,case in enumerate(plan['cases'])]
    for kind,ci,case,seed in tasks:
        ctx['current_case']=case;ctx['current_instance_seed']=seed
        start={r:len(rows[r]) for r in ROLES};tick=time.time()
        result=ctx['one'](case,seed);assert result[-1]['done']
        if kind=='golden':
            target=read(PAIRED/f'evaluation/selected/{mth}/seed_84/case_0_seed_73000.json')
            assert abs(result[0]-target['ttc'])<1e-7
            assert result[-1]['workload_fingerprint']==target['workload_fingerprint']
        row=dict(kind=kind,case_index=ci,case=case,instance_seed=seed,ttc=result[0],decisions=result[1],done=True,
            workload_fingerprint=result[-1]['workload_fingerprint'],wall_seconds=time.time()-tick,
            roles={r:summarize(rows[r][start[r]:]) for r in ROLES})
        schedules.append(row);write(STAGE/'live'/f'{mth}_{kind}_{ci}.json',row)
        write(STAGE/'live'/f'{mth}_progress.json',dict(status='running',completed=len(schedules),total=len(tasks)))
        print('live audit',mth,kind,ci,'ttc',round(result[0],2),'seconds',round(row['wall_seconds'],1),flush=True)
    norm_equal(norm,ctx['sa'].state_norm_state_dict(),ctx['np']);assert signature(ctx['agents'])==before
    write(STAGE/'live'/f'{mth}_all_probes.json',dict(roles=rows,tie_examples=examples))
    verify();write(STAGE/f'live_{method}.json',dict(status='complete',method=mth,schedules=schedules,
        summary={r:summarize(rows[r]) for r in ROLES},feature_max_error={r:max(feature_errors[r]) for r in ROLES},
        parameters_unchanged=True,normalizers_unchanged=True,golden_replay_exact=True,
        independent_feature_reconstruction=True,simulator_primitives_not_independently_reimplemented=True,
        training_episodes_added=0,optimizer_steps=0))
    write(STAGE/'live'/f'{mth}_progress.json',dict(status='complete',completed=len(tasks),total=len(tasks)))

def report():
    verify();cache={f'{m}/{s}':read(STAGE/'cache'/f'{m}_{s}.json') for m in ('A','B','Lei') for s in (84,85,86)}
    a,b=read(STAGE/'live_main.json'),read(STAGE/'live_lei.json')
    for x,y in zip(a['schedules'],b['schedules']):
        assert (x['kind'],x['case'],x['instance_seed'])==(y['kind'],y['case'],y['instance_seed'])
        assert x['workload_fingerprint']==y['workload_fingerprint']
    allcache={r:summarize([row for v in cache.values() if v['method']!='Lei' for row in v['roles'][r]['rows']]) for r in ROLES}
    result=dict(status='complete',cache_main_summary=allcache,live_main=a,live_Lei=b,
        static_contract=read(STAGE/'static_contract.json'),total_frozen_models=9,
        new_diagnostic_schedules=12,golden_replay_schedules=2,training_episodes_added=0,optimizer_steps=0,
        all_previous_definitions_unchanged=True,
        caveats=['cached states are policy-dependent and not paired between methods',
            'live diagnostic uses one training seed and one instance seed across six cases',
            'independent decoder/feature assembly does not independently validate every simulator primitive',
            'paper does not disclose the comparator candidate encoder or tie resolution',
            'choice-change frequency is not a causal TTC effect or a training prescription'])
    write(STAGE/'results.json',result)
    print(json.dumps(dict(cache_main_summary=allcache,live_main_summary=a['summary'],feature_error=a['feature_max_error']),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['init','cache-main','cache-lei','live-main','live-lei','report']);a=p.parse_args()
    if a.mode=='init':init()
    elif a.mode.startswith('cache-'):cache(a.mode.split('-')[1])
    elif a.mode.startswith('live-'):live(a.mode.split('-')[1])
    else:report()
