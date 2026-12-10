"""Frozen-policy / constant-action checks of the Eq.(6) interpretation."""
import _diagnose_v5_execution as p

def zero_policy(env):
    sa=p.ex.sa
    ti=sa.decode_task_action(p.np.zeros(5),env);task=env.task_pool[ti]
    mid=sa.decode_machine_action(p.np.zeros(3),env,task) if task['type']=='to_machine' else None
    aid=sa.decode_agv_action(p.np.zeros(3),env,task)
    return ti,mid,aid

def main():
    p.ex.prepare();p.ex.tm.ShopEnv=p.ProbeEnv;p.ProbeEnv.honor_flag=True
    rows=[]
    for family in ('nominal','transport'):
        for method in ('v5_model','zero_weights','v2_transferred_model'):
            model=(p.STAGE/'results'/family/'seed_50/best' if method!='v2_transferred_model'
                   else p.ROOT/'experiments/corrected_20261028/seed_50/best')
            agents=p.ex.load_agents(str(model))[0] if method!='zero_weights' else None
            for mode in ('literal_eq6','pickup_prefix'):
                for seed in (62001,62002,62003):
                    p.configure(family,dict(jnew=100));p.ex.config.EATP_INDEX_MODE=mode
                    p.ex.config.EVALUATION_FUZZY_SEED=seed;p.ex.sa.set_norm_training(False)
                    if agents:
                        r=p.ex.tm.collect_episode(agents['task'],agents['machine'],agents['agv'],seed=seed,training=False,collect=False)
                        env=p.ProbeEnv.last;cost=r[0]
                    else:
                        env=p.ProbeEnv(seed=seed);cost=env.run_episode(zero_policy)
                    rows.append(dict(family=family,method=method,mode=mode,seed=seed,**p.summarize(env,cost)))
            print(family,method,'complete',flush=True)
    summary={}
    for family in ('nominal','transport'):
        summary[family]={}
        for method in ('v5_model','zero_weights','v2_transferred_model'):
            summary[family][method]={mode:float(p.np.mean([r['ttc'] for r in rows if r['family']==family and r['method']==method and r['mode']==mode]))
                                     for mode in ('literal_eq6','pickup_prefix')}
    result=dict(scope='Diagnostic only: 3 fixed instances per family; one realization; honored AGV flag; frozen actors are transferred across definitions, not retrained',
        rows=rows,summary=summary,all_completed=True,schedules=len(rows))
    (p.OUT/'decoding_probe.json').write_text(p.json.dumps(result,indent=2),encoding='utf8')
    print(p.json.dumps(summary),flush=True)

if __name__=='__main__':main()
