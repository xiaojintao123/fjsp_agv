"""Prespecified group effects plus descriptive clustered intervals; no selection."""
import json
import statistics as st

import numpy as np
import factorial_mechanism_v47 as c


def main():
    c.verify();data={}
    for arm in c.ARMS:
        for seed in c.SEEDS:
            ev=c.read(c.folder(arm,seed)/'evaluation.json')
            for ep in [0,20]:
                for row in ev['endpoints'][str(ep)]['rows']:
                    data[(arm,ep,seed,row['case_index'],row['seed'])]=float(row['ttc'])
    keys=[(s,ci,i) for s in c.SEEDS for ci in range(6) for i in c.TEST_INSTANCES]
    def effect(arm,kk):
        a0=st.mean(data[(arm,0,*k)] for k in kk);a20=st.mean(data[(arm,20,*k)] for k in kk)
        b0=st.mean(data[('hard_shared',0,*k)] for k in kk);b20=st.mean(data[('hard_shared',20,*k)] for k in kk)
        return dict(initial_ttc=a0,final_ttc=a20,final_change_pct=(a20/b20-1)*100,learning_DID=(a20-a0)-(b20-b0))
    groups=[]
    for arm in c.ARMS:
        for dimension,values in [('seed',c.SEEDS),('case_index',range(6)),('instance',c.TEST_INSTANCES)]:
            column={'seed':0,'case_index':1,'instance':2}[dimension]
            for value in values:
                kk=[k for k in keys if k[column]==value]
                groups.append(dict(arm=arm,dimension=dimension,value=value,pairs=len(kk),**effect(arm,kk)))
    rng=np.random.default_rng(470047);boot={a:[] for a in c.ARMS if a!='hard_shared'}
    for _ in range(2000):
        ss=rng.choice(c.SEEDS,3,replace=True);ii=rng.choice(c.TEST_INSTANCES,2,replace=True)
        kk=[(int(s),ci,int(i)) for s in ss for ci in range(6) for i in ii]
        for arm in boot:boot[arm].append(effect(arm,kk))
    intervals={a:{name:np.quantile([r[name] for r in rr],[.025,.975]).tolist() for name in ['final_change_pct','learning_DID']} for a,rr in boot.items()}
    formal=[r for seed in [90,91,92] for r in c.read(c.STAGE/'formal'/f'seed_{seed}.json')['rows']]
    strata={}
    for row in formal:
        target=strata.setdefault(str(row['MS']),{})
        for key,value in row['machine']['strata'].items():
            aggregate=target.setdefault(key,dict(calls=0,changes=0))
            for name in ['calls','changes']:aggregate[name]+=value[name]
    for setting,rr in strata.items():
        assert sum(v['calls'] for v in rr.values())==sum(r['machine']['calls'] for r in formal if str(r['MS'])==setting)
        assert sum(v['changes'] for v in rr.values())==sum(r['machine']['changes_vs_MS1'] for r in formal if str(r['MS'])==setting)
    c.atomic(c.STAGE/'group_effects.json',dict(status='complete',groups=groups,descriptive_intervals=intervals,formal_MS_strata=strata,
        warning='three existing policy sources and two instance clusters only; six cases fixed; not a population coverage guarantee or admission gate',
        new_training_episodes=0,optimizer_steps=0,source_sha256=c.sha(__file__)))
    print(json.dumps(intervals,ensure_ascii=False))


if __name__=='__main__':main()
