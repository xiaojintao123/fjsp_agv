"""Replay the eight published GP expressions; no invented GP evolutionary training."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
import diagnose_v8_breakdown_ms as d
from composite_pdr import generate_composite_pdrs

NAMES=('BEWT','LWKR','CR','EDD','SRT','SPT')
EXPRESSIONS={
 'nominal':['SRT-SRT*SRT+max(SPT,SRT)',
    'BEWT/SRT+EDD-LWKR+max(BEWT,EDD)-CR*BEWT',
    'LWKR+SPT+min(min(LWKR,EDD),EDD-LWKR)',
    'max(CR*LWKR*CR*CR,LWKR+SPT)'],
 'disturbance':['max(LWKR,SPT)','max(CR,BEWT+LWKR)+SPT',
    'max(SPT*min(CR,BEWT),max(LWKR,EDD))',
    'min(LWKR+EDD,max(LWKR,EDD))']}

def expressions(x,family):
    b,l,c,e,s,p=np.asarray(x).T
    if family=='nominal':
        # Protected division is a declared local numerical convention.
        divide=np.divide(b,s,out=np.ones_like(b),where=np.abs(s)>1e-8)
        return np.column_stack([s-s*s+np.maximum(p,s),divide+e-l+np.maximum(b,e)-c*b,
            l+p+np.minimum(np.minimum(l,e),e-l),np.maximum(c*l*c*c,l+p)])
    return np.column_stack([np.maximum(l,p),np.maximum(c,b+l)+p,
        np.maximum(p*np.minimum(c,b),np.maximum(l,e)),np.minimum(l+e,np.maximum(l,e))])

def terminals(env):
    # This is explicitly an interpretation: public E-2 gives symbolic rule names,
    # not the scalar terminal encoding, normalization, or output orientation.
    p=[]
    for task in env.task_pool:
        idx=int(task.get('op_idx',0));ops=task['job'].operations
        p.append(ops[idx]['processing_time'] if idx<len(ops) else 0.)
    pt=d.sa._minmax(np.asarray(p),larger_better=False)
    return np.column_stack([d.sa.score_pdr_tasks(env),pt])

class GP:
    def __init__(self,family,index):
        self.family=family;self.index=index;self.resources=generate_composite_pdrs()[0]
    def get_action(self,env):
        priorities=expressions(terminals(env),self.family)[:,self.index]
        valid=np.flatnonzero(d.sa.task_candidate_mask(env)>0)
        if not len(valid):raise RuntimeError('No executable resource assignment')
        selected=int(valid[np.argmax(priorities[valid])]);task=env.task_pool[selected]
        mid=self.resources.decide_machine(env,task) if task['type']=='to_machine' else None
        aid=self.resources.decide_agv(env,task,mid)
        return selected,mid,aid

def preflight(family):
    import ast,re
    source=d.read(d.ROOT/'experiments/protocol_audit_20261030/supp_blocks.json')
    blocks={row['block']:row.get('text','') for row in source}
    def tree_value(node,values):
        if isinstance(node,ast.Expression):return tree_value(node.body,values)
        if isinstance(node,ast.Name):return values[node.id]
        if isinstance(node,ast.BinOp):
            a,b=tree_value(node.left,values),tree_value(node.right,values)
            if isinstance(node.op,ast.Add):return a+b
            if isinstance(node.op,ast.Sub):return a-b
            if isinstance(node.op,ast.Mult):return a*b
            if isinstance(node.op,ast.Div):return np.divide(a,b,out=np.ones_like(a),where=np.abs(b)>1e-8)
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in ('min','max'):
            return {'min':np.minimum,'max':np.maximum}[node.func.id](*[tree_value(a,values) for a in node.args])
        raise ValueError(ast.dump(node))
    data=np.random.default_rng(20261102).uniform(size=(100,6));data[0,4]=0
    for group,block in [('nominal',49),('disturbance',51)]:
        source_expr=re.findall(r'\([1-4]\)\s*([^;]+)',blocks[block])
        assert len(source_expr)==4
        for k,text in enumerate(source_expr):
            text=text.rstrip('. ').replace('S/RT','SRT').replace('–','-')
            expected=tree_value(ast.parse(text,mode='eval'),dict(zip(NAMES,data.T)))
            np.testing.assert_allclose(expressions(data,group)[:,k],expected,rtol=1e-13,atol=1e-13)
    # Independently check published parentheses on concrete values.
    x=np.array([[.2,.3,.4,.5,.6,.7],[.9,.8,.7,.6,0.,.4]])
    out=expressions(x,'nominal');other=expressions(x,'breakdown')
    for i,(b,l,c,e,s,p) in enumerate(x):
        expected=[s-s*s+max(p,s),(b/s if abs(s)>1e-8 else 1)+e-l+max(b,e)-c*b,
                  l+p+min(min(l,e),e-l),max(c*l*c*c,l+p)]
        np.testing.assert_allclose(out[i],expected)
        np.testing.assert_allclose(other[i],[max(l,p),max(c,b+l)+p,max(p*min(c,b),max(l,e)),min(l+e,max(l,e))])
    d.atomic(d.STAGE/f'gp_protocol_{family}.json',dict(expressions=EXPRESSIONS,source='Supplied supplement E-2',
        resource_rules=dict(machine='SCTM',agv='SCTA'),candidate_pool='full released pool, failed-machine task exclusion',
        terminal_encoding='six min-max normalized higher-is-better PDR priorities; final logistics SPT=0 before normalization',
        output='maximum expression priority; stable first-index ties',division='a/b -> 1 if abs(b)<=1e-8',
        fidelity='Published expression replay under a declared terminal interpretation. Author terminal encoding/orientation/GP population details undisclosed. Not a claim of author-identical GP training.',
        preflight_formula_checks=8,source_parsed_expression_checks=800))

def evaluate(family):
    d.runner.ex.prepare();preflight(family)
    main=d.read(d.V8/'results'/family/'results.json')
    dest=d.STAGE/'gp'/family;dest.mkdir(parents=True,exist_ok=True)
    repeats=main['repetitions'];b=np.zeros((len(main['cases']),4,len(main['test_seeds']),repeats))
    for ci,case in enumerate(main['cases']):
        for rule in range(4):
            path=dest/f'case_{ci}_GR{rule+1}.json'
            if path.exists():saved=d.read(path);b[ci,rule]=saved['ttc']
            else:
                rows=[]
                for si,seed in enumerate(main['test_seeds']):
                    vals=[]
                    for rep in range(repeats):
                        d.configure(family,case);d.config.EVALUATION_FUZZY_SEED=seed+1000000*rep
                        env=d.ShopEnv(seed=seed);cost=env.run_episode(GP(family,rule).get_action)
                        assert env.done and all(j.completed and j.location=='finished' for j in env.jobs)
                        independently=sum(j.weight*max(0.,j.completion_time-j.due_date) for j in env.jobs)
                        np.testing.assert_allclose(cost,independently,rtol=0,atol=1e-7)
                        vals.append(cost);b[ci,rule,si,rep]=cost
                    rows.append(vals)
                d.atomic(path,dict(case=case,rule=rule+1,seeds=main['test_seeds'],ttc=rows,all_done=True,independent_ttc_checked=True))
            print(f'published GP {family} case={ci+1}/{len(main["cases"])} GR{rule+1} complete',flush=True)
    x=np.asarray(main['models']['50']['ttc']);means=b.mean(axis=-1);sp=(means-x[:,None,:])/x[:,None,:]*100
    d.atomic(dest/'results.json',dict(status='complete',family=family,source_hash=main['source_hash'],cases=main['cases'],
        ttc_repeats=b.tolist(),baseline_ttc=means.tolist(),sp=sp.tolist(),mean_sp=sp.mean(axis=(0,2)).tolist(),
        mean_ttc=means.mean(axis=(0,2)).tolist(),schedules=b.size,scope='Published GP expressions under declared terminal interpretation; not a verified author GP simulator'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('family',choices=['nominal','transport','breakdown','rework']);a=p.parse_args();evaluate(a.family)
