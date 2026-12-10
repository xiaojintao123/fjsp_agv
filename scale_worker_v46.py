"""Reuse the frozen v45 collector; fresh instances and policy streams only."""
import argparse
import copy
import time
import scale_baseline_v46 as c
import baseline_worker_v45 as worker


def collect(seed):
    c.verify()
    # Process-local routing only. No original source, model or data is changed.
    worker.c.STAGE=c.STAGE
    worker.c.verify=c.verify
    worker.collect(seed)


def branches(seed):
    c.verify();lock=c.read(c.STAGE/'prediction_lock.json')
    w,agents,*_=worker.context(seed);torch,np=w.torch,w.np
    old=worker.old;before=copy.deepcopy(old.driver.capture(w,agents)['agents'])
    for ci in range(6):
        name=c.prior.key(seed,ci);root=c.STAGE/'roots'/name
        for f,h in lock['roots'][name].items():assert c.sha(root/f)==h
        spec=c.read(root/'descriptor.json');s=old.load(spec['path']);anchor=c.read(spec['anchor_path'])
        dest=c.STAGE/'continuations'/name;dest.mkdir(exist_ok=True)
        if not (dest/'bridge.json').exists():
            row,rng,norm=old.continuation(w,agents,spec,spec['original_machine'],0)
            for k in ('actions','rewards','machine_values'):assert row[k]==anchor[k][s['decision_index']:],k
            for k in ('ttc','makespan','final_ewt','cum_machine_idle','completion_times','fault_events','n_breakdowns','n_repairs'):
                assert row['outcome'][k]==anchor['outcome'][k],k
            old.equal(rng,old.load(root/'ending_rng.pkl'),torch,np);old.equal(norm,old.load(root/'ending_norm.pkl'),torch,np)
            c.atomic(dest/'bridge.json',dict(status='passed',exact_suffix_RNG_norm=True))
        for r in range(8):
            explicit=46000000+seed*100000+ci*1000+r
            offset=explicit-(43000000+seed*1000+ci*10)
            for mid in spec['machine_ids']:
                path=dest/f'm{mid}_r{r}.json.gz'
                if path.exists():
                    cached=old.read_compressed(path);assert cached['plan_sha256']==c.sha(c.STAGE/'plan.json') and cached['policy_seed']==explicit
                    continue
                start=time.perf_counter();row,_,_=old.continuation(w,agents,spec,mid,offset)
                assert torch.initial_seed()==explicit
                row.update(helper_replicate_offset=row['replicate'],v43_helper_plan_sha256=row['plan_sha256'],
                    replicate=r,policy_seed=explicit,plan_sha256=c.sha(c.STAGE/'plan.json'),wall_seconds=time.perf_counter()-start,
                    fault_stream_gate=old.physical.fault_gate(anchor,row))
                old.equal(before,old.driver.capture(w,agents)['agents'],torch,np)
                old.compressed(path,row)
            c.atomic(c.STAGE/'progress'/f'branches_{seed}.json',dict(seed=seed,case_index=ci,paired_streams=r+1,PPO_optimizer_steps=0))
            print(name,r+1,'/8',flush=True)
    c.verify()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['collect','branches']);p.add_argument('--seed',type=int,required=True);a=p.parse_args()
    collect(a.seed) if a.command=='collect' else branches(a.seed)
