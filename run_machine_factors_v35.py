"""Finite, sequential, recoverable v35 controller; no external automation."""
import argparse
import ctypes
import os
import subprocess
import sys
import time
import machine_factors_v35 as c


def main(preflight=False):
    p=c.verify();(c.STAGE/'logs').mkdir(exist_ok=True)
    def publish(status,**extra):
        c.atomic(c.STAGE/'queue.json',dict(status=status,pid=os.getpid(),updated=time.time(),**extra))
    def job(name,args,phase):
        publish('running',phase=phase,current=name)
        with (c.STAGE/'logs'/f'{name}.out').open('a',encoding='utf8') as out,(c.STAGE/'logs'/f'{name}.err').open('a',encoding='utf8') as err:
            subprocess.run([sys.executable,'-X','utf8','machine_factors_v35.py',*args],cwd=c.ROOT,stdout=out,stderr=err,check=True)
    def state(phase,training=False):
        (c.STAGE/'research/research-state.yaml').write_text(f'phase: {phase}\ntraining_started: {str(training).lower()}\nprogress_source: ../queue.json\n',encoding='utf8')
        with (c.STAGE/'research/research-log.md').open('a',encoding='utf8') as f:f.write(f'\nPhase {phase}; controller time {time.time()}.\n')
    def finish(status,training=False):
        output=c.report(status);state(status,training)
        publish(status,phase='complete',report=str(output),training_started=training)
        paths=[n for n in ('summary.json','candidate_lock.json','development_manifest.json','development_summary.json','confirmation_manifest.json','confirmation_summary.json','pilot_summary.json','research') if (c.STAGE/n).exists()]
        subprocess.run(['git','-C',str(c.STAGE),'add',*paths],check=True)
        subprocess.run(['git','-C',str(c.STAGE),'commit','--quiet','-m','research(results): '+status],check=True)
    if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        gate=c.STAGE/'unit_gate.json'
        if not gate.exists():job('unit',['unit'],'preflight')
        assert c.read(gate)['status']=='passed' and c.read(gate)['plan_sha256']==c.sha(c.STAGE/'plan.json')
        if not (c.STAGE/'integration_gate.json').exists():
            job('integration_first_anchor',['development','--seed','310','--limit','8'],'preflight')
            rows=[c.read(c.devpath(310,0,97011,v)) for v in range(8)]
            assert all(r['done'] and r['frozen_parameters_RMS'] for r in rows)
            assert len({r['workload_fingerprint'] for r in rows})==1 and rows[0]['exact_v34_baseline_replay']
            c.atomic(c.STAGE/'integration_gate.json',dict(status='passed',variants=8,baseline_replayed=True,workloads_matched=True,reused_in_development=True,new_training_episodes=0,plan_sha256=c.sha(c.STAGE/'plan.json')))
        if preflight:publish('preflight_complete',phase='preflight',training_started=False);return
        state('development')
        for seed in p['training_sources']:
            prog=c.STAGE/'progress'/f'development_{seed}.json'
            if not prog.exists() or c.read(prog)['status']!='complete':job(f'development_{seed}',['development','--seed',str(seed)],'development')
        job('lock_candidate',['lock'],'selection')
        if not c.read(c.STAGE/'candidate_lock.json')['development_gate']['passed']:
            finish('development_rejected');return
        state('fresh_confirmation')
        for seed in p['training_sources']:
            for arm in p['confirmation_arms']:
                prog=c.STAGE/'progress'/f'confirmation_{arm}_{seed}.json'
                if not prog.exists() or c.read(prog)['status']!='complete':job(f'confirmation_{arm}_{seed}',['confirmation','--seed',str(seed),'--arm',arm],'fresh_confirmation')
        job('confirmation_gate',['confirmation_gate'],'confirmation_review')
        if not c.read(c.STAGE/'confirmation_summary.json')['gate']['passed']:
            finish('confirmation_rejected');return
        state('paired_300_pilot',True)
        for pair in p['pilot']['pairs']:
            seed=pair['training_seed']
            for arm in p['pilot']['arms']:
                sel=c.pilot_folder(arm,seed)/'selection.json'
                if not sel.exists():job(f'pilot_train_{arm}_{seed}',['pilot_train','--arm',arm,'--seed',str(seed)],'paired_300_pilot')
            a=c.read(c.pilot_folder('baseline',seed)/'protocol.json');b=c.read(c.pilot_folder('candidate',seed)/'protocol.json')
            assert a['initial_actor_critic_optimizer_hash']==b['initial_actor_critic_optimizer_hash']
        state('pilot_independent_test',True)
        for pair in p['pilot']['pairs']:
            for arm in p['pilot']['arms']:
                job(f'pilot_test_{arm}_{pair["training_seed"]}',['pilot_test','--arm',arm,'--seed',str(pair['training_seed'])],'pilot_independent_test')
        job('pilot_report',['pilot_report'],'pilot_review')
        ok=c.read(c.STAGE/'pilot_summary.json')['eligible_for_full_from_scratch_protocol']
        finish('pilot_passed' if ok else 'pilot_not_promoted',True)
    except Exception as e:
        previous=c.read(c.STAGE/'queue.json') if (c.STAGE/'queue.json').exists() else {}
        publish('failed',phase=previous.get('phase'),current=previous.get('current'),error=repr(e));raise
    finally:
        if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--preflight-only',action='store_true');a=ap.parse_args();main(a.preflight_only)
