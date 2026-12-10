"""Bounded serial queue with checkpoint/normalization-preserving resume."""
import argparse
import ctypes
import os
import subprocess
import sys
import time
import agv_common_v33 as c


def run(args,label):
    log=c.STAGE/'logs'/f'{label}.log';log.parent.mkdir(exist_ok=True)
    with log.open('a',encoding='utf-8') as stream:
        process=subprocess.Popen([sys.executable,'-X','utf8',*args],cwd=c.ROOT,stdout=stream,stderr=subprocess.STDOUT,
                                 creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        c.atomic(c.STAGE/'queue.json',dict(status='running',current=label,pid=os.getpid(),
            worker_pid=process.pid,updated=time.time(),log=str(log)))
        while process.poll() is None:
            if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
            time.sleep(5)
        assert process.returncode==0,f'{label} failed; see {log}'


def main(preflight_only=False):
    plan=c.verify()
    try:
        if not (c.STAGE/'unit_gate.json').exists() or c.read(c.STAGE/'unit_gate.json').get('plan_sha256')!=c.sha(c.STAGE/'plan.json'):
            run(['agv_factorial_v33.py','unit'],'unit')
        assert c.read(c.STAGE/'unit_gate.json')['status']=='passed'
        if not (c.STAGE/'integration_gate.json').exists():
            run(['agv_factorial_v33.py','development','--seed','310','--limit','1'],'integration_first_anchor')
            rows=[c.read(p) for p in (c.STAGE/'development/seed_310').glob('c0_i93001_*.json')]
            assert len(rows)==15 and all(r['done'] and r['frozen_parameters_and_RMS'] for r in rows)
            assert len({r['workload_fingerprint'] for r in rows})==1
            assert next(r for r in rows if r['residual']=='on' and r['sampler']=='greedy')['original_replay_passed']
            c.atomic(c.STAGE/'integration_gate.json',dict(status='passed',schedules=15,
                checkpoint_replay=True,all_factor_cells_complete=True,frozen_parameters_and_RMS=True,
                reused_in_development=True,new_training_episodes=0))
        if preflight_only:
            c.atomic(c.STAGE/'queue.json',dict(status='preflight_complete',pid=os.getpid(),updated=time.time()));return
        (c.RESEARCH/'research-state.yaml').write_text('phase: development\ntraining_started: false\nprogress_source: ../queue.json\n',encoding='utf-8')
        for seed in plan['training_seeds']:
            path=c.STAGE/'progress'/f'development_{seed}.json'
            if not path.exists() or c.read(path)['status']!='complete':
                run(['agv_factorial_v33.py','development','--seed',str(seed)],f'development_{seed}')
        run(['analyze_agv_v33.py','lock'],'lock_candidates')
        (c.RESEARCH/'research-state.yaml').write_text('phase: fresh_confirmation\ntraining_started: false\nprogress_source: ../queue.json\n',encoding='utf-8')
        for seed in plan['training_seeds']:
            for arm in c.CONFIRM_ARMS:
                path=c.STAGE/'progress'/f'confirmation_{arm}_{seed}.json'
                if not path.exists() or c.read(path)['status']!='complete':
                    run(['agv_factorial_v33.py','confirmation','--seed',str(seed),'--arm',arm],f'confirmation_{arm}_{seed}')
        run(['analyze_agv_v33.py','report'],'report')
        c.verify()
        c.atomic(c.STAGE/'queue.json',dict(status='complete',pid=os.getpid(),updated=time.time()))
    except Exception as error:
        previous=c.read(c.STAGE/'queue.json') if (c.STAGE/'queue.json').exists() else {}
        c.atomic(c.STAGE/'queue.json',dict(previous,status='failed',error=repr(error),updated=time.time()))
        raise
    finally:
        if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--preflight-only',action='store_true');a=p.parse_args();main(a.preflight_only)
