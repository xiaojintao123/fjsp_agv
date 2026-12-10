"""Finite sequential experiment queue, with full logs and no ranking-based pruning."""
import argparse
import ctypes
import os
import subprocess
import sys
import time
import candidate_common_v32 as c


def run(args, label):
    logs=c.STAGE/'queue_logs'
    logs.mkdir(exist_ok=True)
    path=logs/(label+'.log')
    with path.open('a',encoding='utf-8') as stream:
        process=subprocess.Popen([sys.executable,'-X','utf8',*args],cwd=c.ROOT,stdout=stream,
            stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        c.atomic(c.STAGE/'queue.json',dict(status='running',current=label,pid=os.getpid(),
                  worker_pid=process.pid,updated=time.time(),log=str(path)))
        while process.poll() is None:
            if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
            time.sleep(5)
        if process.returncode:
            raise RuntimeError(f'{label} failed ({process.returncode}); see {path}')


def preflight():
    for arm in c.ARMS:
        path=c.STAGE/'preflight'/f'policy_{arm}.json'
        if not path.exists():run(['check_candidate_v32.py','--arm',arm],f'policy_{arm}')
        assert c.read(path)['status']=='passed'
        for phase,stop in [('preflight_continuous',None),('preflight_resumed',4),('preflight_resumed',None)]:
            folder=c.folder(arm,89322,phase)
            if (folder/'progress.json').exists() and c.read(folder/'progress.json')['status']=='complete':continue
            args=['train_candidate_v32.py','--arm',arm,'--seed','89322','--phase',phase,
                  '--total','8','--every','4','--start','4']
            if stop:args+=['--stop-after',str(stop)]
            if arm in ('attention','Lei'):
                # Recovery equivalence does not require repeatedly evaluating
                # the complete six-condition development grid. Physical checks
                # cover both fault levels; the formal pilot still uses all six.
                code=(f'import train_candidate_v32 as d; d.train({arm!r},89322,phase={phase!r},'
                      f'total=8,every=8,start=4,stop_after={stop!r},'
                      'cases=[dict(jnew=100,Ag=.025),dict(jnew=100,Ag=.05)],seeds=[89323])')
                args=['-c',code]
            run(args,f'{phase}_{arm}_{stop or 8}')
    run(['check_candidate_v32.py','--recovery'],'recovery_audit')


def main(preflight_only=False):
    c.verify()
    try:
        if not (c.STAGE/'preflight_gate.json').exists():preflight()
        assert c.read(c.STAGE/'preflight_gate.json')['status']=='passed'
        if preflight_only:
            c.atomic(c.STAGE/'queue.json',dict(status='preflight_complete',pid=os.getpid(),updated=time.time()))
            return
        plan=c.read(c.STAGE/'plan.json')
        for seed in plan['training_seeds']:
            for arm in plan['training_order_per_seed']:
                path=c.folder(arm,seed)/'progress.json'
                if not path.exists() or c.read(path)['status']!='complete':
                    run(['train_candidate_v32.py','--arm',arm,'--seed',str(seed)],f'train_{arm}_{seed}')
        # Held-out test only after all models and selections are fixed.
        for seed in plan['training_seeds']:
            for arm in plan['training_order_per_seed']:
                if all((c.folder(arm,seed)/f'test_{label}.json').exists() for label in ('selected','final')):continue
                run(['train_candidate_v32.py','--arm',arm,'--seed',str(seed),'--test'],f'test_{arm}_{seed}')
        run(['report_candidate_v32.py'],'report')
        c.verify()
        c.atomic(c.STAGE/'queue.json',dict(status='complete',pid=os.getpid(),updated=time.time(),
                    summary=str(c.STAGE/'summary.json')))
    except Exception as error:
        previous=c.read(c.STAGE/'queue.json') if (c.STAGE/'queue.json').exists() else {}
        c.atomic(c.STAGE/'queue.json',dict(previous,status='failed',error=repr(error),updated=time.time()))
        raise
    finally:
        if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--preflight-only',action='store_true');a=p.parse_args()
    main(a.preflight_only)
