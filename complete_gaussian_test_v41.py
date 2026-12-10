"""Bounded evaluation-only coordinator; original frozen controller resumes.

Temporarily suspend only the original waiting controller, adopt its active test
child, run distinct arm/seed groups with at most two test workers, then resume
the original controller to verify cached results and perform its own summary.
No frozen source, checkpoint, seed, selection or test definition is changed.
"""
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import gaussian_pilot_v41 as c


kernel=ctypes.WinDLL('kernel32',use_last_error=True)
native=ctypes.WinDLL('ntdll')
kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
kernel.OpenProcess.restype=wintypes.HANDLE
kernel.CloseHandle.argtypes=[wintypes.HANDLE]
kernel.WaitForSingleObject.argtypes=[wintypes.HANDLE,wintypes.DWORD]
kernel.WaitForSingleObject.restype=wintypes.DWORD
native.NtSuspendProcess.argtypes=[wintypes.HANDLE];native.NtSuspendProcess.restype=wintypes.LONG
native.NtResumeProcess.argtypes=[wintypes.HANDLE];native.NtResumeProcess.restype=wintypes.LONG


def query(filter_text):
    command=f'@(Get-CimInstance Win32_Process -Filter "{filter_text}" | Select-Object ProcessId,Name,CommandLine) | ConvertTo-Json -Compress'
    result=subprocess.run(['powershell','-NoProfile','-NonInteractive','-Command',command],capture_output=True,text=True,check=True)
    if not result.stdout.strip():return []
    value=json.loads(result.stdout)
    return value if isinstance(value,list) else [value]


def complete(arm,seed):
    for label in ('selected','final'):
        path=c.folder(arm,seed)/f'test_{label}.json'
        if not path.exists():return False
        r=c.read(path)
        assert r['status']=='complete' and len(r['rows'])==30
        assert r['plan_sha256']==c.sha(c.STAGE/'plan.json')
    return True


def completed_count():
    return sum(len(c.read(path)['rows']) for path in (c.STAGE/'training').glob('*/*/test_*.json'))


def main():
    c.verify();assert c.read(c.STAGE/'test_lock.json')['locked_before_test_outcomes']
    assert c.read(c.STAGE/'queue.json')['phase']=='locked_new_instance_test'
    execution=c.read(c.STAGE/'execution.json');pid=execution['controller_pid']
    parent=query(f'ProcessId={pid}')
    assert len(parent)==1 and 'gaussian_pilot_v41.py' in parent[0]['CommandLine'] and parent[0]['CommandLine'].rstrip().endswith(' run')
    handle=kernel.OpenProcess(0x101800,False,pid)
    if not handle:raise ctypes.WinError(ctypes.get_last_error())
    suspended=False;running={};owned=[];all_groups=[(arm,seed) for seed in c.SEEDS for arm in c.ARMS]
    try:
        status=native.NtSuspendProcess(handle);assert status==0,status;suspended=True
        kernel.SetThreadExecutionState(0x80000001)
        for child in query(f'ParentProcessId={pid}'):
            command=child.get('CommandLine') or ''
            if 'train_gaussian_pilot_v41.py test' not in command:continue
            parts=command.split();arm=parts[parts.index('--arm')+1];seed=int(parts[parts.index('--seed')+1]);key=(arm,seed)
            assert key in all_groups
            child_handle=kernel.OpenProcess(0x100000,False,child['ProcessId'])
            if child_handle:running[key]=dict(adopted=True,handle=child_handle,pid=child['ProcessId'])
            else:assert complete(*key),'Active original worker disappeared without complete outputs'
        record=dict(status='running',original_controller_pid=pid,coordinator_pid=os.getpid(),max_test_workers=2,
            original_controller_temporarily_suspended=True,adopted_workers=[dict(arm=k[0],seed=k[1],pid=v['pid']) for k,v in running.items()],
            original_plan_sha256=c.sha(c.STAGE/'plan.json'),test_lock_sha256=c.sha(c.STAGE/'test_lock.json'),
            checkpoint_and_algorithm_changes=False,new_training_episodes=0,script_sha256=c.sha(__file__))
        c.atomic(c.STAGE/'test_execution_acceleration.json',record)
        with (c.STAGE/'research/research-log.md').open('a',encoding='utf8') as stream:
            stream.write('\nEvaluation-only execution adjustment: original waiting controller temporarily suspended; its active test worker adopted, other distinct arm/seed groups scheduled with max2 isolated workers. Frozen model/test/selection definitions unchanged; no extra schedules requested. Original controller resumes to verify cache and produce its original summary.\n')
        lock=c.read(c.STAGE/'test_lock.json')
        def remaining_cost(key):
            arm,seed=key
            return len({lock['models'][f'{arm}/{seed}/{label}']['checkpoint'] for label in ('selected','final')
                if not (c.folder(arm,seed)/f'test_{label}.json').exists()})
        while True:
            for key,item in list(running.items()):
                done=(kernel.WaitForSingleObject(item['handle'],0)==0) if item['adopted'] else item['process'].poll() is not None
                if not done:continue
                if item['adopted']:kernel.CloseHandle(item['handle'])
                else:
                    code=item['process'].returncode;item['out'].close();item['err'].close();assert code==0,(key,code)
                assert complete(*key),(key,'test outputs incomplete')
                del running[key]
            pending=[key for key in all_groups if key not in running and not complete(*key)]
            pending.sort(key=lambda key:(-remaining_cost(key),key[1],c.ARMS.index(key[0])))
            while pending and len(running)<2:
                key=pending.pop(0);arm,seed=key
                out=(c.STAGE/'logs'/f'parallel_test_{arm}_{seed}.out').open('a',encoding='utf8')
                err=(c.STAGE/'logs'/f'parallel_test_{arm}_{seed}.err').open('a',encoding='utf8')
                job=subprocess.Popen([sys.executable,'-X','utf8','train_gaussian_pilot_v41.py','test','--arm',arm,'--seed',str(seed)],cwd=c.ROOT,stdout=out,stderr=err)
                item=dict(adopted=False,process=job,pid=job.pid,out=out,err=err);running[key]=item;owned.append(item)
            count=completed_count()
            c.atomic(c.STAGE/'queue.json',dict(status='running',phase=f'new_instance_test_{count}_of_360',
                completed_test_results=count,total_test_results=360,test_workers=[dict(arm=k[0],seed=k[1],pid=v['pid']) for k,v in running.items()]))
            if not running and not pending:
                assert all(complete(*key) for key in all_groups) and count==360
                break
            time.sleep(3)
        c.verify();record.update(status='all_test_groups_complete',completed_test_results=360)
        c.atomic(c.STAGE/'test_execution_acceleration.json',record)
    except Exception as error:
        c.atomic(c.STAGE/'test_execution_acceleration_error.json',dict(error=repr(error),original_controller_pid=pid,
            fallback='owned auxiliary workers stopped; original controller resumed in finally to continue its own frozen sequence'))
        raise
    finally:
        for item in owned:
            if item['process'].poll() is None:item['process'].terminate()
            item['process'].wait()
            if not item['out'].closed:item['out'].close()
            if not item['err'].closed:item['err'].close()
        for item in running.values():
            if item['adopted']:kernel.CloseHandle(item['handle'])
        if suspended:
            result=native.NtResumeProcess(handle)
            if result!=0:print('Controller resume failed:',result,flush=True)
            assert result==0,result
        kernel.CloseHandle(handle);kernel.SetThreadExecutionState(0x80000000)
    print('All360 logical results complete; original controller resumed for native verification and summary.',flush=True)


if __name__=='__main__':main()
