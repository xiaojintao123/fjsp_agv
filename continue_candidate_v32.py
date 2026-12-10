"""Finish the in-flight preflight, migrate provenance only, then run the queue.

Used once for a technical preflight-controller amendment. No episode, tensor,
optimizer, normalization, random state, trajectory or score is changed.
"""
import argparse
import ctypes
import os
import shutil
import subprocess
import sys
import time
import candidate_common_v32 as c


def main(pid):
    c.atomic(c.STAGE/'continuation.json',dict(status='waiting_for_inflight_preflight',
             pid=os.getpid(),waiting_for=pid,updated=time.time()))
    kernel=ctypes.windll.kernel32
    kernel.OpenProcess.restype=ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes=[ctypes.c_void_p,ctypes.c_uint32]
    kernel.CloseHandle.argtypes=[ctypes.c_void_p]
    handle=kernel.OpenProcess(0x00100000,False,pid)
    if handle:
        while kernel.WaitForSingleObject(handle,5000)==258:
            kernel.SetThreadExecutionState(0x80000001)
        kernel.CloseHandle(handle)
    try:
        plan=c.verify()
        path=c.folder('direct_pdr',89322,'preflight_resumed')
        progress=c.read(path/'progress.json')
        assert progress['committed_episode']==4, progress
        import torch
        import numpy as np
        from check_candidate_v32 import equal
        torch.set_num_threads(1)
        archive=c.STAGE/'preflight_provenance_archive'
        archive.mkdir(exist_ok=True)
        rows=[]
        for name in ('runtime_latest.pth','runtime_previous.pth'):
            original=path/name
            shutil.copy2(original,archive/name)
            state=torch.load(original,weights_only=False,map_location='cpu')
            old_record=dict(state['record'])
            state['record']=dict(old_record,plan_sha256=c.sha(c.STAGE/'plan.json'),source_sha256=plan['source_sha256'])
            temp=path/(name+'.provenance.tmp')
            torch.save(state,temp)
            restored=torch.load(temp,weights_only=False,map_location='cpu')
            prior=torch.load(archive/name,weights_only=False,map_location='cpu')
            for key in prior:
                if key!='record':equal(prior[key],restored[key],torch,np)
            os.replace(temp,original)
            rows.append(dict(file=name,episode=state['episode'],source_sha256=c.sha(archive/name),
                             target_sha256=c.sha(original),all_numerical_state_bitwise_equal=True))
        shutil.copy2(path/'protocol.json',archive/'protocol.json')
        c.atomic(path/'protocol.json',state['record'])
        c.atomic(c.STAGE/'preflight_metadata_migration.json',dict(status='passed',rows=rows,
            fields_changed=['record.plan_sha256','record.source_sha256'],
            reason='Technical test assertion and preflight-controller-only amendments; no method or driver numerical changes.'))
        c.atomic(c.STAGE/'continuation.json',dict(status='queue_started',pid=os.getpid(),updated=time.time()))
        result=subprocess.run([sys.executable,'-X','utf8','run_candidate_v32.py'],cwd=c.ROOT,
                              creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if result.returncode:raise RuntimeError(f'Experiment queue returned {result.returncode}')
    except Exception as error:
        c.atomic(c.STAGE/'continuation.json',dict(status='failed',error=repr(error),pid=os.getpid(),updated=time.time()))
        raise
    finally:
        kernel.SetThreadExecutionState(0x80000000)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait-pid',type=int,required=True);a=p.parse_args()
    main(a.wait_pid)
