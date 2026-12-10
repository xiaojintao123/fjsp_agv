"""Finish the three active runs; do not launch the repetitions declined by the user."""
from pathlib import Path
import ctypes,json,os,sys,time,subprocess
ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/paper_followup_20261028';OUT=STAGE/'fig7_v3'
SOURCE=STAGE/'disturbance_source'
scope=json.loads((OUT/'selected_scope.json').read_text())
k=ctypes.WinDLL('kernel32',use_last_error=True)
k.OpenProcess.argtypes=[ctypes.c_ulong,ctypes.c_bool,ctypes.c_ulong];k.OpenProcess.restype=ctypes.c_void_p
k.WaitForSingleObject.argtypes=[ctypes.c_void_p,ctypes.c_ulong]
k.CloseHandle.argtypes=[ctypes.c_void_p]
k.TerminateProcess.argtypes=[ctypes.c_void_p,ctypes.c_uint]
# Keep a handle to this exact scheduler object; never terminate by a reused PID.
scheduler_handle=k.OpenProcess(0x100001,False,scope['suspended_scheduler_pid'])
handles=[k.OpenProcess(0x100000,False,row['pid']) for row in scope['running']]
def status(d):
    p=OUT/'pipeline_status.tmp';p.write_text(json.dumps(d,indent=2),encoding='utf8');p.replace(OUT/'pipeline_status.json')
while any(h and k.WaitForSingleObject(h,0)==258 for h in handles):
    progress={}
    for row in scope['running']:
        p=OUT/row['family']/'seed_50/progress.json'
        if p.exists():
            v=json.loads(p.read_text())
            if v['status']=='failed':status(dict(status='failed',family=row['family'],error=v));raise RuntimeError(v)
        hist=OUT/row['family']/'seed_50/history.jsonl'
        progress[row['family']]=len(hist.read_text().splitlines()) if hist.exists() else 0
    status(dict(status='training',scope='one model per family',progress=progress));time.sleep(10)
for h in handles:
    if h:k.CloseHandle(h)
# All descendants have exited; the obsolete scheduler can now be removed safely.
if scheduler_handle:
    if k.WaitForSingleObject(scheduler_handle,0)==258:k.TerminateProcess(scheduler_handle,0)
    k.CloseHandle(scheduler_handle)
env=dict(os.environ,FJSP_FIG7_OUT=str(OUT));workers=[]
status(dict(status='evaluating',scope='one model per family'))
for family in ('breakdown','rework','transport'):
    p=OUT/family/'seed_50/progress.json'
    if json.loads(p.read_text())['status']!='complete':raise RuntimeError(f'Incomplete {family} training')
    log=(OUT/f'evaluate_{family}.log').open('w',encoding='utf8')
    child=subprocess.Popen([sys.executable,'-u',str(SOURCE/'paper_disturbance.py'),'evaluate',
        '--family',family,'--seeds','50'],cwd=SOURCE,env=env,stdout=log,stderr=subprocess.STDOUT,
        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));workers.append((family,child,log))
for family,p,log in workers:
    p.wait();log.close()
    if p.returncode:status(dict(status='failed',family=family));raise RuntimeError('Evaluation failed')
status(dict(status='complete',scope='one model per family',training_episodes=1800,
            baseline_schedules=1500,model_schedules=150))
print('Fig.7 single-model main experiment completed.',flush=True)
