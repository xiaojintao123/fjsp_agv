from pathlib import Path
import ctypes,time,json
r=Path('experiments/paper_followup_20261028/fig7_v3');scope=json.loads((r/'selected_scope.json').read_text())
k=ctypes.WinDLL('kernel32',use_last_error=True);n=ctypes.WinDLL('ntdll')
k.OpenProcess.argtypes=[ctypes.c_ulong,ctypes.c_bool,ctypes.c_ulong];k.OpenProcess.restype=ctypes.c_void_p
k.CloseHandle.argtypes=[ctypes.c_void_p]
for f in ('NtSuspendProcess','NtResumeProcess'):
 getattr(n,f).argtypes=[ctypes.c_void_p];getattr(n,f).restype=ctypes.c_long
paused=[]
def counts():return {f:len((r/f'{f}/seed_50/history.jsonl').read_text().splitlines()) for f in ('breakdown','rework','transport')}
before=counts();start=time.time()
try:
 for row in scope['running']:
  if row['family']=='transport':continue
  h=k.OpenProcess(0x0800,False,row['pid'])
  if not h:raise ctypes.WinError(ctypes.get_last_error())
  rc=n.NtSuspendProcess(h)
  if rc:k.CloseHandle(h);raise RuntimeError(rc)
  paused.append(h)
 time.sleep(45)
finally:
 for h in paused:n.NtResumeProcess(h);k.CloseHandle(h)
after=counts();result=dict(before=before,after=after,seconds=time.time()-start,restored_all_workers=True)
(r/'resource_check.json').write_text(json.dumps(result,indent=2));print(result)
