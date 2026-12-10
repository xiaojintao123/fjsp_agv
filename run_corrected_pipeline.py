"""Run five independent CPU workers, then compare the completed models."""
from pathlib import Path
import json
import subprocess
import sys
import time
import zipfile

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'experiments'/'corrected_20261028'
OUT.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(OUT/'source_snapshot.zip','w',zipfile.ZIP_DEFLATED) as archive:
    for pattern in ('*.py','env/*.py','agent/*.py','tests/*.py','data/*.npy'):
        for path in ROOT.glob(pattern):archive.write(path,path.relative_to(ROOT))
workers=[]
for seed in (50,51,52,53,54):
    log=(OUT/f'train_{seed}.log').open('w',encoding='utf8')
    p=subprocess.Popen([sys.executable,'-u','corrected_experiment.py','train','--seed',str(seed),
                        '--episodes','600','--eval-every','100'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    workers.append((seed,p,log))
    print(f'Training seed {seed} started, pid={p.pid}',flush=True)
while any(p.poll() is None for _,p,_ in workers):
    state={}
    for seed,p,_ in workers:
        hist=OUT/f'seed_{seed}'/'history.jsonl'
        lines=hist.read_text(encoding='utf8').splitlines() if hist.exists() else []
        state[str(seed)]={'pid':p.pid,'episode':len(lines),'exit_code':p.poll()}
    (OUT/'pipeline_status.json').write_text(json.dumps({'status':'training','workers':state},indent=2),encoding='utf8')
    print('Progress '+', '.join(f's{s}={v["episode"]}/600' for s,v in state.items()),flush=True)
    time.sleep(30)
failed=[(seed,p.returncode) for seed,p,_ in workers if p.returncode]
for _,_,log in workers:log.close()
if failed:
    (OUT/'pipeline_status.json').write_text(json.dumps({'status':'failed','failed':failed}),encoding='utf8')
    raise SystemExit(f'Training failed: {failed}')
(OUT/'pipeline_status.json').write_text(json.dumps({'status':'evaluating'}),encoding='utf8')
with (OUT/'evaluate.log').open('w',encoding='utf8') as log:
    subprocess.run([sys.executable,'-u','corrected_experiment.py','evaluate'],cwd=ROOT,
                   stdout=log,stderr=subprocess.STDOUT,check=True,
                   creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
(OUT/'pipeline_status.json').write_text(json.dumps({'status':'complete'}),encoding='utf8')
print('Training and Table IV evaluation completed.',flush=True)
