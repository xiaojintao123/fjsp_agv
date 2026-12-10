"""Freeze v5, train one model per family, then evaluate and export results."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,sys,time,zipfile
ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/paper_definition_audit_20261028'
SOURCE=STAGE/'source_v5';OUT=STAGE/'results'

def write(d):
    p=STAGE/'pipeline_status.json';tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,indent=2),encoding='utf8')
    for i in range(50):
        try:tmp.replace(p);return
        except PermissionError:
            if i==49:raise
            time.sleep(.02)

def freeze():
    if SOURCE.exists():raise RuntimeError('Frozen v5 already exists; refusing to overwrite')
    SOURCE.mkdir()
    old=ROOT/'experiments/paper_followup_20261028/disturbance_source'
    files=[f.relative_to(old) for f in old.rglob('*') if f.is_file() and '__pycache__' not in f.parts]
    files += [Path(n) for n in ['paper_v5_protocol.py','paper_v5_experiment.py','tests/test_paper_v5.py']]
    for rel in files:
        dest=SOURCE/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/rel,dest)
    manifest={rel.as_posix():hashlib.sha256((SOURCE/rel).read_bytes()).hexdigest() for rel in files}
    (STAGE/'source_v5_hashes.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    with zipfile.ZipFile(STAGE/'source_v5.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in SOURCE.rglob('*'):
            if f.is_file():z.write(f,f.relative_to(SOURCE))

def launch(family,mode):
    OUT.mkdir(exist_ok=True)
    log=(STAGE/f'{mode}_{family}.log').open('w',encoding='utf8')
    args=[sys.executable,'-u',str(SOURCE/'paper_v5_experiment.py'),mode,'--family',family,'--seed','50']
    if mode=='train':args+=['--episodes','2000']
    p=subprocess.Popen(args,cwd=SOURCE,env=dict(os.environ,FJSP_V5_OUT=str(OUT)),stdout=log,
        stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    return dict(family=family,mode=mode,p=p,log=log)

def main():
    freeze();pending=['transport','nominal','breakdown','rework'];workers=[];completed=[]
    write(dict(status='starting',episodes_per_model=2000,seed=50))
    try:
        while pending or workers:
            while pending and len(workers)<2:workers.append(launch(pending.pop(0),'train'))
            active=[]
            for w in workers:
                if w['p'].poll() is None:active.append(w);continue
                w['log'].close()
                if w['p'].returncode:raise RuntimeError(f"{w['family']} {w['mode']} failed")
                if w['mode']=='train':active.append(launch(w['family'],'evaluate'))
                else:completed.append(w['family'])
            workers=active;progress={}
            for f in ('transport','nominal','breakdown','rework'):
                p=OUT/f/'seed_50/progress.json'
                progress[f]=json.loads(p.read_text()) if p.exists() else dict(status='queued')
            write(dict(status='running',seed=50,episodes_per_model=2000,pending=pending,
                workers=[dict(family=w['family'],mode=w['mode'],pid=w['p'].pid) for w in workers],
                completed=completed,progress=progress))
            if workers:time.sleep(10)
        subprocess.run([sys.executable,str(ROOT/'summarize_paper_v5.py')],cwd=ROOT,check=True)
        write(dict(status='complete',seed=50,episodes_per_model=2000,completed=completed))
    except Exception as e:
        write(dict(status='failed',error=str(e)))
        for w in workers:
            if w['p'].poll() is None:w['p'].terminate()
        raise

if __name__=='__main__':main()
