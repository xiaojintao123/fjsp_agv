"""Gated fresh training using immutable v6 source, one model per family."""
from pathlib import Path
import hashlib,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parent;STAGE=ROOT/'experiments/paper_execution_fix_20261029';SOURCE=STAGE/'source_v6';OUT=STAGE/'results'

def read(path):return json.loads(path.read_text(encoding='utf8'))
def write(data):
    p=STAGE/'pipeline_status.json';tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
    for n in range(50):
        try:tmp.replace(p);return
        except PermissionError:
            if n==49:raise
            time.sleep(.02)

def verify_gate():
    manifest=read(STAGE/'source_v6_hashes.json')
    assert all(hashlib.sha256((SOURCE/k).read_bytes()).hexdigest()==v for k,v in manifest.items())
    assert read(STAGE/'comparison_validation.json')['status']=='passed'
    assert read(STAGE/'comparison_validation.json')['schedules']==5670
    assert read(STAGE/'preflight_validation.json')['status']=='passed'
    assert read(STAGE/'parameter_update_validation.json')['status']=='passed'
    review=read(STAGE/'definition_review.json')
    assert review['status']=='accepted_with_documented_interpretations' and review['allow_fresh_training'] is True
    assert review['definition_sha256']==hashlib.sha256((SOURCE/'paper_v6_definitions.json').read_bytes()).hexdigest()
    assert not (OUT.exists() and any(OUT.glob('*/seed_50'))),'Fresh training output already exists; refuse overwrite or implicit resume'

def launch(family,mode):
    OUT.mkdir(exist_ok=True);log=(STAGE/f'{mode}_{family}.log').open('w',encoding='utf8')
    args=[sys.executable,'-u',str(SOURCE/'paper_v5_experiment.py'),mode,'--family',family,'--seed','50']
    if mode=='train':args+=['--episodes','2000']
    p=subprocess.Popen(args,cwd=SOURCE,env=dict(os.environ,FJSP_V5_OUT=str(OUT),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),
        stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    return dict(family=family,mode=mode,p=p,log=log)

def main():
    verify_gate();pending=['nominal','transport','breakdown','rework'];active=[];completed=[]
    try:
        while pending or active:
            while pending and len(active)<2:active.append(launch(pending.pop(0),'train'))
            remain=[]
            for w in active:
                if w['p'].poll() is None:remain.append(w);continue
                w['log'].close()
                if w['p'].returncode:raise RuntimeError(f"v6 {w['family']} {w['mode']} failed; see {w['mode']}_{w['family']}.log")
                if w['mode']=='train':remain.append(launch(w['family'],'evaluate'))
                else:completed.append(w['family'])
            active=remain;progress={}
            for family in ['nominal','transport','breakdown','rework']:
                p=OUT/family/'seed_50/progress.json'
                progress[family]=read(p) if p.exists() else dict(status='queued')
            write(dict(status='running',method_version=6,seed=50,episodes_per_model=2000,pending=pending,completed=completed,progress=progress,
                workers=[dict(family=w['family'],mode=w['mode'],pid=w['p'].pid) for w in active],definition_review='definition_review.json'))
            if active:time.sleep(5)
        subprocess.run([sys.executable,str(ROOT/'summarize_paper_v6.py')],cwd=ROOT,check=True)
        write(dict(status='complete',method_version=6,seed=50,episodes_per_model=2000,pending=[],workers=[],completed=completed))
    except Exception as e:
        write(dict(status='failed',method_version=6,error=str(e),seed=50,episodes_per_model=2000,workers=[]))
        for w in active:
            if w['p'].poll() is None:w['p'].terminate()
        raise

if __name__=='__main__':main()
