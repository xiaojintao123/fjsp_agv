"""Freeze corrected source and run complete paired comparisons in bounded workers."""
from pathlib import Path
import argparse,hashlib,json,os,shutil,subprocess,sys,time,zipfile
ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/paper_execution_fix_20261029'
SOURCE=STAGE/'source_v6'

def write(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8')
    for n in range(50):
        try:tmp.replace(path);return
        except PermissionError:
            if n==49:raise
            time.sleep(.02)

def freeze():
    STAGE.mkdir(exist_ok=True)
    if SOURCE.exists():
        manifest=json.loads((STAGE/'source_v6_hashes.json').read_text(encoding='utf8'))
        assert all(hashlib.sha256((SOURCE/k).read_bytes()).hexdigest()==v for k,v in manifest.items())
        return
    SOURCE.mkdir()
    old=json.loads((ROOT/'experiments/paper_definition_audit_20261028/source_v5_hashes.json').read_text(encoding='utf8'))
    names=list(old)+['tests/test_agv_config.py','compare_execution_v6.py','paper_v6_definitions.json']
    manifest={}
    for name in names:
        target=SOURCE/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,target)
        manifest[name]=hashlib.sha256(target.read_bytes()).hexdigest()
    write(STAGE/'source_v6_hashes.json',manifest)
    with zipfile.ZipFile(STAGE/'source_v6.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in names:z.write(SOURCE/name,name)

def main(workers):
    freeze();old=ROOT/'experiments/paper_definition_audit_20261028'
    pending=[(family,i,n) for family,n in [('nominal',3),('transport',6)] for i in range(n)]
    active=[];complete=[];failed=False
    write(STAGE/'pipeline_status.json',dict(status='comparison',seed=50,episodes_per_model=2000,workers=[],pending=['nominal','transport','breakdown','rework'],completed=[]))
    try:
        while pending or active:
            while pending and len(active)<workers:
                family,i,n=pending.pop(0);out=STAGE/'comparison'/family/f'shard_{i}';out.mkdir(parents=True,exist_ok=True)
                log=(out/'worker.log').open('w',encoding='utf8')
                args=[sys.executable,'-u',str(SOURCE/'compare_execution_v6.py'),'--family',family,'--out',str(out),
                      '--old-root',str(old),'--shard',str(i),'--shards',str(n)]
                process=subprocess.Popen(args,cwd=SOURCE,env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),
                    stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                active.append(dict(family=family,shard=i,p=process,log=log,out=out))
            remain=[]
            for w in active:
                if w['p'].poll() is None:remain.append(w)
                else:
                    w['log'].close()
                    if w['p'].returncode:raise RuntimeError(f"Comparison failed: {w['family']} shard {w['shard']}, exit={w['p'].returncode}; see {w['out']/'worker.log'}")
                    complete.append(dict(family=w['family'],shard=w['shard']))
            active=remain;progress={}
            for family,n in [('nominal',3),('transport',6)]:
                rows=[]
                for i in range(n):
                    path=STAGE/'comparison'/family/f'shard_{i}/progress.json'
                    if path.exists():rows.append(json.loads(path.read_text(encoding='utf8')))
                progress[family]=dict(completed=sum(x.get('completed',0) for x in rows),total=1620 if family=='nominal' else 4050,
                                      status='complete' if sum(x.get('completed',0) for x in rows)==(1620 if family=='nominal' else 4050) else 'running')
            write(STAGE/'comparison_status.json',dict(status='running' if active or pending else 'complete',families=progress,
                    completed=sum(x['completed'] for x in progress.values()),total=5670,
                    workers=[dict(family=w['family'],shard=w['shard'],pid=w['p'].pid) for w in active],completed_shards=complete))
            if active:time.sleep(3)
        write(STAGE/'pipeline_status.json',dict(status='definition_review',seed=50,episodes_per_model=2000,workers=[],pending=['nominal','transport','breakdown','rework'],completed=[]))
    except Exception as e:
        failed=True
        write(STAGE/'comparison_failure.json',dict(error=str(e)))
        write(STAGE/'pipeline_status.json',dict(status='failed',error=str(e),workers=[]))
        raise
    finally:
        if failed:
            for w in active:
                if w['p'].poll() is None:w['p'].terminate()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=8);a=p.parse_args();main(a.workers)
