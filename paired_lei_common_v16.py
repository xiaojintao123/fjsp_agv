"""Immutable shared-validation comparison contract; standard library only."""
from pathlib import Path
import hashlib,json,os,time

ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/paired_lei_20261108'
MAIN=ROOT/'experiments/fault_full_budget_20261105'

def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+f'.{os.getpid()}.tmp')
    with tmp.open('w',encoding='utf8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    for attempt in range(100):
        try:os.replace(tmp,p);return
        except PermissionError:
            if attempt==99:raise
            time.sleep(.03)

def verify():
    assert sha(STAGE/'plan.json')==read(STAGE/'plan_lock.json')['sha256']
    plan=read(STAGE/'plan.json')
    for rel,value in plan['locked_dependencies'].items():assert sha(ROOT/rel)==value,rel
    hashes=read(STAGE/'implementation_hashes.json');assert hashes==plan['implementation_sha256']
    for name,value in hashes.items():
        assert sha(ROOT/name)==value,name
        assert sha(STAGE/'source'/name)==value,name

def verify_bundle(folder):
    for name,value in read(Path(folder)/'checkpoint_manifest.json')['files'].items():assert sha(Path(folder)/name)==value,name

def choose(records,start,total):
    def best(seq):return min(seq,key=lambda r:(r['mean_ttc'],r['episode'])) if seq else None
    return dict(best_all=best(records),selected=best([r for r in records if r['episode']>=start]),
        final=next((r for r in records if r['episode']==total),None))

def append(p,row):
    with p.open('a',encoding='utf8') as f:f.write(json.dumps(row,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
