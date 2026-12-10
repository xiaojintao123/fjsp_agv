"""Standard-library contracts for the full matched EATP study."""
from pathlib import Path
import hashlib
import json
import os
import time

ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/eatp_full_matched_20261112'
CELLS=('literal','pickup_prefix')
METHODS=('main','Lei')


def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def atomic(p,data):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_name(p.name+f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    for attempt in range(100):
        try:os.replace(temp,p);return
        except PermissionError:
            if attempt==99:raise
            time.sleep(.03)


def append(p,row):
    with Path(p).open('a',encoding='utf8') as f:
        f.write(json.dumps(row,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())


def choose(records,start,total):
    best=lambda rr:min(rr,key=lambda r:(r['mean_ttc'],r['episode'])) if rr else None
    return dict(best_all=best(records),selected=best([r for r in records if r['episode']>=start]),
                final=next((r for r in records if r['episode']==total),None))


def verify_bundle(folder):
    for name,digest in read(Path(folder)/'checkpoint_manifest.json')['files'].items():
        assert sha(Path(folder)/name)==digest,(folder,name)


def verify():
    import run_eatp_short_v24 as old
    old.verify()
    import paired_lei_common_v16 as original_Lei
    original_Lei.verify()
    p=read(STAGE/'plan.json')
    assert sha(STAGE/'plan.json')==read(STAGE/'plan_lock.json')['sha256']
    for name,digest in p['implementation_sha256'].items():
        assert sha(ROOT/name)==digest==sha(STAGE/'source'/name),name
    for name,digest in p['locked_inputs'].items():assert sha(ROOT/name)==digest,name
    return p


def folder(method,cell,seed):return STAGE/'training'/method/cell/f'seed_{seed}'
