"""Frozen paired-pilot inputs, initialization and checkpoint utilities."""
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
from time import sleep
from .runner import torch_runtime


def digest(path):return sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(value):
    h=sha256()
    def visit(x):
        if hasattr(x,'detach'):
            a=x.detach().cpu().contiguous();h.update(str(a.dtype).encode());h.update(str(tuple(a.shape)).encode());h.update(a.numpy().tobytes())
        elif isinstance(x,dict):
            for k in sorted(x,key=str):h.update(repr(k).encode());visit(x[k])
        elif isinstance(x,(list,tuple)):
            h.update(type(x).__name__.encode())
            for item in x:visit(item)
        else:h.update(repr(x).encode())
    visit(value);return h.hexdigest()


def verify_registration(root,ready=False):
    root=Path(root)
    wanted=(root/'protocol.sha256').read_text().strip()
    if digest(root/'protocol.json')!=wanted:raise ValueError('Registered protocol changed')
    protocol=json.loads((root/'protocol.json').read_text(encoding='utf-8'))
    if digest(protocol['base_bundle'])!=protocol['base_bundle_sha256']:raise ValueError('Base instance changed')
    for path,wanted in protocol.get('workbook_hashes',{}).items():
        if digest(path)!=wanted:raise ValueError('Source workbook changed')
    for name,wanted in json.loads((root/'source_manifest.json').read_text()).items():
        if digest(root/'source'/'factory_worker'/name)!=wanted:raise ValueError('Frozen source changed: '+name)
    for pair in protocol['pairs']:
        if digest(pair['initial_checkpoint'])!=pair['checkpoint_sha256']:raise ValueError('Initial checkpoint changed')
        if pair.get('source_checkpoint') and digest(pair['source_checkpoint'])!=pair['checkpoint_sha256']:
            raise ValueError('Formal source checkpoint changed')
    if ready:
        admission=json.loads((root/'ready.json').read_text(encoding='utf-8'))
        if not admission['passed']:raise ValueError('Preflight not passed')
        for name,wanted in admission['file_hashes'].items():
            if digest(root/name)!=wanted:raise ValueError('Readiness evidence changed: '+name)
        for c in json.loads((root/'dataset_manifest.json').read_text(encoding='utf-8')):
            if digest(c['path'])!=c['sha256']:raise ValueError('Prepared case changed')
    return protocol


def load_initial(pair,protocol):
    import random
    torch=torch_runtime()
    from .policy import WorkerCooperativePolicy
    checkpoint=torch.load(pair['initial_checkpoint'],map_location='cpu',weights_only=False)
    model=WorkerCooperativePolicy(20,12,22);model.load_state_dict(checkpoint['state_dict'])
    optimizer=torch.optim.Adam(model.parameters(),lr=protocol['learning_rate'])
    optimizer.load_state_dict(checkpoint['optimizer'])
    if any(g['lr']!=protocol['learning_rate'] for g in optimizer.param_groups):raise ValueError('Inherited LR differs')
    torch.manual_seed(pair['rng_seed']);random.seed(pair['rng_seed'])
    return model,optimizer


def save_checkpoint(path,value):
    torch=torch_runtime();path=Path(path);temp=path.with_suffix('.tmp')
    torch.save(value,temp)
    for attempt in range(51):
        try:os.replace(temp,path);return
        except PermissionError:
            if attempt==50:raise
            sleep(.04)


def replace_text(path,text):
    path=Path(path);temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(text,encoding='utf-8')
    for attempt in range(51):
        try:os.replace(temp,path);return
        except PermissionError:
            if attempt==50:raise
            sleep(.04)


@contextmanager
def run_lock(root):
    handle=(Path(root)/'.run.lock').open('a+b')
    handle.seek(0,2)
    if handle.tell()==0:handle.write(b'0');handle.flush()
    handle.seek(0)
    try:
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError:
        handle.close();raise RuntimeError('Another writer already holds this run')
    try:yield
    finally:
        handle.seek(0)
        if os.name=='nt':msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
        else:fcntl.flock(handle,fcntl.LOCK_UN)
        handle.close()
