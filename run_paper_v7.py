"""Immutable v7 pipeline: preflight, full paired controls, fresh training, evaluation."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,sys,time,zipfile
ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/reference_alignment_20261029'
SOURCE=STAGE/'source_v7'
FAMILIES=['nominal','transport','breakdown','rework']
ENV=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MAPPO_STRICT='1')


def read(path): return json.loads(path.read_text(encoding='utf8'))


def atomic(path,data):
    path.parent.mkdir(parents=True,exist_ok=True); temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    for attempt in range(50):
        try: temp.replace(path); return
        except PermissionError:
            if attempt==49:raise
            time.sleep(.02)


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_source():
    assert all(sha(SOURCE/k)==v for k,v in read(STAGE/'source_v7_hashes.json').items())
    assert all(sha(ROOT/k)==v for k,v in read(STAGE/'protected_v6_hashes.json').items())


def freeze():
    STAGE.mkdir(exist_ok=True)
    if SOURCE.exists(): verify_source(); return
    old=ROOT/'experiments/paper_execution_fix_20261029'
    manifest=read(old/'source_v6_hashes.json')
    assert all(sha(old/'source_v6'/k)==v for k,v in manifest.items())
    names=list(manifest)+['paper_v7_protocol.py','paper_v7_experiment.py','compare_paper_v7.py',
        'validate_preflight_v7.py','summarize_comparison_v7.py','tests/test_paper_v7.py','paper_v7_definitions.json']
    SOURCE.mkdir(); new={}
    for name in names:
        dst=SOURCE/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dst);new[name]=sha(dst)
    atomic(STAGE/'source_v7_hashes.json',new)
    with zipfile.ZipFile(STAGE/'source_v7.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in names:z.write(SOURCE/name,name)
    protected={str((old/'source_v6'/k).relative_to(ROOT)):v for k,v in manifest.items()}
    for path in list((old/'results').glob('*/seed_50/best/*'))+list((old/'results').glob('*/results.json')):
        if path.is_file():protected[str(path.relative_to(ROOT))]=sha(path)
    atomic(STAGE/'protected_v6_hashes.json',protected)
    ref=ROOT/'references/skripsi_006aff7'
    atomic(STAGE/'reference_provenance.json',dict(repository='https://github.com/farhanhanafi/skripsi',
        commit='006aff77202c330700c12e41fd99b832410d4d7f',license='MIT',execution='not executed; source inspected only',
        files={str(p.relative_to(ref)):sha(p) for p in ref.rglob('*') if p.is_file()}))


def launch(label,script,args=(),out=None,worker_mode=None,family=None):
    log=(STAGE/f'{label}.log').open('a',encoding='utf8')
    env=dict(ENV,FJSP_V7_OUT=str(out or STAGE/'results'))
    p=subprocess.Popen([sys.executable,'-u',str(SOURCE/script),*args],cwd=SOURCE,env=env,
        stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    return dict(p=p,log=log,label=label,family=family,mode=worker_mode)


def state(status,active=(),completed=(),**extra):
    atomic(STAGE/'pipeline_status.json',dict(status=status,method_version=7,seed=50,episodes_per_model=2000,
        pending=[f for f in FAMILIES if f not in completed and not any(w['family']==f for w in active)],
        completed=list(completed),workers=[dict(pid=w['p'].pid,family=w['family'],mode=w['mode']) for w in active if w['family']],**extra))


def wait_workers(active,status):
    while active:
        remaining=[]
        for w in active:
            code=w['p'].poll()
            if code is None:remaining.append(w);continue
            w['log'].close()
            if code:raise RuntimeError(f"{w['label']} failed ({code}); see {w['label']}.log")
        active[:]=remaining
        if status=='comparison':
            counts=[read(STAGE/f'comparison/shard_{i}/progress.json').get('completed',0)
                if (STAGE/f'comparison/shard_{i}/progress.json').exists() else 0 for i in range(3)]
            atomic(STAGE/'comparison_status.json',dict(status='running' if active else 'complete',
                completed=sum(counts),total=3840,families=dict(nominal=dict(completed=sum(counts),total=3840))))
        state(status,active)
        if active:time.sleep(3)


def main():
    freeze();active=[]
    if (STAGE/'results').exists():raise RuntimeError('Formal output exists; refuse implicit restart or overwrite')
    try:
        state('preflight')
        with (STAGE/'unit_tests.log').open('w',encoding='utf8') as log:
            subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-v'],cwd=SOURCE,env=ENV,
                stdout=log,stderr=subprocess.STDOUT,check=True)
        atomic(STAGE/'unit_tests_validation.json',dict(status='passed',tests=36))
        for family in FAMILIES:
            if not (STAGE/'preflight'/family/'seed_48/progress.json').exists():
                active=[launch(f'preflight_{family}','paper_v7_experiment.py',
                    ['train','--family',family,'--seed','48','--episodes','8','--validation-every','8'],out=STAGE/'preflight')]
                wait_workers(active,'preflight')
        active=[launch('preflight_validation','validate_preflight_v7.py',['--stage',str(STAGE)])]
        wait_workers(active,'preflight');assert read(STAGE/'preflight_validation.json')['status']=='passed'
        active=[launch(f'comparison_{i}','compare_paper_v7.py',['--stage',str(STAGE),'--shard',str(i),'--shards','3'],
                worker_mode='compare',family='nominal') for i in range(3)]
        wait_workers(active,'comparison')
        active=[launch('comparison_validation','summarize_comparison_v7.py',['--stage',str(STAGE)])]
        wait_workers(active,'definition_review')
        assert read(STAGE/'comparison_validation.json')['status']=='passed';verify_source()
        atomic(STAGE/'training_gate.json',dict(status='passed',allow_training=True,
            interpretation='arrival FCFS, full anticipatory task pool; documented reconstruction',sp_used_for_selection=False))
        pending=list(FAMILIES);completed=[];active=[]
        while pending or active:
            while pending and len(active)<2:
                family=pending.pop(0)
                active.append(launch(f'train_{family}','paper_v7_experiment.py',
                    ['train','--family',family,'--seed','50','--episodes','2000'],worker_mode='train',family=family))
            remaining=[]
            for w in active:
                code=w['p'].poll()
                if code is None: remaining.append(w);continue
                w['log'].close()
                if code:raise RuntimeError(f"{w['label']} failed ({code}); see log")
                verify_source()
                if w['mode']=='train':
                    remaining.append(launch(f"evaluate_{w['family']}",'paper_v7_experiment.py',
                        ['evaluate','--family',w['family'],'--seed','50'],worker_mode='evaluate',family=w['family']))
                else:completed.append(w['family'])
            active=remaining;state('running',active,completed)
            if active:time.sleep(3)
        # Export using the reviewed v6 exporter with explicit v7 paths and assertions.
        subprocess.run([sys.executable,str(ROOT/'summarize_paper_v7.py')],cwd=ROOT,env=ENV,check=True)
        verify_source();state('complete',(),completed)
    except Exception as e:
        for w in active:
            if w['p'].poll() is None:w['p'].terminate()
            w['log'].close()
        state('failed',error=str(e));raise


if __name__=='__main__':main()
