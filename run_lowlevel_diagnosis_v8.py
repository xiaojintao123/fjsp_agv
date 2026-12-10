"""Bounded CPU-only, inference-only diagnostic queue; never launches training."""
from pathlib import Path
import hashlib,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'experiments/lowlevel_diagnosis_20261103'
FAMILIES=('nominal','breakdown','rework','transport')
BASE=('MM','LM','ML','LL','MM_ms_off','LM_ms_off')
DRIFT=('late_task','late_machine','late_both','late_norm_only')

def read(path):return json.loads(path.read_text(encoding='utf8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def atomic(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8');os.replace(tmp,path)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    for family in FAMILIES:
        for arm in ('MM','LM','ML','LL','MM_ms_off'):
            r=read(OUT/'preflight'/family/arm/'results.json')
            assert r['status']=='complete' and r['schedules']==1
            if arm in ('MM','LL'):assert r['rows'][0]['original_endpoint_matched']
    path=OUT/'queue.json'
    assert not path.exists(),'Inspect the existing queue before restarting'
    jobs=[dict(family=f,arm=a,status='queued') for f in FAMILIES for a in BASE]
    for f in FAMILIES:
        best=read(ROOT/'experiments/paper_state_fix_20261030/results'/f/'seed_50/best/caliber.json')['BEST_EPISODE']
        if best!=2000:jobs.extend(dict(family=f,arm=a,status='queued') for a in DRIFT)
    order=('MM','LL','LM','ML','MM_ms_off','LM_ms_off')+DRIFT
    jobs.sort(key=lambda j:(order.index(j['arm']),j['family']!='transport',j['family']!='breakdown'))
    source_hash=sha(ROOT/'diagnose_lowlevel_v8.py')
    manifest=dict(status='running',jobs=jobs,concurrency=6,total_schedules=732,training_episodes_added=0,
        common_cases=27,common_grid_instance_pairs=54,raw_schedules_per_arm=78,
        repeated_transport='all five repeats, averaged per instance before means',
        no_training_or_test_selection=True,source_hash=source_hash,preflight_schedules=20,
        role_source_convention='first letter task, second machine; M=main best, L=Lei best',
        release='immediate',agv='SCTA',created=time.time())
    atomic(path,manifest)
    snapshot=OUT/'source';snapshot.mkdir(exist_ok=True)
    for name in ('diagnose_lowlevel_v8.py','run_lowlevel_diagnosis_v8.py'):
        (snapshot/name).write_bytes((ROOT/name).read_bytes())
    active=[]
    while any(j['status'] in ('queued','running') for j in jobs):
        assert sha(ROOT/'diagnose_lowlevel_v8.py')==source_hash
        while len(active)<6 and any(j['status']=='queued' for j in jobs):
            job=next(j for j in jobs if j['status']=='queued')
            log=(OUT/f'{job["family"]}_{job["arm"]}.log').open('w',encoding='utf8')
            proc=subprocess.Popen([sys.executable,'-u',str(ROOT/'diagnose_lowlevel_v8.py'),
                '--family',job['family'],'--arms',job['arm']],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            job.update(status='running',pid=proc.pid,started=time.time());active.append((job,proc,log))
        for job,proc,log in active[:]:
            code=proc.poll()
            if code is None:continue
            log.close();job.update(status='complete' if code==0 else 'failed',exit_code=code,ended=time.time())
            active.remove((job,proc,log));print(f'{job["family"]} {job["arm"]} {job["status"]}',flush=True)
        manifest['updated']=time.time();atomic(path,manifest);time.sleep(2)
    manifest['status']='complete' if all(j['status']=='complete' for j in jobs) else 'failed';atomic(path,manifest)

if __name__=='__main__':main()
