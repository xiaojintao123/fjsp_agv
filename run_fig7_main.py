"""Complete the user-selected one-model-per-family experiment."""
from pathlib import Path
import json,os,shutil,subprocess,sys,time,zipfile
ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/paper_followup_20261028'
SOURCE=STAGE/'disturbance_source_v4'
OLD=STAGE/'disturbance_source'
OUT=STAGE/'fig7_v4'
FAMILIES=('breakdown','rework','transport')

def status(data):
    p=STAGE/'fig7_main_status.tmp'
    p.write_text(json.dumps(data,indent=2),encoding='utf8')
    p.replace(STAGE/'fig7_main_status.json')

def launch(mode,family):
    source=OLD if family=='transport' else SOURCE
    dest=STAGE/('fig7_v3' if family=='transport' else 'fig7_v4')
    dest.mkdir(exist_ok=True)
    log=(dest/f'{mode}_{family}_50.log').open('w',encoding='utf8')
    args=[sys.executable,'-u',str(source/'paper_disturbance.py'),mode,'--family',family]
    args+=['--seed','50','--episodes','600'] if mode=='train' else ['--seeds','50']
    p=subprocess.Popen(args,cwd=source,env=dict(os.environ,FJSP_FIG7_OUT=str(dest)),
        stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    return dict(family=family,mode=mode,p=p,log=log)

def main():
    # Preserve v3 transport and all partial runs; freeze the corrected source separately.
    if not SOURCE.exists():
        SOURCE.mkdir()
        for f in OLD.rglob('*'):
            if f.is_file() and '__pycache__' not in f.parts:
                rel=f.relative_to(OLD);target=SOURCE/rel;target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(ROOT/rel,target)
        with zipfile.ZipFile(STAGE/'disturbance_source_v4.zip','w',zipfile.ZIP_DEFLATED) as z:
            for f in SOURCE.rglob('*'):
                if f.is_file():z.write(f,f.relative_to(SOURCE))
    transport=STAGE/'fig7_v3/transport/seed_50/progress.json'
    if json.loads(transport.read_text())['status']!='complete':raise RuntimeError('Transport not complete')
    protocol=json.loads((STAGE/'disturbance_protocol.json').read_text())
    protocol.update(unit_tests_passed=22,source_by_family={'breakdown':'disturbance_source_v4',
        'rework':'disturbance_source_v4','transport':'disturbance_source'},
        results_by_family={'breakdown':'fig7_v4','rework':'fig7_v4','transport':'fig7_v3'},
        v4_fix='Cancelled empty pickup utilization does not deduct delivery duration twice; transport never cancels tasks.')
    (STAGE/'disturbance_protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf8')
    workers=[launch('train',f) for f in FAMILIES[:2]]+[launch('evaluate','transport')]
    completed=[]
    try:
        while workers:
            active=[]
            for w in workers:
                p=w['p']
                if p.poll() is None:active.append(w);continue
                w['log'].close()
                if p.returncode:raise RuntimeError(f"{w['family']} {w['mode']} failed ({p.returncode})")
                if w['mode']=='train':active.append(launch('evaluate',w['family']))
                else:completed.append(w['family'])
            workers=active
            progress={}
            for f in FAMILIES:
                dest=STAGE/('fig7_v3' if f=='transport' else 'fig7_v4')
                hist=dest/f/'seed_50/history.jsonl'
                progress[f]=len(hist.read_text().splitlines()) if hist.exists() else 0
            status(dict(status='running',scope='one model per family',progress=progress,
                completed=completed,workers=[dict(family=w['family'],mode=w['mode'],pid=w['p'].pid) for w in workers]))
            if workers:time.sleep(10)
        status(dict(status='complete',training_episodes=1800,baseline_schedules=1500,model_schedules=150))
        print('Fig.7 main experiment complete.',flush=True)
    except Exception as e:
        status(dict(status='failed',error=str(e)))
        for w in workers:
            if w['p'].poll() is None:w['p'].terminate()
        raise

if __name__=='__main__':main()
