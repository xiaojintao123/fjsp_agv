"""Wait for reward ablation, then train and evaluate frozen Fig.7 source."""
from pathlib import Path
import json,os,sys,subprocess,time
ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/paper_followup_20261028'
SOURCE=STAGE/'disturbance_source'
OUT=STAGE/'fig7_v3'
OUT.mkdir(exist_ok=True)
FAMILIES=('breakdown','rework','transport')
env=dict(os.environ,FJSP_FIG7_OUT=str(OUT))

def status(data):
    tmp=OUT/'pipeline_status.tmp';tmp.write_text(json.dumps(data,indent=2),encoding='utf8');tmp.replace(OUT/'pipeline_status.json')

while True:
    p=STAGE/'nominal_status.json'
    if p.exists() and json.loads(p.read_text())['status']=='complete':break
    status(dict(status='waiting_for_reward_ablation'));time.sleep(10)
pending=[(family,seed) for seed in (50,) for family in FAMILIES]
running=[]
while pending or running:
    while pending and len(running)<3:
        family,seed=pending.pop(0);log=(OUT/f'train_{family}_{seed}.log').open('w',encoding='utf8')
        p=subprocess.Popen([sys.executable,'-u',str(SOURCE/'paper_disturbance.py'),'train','--family',family,
                            '--seed',str(seed),'--episodes','600'],cwd=SOURCE,env=env,stdout=log,stderr=subprocess.STDOUT,
                            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        running.append((family,seed,p,log));print(f'Started {family} seed={seed}',flush=True)
    active=[]
    for family,seed,p,log in running:
        if p.poll() is None:active.append((family,seed,p,log))
        else:
            log.close()
            if p.returncode:
                status(dict(status='failed',family=family,seed=seed));raise RuntimeError('Training failed')
    running=active
    status(dict(status='training',pending=len(pending),running=[dict(family=f,seed=s,pid=p.pid) for f,s,p,_ in running]))
    time.sleep(10)
workers=[];status(dict(status='evaluating'))
for family in FAMILIES:
    log=(OUT/f'evaluate_{family}.log').open('w',encoding='utf8')
    p=subprocess.Popen([sys.executable,'-u',str(SOURCE/'paper_disturbance.py'),'evaluate','--family',family,'--seeds','50'],
                       cwd=SOURCE,env=env,stdout=log,stderr=subprocess.STDOUT,
                       creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));workers.append((family,p,log))
for family,p,log in workers:
    p.wait();log.close()
    if p.returncode:status(dict(status='failed',family=family,stage='evaluation'));raise RuntimeError('Evaluation failed')
status(dict(status='complete'));print('Fig.7 training and evaluations complete.',flush=True)
