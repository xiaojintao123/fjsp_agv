import os,sys,subprocess
from pathlib import Path
out=Path('experiments/paper_followup_20261028/smoke_v3').resolve();out.mkdir(exist_ok=True)
env=dict(os.environ,FJSP_FIG7_OUT=str(out));ps=[]
for family in ('breakdown','rework','transport'):
 log=(out/f'{family}.log').open('w');p=subprocess.Popen([sys.executable,'-u','paper_disturbance.py','train','--family',family,'--seed','49','--episodes','6'],stdout=log,stderr=subprocess.STDOUT,env=env,creationflags=subprocess.CREATE_NO_WINDOW);ps.append((family,p,log))
for f,p,l in ps:p.wait();l.close();print(f,p.returncode,flush=True)
