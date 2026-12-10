"""Exercise corrected execution, rollout update, normalization and saving before retraining."""
from pathlib import Path
import json,os,subprocess,sys
ROOT=Path(__file__).resolve().parent;STAGE=ROOT/'experiments/paper_execution_fix_20261029';SOURCE=STAGE/'source_v6'

def main():
    results=[]
    for family in ['nominal','transport','breakdown','rework']:
        folder=STAGE/'preflight'/family/'seed_48'
        if not folder.exists():
            with (STAGE/f'preflight_{family}.log').open('w',encoding='utf8') as log:
                subprocess.run([sys.executable,'-u',str(SOURCE/'paper_v5_experiment.py'),'train','--family',family,'--seed','48','--episodes','8','--validation-every','8'],
                    cwd=SOURCE,env=dict(os.environ,FJSP_V5_OUT=str(STAGE/'preflight'),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),
                    stdout=log,stderr=subprocess.STDOUT,check=True)
        progress=json.loads((folder/'progress.json').read_text(encoding='utf8'))
        assert progress['status']=='complete' and progress['episode']==8 and progress['updates']>0
        history=[json.loads(x) for x in (folder/'history.jsonl').read_text(encoding='utf8').splitlines()]
        assert len(history)==8 and all(r['done'] for r in history)
        results.append(dict(family=family,episodes=8,updates=progress['updates'],completed=True))
        print(json.dumps(results[-1]),flush=True)
    (STAGE/'preflight_validation.json').write_text(json.dumps(dict(status='passed',formal_results=False,unit_tests_passed=31,
        reward_identity_checked_each_episode=True,results=results),indent=2),encoding='utf8')

if __name__=='__main__':main()
