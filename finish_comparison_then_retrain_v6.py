"""Run the authorized dependency chain; never train on failed comparisons."""
from pathlib import Path
import json,subprocess,sys,time
ROOT=Path(__file__).resolve().parent;STAGE=ROOT/'experiments/paper_execution_fix_20261029'

def read(path):
    try:return json.loads(path.read_text(encoding='utf8'))
    except (FileNotFoundError,json.JSONDecodeError):return {}

def note(status,**kwargs):
    path=STAGE/'continuation_status.json';tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(status=status,updated_at=time.time(),**kwargs),ensure_ascii=False,indent=2),encoding='utf8')
    for attempt in range(50):
        try:tmp.replace(path);return
        except PermissionError:
            if attempt==49:raise
            time.sleep(.02)

def main():
    note('waiting_for_complete_comparison',training_started=False)
    try:
        while True:
            pipeline=read(STAGE/'pipeline_status.json');comparison=read(STAGE/'comparison_status.json')
            if pipeline.get('status')=='failed':raise RuntimeError(pipeline.get('error','Comparison failed'))
            if pipeline.get('status')=='definition_review' and comparison.get('status')=='complete':break
            time.sleep(5)
        note('validating_complete_comparison',training_started=False)
        subprocess.run([sys.executable,str(ROOT/'summarize_execution_comparison.py')],cwd=ROOT,check=True)
        assert read(STAGE/'comparison_validation.json')['status']=='passed'
        assert read(STAGE/'preflight_validation.json')['status']=='passed'
        assert read(STAGE/'definition_review.json')['allow_fresh_training'] is True
        note('starting_fresh_training',training_started=False,comparison_schedules=5670)
        with (STAGE/'pipeline_driver.log').open('w',encoding='utf8') as log:
            p=subprocess.Popen([sys.executable,'-u',str(ROOT/'run_paper_v6.py')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            note('fresh_training_driver_running',training_started=True,driver_pid=p.pid,comparison_schedules=5670)
            code=p.wait()
        if code:raise RuntimeError(f'Fresh training pipeline exited {code}; see pipeline_driver.log')
        note('complete',training_started=True)
    except Exception as e:
        note('failed',error=str(e),training_started=(STAGE/'results').exists());raise

if __name__=='__main__':main()
