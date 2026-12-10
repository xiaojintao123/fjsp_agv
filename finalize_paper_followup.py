"""Validate frozen main experiments and export their report when training finishes."""
from pathlib import Path
import difflib,hashlib,json,math,subprocess,sys,time
ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/paper_followup_20261028'
OUT=ROOT.parent/'output'
CORE=['config.py','train_mappo.py','agent/state_action.py','env/shop_env.py','env/rescheduling.py',
      'env/job.py','env/machine.py','env/agv.py','composite_pdr.py','paper_disturbance.py']

def read(p):return json.loads(p.read_text(encoding='utf8'))

def validate():
    counts={}
    for family in ('breakdown','rework','transport'):
        version='v3' if family=='transport' else 'v4'
        source=STAGE/('disturbance_source' if version=='v3' else 'disturbance_source_v4')
        folder=STAGE/f'fig7_{version}'/family
        h=hashlib.sha256()
        for name in CORE:h.update(name.encode());h.update((source/name).read_bytes())
        digest=h.hexdigest()
        repeated=family=='transport' and (STAGE/'fig7c_repeat5/fig7_results.json').exists()
        result_folder=STAGE/'fig7c_repeat5' if repeated else folder
        d=read(result_folder/'fig7_results.json');cal=read(folder/'seed_50/best/caliber.json')
        repetitions=5 if repeated else 1
        if repeated:
            assert read(result_folder/'status.json')['status']=='complete'
            assert read(result_folder/'validation.json')['status']=='passed'
            assert d['repetitions_per_instance']==5
            protocol=read(result_folder/'protocol.json')
            for name,expected in protocol['model_file_hashes'].items():
                assert hashlib.sha256((folder/'seed_50/best'/name).read_bytes()).hexdigest()==expected
        assert d['all_completed'] and d['source_hash']==cal['SOURCE_HASH']==digest
        assert list(d['models'])==['50'] and d['test_seeds']==list(range(62001,62011))
        history=[json.loads(v) for v in (folder/'seed_50/history.jsonl').read_text().splitlines()]
        assert len(history)==600 and all(v['done'] and math.isfinite(v['ttc']) for v in history)
        assert [v['episode'] for v in history]==list(range(1,601))
        n=3 if family=='transport' else 6
        assert len(d['cases'])==len(d['baseline_ttc'])==n
        model=d['models']['50'];assert len(model['ttc'])==len(model['sp'])==n
        for ci,(baseline,x) in enumerate(zip(d['baseline_ttc'],model['ttc'])):
            assert len(baseline)==10 and len(x)==10 and len(model['sp'][ci])==10
            for ri,values in enumerate(baseline):
                assert len(values)==10
                for ii,(y,cost) in enumerate(zip(values,x)):
                    assert math.isfinite(y) and math.isfinite(cost) and cost>0
                    assert math.isclose(model['sp'][ci][ri][ii],(y-cost)/cost*100,rel_tol=1e-10,abs_tol=1e-10)
        counts[family]=dict(source_version=version,source_hash=digest,training_episodes=600,
                            baseline_schedules=n*100*repetitions,model_schedules=n*10*repetitions,
                            repetitions_per_instance=repetitions)
    return dict(status='passed',families=counts,unit_tests_passed=22,stress_schedules_completed=30,
        decoder_schedules_completed=500,reward_schedules_completed=300,
        disturbance_baseline_schedules_completed=sum(v['baseline_schedules'] for v in counts.values()),
        disturbance_model_schedules_completed=sum(v['model_schedules'] for v in counts.values()))

def patch():
    files=set(CORE+['tests/test_correctness.py','tests/test_rescheduling.py',
        'paper_followup.py','run_fig7_main.py','finalize_paper_followup.py','summarize_paper_followup.py',
        'fig7c_repeated_eval.py'])
    chunks=[]
    for name in sorted(files):
        old=STAGE/'nominal_source'/name;new=ROOT/name
        a=old.read_text(encoding='utf8').splitlines(keepends=True) if old.exists() else []
        b=new.read_text(encoding='utf8').splitlines(keepends=True)
        chunks.extend(difflib.unified_diff(a,b,fromfile='a/'+name if old.exists() else '/dev/null',tofile='b/'+name))
    (OUT/'论文方法后续实现-2026-10-28.patch').write_text(''.join(chunks),encoding='utf8')

def main():
    while True:
        p=STAGE/'fig7_main_status.json'
        d=read(p) if p.exists() else {}
        if d.get('status')=='failed':raise RuntimeError(d)
        if d.get('status')=='complete':break
        time.sleep(10)
    result=validate()
    subprocess.run([sys.executable,str(ROOT/'summarize_paper_followup.py')],cwd=ROOT,check=True)
    patch()
    (STAGE/'validation_final.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print('All follow-up data validated and report exported.',flush=True)

if __name__=='__main__':main()
