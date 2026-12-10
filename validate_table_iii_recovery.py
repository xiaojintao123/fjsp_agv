"""Compare frozen training against stop/restart, including an MUC update and validation."""
from pathlib import Path
import json,os,subprocess,sys
ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/table_iii_v8_20261031'
OUT=STAGE/'recovery_validation'
ENV=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MAPPO_STRICT='1')
def run(label,args):
    with (OUT/f'{label}.log').open('w',encoding='utf8') as stream:
        subprocess.run([sys.executable,*args],cwd=ROOT,env=ENV,stdout=stream,stderr=subprocess.STDOUT,check=True)
def main():
    OUT.mkdir(exist_ok=False)
    code="import pathlib,table_iii_v8 as w; w.ex.OUT=pathlib.Path('experiments/table_iii_v8_20261031/recovery_validation/reference'); w.ex.train('nominal',48,8,8)"
    run('reference',['-c',code])
    args=['-u','table_iii_recoverable_train.py','--seed','48','--out',str(OUT/'resumed'),'--episodes','8','--validation-every','8']
    run('first_four',[*args,'--stop-after','4'])
    # A stale append after the committed snapshot must be discarded on recovery.
    dest=OUT/'resumed/nominal/seed_48'
    with (dest/'history.jsonl').open('a') as stream:stream.write('{"episode":5,"uncommitted":true}\n')
    run('resume',args)
    import torch,numpy as np
    def read(p):return json.loads(p.read_text(encoding='utf8'))
    def rows(p):return [json.loads(l) for l in p.read_text().splitlines()]
    reference=OUT/'reference/nominal/seed_48'
    h1=rows(reference/'history.jsonl');h2=rows(dest/'history.jsonl')
    assert len(h1)==len(h2)==8
    for a,b in zip(h1,h2):
        assert {k:v for k,v in a.items() if k!='seconds'}=={k:v for k,v in b.items() if k!='seconds'}
    assert rows(reference/'validation.jsonl')==rows(dest/'validation.jsonl')
    changed=[]
    for role in ('task','machine','agv'):
        for kind in ('actor','critic'):
            a=torch.load(reference/f'last/{role}_{kind}.pth',map_location='cpu',weights_only=True)
            b=torch.load(dest/f'last/{role}_{kind}.pth',map_location='cpu',weights_only=True)
            assert all(torch.equal(a[k],b[k]) for k in a)
            changed.append(role+'_'+kind)
    a=torch.load(reference/'last/state_norm.pth',weights_only=False)
    b=torch.load(dest/'last/state_norm.pth',weights_only=False)
    assert a['dims']==b['dims']
    for role in a['norm']:
        for k in a['norm'][role]:np.testing.assert_array_equal(a['norm'][role][k],b['norm'][role][k])
    progress=read(dest/'progress.json');assert progress['updates']>0
    result=dict(status='passed',episodes=8,interrupted_after=4,updates=progress['updates'],
        histories_equal_ignoring_wall_time=True,validation_equal=True,network_parameters_bitwise_equal=changed,
        state_normalization_equal=True,uncommitted_log_tail_removed=True,
        scope='Original frozen trainer vs full-runtime recovery; cache accumulation, MUC update, validation covered')
    (STAGE/'recovery_equivalence_validation.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result))
if __name__=='__main__':main()
