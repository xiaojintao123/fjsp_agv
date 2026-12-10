"""Isolated machine decoder repair API; all original v8 artifacts are read-only."""
from pathlib import Path
import copy,hashlib,json,os,sys
ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/reference_optimization_20261103'
SOURCE=STAGE/'source_v10'
V8=ROOT/'experiments/paper_state_fix_20261030'
sys.path.insert(0,str(SOURCE))
os.environ['FJSP_V8_OUT']=str(STAGE/'unused_training')
import numpy as np
import torch
import paper_v8_experiment as runner
import config,train_mappo as tm,agent.state_action as sa
from env.shop_env import ShopEnv
from paper_v8_protocol import configure,ProblemCycle
from paper_v5_protocol import test_cases
from _eval_kit import load_agents,verify_checkpoint_bundle
for _module in (runner,config,tm,sa,sys.modules['_eval_kit'],sys.modules['paper_v5_protocol'],sys.modules['paper_v8_protocol']):
    if not Path(_module.__file__).resolve().is_relative_to(SOURCE.resolve()):
        raise ImportError(f'Repair source isolation failed: {_module.__name__}: {_module.__file__}')
VARIANTS=('baseline','reference_relu','reference_tanh','reference_explore')
ex=runner.ex

def read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def atomic(path,value):ex.atomic(path,value)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def verify():
    for rel,value in read(V8/'source_v8_hashes.json').items():assert sha(V8/'source_v8'/rel)==value,rel
    for rel,value in read(ROOT/'experiments/v8_followup_20261102/comparison_manifest.json')['files'].items():assert sha(ROOT/rel)==value,rel
    protected=ROOT/'experiments/machine_decoder_fix_20261103'
    for rel,value in read(protected/'source_v9_hashes.json').items():assert sha(protected/'source_v9'/rel)==value,rel
    manifest=STAGE/'source_v10_hashes.json'
    if manifest.exists():
        for rel,value in read(manifest).items():assert sha(SOURCE/rel)==value,rel
    implementation=STAGE/'implementation_hashes.json'
    if implementation.exists():
        for rel,value in read(implementation).items():assert sha(ROOT/rel)==value,rel

def prepare(variant='baseline',agents=None):
    if variant not in VARIANTS:raise ValueError(variant)
    ex.prepare()
    config.OPT_PROFILE=variant
    config.MACHINE_TIE_POLICY='learned_pdr' if variant=='reference_explore' else 'first'
    config.MACHINE_MEAN_L2_CAP=1. if variant=='reference_explore' else 0.
    config.MACHINE_ORTHOGONAL=variant!='baseline'
    config.MACHINE_ACTIVATION='tanh' if variant=='reference_tanh' else 'relu'
    config.MACHINE_ADAM_EPS=1e-8 if variant=='baseline' else 1e-5
    config.MACHINE_ACTIVE_ADV_NORM=variant!='baseline'
    config.IMPLEMENTATION_REVISION='reference_screen_v10'
    if agents:
        for role,a in agents.items():
            a.actor.mean_l2_cap=config.MACHINE_MEAN_L2_CAP if role=='machine' else 0.
    return dict(VARIANT=variant,OPT_PROFILE=variant,
        MACHINE_TIE_POLICY=config.MACHINE_TIE_POLICY,MACHINE_MEAN_L2_CAP=config.MACHINE_MEAN_L2_CAP,
        MACHINE_ORTHOGONAL=config.MACHINE_ORTHOGONAL,MACHINE_ACTIVATION=config.MACHINE_ACTIVATION,
        MACHINE_ADAM_EPS=config.MACHINE_ADAM_EPS,MACHINE_ACTIVE_ADV_NORM=config.MACHINE_ACTIVE_ADV_NORM,
        IMPLEMENTATION_REVISION=config.IMPLEMENTATION_REVISION,
        REFERENCE_COMMIT='de66d7a4b23fac2513f56f96f73b3f5cb96695ac',
        EXPLORATION_EXTENSION=variant=='reference_explore',SOURCE_HASH=ex.core_hash())

def validation_cases(family):
    return [dict(jnew=j,DDTH=1.5,U=.9) for j in (100,150,200)] if family=='nominal' else test_cases(family)

def load_model(folder,variant=None):
    saved_profile=read(Path(folder)/'caliber.json').get('OPT_PROFILE','baseline')
    if variant is not None and variant!=saved_profile:
        raise ValueError('Initialization/activation profiles require fresh training; checkpoint relabeling is forbidden')
    prepare('baseline');agents,_=load_agents(str(folder))
    for role,a in agents.items():
        a.critic.load_state_dict(torch.load(Path(folder)/f'{role}_critic.pth',map_location='cpu',weights_only=True))
        saved=torch.load(Path(folder)/f'{role}_training.pth',map_location='cpu',weights_only=False)
        a.popart.rms.__dict__.update(saved['popart']);a.noise=saved['noise']
    if variant is not None:prepare(variant,agents)
    return agents

def static_job(job):
    return [job.arrival_time,job.due_date,job.weight,
        [{k:v for k,v in op.items() if k!='machine_id'} for op in job.operations]]

class CheckedEnv(ShopEnv):
    last=None
    def reset(self):
        result=super().reset();CheckedEnv.last=self
        self.initial={j.job_id:copy.deepcopy(static_job(j)) for j in list(self.jobs)+list(self.future_jobs)}
        self.machine_choices=0;self.machine_ties=0;self.tie_choices_changed=0
        return result

ORIGINAL_ACT=tm.PPOAgent.act
def traced_act(self,state,feats,deterministic=False,mask=None,critic_state=None):
    result=ORIGINAL_ACT(self,state,feats,deterministic,mask,critic_state)
    env=CheckedEnv.last
    if self.name=='machine' and env is not None:
        raw=torch.as_tensor(result[0]).unsqueeze(0);f,m=self._feats_tensor(feats,mask)
        with torch.no_grad():scores=tm.candidate_logits('machine',raw,f,m,1.)[0]
        env.machine_choices+=1
        env.machine_ties+=int(torch.sum(scores==scores.max())>1)
        env.tie_choices_changed+=int(result[1]!=int(scores.argmax().item()))
        assert bool(m[0,result[1]]>0) and bool(scores[result[1]]==scores.max())
    return result

def checked_episode(agents,family,case,seed,training=False,collect=False,repeat=0):
    configure(family,case);config.EVALUATION_FUZZY_SEED=seed+1000000*repeat
    sa.set_norm_training(training)
    before=copy.deepcopy(sa.state_norm_state_dict()) if not training else None
    tm.ShopEnv=CheckedEnv;tm.PPOAgent.act=traced_act
    try:r=tm.collect_episode(agents['task'],agents['machine'],agents['agv'],seed=seed,training=training,collect=collect)
    finally:tm.PPOAgent.act=ORIGINAL_ACT;tm.ShopEnv=ShopEnv
    env=CheckedEnv.last
    assert env.done and len(env.jobs)==len(env.initial) and all(j.completed and j.location=='finished' for j in env.jobs)
    assert all(static_job(j)==env.initial[j.job_id] for j in env.jobs)
    cost=sum(j.weight*max(0.,j.completion_time-j.due_date) for j in env.jobs)
    np.testing.assert_allclose(cost,r[0],rtol=0,atol=1e-7)
    np.testing.assert_allclose(r[-1]['reward_total'],r[-1]['reward_expected'],rtol=1e-8,atol=1e-5)
    if before is not None:
        after=sa.state_norm_state_dict();assert before.keys()==after.keys()
        for role in before:
            for key,value in before[role].items():np.testing.assert_array_equal(value,after[role][key])
    r[-1].update(machine_choices=env.machine_choices,machine_ties=env.machine_ties,
        tie_choices_changed=env.tie_choices_changed,independent_ttc=cost,original_instance_preserved=True)
    return r

def validation(family,variant):
    if variant!='baseline':
        raise ValueError('Reference training profiles cannot be evaluated by relabeling old weights')
    verify();folder=V8/'results'/family/'seed_50/best'
    agents=load_model(folder,variant);contract=prepare(variant,agents)
    rows=[]
    dest=STAGE/'validation'/family/variant;dest.mkdir(parents=True,exist_ok=True)
    protocol=dict(**contract,family=family,cases=validation_cases(family),seeds=list(range(61000,61005)),
        selection='original fixed validation only; no test evaluation or checkpoint selection',
        original_checkpoint={p.name:sha(p) for p in folder.iterdir() if p.is_file()},
        training_episodes_added=0,transport_repetitions=1)
    if (dest/'protocol.json').exists():assert read(dest/'protocol.json')==protocol
    else:atomic(dest/'protocol.json',protocol)
    for ci,case in enumerate(protocol['cases']):
        for seed in protocol['seeds']:
            path=dest/f'case_{ci:02d}_seed_{seed}.json'
            if path.exists():row=read(path)
            else:
                r=checked_episode(agents,family,case,seed)
                row=dict(case=case,case_index=ci,seed=seed,ttc=r[0],done=r[-1]['done'],
                    independent_ttc=r[-1]['independent_ttc'],original_instance_preserved=True,
                    machine_choices=r[-1]['machine_choices'],machine_ties=r[-1]['machine_ties'],
                    tie_choices_changed=r[-1]['tie_choices_changed'])
                atomic(path,row)
            rows.append(row)
            atomic(dest/'progress.json',dict(status='running',completed=len(rows),total=len(protocol['cases'])*5))
        print(f'{family} {variant} validation case {ci+1}/{len(protocol["cases"])}',flush=True)
    mean=float(np.mean([r['ttc'] for r in rows]))
    if variant=='baseline':
        expected=read(V8/'results'/family/'seed_50/progress.json')['best_validation_ttc']
        np.testing.assert_allclose(mean,expected,rtol=0,atol=1e-7)
    verify();atomic(dest/'results.json',dict(status='complete',mean_ttc=mean,rows=rows,schedules=len(rows),protocol=protocol))
    atomic(dest/'progress.json',dict(status='complete',completed=len(rows),total=len(rows)))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['validate','verify'])
    p.add_argument('--family',choices=['nominal','breakdown','rework','transport'],default='nominal')
    p.add_argument('--variant',choices=VARIANTS,default='baseline');a=p.parse_args()
    if a.mode=='validate':validation(a.family,a.variant)
    else:verify();print('Source hashes verified')
