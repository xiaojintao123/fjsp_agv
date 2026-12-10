"""Documented paper definitions, independent of whether their results look close."""
import random
import config

FAMILIES=('transport','nominal','breakdown','rework')

def configure(family,case):
    if family not in FAMILIES:raise ValueError(family)
    config.apply_paper_caliber(seat_mode='eatp',ready_only=False,require_ready=False)
    config.CR_REMAINING_MODE='processing_reference6'
    config.EATP_INDEX_MODE='literal_eq6'
    config.FUZZY_SCOPE='task'
    config.TRANSPORT_FORECAST_MODE='nominal'
    config.EVALUATION_FUZZY_SEED=None
    config.apply_disturbance(jnew=case['jnew'],ddth=case.get('DDTH',1.5),
        utilization=case.get('U',.9),Ag=case.get('Ag',.025),JRP=case.get('JRP',.03),
        breakdown=family=='breakdown',rework=family=='rework',transport=False)
    # Disable forecast-time perturbation; only actual task execution can vary.
    config.MAPPO_FUZZY_AMP=.1 if family=='transport' else 0.0
    config.MAPPO_FUZZY_PROB=.1

def test_cases(family):
    if family=='nominal':
        return [dict(jnew=j,DDTH=d,U=u) for j in (100,150,200) for d in (1.5,2.) for u in (.9,.95)]
    if family=='breakdown':return [dict(jnew=j,Ag=a) for a in (.025,.05) for j in (100,150,200)]
    if family=='rework':return [dict(jnew=j,JRP=p) for p in (.03,.06) for j in (100,150,200)]
    return [dict(jnew=j) for j in (100,150,200)]

class ProblemCycle:
    """Algorithm 3 line 28: PROB changes after an MUC update, not each episode."""
    def __init__(self,family,seed):
        self.family=family;self.rng=random.Random(seed+30000);self.seed=seed;self.index=-1
        self.after_update()

    def after_update(self):
        self.index+=1
        self.problem_seed=700000+self.seed*10000+self.index
        self.case=dict(jnew=self.rng.randint(100,200),DDTH=self.rng.choice((1.5,2.)),U=self.rng.choice((.9,.95)))
        if self.family=='breakdown':self.case['Ag']=self.rng.choice((.025,.05))
        if self.family=='rework':self.case['JRP']=self.rng.choice((.03,.06))
        return self.case
