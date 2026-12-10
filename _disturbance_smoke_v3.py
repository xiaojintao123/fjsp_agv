import config,time
from env.shop_env import ShopEnv
from composite_pdr import generate_composite_pdrs
config.apply_paper_caliber(seat_mode='eatp')
for family in ('breakdown','rework','transport'):
 config.apply_disturbance(jnew=20,Ag=.05,JRP=.06,breakdown=family=='breakdown',rework=family=='rework',transport=False)
 for ri,p in enumerate(generate_composite_pdrs()[:2]):
  e=ShopEnv(seed=900+ri);start=time.time();v=e.run_episode(p.get_action)
  print(family,ri,'done',e.done,'ttc',v,'time',e.current_time,'reschedules',e.n_rescheduled,'failures',e.n_breakdowns,'reworks',e.jobs_reworked,'seconds',time.time()-start,flush=True)
