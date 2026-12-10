import config,time
from env.shop_env import ShopEnv
from composite_pdr import generate_composite_pdrs
config.apply_paper_caliber(seat_mode='eatp')
for family in ('breakdown','rework','transport'):
 config.apply_disturbance(jnew=200,Ag=.05,JRP=.06,ddth=1.5,utilization=.9,breakdown=family=='breakdown',rework=family=='rework',transport=False)
 for ri,p in enumerate(generate_composite_pdrs()[:10]):
  e=ShopEnv(seed=63001);v=e.run_episode(p.get_action)
  print(family,ri+1,'done',e.done,'ttc',v,'reschedules',e.n_rescheduled,flush=True)
  if not e.done:raise RuntimeError('Incomplete stress test')
