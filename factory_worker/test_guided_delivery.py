import unittest
from .runner import torch_runtime
from .order_environment import WAIT


class Env:
    t=0;busy_workers=set()
    operations={'a':{'order_id':'early','family':'A'},'b':{'order_id':'late','family':'B'},'c':{'order_id':'early','family':'C'}}
    specs={'early':{'due_minutes':10,'urgent':False},'late':{'due_minutes':20,'urgent':False}}
    worker_load={'x':0,'y':0}
    def action_ids(self):return ['a','b','c',WAIT]
    def global_features(self):return [0.0]*22
    def task_features(self,ids):return [[0.0]*20 for _ in ids]
    def crew_options_for_action(self,oid):return [('x',),('y',)]
    def crew_features_for_action(self,oid,options):return [[0.0]*12 for _ in options]
    def processing_duration(self,oid,crew):return 1 if crew==('x',) else 2


class Policy:
    def __init__(self,wait=False):self.wait=wait;self.tasks=[]
    def _distributions(self,g,t,c,task_index=None):
        import torch
        from torch.distributions import Categorical
        td=Categorical(logits=torch.tensor([0.,2.,1.,3. if self.wait else -1.]))
        if task_index is None:return td
        self.tasks.append(task_index)
        return td,Categorical(logits=torch.tensor([0.,1.]))


class GuidedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch_runtime()

    def test_guide_keeps_actor_within_earliest_order(self):
        from .guided_delivery import choose_guided
        policy=Policy();oid,crew,entry=choose_guided(Env(),policy,'GWP')
        self.assertEqual(oid,'c')  # raw actor chooses b, full EDD chooses a
        self.assertEqual(crew,('y',));self.assertEqual(policy.tasks,[2])
        self.assertTrue(entry['guide_changes_learned_task'])
        self.assertTrue(entry['guided_differs_from_full_edd'])

    def test_wait_gate_separates_guidance_from_voluntary_wait(self):
        from .guided_delivery import choose_guided
        self.assertEqual(choose_guided(Env(),Policy(wait=True),'GPP')[0],WAIT)
        self.assertEqual(choose_guided(Env(),Policy(wait=True),'GWP')[0],'c')

    def test_no_guide_matches_original_rank_with_gate_closed(self):
        from .guided_delivery import choose_guided
        self.assertEqual(choose_guided(Env(),Policy(wait=True),'PWP')[0],'b')

    def test_equal_due_orders_remain_eligible_for_actor(self):
        from copy import deepcopy
        from .guided_delivery import choose_guided
        env=Env();env.specs=deepcopy(env.specs);env.specs['late']['due_minutes']=10
        self.assertEqual(choose_guided(env,Policy(),'GWP')[0],'b')


if __name__=='__main__':unittest.main()
