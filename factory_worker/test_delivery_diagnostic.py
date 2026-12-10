import unittest
from .runner import torch_runtime
from .order_environment import WAIT


class FakeEnv:
    t=0;busy_workers=set()
    operations={'a':{'order_id':'early','family':'A'},'b':{'order_id':'late','family':'B'}}
    specs={'early':{'due_minutes':10,'urgent':False},'late':{'due_minutes':20,'urgent':False}}
    worker_load={'slow':0,'fast':0}
    def action_ids(self):return ['a','b',WAIT]
    def global_features(self):return [0.0]*22
    def task_features(self,ids):return [[0.0]*20 for _ in ids]
    def crew_options_for_action(self,oid):return [('slow',),('fast',)]
    def crew_features_for_action(self,oid,options):return [[0.0]*12 for _ in options]
    def processing_duration(self,oid,c):return 2 if c==('slow',) else 1


class FakePolicy:
    def __init__(self,wait=False):self.wait=wait;self.conditional_tasks=[]
    def _distributions(self,g,t,c,task_index=None):
        import torch
        from torch.distributions import Categorical
        td=Categorical(logits=torch.tensor([0.,1.,2. if self.wait else -1.]))
        if task_index is None:return td
        self.conditional_tasks.append(task_index)
        return td,Categorical(logits=torch.tensor([1.,0.]))


class DiagnosticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch_runtime()

    def test_policy_wait_gate_is_independent_of_task_replacement(self):
        from .diagnose_delivery import choose
        for mode in ('PPP','PPF','EPP','EPF'):
            oid,crew,record=choose(FakeEnv(),FakePolicy(wait=True),mode)
            self.assertEqual(oid,WAIT);self.assertEqual(crew,())
            self.assertTrue(record['executed_wait'])

    def test_disabling_voluntary_wait_preserves_selected_nonwait_rank(self):
        from .diagnose_delivery import choose
        policy=FakePolicy(wait=True)
        self.assertEqual(choose(FakeEnv(),policy,'PWP')[0],'b')
        self.assertEqual(choose(FakeEnv(),policy,'EWP')[0],'a')

    def test_conditional_worker_is_evaluated_for_forced_edd_task(self):
        from .diagnose_delivery import choose
        policy=FakePolicy()
        oid,crew,_=choose(FakeEnv(),policy,'EWP')
        self.assertEqual(oid,'a');self.assertEqual(policy.conditional_tasks,[0])
        self.assertEqual(crew,('slow',))

    def test_fastest_crew_replacement_leaves_task_rank_unchanged(self):
        from .diagnose_delivery import choose
        oid,crew,record=choose(FakeEnv(),FakePolicy(),'PWF')
        self.assertEqual(oid,'b');self.assertEqual(crew,('fast',))
        self.assertEqual(record['duration_excess'],0)

    def test_full_policy_matches_original_joint_decision(self):
        from .diagnose_delivery import choose
        self.assertEqual(choose(FakeEnv(),FakePolicy(),'PPP')[:2],('b',('slow',)))


if __name__=='__main__':unittest.main()
