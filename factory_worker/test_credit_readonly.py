import unittest
from .runner import torch_runtime


class CreditAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.torch=torch_runtime()

    def test_adam_proposal_matches_first_step_formula_without_mutation(self):
        from .audit_credit_readonly import adam_delta
        t=self.torch;p=t.tensor([2.]);g=t.tensor([.3]);state={}
        result=adam_delta(p,g,state,{'lr':.001,'betas':(.9,.999),'eps':1e-8})
        self.assertAlmostEqual(float(result[0]),-.001,places=7)
        self.assertEqual(float(p[0]),2.);self.assertEqual(state,{})

    def test_inherited_momentum_can_oppose_the_fresh_gradient(self):
        from .audit_credit_readonly import adam_delta
        t=self.torch;p=t.tensor([2.]);g=t.tensor([-.01])
        state={'step':t.tensor(100.),'exp_avg':t.tensor([1.]),'exp_avg_sq':t.tensor([1.])}
        before=state['exp_avg'].clone()
        result=adam_delta(p,g,state,{'lr':.001,'betas':(.9,.999),'eps':1e-8})
        self.assertLess(float(result[0]),0.)
        self.assertTrue(t.equal(before,state['exp_avg']))


if __name__=='__main__':unittest.main()
