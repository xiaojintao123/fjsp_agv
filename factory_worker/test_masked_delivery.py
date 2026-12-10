from dataclasses import replace
from copy import deepcopy
import unittest
from .runner import torch_runtime
from .test_guided_delivery import Env


class MaskedDeliveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.torch=torch_runtime()

    def model(self,zero=False):
        from .policy import WorkerCooperativePolicy
        self.torch.manual_seed(906)
        model=WorkerCooperativePolicy(20,12,22)
        if zero:
            for p in model.parameters():p.data.zero_()
        return model

    def test_original_sampling_preserves_rng_and_decisions(self):
        from .masked_delivery import sample_masked
        from .delivery_learning import act_joint
        model=self.model();state=self.torch.get_rng_state()
        old=act_joint(model,Env())
        self.torch.set_rng_state(state);new=sample_masked(model,Env(),version='original')
        self.assertEqual((old.task_id,old.worker_ids),(new.task_id,new.worker_ids))
        self.assertEqual(old.old_log_probability,new.old_log_probability)

    def test_sampling_never_executes_late_order_or_wait(self):
        from .masked_delivery import sample_masked
        model=self.model(zero=True);seen=set()
        for _ in range(50):
            d=sample_masked(model,Env(),version='guided_gate')
            self.assertEqual(d.task_mask,(True,False,True,False));seen.add(d.task_id)
            self.assertTrue(d.task_mask[d.task_index]);self.assertEqual(d.worker_ids,d.crew_ids[d.crew_index])
        self.assertEqual(seen,{'a','c'})

    def test_mixed_padding_replays_both_roles_and_joint_probability(self):
        from .masked_delivery import sample_masked
        from .delivery_learning import update_joint
        model=self.model();env=Env()
        a=sample_masked(model,env,version='guided_gate')
        env.action_ids=lambda:['b','c','__WAIT__']
        b=sample_masked(model,env,version='guided_gate')
        stats=update_joint(model,None,[a,b],[0,0],epochs=0,minibatch=2)
        for role in ('probability_replay_error','task_probability_replay_error','crew_probability_replay_error'):
            self.assertLessEqual(stats[role],3e-6)

    def test_replay_uses_snapshot_when_environment_changes(self):
        from .masked_delivery import sample_masked
        model=self.model();env=Env();env.specs=deepcopy(env.specs)
        d=sample_masked(model,env,version='guided_gate');before=float(model.evaluate(d)[0])
        env.specs['late']['due_minutes']=-100;env.action_ids=lambda:[]
        after=float(model.evaluate(d)[0]);self.assertEqual(before,after)
        self.assertAlmostEqual(after,d.old_log_probability,places=6)

    def test_invalid_executed_mask_is_rejected_before_any_update(self):
        from .masked_delivery import sample_masked
        from .delivery_learning import update_joint
        model=self.model();d=sample_masked(model,Env(),version='guided_gate')
        mask=list(d.task_mask);mask[d.task_index]=False
        with self.assertRaises(ValueError):update_joint(model,None,[replace(d,task_mask=tuple(mask))],[0],epochs=0)

    def test_separate_role_checks_catch_cancelling_probability_errors(self):
        from .masked_delivery import sample_masked
        from .delivery_learning import update_joint
        model=self.model();d=sample_masked(model,Env(),version='guided_gate')
        changed=replace(d,old_task_log_probability=d.old_task_log_probability+.1,
                        old_crew_log_probability=d.old_crew_log_probability-.1)
        with self.assertRaisesRegex(RuntimeError,'task probability'):update_joint(model,None,[changed],[0],epochs=0)

    def test_forbidden_feature_changes_cannot_change_legal_probability(self):
        from .masked_delivery import sample_masked
        from .delivery_learning import update_joint
        model=self.model();d=sample_masked(model,Env(),version='guided_gate')
        features=deepcopy(d.task_features)
        for i,allowed in enumerate(d.task_mask):
            if not allowed:features[i]=[100.0]*20
        modified=replace(d,task_features=features)
        self.assertAlmostEqual(float(model.evaluate(d)[0]),float(model.evaluate(modified)[0]),places=6)
        self.assertLessEqual(update_joint(model,None,[modified],[0],epochs=0)['probability_replay_error'],3e-6)

    def test_single_legal_task_has_zero_log_probability(self):
        from .masked_delivery import sample_masked
        env=Env();env.action_ids=lambda:['a','b','__WAIT__']
        d=sample_masked(self.model(),env,version='guided_gate')
        self.assertEqual(d.task_id,'a');self.assertEqual(d.old_task_log_probability,0.0)

    def test_deterministic_ties_keep_validated_full_candidate_order(self):
        from .masked_delivery import sample_masked,eligibility
        from .guided_delivery import choose_guided
        torch=self.torch;model=self.model()
        class Scores(torch.nn.Module):
            def forward(self,x):return x[:,:1]
        model.task_actor=Scores();env=Env()
        env.task_features=lambda ids:[[{'a':0.,'b':10.,'c':1e-7,'__WAIT__':-1.}[k]]+[0.]*19 for k in ids]
        ids=env.action_ids();g=torch.tensor(env.global_features());t=torch.tensor(env.task_features(ids))
        full=model._distributions(g,t,None);masked=model._distributions(g,t,None,task_mask=eligibility(env,ids,'guided_gate'))
        self.assertEqual(float(full.logits[0]),float(full.logits[2]))
        self.assertGreater(float(masked.logits[2]),float(masked.logits[0]))
        reference=choose_guided(env,model,'GWP')[0]
        self.assertEqual(sample_masked(model,env,True,'guided_gate').task_id,reference)


if __name__=='__main__':unittest.main()
