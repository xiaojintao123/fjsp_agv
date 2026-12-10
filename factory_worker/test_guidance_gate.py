import copy
import unittest
from .analyze_guidance_check import check_gates


def sample():
    return [{'training_seed':s,'data_seed':d,'mode':m,'makespan_minutes':100,
             'delivery':{'deadline_violation_count':1,'weighted_tardiness_minutes':ttc,'expedite_response_minutes':100}}
            for s in (1,2,3) for d in (10,11) for m,ttc in [('PPP',100),('PWP',50),('GWP',40)]]


class GuidanceGateTests(unittest.TestCase):
    def test_no_pair_can_be_hidden_by_a_better_aggregate(self):
        rows=sample()
        for r in rows:
            if r['training_seed']==1 and r['mode']=='GWP':r['delivery']['weighted_tardiness_minutes']=110 if r['data_seed']==10 else 10
        gates=check_gates(rows,[1,2,3])
        self.assertTrue(gates['consistent_aggregate_improvement_all_seeds'])
        self.assertFalse(gates['paired_nonregression']);self.assertFalse(gates['all_behavior_gates_pass'])

    def test_gate_only_improvement_does_not_credit_guidance(self):
        rows=sample()
        for r in rows:
            if r['mode']=='GWP':r['delivery']['weighted_tardiness_minutes']=50
        gates=check_gates(rows,[1,2,3])
        self.assertTrue(gates['paired_nonregression'])
        self.assertFalse(gates['incremental_guidance_over_gate_only'])
        self.assertFalse(gates['all_behavior_gates_pass'])

    def test_all_conditions_are_needed_and_sufficient(self):
        rows=sample();self.assertTrue(check_gates(rows,[1,2,3])['all_behavior_gates_pass'])
        for r in rows:
            if r['training_seed']==3 and r['mode']=='GWP':r['delivery']['weighted_tardiness_minutes']=60
        self.assertFalse(check_gates(rows,[1,2,3])['all_behavior_gates_pass'])


if __name__=='__main__':unittest.main()
