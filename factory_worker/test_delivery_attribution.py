import unittest
from itertools import combinations
from .analyze_delivery_diagnostic import FACTORS,marginal_attribution,replaced_mode,compare_rank


class AttributionTests(unittest.TestCase):
    def test_numerical_noise_is_not_a_paired_win(self):
        a={'makespan_minutes':100,'delivery':{'deadline_violation_count':0,'weighted_tardiness_minutes':0,'expedite_response_minutes':40}}
        b={'makespan_minutes':100+1e-12,'delivery':{'deadline_violation_count':0,'weighted_tardiness_minutes':0,'expedite_response_minutes':40}}
        self.assertEqual(compare_rank(a,b),0)
        b['delivery']['expedite_response_minutes']=41
        self.assertEqual(compare_rank(a,b),-1)

    def test_joint_interaction_is_shared_and_total_gap_closes(self):
        rows=[]
        for n in range(4):
            for subset in combinations(FACTORS,n):
                subset=set(subset)
                reduction=sum({'task':10,'wait':20,'crew':1}[f] for f in subset)
                if {'task','wait'}<=subset:reduction+=30
                cost=100-reduction
                rows.append({'mode':replaced_mode(subset),'makespan_minutes':cost,
                             'delivery':{'deadline_violation_count':cost,'weighted_tardiness_minutes':cost,
                                         'expedite_response_minutes':cost}})
        result=marginal_attribution(rows)
        for metric in ('late_orders','ttc_minutes','rush_minutes','makespan_minutes'):
            self.assertAlmostEqual(result['task'][metric],25)
            self.assertAlmostEqual(result['wait'][metric],35)
            self.assertAlmostEqual(result['crew'][metric],1)

    def test_harmful_intervention_keeps_negative_sign(self):
        rows=[]
        for n in range(4):
            for subset in combinations(FACTORS,n):
                cost=100+5*('crew' in subset)
                rows.append({'mode':replaced_mode(subset),'makespan_minutes':cost,
                             'delivery':{'deadline_violation_count':cost,'weighted_tardiness_minutes':cost,
                                         'expedite_response_minutes':cost}})
        self.assertAlmostEqual(marginal_attribution(rows)['crew']['ttc_minutes'],-5)


if __name__=='__main__':unittest.main()
