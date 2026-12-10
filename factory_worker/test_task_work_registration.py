import unittest
from .prepare_task_work_paired import split_specs, physical_fingerprint, select_validation


class TaskWorkRegistrationTests(unittest.TestCase):
    def test_budget_splits_profiles_and_actual_releases_are_distinct(self):
        profiles,cases=split_specs()
        self.assertEqual({k:len(v) for k,v in cases.items()},{'train':30,'validation':8,'test':24})
        all_profiles=[p for v in profiles.values() for p in v]
        self.assertEqual(len({p['profile_seed'] for p in all_profiles}),25)
        self.assertEqual(len({p['urgent_release_minutes'] for p in all_profiles}),25)
        self.assertEqual(len({c['data_seed'] for v in cases.values() for c in v}),62)
        self.assertTrue(all(c['normal_order_quantity']==1 for c in cases['train']+cases['validation']))
        self.assertEqual(sum(c['normal_order_quantity']==2 for c in cases['test']),8)

    def test_train_case_order_is_frozen_and_each_profile_paired(self):
        p,a=split_specs();_,b=split_specs();self.assertEqual(a,b)
        for profile in p['train']:
            rows=[c for c in a['train'] if c['profile_seed']==profile['profile_seed']]
            self.assertEqual({c['scenario'] for c in rows},{'S0','S2'})
            self.assertEqual(len({c['slack_minutes'] for c in rows}),1)

    def test_fingerprint_ignores_seed_but_not_release_and_roundoff(self):
        a={'data_seed':1,'instance':{'x':1.},'orders':[{'release':10.0000000001}]}
        b={'data_seed':99,'instance':{'x':1.},'orders':[{'release':10.}]}
        self.assertEqual(physical_fingerprint(a),physical_fingerprint(b))
        b['orders'][0]['release']=11
        self.assertNotEqual(physical_fingerprint(a),physical_fingerprint(b))

    def test_selection_uses_validation_key_and_keeps_step0_on_tie(self):
        rows=[{'episode':5,'key':[0,0,10,20],'test_TTC':-999},
              {'episode':0,'key':[0,0,10,20],'test_TTC':999}]
        self.assertEqual(select_validation(rows)['episode'],0)
        rows.append({'episode':10,'key':[0,0,9,25]})
        self.assertEqual(select_validation(rows)['episode'],10)
        with self.assertRaises(ValueError):select_validation([{'episode':99,'key':[0,0,0,0]}])


if __name__=='__main__':unittest.main()
