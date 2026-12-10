import copy
import unittest
from .worker_environment import WorkerScenarioEnv,check_worker_schedule
from .worker_scenarios import make_scenario
from .factory_instance import order_ttc


def tiny():
    return {"operations":[{"id":"o","quantity":2,"daily_cap":2,"cycle_minutes":10,"crews":{"t":1},"equipment":{"m":1}}],
            "workers":[{"id":"fast","team":"t","duration_factor":.8},{"id":"slow","team":"t","duration_factor":1.2}],
            "equipment":{"m":1},"day_minutes":60,"horizon":180}


class WorkerScenarioTests(unittest.TestCase):
    def test_selected_worker_changes_real_processing_duration(self):
        e=WorkerScenarioEnv(**tiny());self.assertEqual(e.processing_duration("o",("fast",)),8)
        e.start("o",("fast",));self.assertEqual(e.events[0][0],8)
        e.advance();e.start("o",("slow",));e.advance()
        self.assertTrue(check_worker_schedule(e)["valid"])
        self.assertEqual(e.t,20)

    def test_absence_masks_actual_interval(self):
        data=tiny();data["workers"][0]["unavailable"]=[[0,15]]
        e=WorkerScenarioEnv(**data)
        self.assertFalse(e._crew_feasible("o",("fast",)))
        e.start("o",("slow",));e.advance()
        self.assertFalse(e._crew_feasible("o",("fast",)))
        e.t=15;self.assertTrue(e._crew_feasible("o",("fast",)))

    def test_checker_detects_injected_absence_overlap(self):
        data=tiny();e=WorkerScenarioEnv(**data)
        e.start("o",("fast",));e.advance();e.start("o",("fast",));e.advance()
        e.workers["fast"]["unavailable"]=[[0,4]]
        self.assertIn("planned absence overlap",check_worker_schedule(e)["errors"])

    def test_cache_invalidates_after_start(self):
        e=WorkerScenarioEnv(**tiny());self.assertIn("o",e.ready())
        e.start("o",("fast",));self.assertEqual(e.ready(),[])
        e.advance();self.assertIn("o",e.ready())

    def test_homogeneous_control_has_equal_candidate_durations(self):
        d=tiny()
        for w in d["workers"]:w["duration_factor"]=1
        e=WorkerScenarioEnv(**d)
        self.assertEqual({e.processing_duration("o",c) for c in e.crew_options("o")},{10})

    def test_ttc_is_nonnegative_and_completion_order_is_used(self):
        rows=[{"operation":"GX165","unit":1,"end":20},{"operation":"GX165","unit":2,"end":10}]
        orders=[{"id":"1","quantity":1,"due_minutes":15},{"id":"2","quantity":1,"due_minutes":18}]
        result=order_ttc(rows,orders)
        self.assertEqual(result[0]["completion_minutes"],10)
        self.assertEqual(result[0]["lateness_minutes"],-5)
        self.assertEqual(result[0]["ttc_minutes"],0)
        self.assertEqual(result[1]["ttc_minutes"],2)


if __name__=="__main__":unittest.main()
