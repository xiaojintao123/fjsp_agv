import copy
import unittest
from fractions import Fraction
from .environment import UnitFlowEnv,WorkCalendar,InfeasibleSchedule,DefinitionRequired,check_schedule
from .runner import technical_instance,rollout


def operation(oid="o",quantity=2,daily_cap=1,pt=10,crews=None):
    return {"id":oid,"quantity":quantity,"daily_cap":daily_cap,"cycle_minutes":pt,
            "crews":crews or {"t":1},"equipment":{"m":1}}


class ResourceTests(unittest.TestCase):
    def test_daily_cap_is_output_not_parallel_groups(self):
        env=UnitFlowEnv([operation()], [{"id":"a","team":"t"},{"id":"b","team":"t"}],{"m":2},day_minutes=60,horizon=120)
        env.start("o",("a",));self.assertFalse(env.ready())
        env.advance();self.assertEqual(env.t,60)
        env.start("o",("b",));env.advance()
        self.assertTrue(check_schedule(env)["valid"])
        self.assertEqual([r["day"] for r in env.records],[0,1])

    def test_mixed_teams_and_atomic_failure(self):
        env=UnitFlowEnv([operation(quantity=1,crews={"a":2,"b":1})],
                        [{"id":"a1","team":"a"},{"id":"a2","team":"a"},{"id":"b1","team":"b"}],{"m":1})
        with self.assertRaises(InfeasibleSchedule):env.start("o",("a1","a1","b1"))
        self.assertFalse(env.busy_workers);self.assertEqual(env.committed["o"],0)
        env.start("o",("a1","a2","b1"));env.advance()
        self.assertTrue(check_schedule(env)["valid"])

    def test_unit_flow_waits_for_actual_completion(self):
        env=UnitFlowEnv(**technical_instance())
        env.start("part_a",("w0","w1"));env.start("part_b",("w2","w3"))
        self.assertNotIn("join",env.ready())
        env.advance();self.assertEqual(env.completed["part_a"],1)
        self.assertNotIn("join",env.ready()) # needs two part_a, not one

    def test_bom_conservation_and_independent_checker(self):
        env=UnitFlowEnv(**technical_instance());rollout(env)
        self.assertTrue(check_schedule(env)["valid"])
        join=next(r for r in env.records if r["operation"]=="join")
        join["start"]=0;join["end"]=10
        self.assertIn("BOM inventory overconsumption",check_schedule(env)["errors"])

    def test_non_consuming_progress_branches(self):
        ops=[operation("p",1,1),operation("a",1,1),operation("b",1,1)]
        edges=[{"parent":"p","child":x,"ratio":1,"type":"progress"} for x in ("a","b")]
        env=UnitFlowEnv(ops,[{"id":"w","team":"t"}],{"m":1},edges,horizon=100)
        rollout(env);self.assertEqual(env.stock["p"],1)
        self.assertTrue(check_schedule(env)["valid"])

    def test_external_substitution_and_concurrent_operation_cap(self):
        workers=[{"id":"w","team":"t"}]+[{"id":f"x{i}","external":True,"universal_substitute":True} for i in range(2)]
        env=UnitFlowEnv([operation(quantity=2,daily_cap=2,crews={"t":2})],workers,{"m":2},external_per_operation={"o":1},external_daily_limit=2)
        env.start("o",("w","x0"));self.assertFalse(env._crew_feasible("o",("x0","x1")))
        env.advance();self.assertTrue(env.ready())
        env.start("o",("w","x0"));env.advance()
        self.assertTrue(check_schedule(env)["valid"])

    def test_external_daily_roster_is_unique_people(self):
        workers=[{"id":f"x{i}","external":True,"universal_substitute":True} for i in range(2)]
        env=UnitFlowEnv([operation(quantity=2,daily_cap=2)],workers,{"m":1},external_per_operation={"o":1},external_daily_limit=1)
        env.start("o",("x0",));env.advance()
        self.assertFalse(env._crew_feasible("o",("x1",)))
        self.assertTrue(env._crew_feasible("o",("x0",)))

    def test_material_first_input_once(self):
        op=operation(quantity=2,daily_cap=2);op["materials"]={"steel":3};op["material_mode"]="once"
        env=UnitFlowEnv([op],[{"id":"w","team":"t"}],{"m":1},materials={"steel":3})
        rollout(env);self.assertEqual(env.materials["steel"],0)
        self.assertEqual([r["materials"] for r in env.records],[{"steel":"3"},{}])
        self.assertTrue(check_schedule(env)["valid"])

    def test_future_material_is_not_available_early(self):
        op=operation(quantity=1);op["materials"]={"steel":2}
        env=UnitFlowEnv([op],[{"id":"w","team":"t"}],{"m":1},material_arrivals=[(15,"steel",2)],horizon=100)
        env.advance();self.assertEqual(env.t,15);rollout(env)
        self.assertTrue(check_schedule(env)["valid"])

    def test_exact_horizon_finish_allowed(self):
        env=UnitFlowEnv([operation(quantity=1,pt=60)],[{"id":"w","team":"t"}],{"m":1},day_minutes=60,horizon=60)
        rollout(env);self.assertEqual(env.t,60);self.assertTrue(env.done)

    def test_calendar_uses_supplied_holidays_and_overtime(self):
        c=WorkCalendar("2026-01-01","2026-01-05",holidays=["2026-01-01"],overtime=["2026-01-03"])
        self.assertEqual(c.wall(0).isoformat(),"2026-01-02T09:00:00")
        self.assertEqual(c.wall(480,finish=True).isoformat(),"2026-01-02T17:00:00")
        self.assertEqual(c.wall(480).isoformat(),"2026-01-03T09:00:00")

    def test_cycles_rejected(self):
        with self.assertRaises(DefinitionRequired):
            UnitFlowEnv([operation("a"),operation("b")],[{"id":"w","team":"t"}],{"m":1},
                        [{"parent":"a","child":"b","ratio":1,"type":"progress"},{"parent":"b","child":"a","ratio":1,"type":"progress"}])

    def test_nearby_float_events_do_not_release_future_equipment(self):
        a=operation("a",1,1,1.0000000000005)
        b=operation("b",1,1,1.0);b["equipment"]={"other":1}
        c=operation("c",1,1,1.0)
        e=UnitFlowEnv([a,b,c],[{"id":f"w{i}","team":"t"} for i in range(3)],{"m":1,"other":1},horizon=10)
        e.start("a",("w0",));e.start("b",("w1",));e.advance()
        self.assertGreaterEqual(e.t,1.0000000000005)
        e.start("c",("w2",));e.advance()
        self.assertTrue(check_schedule(e)["valid"])


if __name__=="__main__":unittest.main()
