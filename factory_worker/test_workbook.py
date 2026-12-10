import copy
from pathlib import Path
import tempfile
import unittest
from .workbook import import_factory,audit_factory
from .model_admission import validate_bom,candidate_edges,require_reviewed_bundle
from .environment import DefinitionRequired


SOURCE=Path(r"C:\Users\15971\Desktop\模板.xlsx")


class ImportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=import_factory(SOURCE)

    def test_source_totals_and_formulas(self):
        audit=audit_factory(self.data)
        self.assertEqual(audit["counts"]["operations"],165)
        self.assertEqual(audit["counts"]["workers"],43)
        self.assertEqual(audit["counts"]["order_quantity"],21)
        self.assertEqual(audit["formula_audit"]["formula_count"],166)
        self.assertFalse(audit["formula_audit"]["cache_differences"])
        self.assertTrue(audit["dag_acyclic"])
        self.assertFalse(audit["formal_training_allowed"])

    def test_multi_team_requirement_not_lost_in_time_text(self):
        op=next(o for o in self.data["operations"] if o["id"]=="GX103")
        self.assertEqual(op["crews"],{"005":4,"001":1})
        self.assertEqual(op["time_text_workers"],4)
        self.assertEqual(sum(op["crews"].values()),5)

    def test_target_formulas_are_recomputed(self):
        by_id={o["id"]:o for o in self.data["operations"]}
        self.assertEqual(by_id["GX001"]["quantity"],168)
        self.assertEqual(by_id["GX006"]["quantity"],336)
        self.assertEqual(by_id["GX165"]["due"],"2026-12-31T00:00:00")

    def test_blind_consuming_ratio_inference_rejected(self):
        edges=candidate_edges(self.data)
        for e in edges:
            e["ratio"]=e["ratio_candidate"];e["type"]="consume"
        audit=validate_bom(self.data,edges)
        self.assertFalse(audit["valid"])
        self.assertTrue(any("GX072" in x for x in audit["errors"]))

    def test_progress_and_consumption_are_distinct(self):
        edges=candidate_edges(self.data)
        for e in edges:
            e["ratio"]=e["ratio_candidate"];e["type"]="progress"
        self.assertTrue(validate_bom(self.data,edges)["valid"])
        # Passing this structural test does not confirm that the interpretation is real.

    def test_unreviewed_import_cannot_train(self):
        with self.assertRaises(DefinitionRequired):require_reviewed_bundle(self.data)
        with self.assertRaises(DefinitionRequired):
            require_reviewed_bundle({"business_confirmed":True,"source_workbook":str(SOURCE),
                                     "instance":{"operations":[]},"objective":"productive_makespan"})


if __name__=="__main__":unittest.main()
