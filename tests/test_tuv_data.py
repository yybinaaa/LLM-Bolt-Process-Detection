"""Offline acceptance checks for the frozen T/U/V data and final fields."""
import json
import unittest
from collections import Counter

from boltcheck.stages.tuv_data import audit, build_sequences, label
from boltcheck.stages.tuv_protocol import boundary_first, parse_final, position_scores
from boltcheck.stages.tuv_train_data import auxiliary_tasks, derive_rows


class TuvDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.splits = build_sequences()
        cls.rows = cls.splits["train"]

    def test_frozen_counts_disjoint_and_bounds(self):
        report = audit(self.splits)
        self.assertEqual((report["synthetic_unique"], report["families"]), (6500, 6500))
        self.assertEqual((report["opq_count"], report["opq_unique"]), (72, 62))
        self.assertEqual([len(self.splits[k]) for k in ("train", "validation", "test")], [5000, 500, 1000])
        self.assertEqual([report["splits"][k]["violations"] for k in ("train", "validation", "test")],
                         [3000, 300, 600])
        self.assertTrue(report["splits"]["test"]["unseen_combos"])
        for split, rows in self.splits.items():
            for row in rows:
                self.assertEqual(boundary_first(row["bounds"]), row["target"]["first_step"])
                if row["source"] == "far":
                    self.assertGreaterEqual(row["gap"], 8)
                if row["source"] == "confusing":
                    self.assertNotEqual(row["first_adjacent_drop"], row["target"]["evidence_step"])
                if row["unseen_combo"]:
                    self.assertEqual(split, "test")
        special = next(row for row in self.splits["opq"] if row["id"] == "pilot-0008-2")
        self.assertEqual(special["first_rc"], [3, 3])
        self.assertEqual(label(special["sequence"]), {"compliant": False, "first_step": 6, "evidence_step": 10})

    def test_auxiliary_balance_and_train_exposure(self):
        lookup = {row["id"]: row for row in self.rows}
        auxiliary = auxiliary_tasks(self.rows)
        counts = Counter((entry["task"], lookup[key]["target"]["compliant"]) for key, entry in auxiliary.items())
        self.assertEqual(counts, {("gate", True): 1000, ("gate", False): 1000,
                                  ("evidence", True): 1000, ("evidence", False): 1000,
                                  ("choice", False): 1000})
        choices = Counter((row["foil_kind"], json.loads(row["response"])["choice"])
                          for row in auxiliary.values() if row["task"] == "choice")
        self.assertEqual(choices, {(kind, option): count for kind, count in
                                   (("earlier", 250), ("later", 125), ("witness", 125))
                                   for option in ("A", "B")})
        data = derive_rows(self.rows)
        for group, rows in data.items():
            self.assertEqual(len(rows), 15000)
            self.assertEqual(Counter(r["id"] for r in rows), dict.fromkeys(lookup, 3))
            for exposure in (1, 2, 3):
                self.assertEqual({r["id"] for r in rows if r["exposure"] == exposure}, lookup.keys())
            main = "main_bounds" if group == "u" else "main"
            self.assertEqual(sum(row["task"] == main for row in rows), 10000 if group == "v" else 15000)
        for exposure in (1, 2, 3):
            self.assertTrue(1660 < sum(row["exposure"] == exposure and row["task"] != "main"
                                       for row in data["v"]) < 1675)

    def test_strict_parsing_and_position_bands(self):
        good = '{"compliant":false,"first_step":6,"evidence_step":10}'
        output = lambda text, finish_reason="stop": {"text": text, "finish_reason": finish_reason}
        self.assertEqual(parse_final(output(good))["prediction"]["first_step"], 6)
        self.assertEqual(parse_final(output(good, "length"))["status"], "truncated")
        for bad in (good.replace("false", '"false"'), good.replace(":6", ":65"),
                    good.replace(":10", ":5"), good.replace("false", "true"),
                    good.replace('"first_step":6', '"first_step":6,"first_step":7')):
            self.assertEqual(parse_final(output(bad))["status"], "invalid")
        structured = good[:-1] + ',"bounds":[[6,10],[12,11],[25,24]]}'
        self.assertEqual(boundary_first(parse_final(output(structured), bounds=True)["bounds"]), 6)
        malformed = structured.replace("[6,10]", "[0,10]")
        self.assertIsNone(parse_final(output(malformed), bounds=True)["bounds"])
        rows = [dict(status="ok", expected_first=6, first_step=7),
                dict(status="invalid", expected_first=1, first_step=None),
                dict(status="ok", expected_first=63, first_step=None),
                dict(status="ok", expected_first=62, first_step=60),
                dict(status="ok", expected_first=None, first_step=None)]
        self.assertEqual(position_scores(rows), {
            "1-8": dict(total=2, hit=0, early=0, late=1, late_by_one=1, missed=0, invalid=1),
            "9-63": dict(total=2, hit=0, early=1, late=0, late_by_one=0, missed=1, invalid=0),
        })
