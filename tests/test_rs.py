"""Offline R/S tests, runnable with the standard-library unittest runner."""
import contextlib
import io
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from boltcheck.stages.local import MODELS
from boltcheck.stages.opq_cases import opq_queries, opq_trials
from boltcheck.stages.probes import timeline_prompt
from boltcheck.stages.rs import RsSuite, rs_queries, sorted_suffix
from boltcheck.stages.rs_report import Baseline, detail, first_round, results, write_report


class FakeBackend:
    def __init__(self, suite, size):
        self.config = dict(model=MODELS[size], profile="base", adapters={}, snapshot=size,
                           files={"weights": 1}, precision="nf4-bf16-double",
                           do_sample=False, thinking=False, gpu="test", packages={})
        self.lookup = {(stage, q.prompt): q.expected for stage, pool in suite.queries.items()
                       for q in pool.values()}
        self.calls = Counter()
        self.interrupted = False
        self.wrong_path = False

    def __call__(self, stage, prompt, limit):
        self.calls[stage] += 1
        if self.wrong_path and stage == "r" and self.calls[stage] == 3:
            self.interrupted = True
            raise RuntimeError("simulated interruption")
        answer = self.lookup[stage, prompt]
        if self.wrong_path and stage == "r":
            answer = {"compliant": True}
        text = "bad JSON" if self.wrong_path and stage == "s" else json.dumps(answer)
        return dict(text=text, finish_reason="stop", latency_s=0.25, peak_mib=1,
                    completion_tokens=2, trace=dict(ids=[10, 99], eos_id=99, raw_text=text, stop="eos"))


class RsTests(unittest.TestCase):
    def test_sorted_suffix_exhaustive_and_frozen_gate(self):
        trials = opq_trials()
        queries = rs_queries(trials)
        original_gate = opq_queries(trials, {})["gate"]
        self.assertEqual(queries["gate"], original_gate)
        self.assertEqual(len(trials), 72)
        for key, trial in trials.items():
            seq = list(trial.seq)
            # Reverse the order visited here so reusing the last transformed suffix would fail.
            for mid in range(63, 0, -1):
                transformed = sorted_suffix(seq, mid)
                self.assertEqual(transformed[:mid], seq[:mid])
                self.assertEqual(transformed[mid:], sorted(seq[mid:]))
                violation = any(seq[i] > min(seq[i+1:]) for i in range(mid))
                transformed_violation = any(a > b for a, b in zip(transformed, transformed[1:]))
                self.assertEqual(violation, transformed_violation, (key, mid))
                query = f"{key}-{mid:02d}"
                self.assertEqual(queries["r"][query].expected, {"compliant": not violation})
                self.assertEqual(queries["s"][query].expected, {"compliant": not violation})
                self.assertEqual(queries["s"][query].prompt,
                                 timeline_prompt(transformed, indexed=True, verdict_only=True))
                self.assertEqual(queries["r"][query].prompt.splitlines()[1:65],
                                 queries["gate"][key].prompt.splitlines()[1:65])
                self.assertEqual(seq, trial.seq)

    def test_mocked_correct_routes_and_report(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            suite = RsSuite(Path(tmp))
            p_rows = {}
            for size, run in suite.runs.items():
                fake = FakeBackend(suite, size)
                run.run_pair(fake)
                self.assertEqual(fake.calls, {"gate": 72, "r": 216, "s": 216})
                p_rows[size] = {}
                for key, trial in suite.trials.items():
                    for method in ("r", "s"):
                        status, pred, visited, _ = run.search(method, key)
                        self.assertEqual((status, pred["first_step"]), ("ok", trial.first))
                        self.assertEqual(len(visited), 6 if trial.first else 0)
                    row = detail(run, "r", key, trial)
                    row["method"] = "p"
                    for step in row["path"]:
                        step["answer"] = not step["answer"]
                        step["expected"] = not step["expected"]
                    p_rows[size][key] = row
            baseline = Baseline(p_rows, {}, {})
            suite = RsSuite(Path(tmp))
            report, rows, pairs = results(suite, baseline)
            self.assertEqual((report["done"], report["paired"], report["calls"]), (288, 144, 1008))
            self.assertEqual((len(rows), len(pairs)), (288, 144))
            self.assertTrue(report["complete"])
            for model in report["models"].values():
                self.assertEqual(model["methods"]["r"]["first_ok"], 36)
                self.assertEqual(model["methods"]["s"]["first_ok"], 36)
                self.assertEqual(model["methods"]["s"]["first_round"], model["baseline_p"]["first_round"])
            self.assertEqual(write_report(suite, baseline), report)

    def test_wrong_branch_invalid_stop_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            suite = RsSuite(root)
            fake = FakeBackend(suite, "4b")
            fake.wrong_path = True
            run = suite.runs["4b"]
            run.quick_pairs = ("pilot-0008",)
            with self.assertRaisesRegex(RuntimeError, "interruption"):
                run.run_pair(fake, quick=True)
            self.assertTrue(fake.interrupted)
            run = RsSuite(root).runs["4b"]
            run.quick_pairs = ("pilot-0008",)
            case = "pilot-0008-2"
            self.assertEqual(run.search("r", case)[3], case + "-56")
            run.run_pair(fake, quick=True)
            self.assertEqual(fake.calls, {"gate": 2, "r": 7, "s": 1})
            self.assertEqual(run.search("r", case)[1], {"first_step": 64})
            self.assertEqual(run.search("s", case), ("invalid", None, [case + "-32"], None))
            self.assertEqual(run.search("r", "pilot-0008-1"), ("ok", {"first_step": None}, [], None))
            run.run_pair(fake, quick=True)
            self.assertEqual(fake.calls, {"gate": 2, "r": 7, "s": 1})
            (root / "4b" / "r" / (case + "-48.json")).unlink()
            with self.assertRaisesRegex(ValueError, "断链"):
                RsSuite(root)

    def test_first_round_normalization(self):
        rows = [dict(method="r", expected_first=6, path=[dict(mid=32, answer=False)]),
                dict(method="s", expected_first=9, path=[dict(mid=32, answer=True)]),
                dict(method="p", expected_first=48, path=[dict(mid=32, answer=True)]),
                dict(method="p", expected_first=48, path=[dict(mid=32, answer=False)]),
                dict(method="s", expected_first=6, path=[dict(mid=32, answer=None)]),
                dict(method="r", expected_first=None, path=[])]
        self.assertEqual(first_round(rows), dict(tp=1, fp=1, fn=1, tn=1, invalid=1, not_asked=1, asked=5))
