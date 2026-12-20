"""Offline protocol, replay and scoring tests. No GPU or run history needed."""
import json
from collections import Counter

import pytest

from boltcheck.stages.local import MODELS
from boltcheck.stages.location_cases import build_trials
from boltcheck.stages.opq import OpqSuite
from boltcheck.stages.opq_cases import SPLITS, intervals
from boltcheck.stages.opq_report import results
from boltcheck.stages.probes import interpret, timeline_prompt
from boltcheck.stages.protocol import compact
from tools import pilot_opq


def output(text):
    return dict(text=text, finish_reason="stop", latency_s=1, peak_mib=12,
                completion_tokens=2, trace=dict(ids=[10, 99], eos_id=99, raw_text=text, stop="eos"))


def config(size):
    return dict(model=MODELS[size], profile="base", adapters={}, snapshot=size, files={"weights": 1},
                precision="nf4-bf16-double", do_sample=False, thinking=False, gpu="mock", packages={})


def test_corpus_and_inputs(tmp_path):
    suite = OpqSuite(tmp_path)
    assert len(suite.trials) == 72 and len({tuple(t.seq) for t in suite.trials.values()}) == 62
    assert build_trials().items() <= suite.trials.items()
    for k, t in suite.trials.items():
        if t.split == "nested" and t.first:
            drop = next(i+2 for i in range(63) if t.seq[i] > t.seq[i+1])
            assert t.first < drop-1 < drop < t.witness
            good, = [g for g in suite.trials.values() if g.pair == t.pair and not g.first]
            assert dict(zip(map(tuple, t.cells), t.seq)) == dict(zip(map(tuple, good.cells), good.seq))
        assert suite.queries["gate"][k].prompt == timeline_prompt(t.seq, indexed=True, verdict_only=True)
        for mid in (1, 32, 63):
            q = suite.queries["p"][f"{k}-{mid:02d}"]
            assert q.prompt.splitlines()[1:65] == [f"第{i}步 第{b}批" for i, b in enumerate(t.seq, 1)]
            assert q.expected["has_violation"] == any(t.seq[i] > min(t.seq[i+1:]) for i in range(mid))
            assert k not in q.prompt and compact(q.expected) not in q.prompt
        runs = list(intervals(t.seq))
        assert [(i, r) for a, b, r in runs for i in range(a, b+1)] == list(enumerate(t.seq, 1))
        assert not t.first or t.first in [a for a, _, _ in runs]
        assert all("第" + str(a) + ("步" if a == b else f"至{b}步") + f" 第{r}批"
                   in suite.queries["q"][k].prompt.splitlines() for a, b, r in runs)
    assert suite.queries["p"]["pilot-0008-2-06"].expected == {"has_violation": True}
    for split in SPLITS:
        counts = Counter()
        for k, opt in suite.options.items():
            t = suite.trials[opt["trial"]]
            if t.split != split:
                continue
            q = suite.queries["o"][k]
            assert k not in q.prompt and compact(q.expected) not in q.prompt
            assert opt["steps"]["AB".index(q.expected["choice"])] == t.first
            other, = set(opt["steps"]) - {t.first}
            if opt["kind"] == "witness":
                assert other == t.witness
            elif opt["kind"] == "earlier":
                assert other < t.first
            else:
                assert other > t.first and other != t.witness and min(t.seq[other:]) < t.seq[other-1]
            counts[opt["kind"], q.expected["choice"]] += 1
        assert counts == {(kind, c): n for c in "AB" for kind, n in
                          (("witness", 6), ("earlier", 3), ("later", 3))}


@pytest.mark.parametrize("stage,text", [
    ("o", '{"choice":"a"}'), ("o", '{"choice":1}'), ("o", '{"choice":"A","choice":"B"}'),
    ("p", '{"has_violation":0}'), ("p", '{"has_violation":"true"}'), ("p", '{"compliant":false}')])
def test_strict_answers(stage, text):
    assert interpret(stage, output(text))["status"] == "invalid"


def test_model_selected_path_and_resume(tmp_path):
    suite = OpqSuite(tmp_path)
    calls = Counter()
    gate = {q.prompt: k for k, q in suite.queries["gate"].items() if k.startswith("pilot-0008")}

    def fake(stage, prompt, limit):
        calls[stage] += 1
        if stage == "gate":
            k = gate.get(prompt)
            if not k:
                return output("invalid")
            # Flip the true verdicts and localize a compliant trial.
            return output(compact({"compliant": k == "pilot-0008-2"}))
        if calls[stage] == 3:
            raise RuntimeError("interrupted")
        return output('{"has_violation":false}')

    fake.config = config("4b")
    with pytest.raises(RuntimeError, match="interrupted"):
        suite.runs["4b"].run("p", fake, quick=True)
    suite = OpqSuite(tmp_path)
    assert suite.runs["4b"].search("pilot-0008-1")[3] == "pilot-0008-1-56"
    suite.runs["4b"].run("p", fake, quick=True)
    report, rows, _ = results(OpqSuite(tmp_path))
    r = report["models"]["4b"]["methods"]["p"]
    assert calls == {"gate": 6, "p": 7}
    assert r["miss"] == r["false_alarm"] == r["routed"] == 1
    assert r["gate_invalid"] == r["invalid"] == 4
    assert next(x for x in rows if x["id"] == "pilot-0008-1")["first_step"] == 64
    fake.config["snapshot"] = "another"
    with pytest.raises(ValueError, match="snapshot"):
        suite.runs["4b"].run("p", fake, quick=True)
    # Removing a saved turn must not silently attach descendants to a new path.
    (tmp_path / "4b/p/pilot-0008-1-48.json").unlink()
    with pytest.raises(ValueError, match="断链"):
        OpqSuite(tmp_path)


def test_invalid_midpoint_is_terminal(tmp_path):
    suite = OpqSuite(tmp_path)

    def fake(stage, prompt, limit):
        return output('{"compliant":false}' if stage == "gate" else "bad JSON")

    fake.config = config("4b")
    suite.runs["4b"].run("p", fake, quick=True)
    suite = OpqSuite(tmp_path)
    suite.runs["4b"].run("p", fake, quick=True)
    r, rows, _ = results(suite)
    assert len(rows) == 6 and r["calls"] == 12
    assert all(x["status"] == "invalid" and x["first_wrong_round"] == 1 for x in rows)
    assert r["models"]["4b"]["methods"]["p"]["rounds"][0]["first_error"] == 3


def test_cli_both_models_quick_full_replay(tmp_path, monkeypatch):
    suite = OpqSuite(tmp_path / "base-opq-v1")
    lookup = {(s, q.prompt): q.expected for s, pool in suite.queries.items() for q in pool.values()}
    calls = []

    class Fake:
        def __init__(self, root, size, profile, weights, *, trace_tokens):
            assert profile == "base" and trace_tokens
            self.size = size
            self.config = config(size)

        def __call__(self, stage, prompt, limit):
            assert limit == 384
            calls.append(self.size)
            answer = lookup[stage, prompt]
            if self.size == "1.7b" and stage == "p":
                answer = {"has_violation": False}
            return output(compact(answer))

    def run(*args):
        monkeypatch.setattr(pilot_opq.sys, "argv", ["cmd", *args])
        pilot_opq.main()

    def report():
        return json.loads((suite.root / "report.json").read_text(encoding="utf8"))

    monkeypatch.setattr(pilot_opq, "WORK", tmp_path)
    monkeypatch.setattr(pilot_opq, "LocalQwen", Fake)
    run("plan")
    run("check")
    assert not calls and not suite.root.exists()
    run("quick", "--size", "4b")
    assert len(calls) == 36 and report()["done"] == 18
    run("all", "--size", "4b")
    assert calls == ["4b"]*432 and report()["pending"] == 216
    run("all")
    run("all")
    assert calls == ["4b"]*432 + ["1.7b"]*432
    monkeypatch.setattr(pilot_opq, "LocalQwen", lambda *a, **kw: pytest.fail("report used GPU"))
    run("report")
    info = report()
    assert info["complete"] and info["done"] == info["planned"] == 432 and info["paired"] == 216
    assert info["calls"] == 864 and info["pending"] == 0 and info["primary"] == "4b"
    assert info["comparison"]["p"]["only_4"] == 36
    assert info["comparison"]["o"]["both_ok"] == 72
    stats = info["models"]["4b"]["methods"]
    assert stats["o"]["both_ok"] == 36 and stats["o"]["groups"]["foil"]["smaller_baseline"] == 18
    for m in ("p", "q"):
        assert stats[m]["first_ok"] == stats[m]["position_ok"] == stats[m]["pairs_ok"] == 36
        assert stats[m]["lmn"]["first_ok"] == 24 and stats[m]["splits"]["nested"]["first_ok"] == 12
    other = info["models"]["1.7b"]["methods"]["p"]
    assert other["first_ok"] == 0 and other["gate_rule_first_ok"] == other["rule_first_ok"] == 36
    assert sum(x["first_error"] for x in other["rounds"]) == 36
    for name, count in (("details", 432), ("pairs", 216)):
        assert len((suite.root / f"{name}.jsonl").read_text(encoding="utf8").splitlines()) == count
    rows = results(OpqSuite(suite.root))[1]
    r = next(r for r in rows if r["method"] == "p" and r["size"] == "4b" and r["id"] == "pilot-0008-2")
    assert [x["mid"] for x in r["path"]] == [32, 16, 8, 4, 6, 5]
    assert r["mapped_rc"] == [3, 3] and r["verified_witness"] == 10
    path = suite.root / "4b/p/pilot-0008-2-06.json"
    path.write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="损坏"):
        run("report")
