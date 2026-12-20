"""CPU checks for first-step scoring, branch decisions and reproducible matched prompts."""
import json
from collections import Counter

import pytest

from boltcheck.stages.cases import make_split
from boltcheck.stages.local import MODELS
from boltcheck.stages.location import LocationSuite, SIZES
from boltcheck.stages.location_report import results
from boltcheck.stages.probes import build_queries, interpret
from boltcheck.stages.protocol import compact
from tools import pilot_lmn


def output(text):
    return dict(text=text, finish_reason="stop", latency_s=1.25, peak_mib=12,
                completion_tokens=2, trace=dict(ids=[10, 99], eos_id=99, raw_text=text+"<eos>", stop="eos"))


def config(size):
    return dict(model=MODELS[size], profile="base", adapters={}, snapshot=size, files={"weights": 1},
                precision="nf4-bf16-double", do_sample=False, thinking=False, gpu="CPU mock", packages={})


def test_cases_prompts_and_swap_invariants(tmp_path):
    suite = LocationSuite(tmp_path)
    assert len(suite.trials) == 48 and len({tuple(t.seq) for t in suite.trials.values()}) == 38
    pilot = build_queries(make_split("pilot", set()))
    for key, t in suite.trials.items():
        for s, pool in suite.queries.items():
            q = pool[key]
            assert q.prompt.splitlines()[1:65] == [f"第{i}步 第{b}批" for i, b in enumerate(t.seq, 1)]
            assert key not in q.prompt and compact(q.expected) not in q.prompt and t.rule not in q.prompt
        if t.split == "pilot":
            assert suite.queries["n"][key].expected == pilot["d"][key].expected
    for pair in {t.pair for t in suite.trials.values()}:
        a, b = sorted((t for t in suite.trials.values() if t.pair == pair), key=lambda t: bool(t.first))
        assert a.first is None and b.first and b.witness > b.first
        if b.split == "swap":
            assert [k for k, (x, y) in enumerate(zip(a.cells, b.cells), 1) if x != y] == [b.first, b.witness]
            assert dict(zip(map(tuple, a.cells), a.seq)) == dict(zip(map(tuple, b.cells), b.seq))
    assert {t.witness-t.first for t in suite.trials.values() if t.split == "swap" and t.first} == {1, 2, 5, 8}
    assert max(t.first or 0 for t in suite.trials.values()) == 63
    t = suite.trials["pilot-0008-2"]
    assert (t.first, t.witness, t.cells[t.first-1]) == (6, 10, [3, 3])


@pytest.mark.parametrize("raw", ['{"first_step":0}', '{"first_step":65}', '{"first_step":true}',
                                  '{"first_step":"1"}', '{"first_step":4,"first_step":6}',
                                  '{"first_step":1,"evidence_step":4}'])
def test_first_step_rejects_malformed(raw):
    for stage in "lm":
        assert interpret(stage, output(raw))["status"] == "invalid"


def test_gate_is_model_driven_and_resumable(tmp_path):
    suite = LocationSuite(tmp_path)
    run = suite.runs["4b"]
    calls = Counter()
    by_prompt = {q.prompt: key for key, q in suite.queries["gate"].items() if key.startswith(("pilot-0008", "swap-10"))}

    def fake(stage, prompt, limit):
        calls[stage] += 1
        if stage == "gate":
            key = by_prompt[prompt]
            if key == "pilot-0008-2":
                return output('{"compliant":true}')  # Missed violation, never ask for a step.
            if key == "pilot-0008-1":
                return output('{"compliant":false}')  # Ask even on a real compliant sequence.
            return output("no decision")
        if calls[stage] == 1:
            raise RuntimeError("interrupted after gate")
        assert prompt == suite.queries["m"]["pilot-0008-1"].prompt
        return output('{"first_step":6}')

    fake.config = config("4b")
    with pytest.raises(RuntimeError, match="interrupted"):
        run.run("m", fake, quick=True)
    suite = LocationSuite(tmp_path)
    assert results(suite)[0]["models"]["4b"]["methods"]["m"]["done"] == 3
    suite.runs["4b"].run("m", fake, quick=True)
    info, rows, _ = results(suite)
    m = info["models"]["4b"]["methods"]["m"]
    assert calls == {"gate": 4, "m": 2}
    assert m["gate_invalid"] == m["invalid"] == 2 and m["done"] == 4
    assert m["miss"] == m["false_alarm"] == m["routed"] == m["unsupported"] == 1
    assert not any(r["exact"] for r in rows)
    fake.config["snapshot"] = "changed"
    with pytest.raises(ValueError, match="snapshot"):
        suite.runs["4b"].run("m", fake, quick=True)


def test_witness_is_not_the_first_step(tmp_path):
    suite = LocationSuite(tmp_path)

    def fake(stage, prompt, limit):
        if stage == "l":
            return output('{"first_step":10}')
        return output('{"first_step":6,"evidence_step":13}')

    fake.config = config("4b")
    for s in ("l", "n"):
        suite.runs["4b"].run(s, fake, quick=True)
    _, rows, _ = results(suite)
    l, n = [r for r in rows if r["id"] == "pilot-0008-2"]
    assert l["witness_as_first"] and not l["first_ok"]
    assert n["first_ok"] and n["evidence_valid"] and not n["earliest_ok"] and not n["joint_exact"]
    assert n["verified_witness"] == 10 and n["model_witness"] == 13
    assert n["mapped_rc"] == [3, 3] and n["mapped_xy"] == [30, 30]


def test_cli_two_models_matching_and_no_history(tmp_path, monkeypatch):
    suite = LocationSuite(tmp_path / "base-lmn-v1")
    lookup = {(s, q.prompt): q.expected for s, pool in suite.queries.items() for q in pool.values()}
    calls = []

    class Fake:
        def __init__(self, root, size, profile, weights, *, trace_tokens):
            assert profile == "base" and trace_tokens
            self.size = size
            self.config = config(size)

        def __call__(self, stage, prompt, limit):
            assert limit == 384
            calls.append((self.size, stage, prompt))
            answer = lookup[stage, prompt]
            if self.size == "1.7b" and stage == "l":
                answer = {"first_step": None}
            return output(compact(answer))

    def run(*args):
        monkeypatch.setattr(pilot_lmn.sys, "argv", ["cmd", *args])
        pilot_lmn.main()

    def report():
        return json.loads((suite.root / "report.json").read_text(encoding="utf8"))

    monkeypatch.setattr(pilot_lmn, "WORK", tmp_path)
    monkeypatch.setattr(pilot_lmn, "LocalQwen", Fake)
    run("plan")
    run("check")
    assert not calls and not suite.root.exists()
    run("quick")
    assert len(calls) == 28 and report()["done"] == 24 and report()["paired"] == 12
    assert [c[0] for c in calls] == ["4b"]*14 + ["1.7b"]*14
    run("M", "--size", "4b")
    assert report()["models"]["4b"]["methods"]["m"]["done"] == 48
    run("all", "--size", "4b")
    assert report()["models"]["4b"]["done"] == 144 and report()["pending"] == 132
    run("all")
    run("all")
    expected = [(size, s, q.prompt) for size in SIZES for s, pool in suite.queries.items()
                for q in pool.values() if s != "m" or q.expected["first_step"] is not None]
    assert Counter(calls) == Counter(expected)
    monkeypatch.setattr(pilot_lmn, "LocalQwen", lambda *a, **kw: pytest.fail("report used a model"))
    run("report")
    r = report()
    assert r["complete"] and r["pending"] == 0 and r["planned"] == r["done"] == 288
    assert r["paired"] == 144 and r["calls"] == 336 and r["primary"] == "4b"
    assert r["comparison"]["l"] == dict(paired=48, violations=24, only_4=24, only_17=0, both_ok=0)
    assert r["models"]["1.7b"]["methods"]["l"]["miss"] == 24
    assert r["models"]["4b"]["methods"]["n"]["joint_exact"] == 48
    assert r["models"]["4b"]["methods"]["m"]["routed_violations"] == 24
    for score in r["models"]["4b"]["methods"].values():
        assert score["first_ok"] == score["position_ok"] == score["pairs_ok"] == 24
        assert score["splits"]["swap"]["delayed_first_ok"] == score["splits"]["swap"]["delayed"] == 9
        assert score["splits"]["swap"]["first_ok"] == score["splits"]["pilot"]["first_ok"] == 12
    for name, n in (("details", 288), ("pairs", 144)):
        assert len((suite.root / f"{name}.jsonl").read_text(encoding="utf8").splitlines()) == n
    path = suite.root / "4b" / "l" / "pilot-0008-2.json"
    row = json.loads(path.read_text(encoding="utf8"))
    row["prompt"] += "!"
    path.write_text(compact(row), encoding="utf8")
    with pytest.raises(ValueError, match="损坏"):
        run("report")
