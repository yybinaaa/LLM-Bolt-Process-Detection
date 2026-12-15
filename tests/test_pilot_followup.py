"""CPU-only paired experiment tests with an isolated mock pilot."""
import json
from collections import Counter

import pytest

from boltcheck.stages.cases import datasets
from boltcheck.stages.followup import FollowUp
from boltcheck.stages.followup_report import results, write_followup
from boltcheck.stages.probe_report import results as probe_results
from boltcheck.stages.probes import LIMITS, QUICK_CASE, STEPS_BY_CASE, ProbeRun, interpret
from boltcheck.stages.protocol import compact, target_grid
from boltcheck.stages.report import write_report
from boltcheck.stages.runner import execute, items, question
from tools import pilot_followup, pilot_probes

CONFIG = dict(model="Qwen/Qwen3-1.7B", profile="pipeline", do_sample=False,
              thinking=False, adapters={"shared": {"sha256": "mock"}}, gpu="CPU mock")


def output(text, truncated=False):
    return dict(text=text, finish_reason="length" if truncated else "stop",
                latency_s=1, completion_tokens=384 if truncated else 20, peak_mib=0)


@pytest.fixture(scope="module")
def pilot(tmp_path_factory):
    root = tmp_path_factory.mktemp("control")
    data = datasets()["pilot"]
    table = {}
    for stage in ("zone", "restore", "standard"):
        for case, q in items(data, stage).values():
            prompt = question(data, stage, case, q, {})[0]
            target = q["expected"] if q else target_grid(case["grid"], pilot=True, zone=stage == "zone")
            table[prompt] = compact(target)

    def fixture_backend(task, prompt, limit):
        if task == "judge":
            return output(prompt, truncated=True)
        if task == "zone":
            return output("explanation\n" + table[prompt])
        return output(table[prompt])

    records = execute(data, root, CONFIG, fixture_backend, "all")
    write_report(data, records, root)
    return root, table


def test_all_quick_resume_and_report(pilot, tmp_path, monkeypatch):
    source, table = pilot
    before = {p: p.stat().st_mtime_ns for p in source.rglob("*") if p.is_file()}
    calls = []

    class Fake:
        def __init__(self, root, size, profile, weights):
            self.config = CONFIG if profile == "pipeline" else dict(CONFIG, profile="base", adapters={})

        def __call__(self, task, prompt, limit):
            short = prompt.split("请回答下面的新题\n")[-1]
            calls.append((task, self.config["profile"], prompt, limit))
            if task == "judge":
                assert prompt == short and limit == 1536
                assert self.config == CONFIG
            else:
                assert task == "zone" and limit == 512
                if self.config == CONFIG:
                    assert "钢板有4行4列" in prompt and prompt.endswith(short)
                    assert table[short] not in prompt
                else:
                    assert prompt == short
            return output(table[short])

    def run(action):
        monkeypatch.setattr(pilot_followup.sys, "argv", ["cmd", action, "--baseline", str(source)])
        pilot_followup.main()

    monkeypatch.setattr(pilot_followup, "LocalQwen", Fake)
    monkeypatch.setattr(pilot_followup, "WORK", tmp_path)
    run("check")
    assert calls == []
    run("quick")
    root = tmp_path / "followup-1.7b-v1"
    stats, paired = results(FollowUp(source, root))
    assert len(calls) == stats["calls"] == 8 and not stats["complete"]
    assert len(paired) == 2 and len({r["extended"]["case_id"] for r in paired}) == 1
    assert {r["extended"]["expected"]["verdict"] for r in paired} == {"合规", "不合规"}
    run("all")
    run("all")
    assert len(calls) == 30 and len(set(calls)) == 30
    monkeypatch.setattr(pilot_followup, "LocalQwen", lambda *a: pytest.fail("report loaded a model"))
    run("report")
    report = json.loads((root / "report.json").read_text(encoding="utf8"))
    assert report["complete"] and report["calls"] == report["planned"] == 30
    assert report["zones"]["old-zone"]["exact"] == 0
    assert report["zones"]["base-zone"]["exact"] == report["zones"]["example-zone"]["exact"] == 3
    assert report["judges"]["old-384"]["copied_both"] == 24
    s = report["judges"]["new-1536"]
    assert s["valid"] == s["verdict_ok"] == 24
    assert s["first_ok"] == s["location_ok"] == s["evidence_ok"] == s["pairs_ok"] == 12
    assert report["transitions"] == dict(formerly_truncated=24, now_finished=24, now_valid=24)
    assert len((root / "judge_pairs.jsonl").read_text(encoding="utf8").splitlines()) == 24
    assert before == {p: p.stat().st_mtime_ns for p in source.rglob("*") if p.is_file()}


def test_controls_interruption_and_corrupt_record(pilot, tmp_path):
    source, table = pilot
    with pytest.raises(ValueError, match="独立目录"):
        FollowUp(source, source / "overwrite")
    calls = []

    class Interrupted:
        config = dict(CONFIG, adapters={"shared": {"sha256": "changed"}})

        def __call__(self, task, prompt, limit):
            calls.append(prompt)
            if len(calls) == 2:
                raise RuntimeError("interrupted")
            return output(table[prompt], truncated=True)

    backend = Interrupted()
    exp = FollowUp(source, tmp_path)
    with pytest.raises(ValueError, match="adapters"):
        exp.run("long-judge", backend)
    assert calls == []
    backend.config = CONFIG
    with pytest.raises(RuntimeError):
        exp.run("long-judge", backend, quick=True)
    resumed = FollowUp(source, tmp_path)
    resumed.run("long-judge", backend, quick=True)
    assert len(calls) == 3 and calls[0] != calls[1] and calls[1] == calls[2]
    stats = write_followup(resumed)
    assert stats["judges"]["new-1536"]["truncated"] == 2
    assert not stats["complete"] and stats["pending"] == 28
    path = next((tmp_path / "long-judge").glob("pilot-*.json"))
    path.write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="记录"):
        FollowUp(source, tmp_path)


def test_four_probes_independent_balanced_inputs(pilot, tmp_path):
    exp = ProbeRun(pilot[0], tmp_path)
    a, b, c, d = (exp.queries[s] for s in "abcd")
    assert list(map(len, (a, b, c, d))) == [12, 24, 24, 24]
    assert len({q.prompt for q in d.values()}) == 14
    assert Counter(q.expected["batch"] for q in b.values()) == {1: 6, 2: 6, 3: 6, 4: 6}
    for case in exp.data["cases"]:
        key = case["id"]
        x, y = case["coords"][STEPS_BY_CASE[key]-1]
        assert a[key].expected == {"rc": [y//10, x//10]}
        assert "分区表" not in a[key].prompt and "批次" not in a[key].prompt
        assert len({b[t["id"]].expected["batch"] for t in case["tasks"]}) == 2
        for t in case["tasks"]:
            idx = t["id"]
            timeline = c[idx].expected["batches"]
            assert len(timeline) == 64
            assert b[idx].expected["batch"] == timeline[STEPS_BY_CASE[key]-1]
            assert compact(timeline) in d[idx].prompt
            assert compact(case["grid"]) not in d[idx].prompt
            assert compact(timeline) not in c[idx].prompt
            for probe in (a[key], b[idx], c[idx], d[idx]):
                assert key not in probe.prompt and t["zone"] not in probe.prompt
    assert a[QUICK_CASE].expected == {"rc": [6, 2]}
    assert d["pilot-0008-2"].expected == {"first_step": 6, "evidence_step": 10}


def test_probe_cli_resume_and_exact_scores(pilot, tmp_path, monkeypatch):
    src, _ = pilot
    exp = ProbeRun(src, tmp_path / "probes-1.7b-v1")
    before = {f: f.stat().st_mtime_ns for f in src.rglob("*") if f.is_file()}
    lookup = {q.prompt: compact(q.expected) for pool in exp.queries.values() for q in pool.values()}
    calls = []

    class Mock:
        config = CONFIG

        def __call__(self, stage, prompt, limit):
            assert limit == LIMITS[stage]
            calls.append(stage)
            return output(lookup[prompt])

    def invoke(action):
        monkeypatch.setattr(pilot_probes.sys, "argv", ["cmd", action, "--baseline", str(src)])
        pilot_probes.main()

    monkeypatch.setattr(pilot_probes, "WORK", tmp_path)
    monkeypatch.setattr(pilot_probes, "LocalQwen", lambda *args: Mock())
    invoke("plan")
    invoke("check")
    assert not calls and not exp.root.exists()
    invoke("quick")
    assert Counter(calls) == dict(a=1, b=2, c=2, d=2)
    assert json.loads((exp.root / "report.json").read_text(encoding="utf8"))["pending"] == 77
    invoke("D")
    assert len(calls) == 29
    invoke("all")
    invoke("all")
    monkeypatch.setattr(pilot_probes, "LocalQwen", lambda *a: pytest.fail("unexpected GPU access"))
    invoke("report")
    assert Counter(calls) == dict(a=12, b=24, c=24, d=24)
    stats = json.loads((exp.root / "report.json").read_text(encoding="utf8"))
    assert stats["complete"] and stats["calls"] == stats["planned"] == 84
    assert len((exp.root / "details.jsonl").read_text(encoding="utf8").splitlines()) == 84
    a, b, c, d = (stats["stages"][s] for s in "abcd")
    assert a["exact"] == b["pairs_exact"] == d["pairs_verdict_ok"] == 12
    assert b["both_ab"] == c["b_and_probe_ok"] == d["verdict_ok"] == 24
    assert d["first_ok"] == d["evidence_ok"] == d["earliest_ok"] == 12
    assert d["unique_exact"] == d["unique"] == 14
    assert c["hits"] == c["valid_steps"] == 1536
    assert before == {f: f.stat().st_mtime_ns for f in src.rglob("*") if f.is_file()}
    next((exp.root / "a").glob("*.json")).write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="损坏"):
        ProbeRun(src, exp.root)


def test_probe_failures_do_not_propagate(pilot, tmp_path):
    src = pilot[0]
    exp = ProbeRun(src, tmp_path)
    calls = []

    class Mixed:
        config = dict(CONFIG, gpu="other GPU")

        def __call__(self, stage, prompt, limit):
            calls.append(prompt)
            if stage == "a":
                return output('注释 {"rc":[6,2]}')
            if stage == "b":
                return output('{"batch":1}', truncated=True)
            if stage == "c":
                if len(calls) == 5:
                    raise RuntimeError("interrupt")
                return output("junk")
            return output('{"first_step":6,"evidence_step":13}' if "1,1,1,1,1,2" in prompt
                          else '{"first_step":null,"evidence_step":null}')

    mock = Mixed()
    with pytest.raises(ValueError, match="gpu"):
        exp.run("a", mock)
    mock.config = CONFIG
    exp.run("a", mock, quick=True)
    exp.run("b", mock, quick=True)
    with pytest.raises(RuntimeError):
        exp.run("c", mock, quick=True)
    exp = ProbeRun(src, tmp_path)
    exp.run("c", mock, quick=True)
    assert calls[4] == calls[5] and len(calls) == 6
    exp.run("d", mock, quick=True)
    stats, _ = probe_results(exp)
    a, b, c, d = (stats["stages"][s] for s in "abcd")
    assert a["candidate_exact"] == 1 and a["exact"] == 0
    assert b["truncated"] == c["invalid"] == 2
    assert d["verdict_ok"] == 2 and d["first_ok"] == d["evidence_ok"] == 1 and d["earliest_ok"] == 0


@pytest.mark.parametrize("stage,text", [
    ("a", '{"rc":[1,true]}'), ("a", '{"rc":[1,9]}'), ("b", '{"batch":1,"batch":4}'),
    ("b", '{"batch":0}'), ("c", '{"batches":[1,2]}'), ("c", compact({"batches": [5]*64})),
    ("d", '{"first_step":4,"evidence_step":null}'), ("d", '{"first_step":0,"evidence_step":2}'),
])
def test_probe_invalid_fields(stage, text):
    assert interpret(stage, output(text))["status"] == "invalid"


def test_base_ad_cli_matched_resume_trace(pilot, tmp_path, monkeypatch):
    from tools import base_ad

    src, _ = pilot
    reference = tmp_path / "probes-1.7b-v1"
    old = ProbeRun(src, reference)
    steps = {q.prompt: STEPS_BY_CASE[q.case_id] for q in old.queries["a"].values()}

    def historical(stage, prompt, limit):
        if stage == "d":
            return dict(output(""), completion_tokens=1)
        return output(f"第{steps[prompt]}步在第{steps[prompt]}行第17列。")

    historical.config = CONFIG
    old.run("a", historical)
    old.run("d", historical)
    before = {p: p.stat().st_mtime_ns for p in reference.rglob("*") if p.is_file()}
    lookup = {(s, q.prompt): compact(q.expected) for s in ("a", "d") for q in old.queries[s].values()}
    calls = []

    class Fake:
        def __init__(self, root, size, profile, weights, *, trace_tokens):
            assert size == "1.7b" and trace_tokens
            self.config = CONFIG if profile == "pipeline" else dict(CONFIG, profile="base", adapters={})

        def __call__(self, stage, prompt, limit):
            assert limit == LIMITS[stage]
            calls.append((self.config["profile"], stage, prompt))
            text = lookup[stage, prompt] if self.config["profile"] == "base" else ""
            ids = [10, 99] if text else [99]
            return dict(output(text), completion_tokens=len(ids),
                        trace=dict(ids=ids, eos_id=99, raw_text=text+"<eos>", stop="eos"))

    def run(action):
        monkeypatch.setattr(base_ad.sys, "argv", ["cmd", action, "--baseline", str(src)])
        base_ad.main()

    monkeypatch.setattr(base_ad, "WORK", tmp_path)
    monkeypatch.setattr(base_ad, "LocalQwen", Fake)
    root = tmp_path / "base-ad-1.7b-v1"
    trace = tmp_path / "ad-lora-trace-1.7b-v1"
    run("plan")
    run("check")
    assert not root.exists() and not calls
    run("quick")
    partial = json.loads((root / "report.json").read_text(encoding="utf8"))
    assert len(calls) == 3 and partial["pending"] == 33 and not partial["complete"]
    assert partial["stages"]["d"]["paired"] == 2
    run("A")
    run("all")
    run("all")
    assert not trace.exists()
    assert Counter(calls) == Counter(("base", s, q.prompt) for s in ("a", "d") for q in old.queries[s].values())
    run("trace-lora")
    run("trace-lora")
    assert calls[36:] and Counter(calls[36:]) == Counter(
        ("pipeline", "d", q.prompt) for q in old.queries["d"].values() if q.case_id == QUICK_CASE)
    monkeypatch.setattr(base_ad, "LocalQwen", lambda *a, **kw: pytest.fail("report loaded a model"))
    run("report")
    run("trace-report")
    report = json.loads((root / "report.json").read_text(encoding="utf8"))
    assert report["complete"] and report["calls"] == report["planned"] == 36
    assert len((root / "pairs.jsonl").read_text(encoding="utf8").splitlines()) == 36
    a, d = (report["stages"][s] for s in "ad")
    assert a["lora"]["out_of_range"] == a["lora"]["step_as_row"] == a["lora"]["readable_rc"] == 12
    assert a["current"]["exact"] == a["gained"] == a["current"]["diagnostic_rc_ok"] == 12
    assert d["lora"]["first_token_eos"] is None and d["current"]["first_token_eos"] == 0
    assert d["lora"]["empty_text"] == d["empty_to_text"] == d["empty_to_valid"] == d["gained"] == 24
    assert d["current"]["first_ok"] == d["current"]["earliest_ok"] == d["current"]["pairs_verdict_ok"] == 12
    assert d["current"]["unique_exact"] == d["current"]["unique"] == 14
    markdown = (root / "report.md").read_text(encoding="utf8")
    assert "|pilot-0008-2|第6步 / 第10步|空文本|第6步 / 第10步|" in markdown
    assert "|pilot-0008-1|合规|空文本|合规|" in markdown
    diag = json.loads((trace / "report.json").read_text(encoding="utf8"))
    assert diag["calls"] == diag["planned"] == diag["stages"]["d"]["current"]["first_token_eos"] == 2
    assert before == {p: p.stat().st_mtime_ns for p in reference.rglob("*") if p.is_file()}
    row = root / "a" / (QUICK_CASE + ".json")
    record = json.loads(row.read_text(encoding="utf8"))
    record["output"]["trace"]["ids"][0] = 3
    row.write_text(compact(record), encoding="utf8")
    with pytest.raises(ValueError, match="损坏"):
        run("report")


def test_ad_requires_complete_reference_and_verified_trace(pilot, tmp_path):
    from boltcheck.stages.ad_control import ADControl
    from boltcheck.stages.probes import validate_trace

    src, _ = pilot
    old = ProbeRun(src, tmp_path / "reference")
    with pytest.raises(ValueError, match="缺失"):
        ADControl(old, tmp_path / "base")
    with pytest.raises(ValueError, match="独立"):
        ADControl(old, src / "base")

    def fake(stage, prompt, limit):
        return output("")

    fake.config = CONFIG
    old.run("d", fake, quick=True)
    diag = ADControl(old, tmp_path / "trace", trace_lora=True)
    with pytest.raises(ValueError, match="未选择"):
        diag.run("a", fake)
    with pytest.raises(ValueError, match="token"):
        diag.run("d", fake)
    assert not list((diag.root / "d").glob("*.json"))
    fake.config = dict(CONFIG, profile="base", adapters={})
    with pytest.raises(ValueError, match="profile"):
        diag.run("d", fake)
    for ids, stop in [([1, 99], "limit"), ([99, 1], "other"), ([1, True], "other"), ([99], "eos")]:
        with pytest.raises(ValueError, match="token"):
            validate_trace(dict(output(""), completion_tokens=2,
                                trace=dict(ids=ids, eos_id=99, raw_text="", stop=stop)), 384)
