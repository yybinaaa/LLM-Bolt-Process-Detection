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


def _traced(text):
    return dict(output(text), completion_tokens=2, trace=dict(ids=[10, 99], eos_id=99,
                raw_text=text + "<eos>", stop="eos"))


@pytest.fixture(scope="module")
def base_ad_archive(pilot, tmp_path_factory):
    from boltcheck.stages.ad_control import ADControl

    root = tmp_path_factory.mktemp("efgh")
    old = ProbeRun(pilot[0], root / "probes-1.7b-v1")

    def fake(stage, prompt, limit):
        return _traced('{"first_step":1,"evidence_step":5}' if stage == "d" else '{"rc":[9,10]}')

    fake.config = CONFIG
    for s in "ad":
        old.run(s, fake)
    base = ADControl(old, root / "base-ad-1.7b-v1")
    fake.config = base.expected_config("base")
    for s in "ad":
        base.run(s, fake)
    return base


def test_efgh_inputs_and_bounds(base_ad_archive, tmp_path):
    from boltcheck.stages.efgh import EFGHRun

    ref = base_ad_archive
    exp = EFGHRun(ref, tmp_path / "new")
    for key, a in ref.queries["a"].items():
        grid = json.loads(a.prompt.splitlines()[1])
        e, f = (exp.queries[s][key] for s in "ef")
        assert e.expected == f.expected == a.expected
        assert e.prompt.splitlines()[-1] == f.prompt.splitlines()[-1] == a.prompt.splitlines()[-1]
        assert e.prompt.splitlines()[1].split(" | ")[1:] == [f"第{i}列" for i in range(1, 9)]
        events = [None] * 64
        for i, row in enumerate(grid, 1):
            assert e.prompt.splitlines()[i+1].split(" | ") == [f"第{i}行", *map(str, row)]
            for j, t in enumerate(row, 1):
                events[t-1] = f"第{t}步 第{i}行 第{j}列"
        assert f.prompt.splitlines()[1:-1] == events
    for key, d in ref.queries["d"].items():
        seq = json.loads(d.prompt.splitlines()[1])
        g, h = (exp.queries[s][key] for s in "gh")
        assert g.expected == h.expected == d.expected
        assert g.prompt == d.prompt.replace(compact(seq), compact(seq[:16]))
        assert h.prompt.splitlines()[1:-1] == [f"第{i}步 第{b}批" for i, b in enumerate(seq, 1)]
        assert h.prompt.split("必须先", 1)[1] == d.prompt.split("必须先", 1)[1]
    assert all("pilot-" not in q.prompt and compact(q.expected) not in q.prompt
               for pool in exp.queries.values() for q in pool.values())
    over = '{"first_step":1,"evidence_step":17}'
    assert exp.parse_answer("g", output(over))["status"] == "invalid"
    assert exp.parse_answer("g", output("说明" + over))["candidate"] is None
    assert exp.parse_answer("h", output(over))["status"] == "ok"
    assert exp.parse_answer("g", output('{"first_step":8,"evidence_step":16}'))["status"] == "ok"
    assert exp.parse_answer("e", output('{"rc":[0,7]}'))["status"] == "invalid"
    assert not exp.root.exists()


def test_efgh_guards(base_ad_archive, tmp_path, monkeypatch):
    from boltcheck.stages.efgh import EFGHRun

    ref = base_ad_archive
    for root in (ref.root, ref.source, ref.reference.root):
        with pytest.raises(ValueError, match="独立"):
            EFGHRun(ref, root / "new")
    with monkeypatch.context() as m:
        m.delitem(ref.answers["d"], QUICK_CASE + "-1")
        with pytest.raises(ValueError, match="完整"):
            EFGHRun(ref, tmp_path)
    with monkeypatch.context() as m:
        m.setitem(ref.queries["c"][QUICK_CASE + "-2"].expected, "batches", [1] * 16 + [2, 1] * 24)
        with pytest.raises(ValueError, match="G 可见序列"):
            EFGHRun(ref, tmp_path)
    exp = EFGHRun(ref, tmp_path / "new")
    with pytest.raises(ValueError, match="未选择"):
        exp.run("a", None)
    with pytest.raises(ValueError, match="profile"):
        exp.run("f", type("WrongProfile", (), {"config": CONFIG}))


def test_efgh_cli_resume_and_scores(base_ad_archive, tmp_path, monkeypatch):
    from tools import pilot_efgh

    ref = base_ad_archive
    before = {p: p.stat().st_mtime_ns for p in ref.root.parent.rglob("*") if p.is_file()}
    exp = pilot_efgh.EFGHRun(ref, tmp_path / "base-efgh-1.7b-v1")
    lookup = {(s, q.prompt): compact(q.expected) for s, qs in exp.queries.items() for q in qs.values()}
    calls = []

    class Fake:
        def __init__(self, root, size, profile, weights, *, trace_tokens):
            assert trace_tokens and profile == "base" and size == "1.7b"
            self.config = ref.expected_config(profile)

        def __call__(self, stage, prompt, limit):
            assert limit == (320 if stage in "ef" else 384)
            calls.append((stage, prompt))
            return _traced(lookup[stage, prompt])

    def run(action):
        monkeypatch.setattr(pilot_efgh.sys, "argv", ["cmd", action, "--baseline", str(ref.source),
                            "--reference", str(ref.root), "--probes", str(ref.reference.root)])
        pilot_efgh.main()

    def report():
        return json.loads((exp.root / "report.json").read_text(encoding="utf8"))

    monkeypatch.setattr(pilot_efgh, "WORK", tmp_path)
    monkeypatch.setattr(pilot_efgh, "LocalQwen", Fake)
    run("plan")
    run("check")
    assert not exp.root.exists() and not calls
    run("quick")
    assert len(calls) == 6 and report()["pending"] == 66 and not report()["complete"]
    run("G")
    assert len(calls) == 28 and report()["stages"]["g"]["calls"] == 24
    run("all")
    run("all")
    assert Counter(calls) == Counter((s, q.prompt) for s, pool in exp.queries.items() for q in pool.values())
    monkeypatch.setattr(pilot_efgh, "LocalQwen", lambda *a, **kw: pytest.fail("report used a model"))
    run("report")
    r = report()
    assert r["complete"] and r["profile"] == "base" and r["calls"] == r["planned"] == 72
    assert r["controls"]["d"]["first_one"] == r["controls"]["d"]["claimed_violation"] == 24
    for s, scores in r["stages"].items():
        assert scores["valid"] == scores["exact"] == scores["paired"] == scores["gained"] == (12 if s in "ef" else 24)
        if s in "gh":
            assert scores["earliest_ok"] == scores["pairs_verdict_ok"] == scores["witness_valid"] == 12
            assert scores["unique"] == scores["unique_exact"] == 14
    assert r["stages"]["g"]["constant_correct"] == 8 and r["stages"]["h"]["constant"] == 0
    assert len((exp.root / "pairs.jsonl").read_text(encoding="utf8").splitlines()) == 72
    md = (exp.root / "report.md").read_text(encoding="utf8")
    assert "|pilot-0008-2|6/10|1/5|6/10|6/10|" in md and "|pilot-0008|[6,2]|invalid|[6,2]|[6,2]|" in md
    assert before == {p: p.stat().st_mtime_ns for p in ref.root.parent.rglob("*") if p.is_file()}
    path = exp.root / "g" / (QUICK_CASE + "-1.json")
    row = json.loads(path.read_text(encoding="utf8"))
    row["prompt"] += "!"
    path.write_text(compact(row), encoding="utf8")
    with pytest.raises(ValueError, match="损坏"):
        run("report")


@pytest.mark.parametrize("stage,text", [
    ("i", '{"position":"R9C2"}'), ("i", '{"position":"R00C01"}'), ("i", '{"position":"R01C09"}'),
    ("i", '{"position":"r06c02"}'), ("i", '{"position":[6,2]}'), ("j", '{"compliant":0}'),
    ("j", '{"compliant":"true"}'), ("j", '{"compliant":true,"reason":"text"}'),
    ("k", '{"compliant":null}'), ("k", '{"compliant":true,"compliant":false}'),
])
def test_ijk_strict_fields(stage, text):
    assert interpret(stage, output(text))["status"] == "invalid"


def test_ijk_diagnoses_step_as_row_without_changing_score():
    from boltcheck.stages.ijk_report import _read_code

    reply = output('{"position":"R19C08"}')
    assert interpret("i", reply)["status"] == "invalid" and _read_code(reply) == (19, 8)
    assert _read_code(output("R19C08 R06C08")) is None
    assert _read_code(output("R06C08", truncated=True)) is None
    assert interpret("k", output('{"compliant":false}'))["parsed"] == {"compliant": False}


def test_ijk_paired_cli_and_resume(base_ad_archive, tmp_path, monkeypatch):
    from shutil import copytree
    from boltcheck.stages.efgh import EFGHRun
    from boltcheck.stages.ijk import IJKSuite, K_PAIRS, SIZES
    from boltcheck.stages.local import MODELS
    from tools import pilot_ijk

    src = tmp_path / "old"
    copytree(base_ad_archive.source, src / "pilot-1.7b-pipeline-baseline")
    copytree(base_ad_archive.reference.root, src / "probes-1.7b-v1")
    copytree(base_ad_archive.root, src / "base-ad-1.7b-v1")
    ref = EFGHRun(base_ad_archive, src / "base-efgh-1.7b-v1")

    def historical(stage, prompt, limit):
        return _traced('{"rc":[5,1]}' if stage == "f" else '{"first_step":1,"evidence_step":2}')

    historical.config = ref.expected_config("base")
    root = tmp_path / "base-ijk-v1"
    ref.run("f", historical)
    with pytest.raises(ValueError, match="历史记录"):
        IJKSuite(ref, root)
    ref.run("h", historical)
    before = {p: p.stat().st_mtime_ns for p in src.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="独立"):
        IJKSuite(ref, ref.root / "unsafe")
    suite = IJKSuite(ref, root)
    queries = suite.queries
    assert [len(queries[s]) for s in "ijk"] == [12, 24, 16]
    for key, q in queries["i"].items():
        lines = q.prompt.splitlines()
        assert len(lines) == 66 and len(set(lines[1:65])) == 64
        assert lines[STEPS_BY_CASE[key]] == f"S{STEPS_BY_CASE[key]:02d} = {q.expected['position']}"
    assert queries["i"][QUICK_CASE].expected == {"position": "R06C02"}
    for key, q in queries["j"].items():
        h = ref.queries["h"][key]
        assert q.prompt.split("仅判断")[0] == h.prompt.split("找最早")[0]
        assert "first_step" not in q.prompt and "evidence_step" not in q.prompt
        assert q.expected["compliant"] is (h.expected["first_step"] is None)
    assert set(K_PAIRS.values()) == {(a, b) for a in range(1, 5) for b in range(1, 5)}
    for key, (a, b) in K_PAIRS.items():
        q = queries["k"][key]
        assert q.prompt.splitlines()[1:3] == [f"第1步 第{a}批", f"第2步 第{b}批"]
        assert q.expected == {"compliant": not (b < a)}
    assert all("pilot-" not in q.prompt and compact(q.expected) not in q.prompt
               for pool in queries.values() for q in pool.values())
    targets = {(s, q.prompt): compact(q.expected) for s, pool in queries.items() for q in pool.values()}
    calls = []
    snapshot = "mock-four"

    class Fake:
        def __init__(self, root, size, profile, weights, *, trace_tokens):
            assert profile == "base" and trace_tokens
            self.size = size
            self.config = dict(historical.config)
            if size == "4b":
                self.config.update(model=MODELS[size], snapshot=snapshot, files={"x": 99})

        def __call__(self, stage, prompt, limit):
            assert limit == (320 if stage == "i" else 384)
            calls.append((self.size, stage, prompt))
            if self.size == "1.7b" and stage != "i":
                return _traced('{"compliant":true}')
            return _traced(targets[stage, prompt])

    def run(*args):
        monkeypatch.setattr(pilot_ijk.sys, "argv", ["cmd", *args, "--archive-root", str(src)])
        pilot_ijk.main()

    def report():
        return json.loads((root / "report.json").read_text(encoding="utf8"))

    monkeypatch.setattr(pilot_ijk, "WORK", tmp_path)
    monkeypatch.setattr(pilot_ijk, "LocalQwen", Fake)
    run("plan")
    run("check")
    assert not calls and not root.exists()
    run("quick")
    assert len(calls) == 12 and report()["paired"] == 6 and report()["pending"] == 92
    assert report()["reference_sha256"] == suite.reference_sha256
    run("K", "--size", "4B")
    assert len(calls) == 25 and report()["models"]["4b"]["stages"]["k"]["calls"] == 16
    run("all", "--size", "1.7b")
    assert not report()["complete"] and report()["models"]["1.7b"]["calls"] == 52
    run("all")
    run("all")
    assert Counter(calls) == Counter((size, s, q.prompt) for size in SIZES
                                     for s, pool in queries.items() for q in pool.values())
    snapshot = "other-snapshot"
    with pytest.raises(ValueError, match="snapshot"):
        run("check", "--size", "4b")
    monkeypatch.setattr(pilot_ijk, "LocalQwen", lambda *a, **kw: pytest.fail("CPU report loaded weights"))
    run("report")
    r = report()
    assert r["complete"] and r["calls"] == r["planned"] == 104 and r["paired"] == 52 and r["pending"] == 0
    a, b = (r["models"][size]["stages"] for size in SIZES)
    assert a["i"]["exact"] == b["i"]["exact"] == 12
    assert a["j"]["miss"] == a["j"]["exact"] == 12 and a["j"]["pairs_ok"] == 0
    assert b["j"]["pairs_ok"] == 12 and b["j"]["unique_ok"] == 14
    assert a["k"]["exact"] == 10 and a["k"]["balanced_accuracy"] == 0.5 and a["k"]["reversed_pairs_ok"] == 0
    assert b["k"]["balanced_accuracy"] == 1 and b["k"]["reversed_pairs_ok"] == b["k"]["violation_ok"] == 6
    assert b["k"]["compliant_ok"] == 10 and b["k"]["equal_ok"] == 4 and b["k"]["up_ok"] == 6
    assert r["comparison"]["k"] == dict(paired=16, only_17=0, only_4=6, both_ok=10)
    for name, n in (("details", 104), ("pairs", 52)):
        assert len((root / f"{name}.jsonl").read_text(encoding="utf8").splitlines()) == n
    assert "|I|pilot-0008|R06C02|R06C02|R06C02|" in (root / "report.md").read_text(encoding="utf8")
    assert before == {p: p.stat().st_mtime_ns for p in src.rglob("*") if p.is_file()}
    path = root / "4b" / "k" / "k-1-2.json"
    row = json.loads(path.read_text(encoding="utf8"))
    row["output"]["text"] = "tampered"
    path.write_text(compact(row), encoding="utf8")
    with pytest.raises(ValueError, match="损坏"):
        run("report")
