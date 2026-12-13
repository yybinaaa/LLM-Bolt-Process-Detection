"""CPU-only paired experiment tests with an isolated mock pilot."""
import json

import pytest

from boltcheck.stages.cases import datasets
from boltcheck.stages.followup import FollowUp
from boltcheck.stages.followup_report import results, write_followup
from boltcheck.stages.protocol import compact, target_grid
from boltcheck.stages.report import write_report
from boltcheck.stages.runner import execute, items, question
from tools import pilot_followup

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
