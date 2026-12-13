"""CPU fixtures exercise the actual runner without loading or impersonating model results."""
import json
from collections import Counter

import pytest

from boltcheck.stages.cases import datasets, truth
from boltcheck.stages.protocol import (TEXT, compact, judge_prompt, parse, restore_prompt,
                                       target_grid, training_rows, zone_prompt)
from boltcheck.stages.report import summarize, write_report
from boltcheck.stages.replay import compare
from boltcheck.stages.runner import execute, read_records

CONFIG = {"fixture": "unit-test"}


@pytest.fixture(scope="module")
def splits():
    return datasets()


def answer(obj, finish="stop"):
    return dict(text=compact(obj), finish_reason=finish, latency_s=0, completion_tokens=1, peak_mib=0)


def scripted(data):
    """Prompt lookup in tests only. Any extra hints in the prompts invalidate this fixture."""
    responses = {}
    pilot = data["split"] == "pilot"
    for z in data["zones"].values():
        text = TEXT[z["rule"]][data["split"]][z["wording"]]
        responses[zone_prompt(z["shape"], text)] = answer(target_grid(z["grid"], zone=True))
    for c in data["cases"]:
        responses[restore_prompt(c["coords"], pilot)] = answer(target_grid(c["grid"], pilot))
        for q in c["tasks"]:
            prompt = judge_prompt(c["grid"], data["zones"][q["zone"]]["grid"])
            responses[prompt] = answer(q["expected"])
    return responses


def test_splits_counts_and_isolation(splits):
    seen = set()
    for split, total, n in (("pilot", 12, 3), ("train", 240, 32), ("val", 40, 8), ("test", 96, 48)):
        data = splits[split]
        assert len(data["cases"]) == total and len(data["zones"]) == n
        for c in data["cases"]:
            key = compact(c["coords"])
            assert key not in seen
            seen.add(key)
            assert {q["expected"]["verdict"] for q in c["tasks"]} == {"合规", "不合规"}
        if split in ("train", "val"):
            assert {z["rule"] for z in data["zones"].values()} == {"ring", "row"}
            rows = training_rows(data)
            assert len(rows["joint"]) == 3 * total + n
            assert Counter(r["task"] for r in rows["joint"]) == {
                "restore": total, "zone": n, "judge": 2 * total}
        else:
            with pytest.raises(ValueError):
                training_rows(data)
    assert datasets() == splits
    for rule in ("ring", "row"):
        t = TEXT[rule]
        assert not set(t["test"]).intersection(t["train"] + t["val"])


def test_first_early_move_is_not_the_later_drop():
    got = truth([[1, 2, 3], [4, 5, 6]], [[1, 3, 3], [2, 1, 3]])
    assert (got["first_step"], got["first_rc"], got["evidence_step"]) == (2, [1, 2], 4)


@pytest.mark.parametrize("suite,budget", [("pilot", 63), ("test", 528)])
def test_smoke_then_resume_and_report(tmp_path, splits, suite, budget):
    data = splits[suite]
    table = scripted(data)
    calls = []

    def replay(task, prompt, limit):
        calls.append(task)
        return table[prompt]

    partial = execute(data, tmp_path, CONFIG, replay, "smoke")
    assert len(calls) == 4
    write_report(data, partial, tmp_path)
    with pytest.raises(ValueError, match="完整报告"):
        compare(tmp_path)
    assert not summarize(data, partial)[0]["complete"]
    records = execute(data, tmp_path, CONFIG, replay, "all")
    assert read_records(data, tmp_path) == records
    result = write_report(data, records, tmp_path)
    assert result["complete"] and result["calls"] == len(calls) == budget
    assert compare(tmp_path)["match"]
    assert json.loads((tmp_path / "report.json").read_text(encoding="utf-8")) == result
    assert result["stages"]["zone"]["exact"] == len(data["zones"])
    for stage in ("standard", "pipeline"):
        scores = result["stages"][stage]
        assert scores["verdict_ok"] == scores["total"]
        assert scores["pairs_ok"] == scores["location_ok"] == scores["evidence_ok"] == len(data["cases"])
        if suite == "test":
            assert len(scores["by_transfer"]) == 4
    execute(data, tmp_path, CONFIG, replay, "all")
    assert len(calls) == budget
    with pytest.raises(ValueError):
        execute(data, tmp_path, {"fixture": "changed"}, replay, "all")
    if suite == "pilot":
        execute(data, tmp_path, CONFIG, replay, "diagnose")
        assert len(calls) == budget + 48
        bad = next((tmp_path / "restore").glob("*.json"))
        bad.write_text("{}", encoding="utf-8")
        with pytest.raises(ValueError):
            read_records(data, tmp_path)


def test_invalid_upstream_is_not_repaired(tmp_path, splits):
    data = splits["pilot"]
    table = scripted(data)
    calls = []

    def replay(task, prompt, limit):
        calls.append(task)
        if task == "zone":
            return answer({"grid": [[1]]})
        if task == "restore":
            return dict(table[prompt], finish_reason="length")
        return table[prompt]

    records = execute(data, tmp_path, CONFIG, replay, "all")
    result, details = summarize(data, records)
    write_report(data, records, tmp_path)
    # The first runner wrote failed IDs in execution order, which varied on resume.
    baseline = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    baseline["stages"]["zone"]["failed_ids"].reverse()
    (tmp_path / "report.json").write_text(compact(baseline), encoding="utf-8")
    replayed = compare(tmp_path)
    assert replayed["match"]
    baseline["stages"]["zone"]["failed_ids"].pop()
    (tmp_path / "report.json").write_text(compact(baseline), encoding="utf-8")
    assert not compare(tmp_path)["match"]
    assert replayed["diagnostics"]["restore"]["truncated"] == 12
    assert replayed["diagnostics"]["pipeline"]["upstream_invalid"] == 24
    assert result["calls"] == len(calls) == 39
    assert result["stages"]["standard"]["first_ok"] == 12
    assert result["stages"]["restore"]["invalid"] == 12
    assert result["skipped"] == 24 and result["complete"]
    assert result["stages"]["pipeline"]["violations"] == 12
    assert all(len(r["blocked"]) == 2 for r in details if r["stage"] == "pipeline")
    assert read_records(data, tmp_path) == records


def test_independent_controls_and_wrong_shape(tmp_path, splits):
    data = splits["val"]
    table = scripted(data)
    first = data["cases"][0]
    n = len(first["coords"])
    table[restore_prompt(first["coords"], False)] = answer(target_grid([list(range(1, n + 1))]))

    def replay(task, prompt, limit):
        return table[prompt]

    execute(data, tmp_path, CONFIG, replay, "all")
    records = execute(data, tmp_path, CONFIG, replay, "diagnose")
    scores = summarize(data, records)[0]["stages"]
    assert scores["restore"]["shape_ok"] == 39
    assert scores["pipeline"]["skipped"] == scores["model_order"]["skipped"] == 2
    assert scores["model_zone"]["skipped"] == 0


def test_scoring_distinguishes_step_position_evidence_and_review(tmp_path, splits):
    data = splits["pilot"]
    table = scripted(data)
    for prompt, out in table.items():
        obj = json.loads(out["text"])
        if obj.get("verdict") == "不合规":
            r, c = obj["first_rc"]
            obj["first_rc"] = [r % 8 + 1, c]
            obj["evidence_step"] = obj["first_step"]
        elif "verdict" in obj:
            obj["verdict"] = "待核对"
        table[prompt] = answer(obj)
    records = execute(data, tmp_path, CONFIG, lambda t, p, m: table[p], "all")
    stats, rows = summarize(data, records)
    s = stats["stages"]["pipeline"]
    assert s["first_ok"] == s["review"] == 12
    assert s["evidence_ok"] == s["location_ok"] == s["pairs_ok"] == s["false_alarm"] == 0
    assert all(r["selected_step_xy"] != r["reported_xy"] for r in rows if r["first_ok"])


def test_missing_parent_and_runtime_failure_are_resumable(tmp_path, splits):
    data = splits["pilot"]
    table = scripted(data)
    calls = []

    def flaky(task, prompt, limit):
        calls.append(prompt)
        if len(calls) == 2:
            raise RuntimeError("simulated interruption")
        return table[prompt]

    with pytest.raises(ValueError, match="restore"):
        execute(data, tmp_path, CONFIG, flaky, "pipeline")
    with pytest.raises(RuntimeError):
        execute(data, tmp_path, CONFIG, flaky, "restore")
    assert len(read_records(data, tmp_path)["restore"]) == 1
    execute(data, tmp_path, CONFIG, flaky, "restore")
    assert len(calls) == 13 and calls[1] == calls[2]


@pytest.mark.parametrize("text", [
    '{"grid":[[1,2],[2,1]],"grid":[[1,2],[2,1]]}', '{"grid":[[1,2],[true,1]]}', "not-json",
])
def test_reject_invalid_zone(text):
    with pytest.raises(ValueError):
        parse(text, "zone", "2x2")


def test_valid_but_wrong_zone_reaches_model_verbatim(splits, tmp_path):
    data = splits["pilot"]
    table = scripted(data)
    wrong = [[1] * 8 for _ in range(8)]
    seen = []

    def replay(task, prompt, limit):
        if task == "zone":
            return answer({"grid": wrong})
        if task == "judge" and compact(wrong) in prompt:
            seen.append(prompt)
            return answer(truth([[1]], [[1]]))
        return table[prompt]

    records = execute(data, tmp_path, CONFIG, replay, "all")
    scores = summarize(data, records)[0]["stages"]
    assert len(seen) == 24 and scores["zone"]["exact"] == 0
    assert scores["standard"]["pairs_ok"] == 12
    assert scores["pipeline"]["pairs_ok"] == 0
    assert scores["pipeline"]["miss"] == scores["pipeline"]["verdict_ok"] == 12


def test_cli_defaults_report_and_training_guard(monkeypatch, tmp_path, splits):
    from tools import three_stage as cli

    table = scripted(splits["pilot"])

    class FixtureModel:
        config = CONFIG

        def __call__(self, task, prompt, limit):
            return table[prompt]

    monkeypatch.setattr(cli, "WORK", tmp_path)
    monkeypatch.setattr(cli, "DATA", tmp_path / "data" / "v1")
    monkeypatch.setattr(cli, "LocalQwen", lambda *args: FixtureModel())
    monkeypatch.setitem(CONFIG, "model", "unit-test")
    monkeypatch.setitem(CONFIG, "gpu", "none")
    commands = []
    monkeypatch.setattr(cli.subprocess, "run", lambda cmd, **kw: commands.append(cmd))

    def invoke(*args):
        monkeypatch.setattr(cli.sys, "argv", ["three_stage.py", *args])
        cli.main()

    for action in ("prepare", "check", "smoke", "all", "report"):
        invoke(action)
    run = tmp_path / "pilot-1.7b-pipeline-v1"
    assert json.loads((run / "report.json").read_text(encoding="utf-8"))["calls"] == 63
    assert "逐张核对分区表" in (run / "report.md").read_text(encoding="utf-8")
    assert not commands
    path = run / "details.jsonl"
    records = path.read_text(encoding="utf-8").splitlines()
    row = json.loads(records[0])
    row["verdict_ok"] = False
    records[0] = compact(row)
    path.write_text("\n".join(records) + "\n", encoding="utf-8")
    files = {f: f.stat().st_mtime_ns for f in run.rglob("*") if f.is_file()}
    diff = compare(run)
    assert not diff["match"] and diff["changed_rows"] == [row["stage"] + "/" + row["id"]]
    assert not diff["changed_metrics"]
    assert files == {f: f.stat().st_mtime_ns for f in run.rglob("*") if f.is_file()}
    invoke("train", "--task", "joint")
    out = tmp_path / "adapters" / "1.7b-v1" / "joint"
    assert commands[0][-1] == str(out)
    assert (cli.DATA / "joint_val.jsonl").is_file()
    out.mkdir(parents=True)
    with pytest.raises(ValueError, match="已存在"):
        invoke("train", "--task", "joint")
    assert len(commands) == 1
