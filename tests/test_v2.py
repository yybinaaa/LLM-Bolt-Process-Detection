import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from boltcheck.backends import OpenAICompatBackend
from boltcheck.cli import main
from boltcheck.dataset import dumps_jsonl, load_dataset
from boltcheck.grid import ALL_COORDS, layer_of
from boltcheck.v2 import Board, Event, judge_events


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def board_json():
    return {"coordinate_system": "reference_px", "group_order": ["inner", "outer"],
            "match_radius": 8, "ambiguity_margin": 2, "sites": [
                {"id": "A", "group": "inner", "position": [0, 0]},
                {"id": "B", "group": "inner", "position": [10, 0]},
                {"id": "C", "group": "outer", "position": [20, 0]},
            ]}


def test_v2_replay_matches_existing_labels():
    board = Board.from_json({"coordinate_system": "sim", "group_order": ["1", "2", "3", "4"],
                             "match_radius": 1, "sites": [
                                 {"id": f"{x},{y}", "group": str(layer_of((x, y))), "position": [x, y]}
                                 for x, y in ALL_COORDS
                             ]})
    samples = load_dataset(ROOT / "data" / "v1.2-eval")
    for sample in samples:
        events = [Event(str(i), i, "initial_tightening", position=tuple(p))
                  for i, p in enumerate(sample["coords"], 1)]
        result = judge_events(board, reversed(events), closed=True)
        assert result["status"] == ("compliant" if sample["compliant"] else "noncompliant"), sample["id"]
        first = result["first_violation"] or {}
        assert first.get("step") == sample["first_violation_step"], sample["id"]
        assert first.get("position") == sample["first_violation_coordinate"], sample["id"]


def test_v2_replay_duplicate_and_incomplete_records(board_json):
    board = Board.from_json(board_json)
    first = Event("a", 100, "initial_tightening", bolt_id="A")
    repeat = Event("retry", 110, "initial_tightening", bolt_id="A")
    premature = Event("c", 200, "initial_tightening", position=(20.5, 0))
    result = judge_events(board, [premature, first, repeat, first])
    assert result["first_violation"]["step"] == 3
    assert result["first_violation"]["position"] == [20, 0]
    assert result["first_violation"]["unfinished_groups"] == {"inner": ["B"]}
    assert [r["status"] for r in result["events"]] == ["completed", "repeat", "violation"]
    assert judge_events(board, [first])["status"] == "in_progress"
    assert judge_events(board, [first], closed=True)["status"] == "needs_review"
    with pytest.raises(ValueError, match="重复记录内容冲突"):
        judge_events(board, [first, Event("a", 101, "initial_tightening", bolt_id="A")])


@pytest.mark.parametrize(("event", "reason"), [
    (Event("u", 100, "initial_tightening", position=(5, 0)), "ambiguous_position"),
    (Event("u", 100, "initial_tightening", bolt_id="A", position=(10, 0)), "id_position_conflict"),
    (Event("u", 100, "initial_tightening", position=(200, 0)), "out_of_range"),
    (Event("u", 100, "unknown"), "unknown_operation"),
    (Event("u", 200, "initial_tightening", bolt_id="A"), "same_time"),
    (Event("u", None, "initial_tightening", bolt_id="A"), "missing_time"),
])
def test_unresolved_order_cannot_confirm_a_first_violation(board_json, event, reason):
    outer = Event("c", 200, "initial_tightening", bolt_id="C")
    result = judge_events(Board.from_json(board_json), [outer, event])
    assert result["status"] == "needs_review"
    assert result["first_violation"] is None
    assert next(r["reason"] for r in result["events"] if r["event_id"] == event.id) == reason


def test_cli_model_comparison_accounts_for_extraction_failure(tmp_path, monkeypatch, board_json):
    board = tmp_path / "board.json"
    board.write_text(json.dumps(board_json), encoding="utf-8")
    cases = tmp_path / "cases.jsonl"
    expected = {"time_ms": 100, "bolt_id": "C", "operation": "initial_tightening"}
    cases.write_text(dumps_jsonl([{"id": "case", "records": [{"id": "e", "text": "100 ms，C 初拧完成"}],
                                  "truth": [{"id": "e", **expected}]}]), encoding="utf-8")
    bodies = []

    def request(self, body):
        bodies.append(body)
        reason = "stop" if body["model"] == "qwen3-0.6b-bf16" else "length"
        return {"choices": [{"message": {"content": json.dumps(expected)}, "finish_reason": reason}]}

    monkeypatch.setattr(OpenAICompatBackend, "check", lambda self: None)
    monkeypatch.setattr(OpenAICompatBackend, "_request", request)
    reports = []
    for model in ("qwen3-0.6b-bf16", "qwen3-1.7b-bf16"):
        out = tmp_path / f"{model}.json"
        assert main(["v2-benchmark", str(board), str(cases), "--model", model,
                     "--models-config", str(ROOT / "configs" / "models.toml"), "--out", str(out)]) == 0
        reports.append(json.loads(out.read_text(encoding="utf-8")))
    assert reports[0]["metrics"]["first_violation_exact_rate"] == 1
    assert reports[1]["metrics"]["detected_rate"] == 0
    assert reports[1]["metrics"]["valid_rate"] == 0
    assert reports[1]["results"][0]["actual"]["status"] == "needs_review"
    assert reports[0]["cases_sha256"] == reports[1]["cases_sha256"]
    assert bodies[0]["messages"] == bodies[1]["messages"]
    sft = tmp_path / "sft.jsonl"
    assert main(["v2-export-sft", str(cases), "--out", str(sft)]) == 0
    training, = load_dataset(sft)
    assert training["prompt"] == bodies[0]["messages"][0]["content"]
    assert json.loads(training["target"]) == expected


def test_reference_detector_reports_ambiguous_and_missing_sites(tmp_path, monkeypatch, board_json):
    from boltcheck.v2_vision import detect_reference

    image, weights = tmp_path / "reference.png", tmp_path / "bolt.pt"
    image.touch()
    weights.touch()

    def tensor(values):
        return SimpleNamespace(tolist=lambda: values)

    result = SimpleNamespace(orig_shape=(30, 40), boxes=SimpleNamespace(
        xyxy=tensor([[-1, -1, 1, 1], [0, -1, 2, 1], [4, -1, 6, 1], [19, -1, 21, 1]]),
        conf=tensor([0.99, 0.9, 0.85, 0.8]), cls=tensor([0, 0, 0, 0]),
    ))
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(
        YOLO=lambda *_args, **_kwargs: SimpleNamespace(predict=lambda **_options: [result])))
    output = detect_reference(image, weights, board=Board.from_json(board_json))
    assert output["association"] == {"coordinate_system": "reference_px", "matched": {"C": 3},
                                     "duplicate_candidates": {"A": [0, 1]}, "missing_bolt_ids": ["B"],
                                     "unmatched": [{"detection_index": 2, "reason": "ambiguous_position"}]}
