"""Regression contracts fixed before refactoring. No model, network or user paths."""
import itertools
import json
import sys
from types import SimpleNamespace

import pytest

from boltcheck import grid, robust
from boltcheck.inference import Perf, chat_prompt, generate
from boltcheck.rectgrid import Layout, first_inversion
from boltcheck.stages.cases import datasets
from boltcheck.stages.diagnostics import inspect_invalid
from boltcheck.stages.protocol import parse, training_rows
from boltcheck.stages.runner import digest, items, question
from boltcheck.stages.timeline import event_prompt
from boltcheck.v2 import Event
from tools.three_stage import parse_args


def test_frozen_experiment():
    data = datasets()
    pilot = data["pilot"]
    prompts = [question(pilot, stage, obj, q, {})[0] for stage in ("restore", "zone", "standard")
               for obj, q in items(pilot, stage).values()]
    assert digest(pilot) == "623656887f9ab709591074e079cb4e76511847bc24a2d8b46c012313b8a06a70"
    assert digest(prompts) == "f5ec770adfd250b0fd4f692dcc88dcfb9e5c32044592b9a208bb691b60173552"
    assert digest(data["test"]) == "4561ce9b344c9b9b1e4da1a911bc2dcdb4bc012354853e32bb0d7fb529fea1df"
    assert digest(training_rows(data["train"])) == "56a377ece19fc9fb178e2e6d787fa2172a52f313c9e2abed89070e84e7daed6a"
    assert digest(training_rows(data["val"])) == "4e81986e021dd51e9d2751d50fbff4c4d11ee76ba7075ad3be36db5ae4a0ec74"


def test_first_violation_against_all_small_sequences():
    for size in range(7):
        for ranks in itertools.product(range(3), repeat=size):
            expected = next(((i, j) for i in range(size) for j in range(i + 1, size)
                             if ranks[i] > ranks[j]), None)
            assert first_inversion(ranks) == expected


def test_shared_layout_and_sparse_step_numbers():
    board = Layout(8, 8)
    for rc in board.all_rc():
        assert board.layer_rc(*rc) == grid.layer_rc(*rc) == robust.layers(8, 8)[rc]
        assert board.coord_of(*rc) == grid.coord_of(*rc)
    assert robust.grid_from_events(2, 2, [(1, 1), (1, 1), (2, 2)]) == [[1, None], [None, 3]]
    with pytest.raises(ValueError):
        board.rc_of([10.5, 20])


def test_timeline_preserves_ids_times_and_offset():
    board = Layout(2, 2, 5, (90, 71))
    events = [Event(str(i), i * 10, "initial_tightening", position=pos)
              for i, pos in enumerate(board.all_coords())]
    prompt, ordered = event_prompt(board, reversed(events))
    assert ordered == events and ordered[2].time_ms == 20
    assert "(90,76)" in prompt and "first_step" not in prompt
    with pytest.raises(ValueError):
        event_prompt(board, events[:-1])
    with pytest.raises(ValueError):
        event_prompt(board, events + [events[0]])


def test_diagnostics_never_turn_wrong_answers_into_passes():
    raw = '解释\n{"grid":[[1,2],[3,4]]}'
    with pytest.raises(ValueError):
        parse(raw, "zone", "2x2")
    category, inner = inspect_invalid(dict(text=raw, finish_reason="stop"), "zone", "2x2", False)
    assert category == "extra_text" and inner == [[1, 2], [3, 4]]
    old = json.dumps(dict(first_violation_step=1, first_violation_coordinate=[10, 10]))
    assert inspect_invalid(dict(text=old, finish_reason="stop"), "judge", "8x8", True) == ("legacy_judge", None)


def test_config_validated_like_cli(tmp_path):
    cfg = tmp_path / "test.toml"
    cfg.write_text('suite="val"\nprofile="base"\ntag="frozen"', encoding="utf-8")
    args = parse_args(["all", "--config", str(cfg), "--tag", "override"])
    assert (args.suite, args.profile, args.tag) == ("val", "base", "override")
    for bad in ('suite="unknown"', 'tag="../data"', 'action="train"', 'size=4'):
        cfg.write_text(bad, encoding="utf-8")
        with pytest.raises(SystemExit):
            parse_args(["all", "--config", str(cfg)])


def test_greedy_generation_and_truncation(monkeypatch):
    from contextlib import nullcontext

    class Encoding(dict):
        def to(self, device):
            return self

    class Tokenizer:
        eos_token_id = 99

        def apply_chat_template(self, messages, **settings):
            assert settings["enable_thinking"] is False
            return messages[0]["content"]

        def __call__(self, text, **kwargs):
            return Encoding(input_ids=SimpleNamespace(shape=(1, 2)))

        def decode(self, tokens, **kwargs):
            return "text"

    def fake_generate(**kwargs):
        assert kwargs["do_sample"] is False
        return [[0, 1, SimpleNamespace(item=lambda: 12)]]

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(no_grad=nullcontext))
    model = SimpleNamespace(device="cpu", generate=fake_generate)
    assert chat_prompt(Tokenizer(), "hello") == "hello"
    plain = generate(model, Tokenizer(), "hello", 1, Perf())
    assert plain["finish_reason"] == "length" and "trace" not in plain

    class Sequence(list):
        def __getitem__(self, key):
            value = super().__getitem__(key)
            return Sequence(value) if isinstance(key, slice) else SimpleNamespace(item=lambda: value)

        def tolist(self):
            return list(self)

    class TracedTokenizer(Tokenizer):
        def decode(self, tokens, *, skip_special_tokens):
            assert list(tokens) == [99]
            return "" if skip_special_tokens else "<|im_end|>"

    model.generate = lambda **kw: [Sequence([0, 1, 99])]
    traced = generate(model, TracedTokenizer(), "hello", 1, Perf(), trace_tokens=True)
    assert traced["text"] == "" and traced["finish_reason"] == "stop"
    assert traced["trace"] == dict(ids=[99], eos_id=99, stop="eos", raw_text="<|im_end|>")
