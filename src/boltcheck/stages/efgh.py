"""E–H change the representation of frozen A/D tasks on the same 1.7B base model."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from boltcheck.rectgrid import Layout

from .ad_control import ADControl
from .probes import LIMITS, STEPS_BY_CASE, ProbeRun, location_question, timeline_prompt
from .runner import digest

TASKS = {"e": "a", "f": "a", "g": "d", "h": "d"}
TITLES = {"e": "带行列标记的步骤表", "f": "按步号排列的行列事件",
          "g": "前 16 步批次数组", "h": "带步号的 64 步批次事件"}


def _labelled_table(grid):
    header = "行 / 列 | " + " | ".join(f"第{c}列" for c in range(1, 9))
    rows = [f"第{r}行 | " + " | ".join(map(str, row)) for r, row in enumerate(grid, 1)]
    return "步骤表，每格的数字是操作步号。\n" + "\n".join([header, *rows]) + "\n"


def _events(cells):
    rows = [f"第{i}步 第{r}行 第{c}列" for i, (r, c) in enumerate(cells, 1)]
    return "按操作时间排列的安装事件为\n" + "\n".join(rows) + "\n"


def _truth(seq):
    # Independent chronological scan. The earliest bad operation may precede a local drop.
    for i, batch in enumerate(seq, 1):
        for j, later in enumerate(seq[i:], i+1):
            if later < batch:
                return dict(first_step=i, evidence_step=j)
    return dict(first_step=None, evidence_step=None)


class EFGHRun(ProbeRun):
    profile = "base"
    tasks = TASKS
    step_counts = {"g": 16, "h": 64}

    def __init__(self, reference: ADControl, destination: Path):
        self.root = destination.resolve()
        if reference.profile != "base":
            raise ValueError("需要基础模型 A、D 对照")
        for original in (reference.source, reference.reference.root, reference.root):
            if self.root.is_relative_to(original) or original.is_relative_to(self.root):
                raise ValueError("输出目录必须独立于历史实验")
        for stage, n in (("a", 12), ("d", 24)):
            if len(reference.answers[stage]) != n or set(reference.answers[stage]) != set(reference.queries[stage]):
                raise ValueError(f"基础模型 {stage.upper()} 需要完整的 {n} 条回答")
        self.reference = reference
        self.source = reference.source
        self.fingerprint = reference.fingerprint
        self.data = reference.data
        self.control = reference.control
        self.queries = self._build_queries()
        self.selected = {s: list(pool) for s, pool in self.queries.items()}
        records = {s: reference.ordered_answers(s) for s in reference.answers}
        self.meta = dict(version="pilot-efgh-v1", config=self.expected_config(self.profile),
                         reference_sha256=digest([reference.meta, records]),
                         tasks=self.tasks, step_counts=self.step_counts, steps=STEPS_BY_CASE,
                         trace_tokens=True, limits={s: LIMITS[t] for s, t in self.tasks.items()},
                         queries_sha256=digest({s: {k: vars(q) for k, q in pool.items()}
                                                for s, pool in self.queries.items()}))
        self.load_answers()

    def timeline(self, stage, key):
        return self.reference.timeline("d", key)[:self.step_counts[stage]]

    def _build_queries(self):
        groups = {s: {} for s in self.tasks}
        for case in self.data["cases"]:
            key = case["id"]
            a = self.reference.queries["a"][key]
            step = STEPS_BY_CASE[key]
            board = Layout.from_case(case)
            cells = [board.rc_of(xy) for xy in case["coords"]]
            grid = case["grid"]
            if (len(cells) != 64 or list(cells[step-1]) != a.expected["rc"]
                    or any(grid[r-1][c-1] != i for i, (r, c) in enumerate(cells, 1))):
                raise ValueError(f"步骤表与坐标事件或原 A 答案不一致 {key}")
            question = location_question(step)
            groups["e"][key] = replace(a, prompt=_labelled_table(grid) + question)
            groups["f"][key] = replace(a, prompt=_events(cells) + question)
        for key, d in self.reference.queries["d"].items():
            for stage, length in self.step_counts.items():
                seq = self.timeline(stage, key)
                answer = _truth(seq)
                if len(seq) != length or answer != d.expected:
                    raise ValueError(f"{stage.upper()} 可见序列的答案与原 D 不一致 {key}")
                groups[stage][key] = replace(d, prompt=timeline_prompt(seq, indexed=stage == "h"), expected=answer)
        return groups
