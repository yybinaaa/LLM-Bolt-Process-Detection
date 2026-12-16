"""Matched spatial retrieval and binary sequence decisions on two local Qwen checkpoints."""
from __future__ import annotations

import json
from itertools import product
from pathlib import Path

from boltcheck.rectgrid import Layout

from .ad_control import ADControl
from .efgh import EFGHRun
from .local import MODELS
from .probes import LIMITS, STEPS_BY_CASE, ProbeRun, Query, timeline_prompt
from .runner import digest

SIZES = ("1.7b", "4b")
BUDGETS = {"i": LIMITS["a"], "j": LIMITS["d"], "k": LIMITS["d"]}
K_PAIRS = {f"k-{a}-{b}": (a, b) for a, b in product(range(1, 5), repeat=2)}


def load_reference(archive: Path):
    probes = ProbeRun(archive / "pilot-1.7b-pipeline-baseline", archive / "probes-1.7b-v1")
    ad = ADControl(probes, archive / "base-ad-1.7b-v1")
    return EFGHRun(ad, archive / "base-efgh-1.7b-v1")


def position(r, c):
    return f"R{r:02d}C{c:02d}"


def build_queries(ref):
    for s, n in (("f", 12), ("h", 24)):
        if set(ref.answers[s]) != set(ref.queries[s]) or len(ref.answers[s]) != n:
            raise ValueError(f"需要完整的 {n} 道 {s.upper()} 历史记录")
    groups = {s: {} for s in BUDGETS}
    for case in ref.data["cases"]:
        key = case["id"]
        step = STEPS_BY_CASE[key]
        layout = Layout.from_case(case)
        codes = [position(*layout.rc_of(xy)) for xy in case["coords"]]
        target = position(*ref.queries["f"][key].expected["rc"])
        if len(set(codes)) != 64 or codes[step-1] != target:
            raise ValueError(f"位置编码与 F 不一致 {key}")
        events = "\n".join(f"S{i:02d} = {code}" for i, code in enumerate(codes, 1))
        prompt = ("安装事件表，S 表示步号，R 表示行号，C 表示列号。\n" + events +
                  f'\nS{step:02d} 对应的位置编码是什么？只输出一个 JSON 对象，唯一字段 "position" '
                  '的值是表中对应的完整位置编码字符串，保留前导零。不要抄表或解释。')
        groups["i"][key] = Query(key, prompt, {"position": target})
    for key, h in ref.queries["h"].items():
        seq = ref.timeline("h", key)
        compliant = seq == sorted(seq)
        if (len(seq) != 64 or h.prompt != timeline_prompt(seq, indexed=True)
                or compliant != (h.expected["first_step"] is None)):
            raise ValueError(f"批次输入或结论与 H 不一致 {key}")
        groups["j"][key] = Query(h.case_id, timeline_prompt(seq, indexed=True, verdict_only=True),
                                 {"compliant": compliant}, h.rule)
    for key, (a, b) in K_PAIRS.items():
        groups["k"][key] = Query(key, timeline_prompt([a, b], indexed=True, verdict_only=True),
                                 {"compliant": a <= b})
    return groups


class IJKRun(ProbeRun):
    profile = "base"
    tasks = {s: s for s in BUDGETS}

    def __init__(self, suite, size):
        self.size = size
        self.root = suite.root / size
        self.data = suite.reference.data
        self.queries = suite.queries
        self.selected = {s: list(pool) for s, pool in self.queries.items()}
        self.control = dict(suite.reference.meta["config"], model=MODELS[size])
        # Keep the 1.7B archive pinned. 4B has its own snapshot and shards, pinned on first use.
        if size == "4b":
            for name in ("snapshot", "files"):
                self.control.pop(name, None)
            manifest = self.root / "manifest.json"
            if manifest.is_file():
                self._bind_snapshot(json.loads(manifest.read_text(encoding="utf8"))["config"])
        self.meta = dict(version="pilot-ijk-v1", size=size, config=self.control, limits=BUDGETS,
                         trace_tokens=True, reference_sha256=suite.reference_sha256,
                         queries_sha256=suite.queries_sha256)
        self.load_answers()

    def _bind_snapshot(self, config):
        if not config.get("snapshot") or not config.get("files"):
            raise ValueError("4B 模型快照或权重文件记录不完整")
        self.control.update(snapshot=config["snapshot"], files=dict(config["files"]))

    def verify_model(self, backend, profile):
        if self.size == "4b" and "snapshot" not in self.control:
            self._bind_snapshot(backend.config)
        super().verify_model(backend, profile)

    def quick_query(self, stage, key):
        if stage == "k":
            return K_PAIRS[key] in ((1, 2), (2, 1), (2, 2))
        return super().quick_query(stage, key)


class IJKSuite:
    def __init__(self, reference: EFGHRun, destination: Path):
        self.root = destination.resolve()
        self.reference = reference
        ad = reference.reference
        for original in (reference.source, ad.reference.root, ad.root, reference.root):
            if self.root.is_relative_to(original) or original.is_relative_to(self.root):
                raise ValueError("输出目录必须独立于历史实验")
        self.queries = build_queries(reference)
        self.queries_sha256 = digest({s: {k: vars(q) for k, q in pool.items()} for s, pool in self.queries.items()})
        self.reference_sha256 = digest([reference.meta, reference.ordered_answers("f"), reference.ordered_answers("h")])
        self.runs = {size: IJKRun(self, size) for size in SIZES}
