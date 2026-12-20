"""Independent queries over a frozen pilot. Ground truth never depends on model output."""
from __future__ import annotations

import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from boltcheck.parse import strip_thinking
from boltcheck.rectgrid import Layout, first_inversion

from .followup import PilotControl
from .protocol import _object, compact
from .runner import digest, save


LIMITS = {"a": 320, "b": 512, "c": 640, "d": 384}
TITLES = {"a": "单点定位", "b": "跨表查批次", "c": "重建批次序列", "d": "纯时序判步"}
QUICK_CASE = "pilot-0008"
# Frozen before inference. Each of the six unordered pairs of batch numbers occurs twice.
STEPS_BY_CASE = {f"pilot-{i:04d}": t for i, t in enumerate(
    (16, 42, 5, 52, 19, 28, 39, 17, 54, 12, 38, 50), start=1)}


@dataclass(frozen=True)
class Query:
    case_id: str
    prompt: str
    expected: dict
    rule: str | None = None


def location_question(step):
    return (f"从上到下数行，从左到右数列，都从1开始。第{step}步在第几行、第几列？"
            '只输出一个 JSON 对象，唯一字段 "rc" 的值为 [行号,列号]，不要抄表或解释。')


def timeline_input(timeline, *, indexed=False):
    if indexed:
        body = "\n".join(f"第{i}步 第{b}批" for i, b in enumerate(timeline, 1)) + "\n"
    else:
        body = f"{compact(timeline)}\n数组第一项是第1步。"
    return (f"按操作时间排列的批次序列为\n{body}"
            '必须先完成较小批次，同批顺序不限。若某一步后面还有批次更小的操作，该步就违规。')


def timeline_prompt(timeline, *, indexed=False, verdict_only=False):
    rule = timeline_input(timeline, indexed=indexed)
    if verdict_only:
        return (rule + '仅判断给出的操作顺序是否合规。只输出一个 JSON 对象，唯一字段 "compliant" '
                '为布尔值，合规填 true，存在违规填 false。不要抄序列或解释。')
    return (rule + '找最早违规步和最早能证明它违规的后续步。只输出一个 JSON 对象，'
            '仅含 "first_step" 和 "evidence_step" 两个字段。违规时填整数步号，合规时两项均填 null。'
            '不要抄序列或解释。')


def build_queries(data):
    if data["split"] != "pilot":
        raise ValueError("四项测试仅适用冻结的 8×8 试跑题")
    groups = {name: {} for name in LIMITS}
    pairs = Counter()
    for case in data["cases"]:
        case_id = case["id"]
        board = Layout.from_case(case)
        step = STEPS_BY_CASE[case_id]
        cells = [board.rc_of(position) for position in case["coords"]]
        if board.name != "8x8" or any(case["grid"][r-1][c-1] != k for k, (r, c) in enumerate(cells, 1)):
            raise ValueError(f"步骤表与原坐标不一致 {case_id}")
        table = f"步骤表，每格的数字是操作步号。\n{compact(case['grid'])}\n"
        groups["a"][case_id] = Query(case_id, table + location_question(step), {"rc": list(cells[step-1])})
        batches = []
        for task in case["tasks"]:
            key = task["id"]
            zone = data["zones"][task["zone"]]
            grid = zone["grid"]
            timeline = [grid[r-1][c-1] for r, c in cells]
            pair = first_inversion(timeline)
            expected = dict(first_step=pair[0]+1 if pair else None, evidence_step=pair[1]+1 if pair else None)
            if any(task["expected"][k] != v for k, v in expected.items()):
                raise ValueError(f"时序答案与原始标注不一致 {key}")
            tables = (table + f"分区表，每格的数字是批次。\n{compact(grid)}\n"
                      "两张表的相同行列代表同一颗螺栓。")
            batch = timeline[step-1]
            batches.append(batch)
            groups["b"][key] = Query(case_id, tables +
                f"先找到第{step}步，再读取该位置在分区表中的批次。"
                '只输出一个 JSON 对象，唯一字段 "batch" 为批次整数，不要抄表或解释。',
                {"batch": batch}, zone["rule"])
            groups["c"][key] = Query(case_id, tables +
                '按照步骤表的步号从1到64，依次读取对应位置的批次。只输出一个 JSON 对象，'
                '唯一字段 "batches" 为一维整数数组，恰好64项，每项为1到4的批次。不要抄表或解释。',
                {"batches": timeline}, zone["rule"])
            groups["d"][key] = Query(case_id, timeline_prompt(timeline), expected, zone["rule"])
        pairs[tuple(sorted(batches))] += 1
    if pairs != Counter({(i, j): 2 for i in range(1, 5) for j in range(i+1, 5)}):
        raise ValueError("配对题批次分布发生变化")
    return groups


def _decode(text, stage, max_step=64):
    obj = json.loads(text, object_pairs_hook=_object)
    fields = {"a": {"rc"}, "b": {"batch"}, "c": {"batches"}, "d": {"first_step", "evidence_step"},
              "i": {"position"}, "j": {"compliant"}, "k": {"compliant"},
              "l": {"first_step"}, "m": {"first_step"}, "o": {"choice"}, "p": {"has_violation"}}
    if not isinstance(obj, dict) or set(obj) != fields[stage]:
        raise ValueError("字段不匹配")

    def integer(value, high):
        return type(value) is int and 1 <= value <= high

    if stage in ("a", "c"):
        values, count, high = (obj["rc"], 2, 8) if stage == "a" else (obj["batches"], 64, 4)
        if not isinstance(values, list) or len(values) != count or not all(integer(v, high) for v in values):
            raise ValueError("数组长度或数字范围不符合要求")
    elif stage == "b" and not integer(obj["batch"], 4):
        raise ValueError("批次必须是1至4的整数")
    elif stage == "d" and not (all(v is None for v in obj.values()) or all(integer(v, max_step) for v in obj.values())):
        raise ValueError(f"两个步号须同时为空或同时为1至{max_step}的整数")
    elif stage == "i" and not (isinstance(obj["position"], str) and re.fullmatch(r"R0[1-8]C0[1-8]", obj["position"])):
        raise ValueError("位置须为两位行列号组成的编码，范围均为 01 到 08")
    elif stage in ("j", "k") and type(obj["compliant"]) is not bool:
        raise ValueError("合规标志必须为 JSON 布尔值")
    elif stage == "o" and obj["choice"] not in ("A", "B"):
        raise ValueError("只能选择 A 或 B")
    elif stage == "p" and type(obj["has_violation"]) is not bool:
        raise ValueError("范围判断必须为 JSON 布尔值")
    elif stage in ("l", "m") and not (stage == "l" and obj["first_step"] is None):
        if not integer(obj["first_step"], max_step):
            raise ValueError("首违步必须是序列中的整数步号")
    return obj


def interpret(stage, output, *, max_step=64):
    """A unique trailing JSON object is diagnostic only. Never score truncated text."""
    if output["finish_reason"] != "stop":
        return dict(status="truncated" if output["finish_reason"] == "length" else "generation_error",
                    parsed=None, candidate=None)
    text = strip_thinking(output["text"]).strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.S)
    body = fence[1] if fence else text
    try:
        return dict(status="ok", parsed=_decode(body, stage, max_step), candidate=None)
    except (ValueError, RecursionError):
        pass
    if body.count("{") == 1 and body.index("{") > 0:
        try:
            inner = _decode(body[body.index("{"):], stage, max_step)
            return dict(status="extra_text", parsed=None, candidate=inner)
        except (ValueError, RecursionError):
            pass
    return dict(status="invalid" if body else "empty", parsed=None, candidate=None)


class ProbeRun(PilotControl):
    profile = "pipeline"
    tasks = {s: s for s in LIMITS}
    step_counts = {"d": 64}

    def parse_answer(self, stage, output):
        return interpret(self.tasks[stage], output, max_step=self.step_counts.get(stage, 64))

    def timeline(self, stage, key):
        return self.queries["c"][key].expected["batches"][:self.step_counts[stage]]

    def __init__(self, source: Path, destination: Path):
        super().__init__(source, destination)
        self.source = source.resolve()
        self.queries = build_queries(self.data)
        self.meta = dict(version="pilot-probes-v1", baseline_sha256=self.fingerprint,
                         config=self.control, limits=LIMITS, steps=STEPS_BY_CASE,
                         queries_sha256=digest({s: {k: vars(q) for k, q in pool.items()}
                                                for s, pool in self.queries.items()}))
        self.selected = {s: list(pool) for s, pool in self.queries.items()}
        self.load_answers()

    def load_answers(self):
        self.answers = {s: {} for s in self.tasks}
        manifest = self.root / "manifest.json"
        if manifest.exists():
            if json.loads(manifest.read_text(encoding="utf8")) != self.meta:
                raise ValueError("基线或配置发生变化，请换用新的 --tag")
        elif self.root.exists() and any(self.root.iterdir()):
            raise ValueError("目标目录非空且缺少实验清单，请检查 --tag")
        for stage, keys in self.selected.items():
            limit = self.meta["limits"][stage]
            for key in keys:
                query = self.queries[stage][key]
                path = self.root / stage / (key + ".json")
                if not path.exists():
                    continue
                row = json.loads(path.read_text(encoding="utf8"))
                checksum = row.pop("sha256", None)
                if (checksum != digest(row) or row["id"] != key or row["stage"] != stage
                        or row["prompt"] != query.prompt or row["limit"] != limit
                        or row["result"] != self.parse_answer(stage, row["output"])):
                    raise ValueError(f"已存回答损坏或不匹配 {path}")
                if self.meta.get("trace_tokens"):
                    validate_trace(row["output"], limit)
                self.answers[stage][key] = row

    def quick_query(self, stage, key):
        return self.queries[stage][key].case_id == QUICK_CASE

    def ordered_answers(self, stage):
        """Match reload order even when a just-completed run was shuffled or resumed."""
        records = self.answers[stage]
        return {k: records[k] for k in self.queries[stage] if k in records}

    def run(self, stage, backend, *, quick=False):
        if stage not in self.selected:
            raise ValueError(f"本次实验未选择 {stage}")
        self.verify_model(backend, self.profile)
        save(self.root / "manifest.json", compact(self.meta) + "\n", immutable=True)
        pool = self.queries[stage]
        limit = self.meta["limits"][stage]
        keys = list(self.selected[stage])
        random.Random(f"{self.data['seed']}-probe-{stage}").shuffle(keys)
        for key in keys:
            query = pool[key]
            if key in self.answers[stage] or (quick and not self.quick_query(stage, key)):
                continue
            # Fresh conversation. Never forward IDs, labels or other answers.
            out = backend(stage, query.prompt, limit)
            if self.meta.get("trace_tokens"):
                validate_trace(out, limit)
            result = self.parse_answer(stage, out)
            row = dict(stage=stage, id=key, prompt=query.prompt, limit=limit,
                       output=out, result=result, time_utc=datetime.now(timezone.utc).isoformat())
            path = self.root / stage / (key + ".json")
            save(path, compact(dict(row, sha256=digest(row))) + "\n", immutable=True)
            self.answers[stage][key] = row
            print(f"{stage.upper()} {len(self.answers[stage])}/{len(keys)} {key} "
                  f"{result['status']} {out['completion_tokens']} tokens", flush=True)


def validate_trace(output, limit):
    trace = output.get("trace", {})
    ids, eos = trace.get("ids"), trace.get("eos_id")
    if (not isinstance(ids, list) or len(ids) != output["completion_tokens"] or len(ids) > limit
            or type(eos) is not int or eos < 0 or any(type(i) is not int or i < 0 for i in ids)
            or not isinstance(trace.get("raw_text"), str)):
        raise ValueError("生成 token 记录缺失或长度不符")
    stop = "eos" if ids and ids[-1] == eos else "limit" if len(ids) == limit else "other"
    if (eos in ids[:-1] or trace.get("stop") != stop
            or (stop == "limit") != (output["finish_reason"] == "length")):
        raise ValueError("生成 token 与停止原因不符")
