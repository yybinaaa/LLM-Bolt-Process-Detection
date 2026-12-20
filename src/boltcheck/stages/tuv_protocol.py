"""T/U/V prompts, strict final-answer parsing and fixed-position reporting."""
from __future__ import annotations

import json
import re

from boltcheck.parse import strip_thinking

from .probes import timeline_input, timeline_prompt
from .protocol import _object

VERSION = "tuv-prompts-v1"
FINAL = {"compliant", "first_step", "evidence_step"}


def main_prompt(sequence, *, bounds=False):
    body = (timeline_input(sequence, indexed=True)
            + "找出最早违规的操作，以及该操作之后最早出现的更小批次操作。"
            '只输出一个 JSON 对象。"compliant" 为布尔值，'
            '"first_step" 与 "evidence_step" 为原始步号，合规时两个步号均填 null。')
    if bounds:
        body += ('先在 "bounds" 中依次填写阈值 g 为 1、2、3 的统计。每项为两元素数组，'
                 '前者是首个批号大于 g 的步号，后者是最后一个批号不大于 g 的步号。'
                 '然后填写 "compliant"、"first_step"、"evidence_step"。')
    return body + "不要抄序列或解释。"


def gate_prompt(sequence):
    return timeline_prompt(sequence, indexed=True, verdict_only=True)


def choice_prompt(sequence, a, b):
    return (timeline_input(sequence, indexed=True)
            + f"候选 A 为第{a}步，候选 B 为第{b}步。哪一个是整条序列最早违规的操作？"
            '只输出一个 JSON 对象，唯一字段 "choice" 填字符串 "A" 或 "B"。不要解释。')


def evidence_prompt(sequence, step):
    return (timeline_input(sequence, indexed=True)
            + f"只看第{step}步之后的操作，找出第一次出现比第{step}步批次更小的操作。"
            '只输出一个 JSON 对象，唯一字段 "evidence_step" 填该操作的原始步号，'
            '不存在则填 null。不要解释。')


def _step(value):
    return type(value) is int and 1 <= value <= 64


def parse_final(output, *, bounds=False):
    """Keep any malformed U statistics separate from the model's final answer."""
    reason = output["finish_reason"]
    if reason != "stop":
        return dict(status="truncated" if reason == "length" else "generation_error", prediction=None,
                    bounds=None, reported_first=None)
    text = strip_thinking(output["text"]).strip()
    fence = re.fullmatch(r"\x60\x60\x60(?:json)?\s*(.*?)\s*\x60\x60\x60", text, re.S)
    reported = None
    try:
        obj = json.loads(fence[1] if fence else text, object_pairs_hook=_object)
        if isinstance(obj, dict) and _step(obj.get("first_step")):
            reported = obj["first_step"]
        if not isinstance(obj, dict) or not FINAL <= obj.keys() or obj.keys() - FINAL - ({"bounds"} if bounds else set()):
            raise ValueError("field names")
        final = {key: obj[key] for key in ("compliant", "first_step", "evidence_step")}
        ok, i, j = final.values()
        if type(ok) is not bool:
            raise ValueError("compliant must be boolean")
        if not ((ok and i is None and j is None) or (not ok and _step(i) and _step(j) and i < j)):
            raise ValueError("invalid steps or conflicting verdict")
    except (ValueError, RecursionError):
        return dict(status="invalid" if text else "empty", prediction=None, bounds=None, reported_first=reported)
    stats = obj.get("bounds") if bounds else None
    valid_stats = (isinstance(stats, list) and len(stats) == 3
                   and all(isinstance(p, list) and len(p) == 2 and all(_step(k) for k in p) for p in stats))
    return dict(status="ok", prediction=final, bounds=stats if valid_stats else None, reported_first=reported)


def boundary_first(stats):
    return min((left for left, right in stats if left < right), default=None)


def position_scores(rows):
    """Count errors against true first steps. Use separate calls for each test set."""
    summary = {}
    for name, lo, hi in (("1-8", 1, 8), ("9-63", 9, 63)):
        group = [row for row in rows if row["expected_first"] is not None
                 and lo <= row["expected_first"] <= hi]
        summary[name] = dict(total=len(group), hit=0, early=0, late=0, late_by_one=0, missed=0, invalid=0)
        for row in group:
            expected, first = row["expected_first"], row["first_step"]
            counts = summary[name]
            if row["status"] != "ok":
                counts["invalid"] += 1
            elif first is None:
                counts["missed"] += 1
            elif first == expected:
                counts["hit"] += 1
            elif first < expected:
                counts["early"] += 1
            else:
                counts["late"] += 1
                counts["late_by_one"] += first == expected+1
    return summary
