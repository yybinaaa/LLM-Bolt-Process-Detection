"""Explain failures separately from the frozen strict success metrics."""
from __future__ import annotations

import json
from collections import Counter

from .protocol import parse, task_type
from .runner import items


def inspect_invalid(output, task, shape, pilot):
    """Inspect a JSON suffix for diagnosis only. Never pass recovered data to the next stage."""
    if output["finish_reason"] != "stop":
        return "truncated" if output["finish_reason"] == "length" else "generation_error", None
    raw = output["text"].strip()
    start = raw.find("{")
    if start < 0:
        return "not_json", None
    try:
        obj, end = json.JSONDecoder().raw_decode(raw, start)
    except (ValueError, RecursionError):
        return "not_json", None
    if task == "judge" and ("first_violation_step" in obj or "block_max" in obj):
        # Old block reasoning lacks a witness. Guessing one would inflate the new score.
        return "legacy_judge", None
    try:
        inner = parse(raw[start:end], task, shape, pilot)
    except (ValueError, RecursionError):
        return "invalid_fields", None
    return "extra_text", inner


def diagnose(data, records):
    counts, issues = {}, []
    for stage, saved in records.items():
        if not saved:
            continue
        pool = items(data, stage)
        summary = Counter()
        for key, rec in saved.items():
            obj, q = pool[key]
            prediction = rec["parsed"]
            if rec["status"] == "skipped":
                kind = "upstream_invalid"
            elif rec["status"] == "invalid":
                kind, inner = inspect_invalid(rec["output"], task_type(stage), obj["shape"],
                                              data["split"] == "pilot")
                if inner is not None and q is None and inner != obj["grid"]:
                    kind = "extra_text_and_wrong_grid"
            elif q is None:
                if len(prediction) != len(obj["grid"]) or len(prediction[0]) != len(obj["grid"][0]):
                    kind = "wrong_shape"
                else:
                    kind = "correct" if prediction == obj["grid"] else "wrong_grid"
            else:
                expected = q["expected"]
                if prediction["verdict"] == "待核对":
                    kind = "review"
                else:
                    kind = next(("wrong_" + field for field in
                                 ("verdict", "first_step", "first_rc", "evidence_step")
                                 if prediction[field] != expected[field]), "correct")
            summary[kind] += 1
            if kind != "correct":
                issues.append(dict(stage=stage, id=key, kind=kind, blocked=rec["blocked"]))
        counts[stage] = dict(summary)
    return dict(counts=counts, issues=issues)
