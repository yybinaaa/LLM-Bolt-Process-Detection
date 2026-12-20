"""Score model final fields without filling them from the timeline or U bounds."""
from __future__ import annotations

from collections import Counter

from .tuv_protocol import boundary_first, position_scores


def score_row(row, parsed, output, setting):
    gold = row["target"]
    expected = gold["first_step"]
    p = parsed["prediction"] or {}
    i, j = p.get("first_step"), p.get("evidence_step")
    valid = parsed["status"] == "ok"
    hit = valid and expected is not None and i == expected
    bounds = parsed["bounds"]
    return dict(id=row["id"], split=row["split"], source=row["source"], recipe=row["recipe"],
                unseen_combo=row["unseen_combo"], gap=row["gap"], status=parsed["status"], setting=setting,
                expected_first=expected, expected_evidence=gold["evidence_step"], expected_rc=row["first_rc"],
                first_step=i, evidence_step=j, mapped_rc=row["cells"][i-1] if i else None,
                compliant=p.get("compliant"), first_ok=hit, joint_ok=hit and j == gold["evidence_step"],
                false_alarm=valid and gold["compliant"] and not p["compliant"],
                missed=valid and not gold["compliant"] and p["compliant"],
                verdict_ok=valid and p["compliant"] == gold["compliant"],
                witness_as_first=valid and expected is not None and i == gold["evidence_step"],
                step64=parsed.get("reported_first") == 64,
                bounds=bounds, expected_bounds=row["bounds"] if setting in ("u", "b0-u") else None,
                bounds_exact=bounds == row["bounds"],
                bounds_items_ok=sum(a == b for a,b in zip(bounds, row["bounds"])) if bounds else 0,
                bounds_self_consistent=valid and bounds is not None and boundary_first(bounds) == i,
                latency_s=output["latency_s"], completion_tokens=output["completion_tokens"],
                finish_reason=output["finish_reason"], peak_mib=output["peak_mib"])


def counts(rows):
    keys = ("first_ok", "joint_ok", "false_alarm", "missed", "verdict_ok", "witness_as_first", "step64")
    out = {key: sum(r[key] for r in rows) for key in keys}
    out["total"] = len(rows)
    out["violations"] = sum(r["expected_first"] is not None for r in rows)
    out["compliant"] = len(rows)-out["violations"]
    out["invalid"] = sum(r["status"] != "ok" for r in rows)
    out["statuses"] = dict(Counter(r["status"] for r in rows))
    out["first_ok_evidence_wrong"] = out["first_ok"] - out["joint_ok"]
    return out


def summarize(rows):
    out = counts(rows)
    out["sources"] = {name: counts([r for r in rows if r["source"] == name])
                      for name in sorted({r["source"] for r in rows})}
    out["positions"] = position_scores(rows)
    out["positions_by_source"] = {name: position_scores([r for r in rows if r["source"] == name])
                                  for name in out["sources"]}
    out["first_early_mid_late"] = {f"{lo}-{hi}": counts([r for r in rows if r["expected_first"] is not None
                                                       and lo <= r["expected_first"] <= hi])
                                   for lo, hi in ((1,8),(9,42),(43,63))}
    gaps = {"1": (1,1), "2-7": (2,7), "8+": (8,63)}
    out["evidence_gaps"] = {name: counts([r for r in rows if r["gap"] is not None and lo <= r["gap"] <= hi])
                            for name,(lo,hi) in gaps.items()}
    out["unseen_combo"] = counts([r for r in rows if r["unseen_combo"]])
    out["original_lmn"] = counts([r for r in rows if r["source"] in ("pilot", "swap")])
    out["nested"] = counts([r for r in rows if r["source"] == "nested"])
    out["bounds"] = dict(exact=sum(r["bounds_exact"] for r in rows), items_ok=sum(r["bounds_items_ok"] for r in rows),
                         applicable=sum(r["expected_bounds"] is not None for r in rows),
                         self_consistent=sum(r["bounds_self_consistent"] for r in rows))
    out["seconds"] = round(sum(r["latency_s"] for r in rows), 3)
    out["peak_mib"] = max((r["peak_mib"] for r in rows), default=0)
    return out


def improvements(baseline, current):
    before = {r["id"]: r for r in baseline}
    after = {r["id"]: r for r in current}
    if before.keys() != after.keys():
        raise ValueError("同题对照题号不一致")
    if any(before[k]["expected_first"] != after[k]["expected_first"] for k in before):
        raise ValueError("同题对照标注不一致")
    return dict(gained=sum(after[k]["first_ok"] and not before[k]["first_ok"] for k in before),
                lost=sum(before[k]["first_ok"] and not after[k]["first_ok"] for k in before))


def best_checkpoint(scores):
    return min(scores, key=lambda step: (-scores[step]["first_ok"], scores[step]["false_alarm"],
                                        -scores[step]["joint_ok"], step))
