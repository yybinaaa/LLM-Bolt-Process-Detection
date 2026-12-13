"""Read an archived run in place. No backend, file writes or guessed answers."""
from __future__ import annotations

import json
from pathlib import Path

from .cases import datasets
from .diagnostics import diagnose
from .report import summarize
from .runner import interpret, items, manifest, read_records


def compare(source: Path) -> dict:
    """Require a complete original report and recompute each result from the raw generation."""
    meta = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    data = datasets()[meta["split"]]
    if manifest(data, meta["config"]) != meta:
        raise ValueError("数据、规则或版本与原始实验不一致")
    baseline = json.loads((source / "report.json").read_text(encoding="utf-8"))
    if baseline.get("manifest") != meta or not baseline.get("complete"):
        raise ValueError("需要同一实验的完整报告，请等原实验结束并生成 report.json")
    recorded = read_records(data, source)
    differences = []
    for stage, saved in recorded.items():
        pool = items(data, stage)
        for key, rec in saved.items():
            if rec["blocked"]:
                if rec["status"] != "skipped" or rec["output"] is not None or rec["parsed"] is not None:
                    raise ValueError(f"跳过记录有误 {stage}/{key}")
                continue
            new = interpret(rec["output"], stage, pool[key][0]["shape"], data["split"] == "pilot")
            if new["status"] != rec["status"] or new["parsed"] != rec["parsed"]:
                differences.append(f"{stage}/{key}")
            rec.update(new)
    result, rows = summarize(data, recorded)
    if not result["complete"]:
        raise ValueError("原始逐题记录不完整")
    # Compare with saved per-item scores as well as totals. Opposite errors can cancel.
    prior = {}
    for line in (source / "details.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = (row["stage"], row["id"])
        if key in prior:
            raise ValueError(f"逐题计分重复 {key}")
        prior[key] = row
    current = {(row["stage"], row["id"]): row for row in rows}
    changed_rows = ["/".join(k) for k in sorted(set(prior) | set(current)) if prior.get(k) != current.get(k)]
    # Old reports preserved completion order. A resumed run may list the same IDs
    # in dataset order. Compare membership with multiplicity, never drop any ID.
    for stage in ("restore", "zone"):
        baseline["stages"][stage]["failed_ids"].sort()
    changed_metrics = [key for key in result if result[key] != baseline.get(key)]
    return dict(match=not (differences or changed_rows or changed_metrics), split=data["split"],
                planned=result["planned"], calls=result["calls"], skipped=result["skipped"],
                changed_answers=sorted(differences), changed_rows=changed_rows, changed_metrics=changed_metrics,
                diagnostics=diagnose(data, recorded)["counts"])
