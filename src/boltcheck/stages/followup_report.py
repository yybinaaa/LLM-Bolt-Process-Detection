"""Matched comparisons with frozen pilot denominators and separate format diagnostics."""
from __future__ import annotations

import json

from .diagnostics import diagnose
from .followup import TRIALS
from .protocol import EXTRA, STEPS, compact
from .report import summarize
from .runner import items, save


def _score(exp, stage, saved):
    data = exp.data
    records = {s: {} for s in STEPS + EXTRA}
    records[stage] = saved
    overall, rows = summarize(data, records)
    scores = overall["stages"][stage]
    errors = diagnose(data, records)["counts"].get(stage, {})
    scores.update(truncated=errors.get("truncated", 0), counts=errors,
                  valid=scores["calls"] - scores["invalid"], seconds=overall["generation_s"],
                  peak_mib=overall["peak_mib"])
    if stage == "zone":
        scores["rules"] = {}
        for key, z in data["zones"].items():
            pred = saved.get(key, {}).get("parsed")
            hits = sum(x == y for row, gold in zip(pred, z["grid"]) for x, y in zip(row, gold)) if pred else None
            scores["rules"][z["rule"]] = dict(
                status=saved.get(key, {}).get("status", "pending"), correct_cells=hits,
                exact=pred == z["grid"], prediction=pred, expected=z["grid"])
        return scores, []
    details = []
    pool = items(data, stage)
    for row in rows:
        key = row["id"]
        if row["stage"] != stage or key not in saved:
            continue
        case, task = pool[key]
        text = "".join(saved[key]["output"]["text"].split())
        copied = all(compact(g) in text for g in (case["grid"], data["zones"][task["zone"]]["grid"]))
        details.append(dict(row, copied_both=copied, finish=saved[key]["output"]["finish_reason"],
                            tokens=saved[key]["output"]["completion_tokens"]))
    scores["copied_both"] = sum(r["copied_both"] for r in details)
    return scores, details


def results(exp):
    zones = {"old-zone": _score(exp, "zone", exp.baseline["zone"])[0]}
    for name in ("base-zone", "example-zone"):
        zones[name] = _score(exp, "zone", exp.answers[name])[0]
    old, prior = _score(exp, "standard", exp.baseline["standard"])
    new, current = _score(exp, "standard", exp.answers["long-judge"])
    prior = {r["id"]: r for r in prior}
    matched = [dict(id=r["id"], original=prior[r["id"]], extended=r) for r in current]
    planned = sum(len(v) for v in exp.prompts.values())
    calls = sum(len(v) for v in exp.answers.values())
    return dict(baseline_sha256=exp.fingerprint, complete=calls == planned, planned=planned,
                calls=calls, pending=planned-calls,
                seconds=round(sum(s["seconds"] for s in (zones["base-zone"], zones["example-zone"], new)), 2),
                zones=zones, judges={"old-384": old, "new-1536": new},
                transitions=dict(
                    formerly_truncated=sum(m["original"]["finish"] == "length" for m in matched),
                    now_finished=sum(m["original"]["finish"] == "length" and
                                     m["extended"]["finish"] == "stop" for m in matched),
                    now_valid=sum(m["original"]["finish"] == "length" and
                                  m["extended"]["status"] == "ok" for m in matched))), matched


def _cell(rule):
    if rule["status"] == "pending":
        return "待运行"
    if rule["status"] != "ok":
        return "无效"
    return f"{rule['correct_cells']}/64"


def write_followup(exp):
    report, matched = results(exp)
    labels = {"old-zone": "首轮 LoRA", "base-zone": "基础模型", "example-zone": "LoRA 加示例",
              "old-384": "首轮 384", "new-1536": "本轮 1536"}
    lines = ["# 1.7B 三组补充实验", "",
             "补充实验已全部完成。" if report["complete"] else "**尚未完成。未运行题保留在分母中，当前计数仅供查看进度。**",
             f"新增调用 {report['calls']}/{report['planned']}，累计生成 {report['seconds']} 秒。首轮对照不计入调用数。",
             "", "## 分区", "", "每条规则独立生成一张 8×8 表。后三列为严格解析通过后填对的格数。", "",
             "|条件|已跑|截断|格式有效|整表正确|逐圈|逐行|逐列|", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, s in report["zones"].items():
        cells = "|".join(_cell(s["rules"][rule]) for rule in ("ring", "row", "col"))
        lines.append(f"|{labels[name]}|{s['calls']}/3|{s['truncated']}|{s['valid']}/3|{s['exact']}/3|{cells}|")
    lines.extend(["", "## 两张标准表判步", "",
                  "|上限|已跑|截断|抄两表|格式有效|结论正确|成对都对|首违步|首违和位置|首违和有效证据|",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for name, s in report["judges"].items():
        lines.append(f"|{labels[name]}|{s['calls']}/24|{s['truncated']}|{s['copied_both']}|{s['valid']}/24|"
                     f"{s['verdict_ok']}/24|{s['pairs_ok']}/12|{s['first_ok']}/12|{s['location_ok']}/12|"
                     f"{s['evidence_ok']}/12|")
    t = report["transitions"]
    lines.extend(["", f"已配对的题中，首轮截断 {t['formerly_truncated']} 道，延长后正常停止 {t['now_finished']} 道，"
                  f"通过严格解析 {t['now_valid']} 道。",
                  "“抄两表”按去除空白后是否包含两张完整输入矩阵统计。格式无效时无法据此判断推理能力。",
                  "首违、位置和证据只统计真实违规题。逐题对比见 judge_pairs.jsonl，分区表与错误类型见 report.json。"])
    save(exp.root / "judge_pairs.jsonl", "".join(compact(m) + "\n" for m in matched))
    save(exp.root / "report.json", json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    save(exp.root / "report.md", "\n".join(lines) + "\n")
    print("\n".join(lines))
    print(exp.root / "report.md")
    return report
