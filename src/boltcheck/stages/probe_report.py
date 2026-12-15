"""Score each ability independently, including invalid and pending calls in planned totals."""
from __future__ import annotations

import json
from collections import Counter, defaultdict

from .probes import LIMITS, STEPS_BY_CASE, TITLES
from .protocol import compact
from .runner import digest, save


def _details(exp, probe):
    stage = exp.tasks[probe]
    for key, q in exp.queries[probe].items():
        saved = exp.answers[probe].get(key, {})
        result = saved.get("result", {})
        pred = result.get("parsed")
        candidate = result.get("candidate")
        actual = q.expected
        step = STEPS_BY_CASE[q.case_id]
        row = dict(id=key, case=q.case_id, stage=probe, rule=q.rule,
                   status=result.get("status", "pending"), expected=actual, prediction=pred,
                   exact=pred == actual, candidate=candidate, candidate_exact=candidate == actual,
                   prompt_sha256=digest(q.prompt))
        if stage in ("a", "b"):
            row["step"] = step
        if stage == "a":
            row["row_ok"] = pred is not None and pred["rc"][0] == actual["rc"][0]
            row["col_ok"] = pred is not None and pred["rc"][1] == actual["rc"][1]
        elif stage == "b":
            row["a_exact"] = _prediction(exp, "a", q.case_id) == exp.queries["a"][q.case_id].expected
        elif stage == "c":
            seq = pred["batches"] if pred else None
            wrong = ([i for i, (a, b) in enumerate(zip(actual["batches"], seq), 1) if a != b]
                     if seq else None)
            single = _prediction(exp, "b", key)
            row.update(hits=64-len(wrong) if seq else 0, first_difference=wrong[0] if wrong else None,
                       probe_step=step, probe_ok=bool(seq and seq[step-1] == actual["batches"][step-1]),
                       b_exact=single == exp.queries["b"][key].expected)
        elif stage == "d":
            # Use the standard timeline, even when the generated answer to C is wrong.
            seq = exp.timeline(probe, key)
            violation = actual["first_step"] is not None
            i = pred["first_step"] if pred else None
            j = pred["evidence_step"] if pred else None
            first = violation and i == actual["first_step"]
            row.update(violation=violation, verdict_ok=pred is not None and (i is not None) == violation,
                       first_ok=first, evidence_ok=first and j > i and seq[j-1] < seq[i-1],
                       earliest_ok=first and j == actual["evidence_step"],
                       false_alarm=not violation and i is not None, miss=violation and pred is not None and i is None)
        yield row


def _prediction(exp, stage, key):
    return exp.answers[stage].get(key, {}).get("result", {}).get("parsed")


def _stats(stage, rows):
    counts = Counter(r["status"] for r in rows)
    n = len(rows)
    out = dict(total=n, pending=counts["pending"], calls=n-counts["pending"], valid=counts["ok"],
               truncated=counts["truncated"], statuses=dict(counts),
               invalid=n-counts["ok"]-counts["pending"])
    fields = {"a": ("row_ok", "col_ok"), "b": ("a_exact",), "c": ("hits", "probe_ok", "b_exact"),
              "d": ("violation", "verdict_ok", "first_ok", "evidence_ok", "earliest_ok", "false_alarm", "miss")}
    for k in ("exact", "candidate_exact", *fields[stage]):
        out[k] = sum(r[k] for r in rows)
    if stage in ("b", "c", "d"):
        pairs = defaultdict(list)
        for row in rows:
            pairs[row["case"]].append(row)
        out["pairs"] = len(pairs)
        out["pairs_exact"] = sum(all(r["exact"] for r in pair) for pair in pairs.values())
        if stage == "d":
            out["pairs_verdict_ok"] = sum(all(r["verdict_ok"] for r in pair) for pair in pairs.values())
    if stage == "b":
        out["both_ab"] = sum(r["a_exact"] and r["exact"] for r in rows)
    if stage == "c":
        out.update(total_steps=n*64, valid_steps=out["valid"]*64,
                   b_and_probe_ok=sum(r["b_exact"] and r["probe_ok"] for r in rows))
    if stage == "d":
        unique = defaultdict(list)
        for row in rows:
            unique[row["prompt_sha256"]].append(row)
        # No cherry-picking among repeated prompts. Require every repetition to pass.
        out.update(unique=len(unique), unique_exact=sum(all(x["exact"] for x in g) for g in unique.values()),
                   unique_complete=sum(all(x["status"] != "pending" for x in g) for g in unique.values()),
                   unique_verdict_ok=sum(all(x["verdict_ok"] for x in g) for g in unique.values()),
                   inconsistent=sum(len({compact(x["prediction"]) for x in g if x["status"] != "pending"}) > 1
                                    for g in unique.values()))
    return out


def score_subset(exp, stage, keys):
    """Score a fixed set of IDs using the original probe metrics and denominators."""
    selected = set(keys)
    rows = [row for row in _details(exp, stage) if row["id"] in selected]
    if len(rows) != len(keys):
        raise ValueError("对照题号不存在或重复")
    return _stats(exp.tasks[stage], rows), rows


def results(exp):
    groups = {s: list(_details(exp, s)) for s in LIMITS}
    stages = {s: _stats(s, rows) for s, rows in groups.items()}
    planned = sum(v["total"] for v in stages.values())
    outputs = [row["output"] for group in exp.answers.values() for row in group.values()]
    return dict(version=exp.meta["version"], baseline_sha256=exp.fingerprint,
                complete=len(outputs) == planned, planned=planned, calls=len(outputs),
                pending=planned-len(outputs), stages=stages,
                seconds=round(sum(o["latency_s"] for o in outputs), 2),
                peak_mib=max((o["peak_mib"] for o in outputs), default=0)), groups


def write_report(exp):
    report, groups = results(exp)
    pending = report["pending"]
    lines = ["# 1.7B 四项能力测试", "",
             "全部完成。" if not pending else f"**进度报告，尚有 {pending} 题待运行。以下分母保留计划题数。**",
             f"调用 {report['calls']}/{report['planned']}，累计生成 {report['seconds']} 秒，显存峰值 {report['peak_mib']} MiB。",
             "", "|测试|已跑|格式有效|截断|严格全对|额外文字后答案正确，单列|",
             "|---|---:|---:|---:|---:|---:|"]
    for stage, s in report["stages"].items():
        lines.append(f"|{stage.upper()} {TITLES[stage]}|{s['calls']}/{s['total']}|{s['valid']}|"
                     f"{s['truncated']}|{s['exact']}/{s['total']}|{s['candidate_exact']}|")
    a, b, c, d = (report["stages"][s] for s in "abcd")
    lines.extend(["", "## 逐步核对", "",
                  f"- A 行号正确 {a['row_ok']}/12，列号正确 {a['col_ok']}/12。",
                  f"- B 同段两条规则都正确 {b['pairs_exact']}/12 对。A 定位正确的 {b['a_exact']} 道对应 B 题中，"
                  f"B 正确 {b['both_ab']} 道。",
                  f"- C 逐步正确 {c['hits']}/{c['total_steps']}。格式有效的序列共覆盖 {c['valid_steps']} 步。"
                  f"与 B 相同位置读对 {c['probe_ok']}/24，两项同时读对 {c['b_and_probe_ok']}/24。",
                  f"- D 合规结论正确 {d['verdict_ok']}/24，同段两条规则的结论都对 {d['pairs_verdict_ok']}/12 对。"
                  f"误报 {d['false_alarm']}，漏判 {d['miss']}，无效 {d['invalid']}。",
                  f"- D 在 12 道真实违规题中，首违步正确 {d['first_ok']}/12，首违和任一有效证据正确 "
                  f"{d['evidence_ok']}/12，首违和最早证据正确 {d['earliest_ok']}/12。",
                  f"- D 按相同输入合并，{d['unique_complete']}/{d['unique']} 组跑完，结论全对 "
                  f"{d['unique_verdict_ok']}/{d['unique']} 组，含证据全对 {d['unique_exact']}/{d['unique']} 组。"
                  f"同一输入解析结果不一致 {d['inconsistent']} 组。",
                  "", "每题独立使用标准输入。D 严格全对要求合规题两项为空，违规题给出首违及最早证据。"
                  "无效输出不给分，也不计为误报或漏判。逐题结果见 details.jsonl。"])
    save(exp.root / "details.jsonl", "".join(compact(r) + "\n" for rows in groups.values() for r in rows))
    save(exp.root / "report.json", json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    save(exp.root / "report.md", "\n".join(lines) + "\n")
    print("\n".join(lines))
    print(exp.root / "report.md")
    return report
