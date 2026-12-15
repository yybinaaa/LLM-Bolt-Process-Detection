"""Score E/F against A and G/H against D using the same strict answers."""
from __future__ import annotations

import json
from collections import Counter

from .ad_control import score_ad
from .efgh import TITLES
from .protocol import compact
from .runner import save


def _score(exp, stage):
    stats, rows = score_ad(exp, stage, exp.selected[stage])
    if exp.tasks[stage] == "d":
        distribution = Counter()
        for key, row in rows.items():
            seq = exp.timeline(stage, key)
            row["constant"] = len(set(seq)) == 1
            pred = row["prediction"]
            if pred is None:
                continue
            i, j = pred["first_step"], pred["evidence_step"]
            distribution["合规" if i is None else f"{i}/{j}"] += 1
            row["first_one"] = i == 1
            row["claimed_violation"] = i is not None
            row["witness_valid"] = i is not None and i < j and seq[i-1] > seq[j-1]
        for field in ("first_one", "claimed_violation", "witness_valid", "constant"):
            stats[field] = sum(bool(r.get(field)) for r in rows.values())
        stats["constant_correct"] = sum(r["constant"] and r["exact"] for r in rows.values())
        stats["nonconstant_exact"] = stats["exact"] - stats["constant_correct"]
        stats["prediction_counts"] = dict(distribution.most_common())
    return stats, rows


def results(exp):
    controls, old = {}, {}
    for s in ("a", "d"):
        controls[s], old[s] = _score(exp.reference, s)
    stages, pairs = {}, []
    for s, task in exp.tasks.items():
        stats, rows = _score(exp, s)
        matched = [k for k, row in rows.items() if row["status"] != "pending"]
        stats.update(reference=task, paired=len(matched),
                     gained=sum(not old[task][k]["exact"] and rows[k]["exact"] for k in matched),
                     lost=sum(old[task][k]["exact"] and not rows[k]["exact"] for k in matched))
        stages[s] = stats
        pairs.extend(dict(stage=s, id=k, reference=old[task][k], current=rows[k]) for k in matched)
    outputs = [r["output"] for pool in exp.answers.values() for r in pool.values()]
    total = sum(r["total"] for r in stages.values())
    return dict(version=exp.meta["version"], profile=exp.profile, reference_sha256=exp.meta["reference_sha256"],
                planned=total, calls=len(outputs), pending=total-len(outputs), complete=len(outputs) == total,
                seconds=round(sum(o["latency_s"] for o in outputs), 2),
                peak_mib=max((o["peak_mib"] for o in outputs), default=0),
                controls=controls, stages=stages), pairs


def _show(answer):
    if "rc" in answer:
        return compact(answer["rc"])
    if answer["first_step"] is None:
        return "合规"
    return f"{answer['first_step']}/{answer['evidence_step']}"


def _display(row):
    if not row:
        return "待跑"
    if row["prediction"]:
        return _show(row["prediction"])
    return "空文本" if row["empty_text"] else row["status"]


def _comparison(pairs, ref, left, right):
    rows = {}
    for pair in pairs:
        if pair["stage"] in (left, right):
            item = rows.setdefault(pair["id"], {ref: pair["reference"]})
            item[pair["stage"]] = pair["current"]
    if not rows:
        return []
    lines = ["", f"|题号|标准答案|{ref.upper()}|{left.upper()}|{right.upper()}|", "|---|---|---|---|---|"]
    for key, item in sorted(rows.items()):
        expected = _show(item[ref]["expected"])
        answers = "|".join(_display(item.get(s)) for s in (ref, left, right))
        lines.append(f"|{key}|{expected}|{answers}|")
    return lines


def write_report(exp):
    report, pairs = results(exp)
    scores = {**report["controls"], **report["stages"]}
    lines = ["# Qwen3-1.7B 基础模型输入表达对照", "",
             f"新增调用 {report['calls']}/{report['planned']}，待运行 {report['pending']}。"
             f"累计生成 {report['seconds']} 秒，进程显存峰值 {report['peak_mib']} MiB。",
             "A、D 来自上轮基础模型。未完成题保留在计划分母中。由错转对和由对转错只计已配对的严格答案。", "",
             "|实验|已配对|格式有效|空文本|截断|严格全对|由错转对|由对转错|",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for s, title in TITLES.items():
        r = scores[s]
        lines.append(f"|{s.upper()} {title}|{r['paired']}/{r['total']}|{r['valid']}|{r['empty_text']}|"
                     f"{r['truncated']}|{r['exact']}/{r['total']}|{r['gained']}|{r['lost']}|")
    lines.extend(["", "## 空间定位", "",
                  "|实验|行正确|列正确|行列全对|原文能读出行列|原文读对|越界|行号等于步号|",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for s in "aef":
        r = scores[s]
        lines.append(f"|{s.upper()}|{r['row_ok']}|{r['col_ok']}|{r['exact']}/{r['total']}|{r['readable_rc']}|"
                     f"{r['diagnostic_rc_ok']}|{r['out_of_range']}|{r['step_as_row']}|")
    lines.append("\n原文诊断不改变严格评分。F 已逐步给出行列，测的是事件查找能力。")
    lines.extend(_comparison(pairs, "a", "e", "f"))
    lines.extend(["", "## 时序判断", "",
                  "|实验|结论正确|成对结论均对|误报|漏判|无效|首违正确|首违及有效证据|首违及最早证据|不同输入严格全对|",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for s in "dgh":
        r = scores[s]
        n = r["violation"]
        lines.append(f"|{s.upper()}|{r['verdict_ok']}/{r['total']}|{r['pairs_verdict_ok']}/{r['pairs']}|"
                     f"{r['false_alarm']}|{r['miss']}|{r['invalid']}|{r['first_ok']}/{n}|{r['evidence_ok']}/{n}|"
                     f"{r['earliest_ok']}/{n}|{r['unique_exact']}/{r['unique']}|")
    lines.append("")
    for s in "dgh":
        r = scores[s]
        lines.append(f"- {s.upper()} 在 {r['valid']} 条有效回答中判违规 {r['claimed_violation']} 次，"
                     f"判第 1 步违规 {r['first_one']} 次。不同输入结论正确 {r['unique_verdict_ok']}/{r['unique']} 组。")
    g = scores["g"]
    lines.extend(["", f"G 只看前 16 步。全部同批的序列严格全对 {g['constant_correct']}/{g['constant']}，"
                  f"其余序列严格全对 {g['nonconstant_exact']}/{g['total']-g['constant']}。"
                  "缩短序列也会改变题目难度。表中步号依次为首违步和最早证据步。"])
    lines.extend(_comparison(pairs, "d", "g", "h"))
    save(exp.root / "pairs.jsonl", "".join(compact(r) + "\n" for r in pairs))
    save(exp.root / "report.json", json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    save(exp.root / "report.md", "\n".join(lines) + "\n")
    return report
