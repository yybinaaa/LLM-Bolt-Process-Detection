"""Matched 1.7B base vs archived LoRA probes. No generation is needed for the reference."""
from __future__ import annotations

import json
import re
from pathlib import Path

from .probe_report import score_subset
from .probes import LIMITS, QUICK_CASE, ProbeRun
from .protocol import compact
from .runner import digest, save


class ADControl(ProbeRun):
    """Select A and D or an isolated, optional two-question LoRA token check."""

    def __init__(self, reference: ProbeRun, destination: Path, *, trace_lora=False):
        self.root = destination.resolve()
        for original in (reference.root, reference.source):
            if self.root.is_relative_to(original) or original.is_relative_to(self.root):
                raise ValueError("输出目录必须独立于首轮和原始四项实验")
        self.reference = reference
        self.source = reference.source
        self.data = reference.data
        self.fingerprint = reference.fingerprint
        self.profile = "pipeline" if trace_lora else "base"
        self.control = reference.control
        self.queries = reference.queries
        self.selected = {s: list(self.queries[s]) for s in ("a", "d")}
        if trace_lora:
            self.selected = {"d": [k for k, q in self.queries["d"].items() if q.case_id == QUICK_CASE]}
        inputs = {}
        for s, keys in self.selected.items():
            for key in keys:
                # ProbeRun validated each raw prompt, output, digest, limit and parsed result.
                if key not in reference.answers[s]:
                    raise ValueError(f"原始 LoRA 回答缺失 {s}/{key}")
                inputs[f"{s}/{key}"] = digest(reference.answers[s][key])
        self.meta = dict(version="ad-control-v1", config=self.expected_config(self.profile),
                         baseline_sha256=reference.fingerprint, reference_sha256=digest([reference.meta, inputs]),
                         trace_tokens=True, selected=self.selected, limits={s: LIMITS[s] for s in self.selected})
        self.load_answers()


def _read_rc(row, text):
    """Recover only an unambiguous row/column pair for diagnostics, including invalid indices."""
    if row["status"] in ("pending", "truncated", "generation_error"):
        return None
    if row["prediction"]:
        return row["prediction"]["rc"]
    matches = set()
    for pattern in (r"第\s*(\d+)\s*行[，、,\s]*第\s*(\d+)\s*列",
                    r"行号\s*[:：]\s*(\d+)[，、,\s]*列号\s*[:：]\s*(\d+)",
                    r'"rc"\s*:\s*\[\s*(\d+)\s*,\s*(\d+)\s*\]'):
        for x, y in re.findall(pattern, text):
            if len(x) <= 5 and len(y) <= 5:
                matches.add((int(x), int(y)))
    return list(next(iter(matches))) if len(matches) == 1 else None


def score_ad(exp, stage, keys):
    """Score the A/D schemas and collect token and free-text diagnostics."""
    spatial = exp.tasks[stage] == "a"
    stats, rows = score_subset(exp, stage, keys)
    for row in rows:
        out = exp.answers[stage].get(row["id"], {}).get("output")
        if not out:
            continue
        trace = out.get("trace")
        row["finish_reason"] = out["finish_reason"]
        row["tokens"] = out["completion_tokens"]
        row["empty_text"] = not out["text"].strip()
        row["first_token_eos"] = trace["ids"] == [trace["eos_id"]] if trace else None
        if spatial:
            rc = _read_rc(row, out["text"])
            row["diagnostic_rc"] = rc
            row["diagnostic_rc_ok"] = rc == row["expected"]["rc"]
            row["out_of_range"] = rc is not None and any(v < 1 or v > 8 for v in rc)
            row["step_as_row"] = rc is not None and rc[0] == row["step"]
    stats["empty_text"] = sum(bool(r.get("empty_text")) for r in rows)
    stats["trace_count"] = sum(r.get("first_token_eos") is not None for r in rows)
    stats["first_token_eos"] = sum(r.get("first_token_eos") is True for r in rows) if stats["trace_count"] else None
    if spatial:
        for field in ("diagnostic_rc_ok", "out_of_range", "step_as_row"):
            stats[field] = sum(bool(r.get(field)) for r in rows)
        stats["readable_rc"] = sum(r.get("diagnostic_rc") is not None for r in rows)
    return stats, {r["id"]: r for r in rows}


def results(exp):
    stages, pairs = {}, []
    for s, keys in exp.selected.items():
        old, a = score_ad(exp.reference, s, keys)
        new, b = score_ad(exp, s, keys)
        matched = [k for k in keys if b[k]["status"] != "pending"]
        stages[s] = dict(lora=old, current=new, paired=len(matched),
                         gained=sum(not a[k]["exact"] and b[k]["exact"] for k in matched),
                         lost=sum(a[k]["exact"] and not b[k]["exact"] for k in matched),
                         empty_to_text=sum(a[k]["empty_text"] and not b[k]["empty_text"] for k in matched),
                         empty_to_valid=sum(a[k]["empty_text"] and b[k]["status"] == "ok" for k in matched))
        pairs.extend(dict(stage=s, id=k, lora=a[k], current=b[k]) for k in matched)
    outputs = [r["output"] for group in exp.answers.values() for r in group.values()]
    total = sum(map(len, exp.selected.values()))
    return dict(profile=exp.profile, reference_sha256=exp.meta["reference_sha256"],
                complete=len(outputs) == total, planned=total, calls=len(outputs), pending=total-len(outputs),
                seconds=round(sum(o["latency_s"] for o in outputs), 2),
                peak_mib=max((o["peak_mib"] for o in outputs), default=0), stages=stages), pairs


def _answer(row):
    if row["status"] != "ok":
        if row["first_token_eos"]:
            return "首个 token 即 EOS"
        return "空文本" if row["empty_text"] else row["status"]
    return _steps(row["prediction"])


def _steps(answer):
    if answer["first_step"] is None:
        return "合规"
    return f"第{answer['first_step']}步 / 第{answer['evidence_step']}步"


def write_report(exp):
    report, pairs = results(exp)
    title = "基础模型" if exp.profile == "base" else "LoRA 复测"
    lines = [f"# Qwen3-1.7B · {title}与原 LoRA 对照", "",
             "本轮已完成。" if report["complete"] else "**进度报告，未运行题仍保留在计划分母中。**",
             f"新增调用 {report['calls']}/{report['planned']}，累计生成 {report['seconds']} 秒，"
             f"进程显存峰值 {report['peak_mib']} MiB。", "",
             "|测试|条件|已跑|空文本|首个 token 即 EOS|截断|严格格式有效|严格全对|",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for s, group in report["stages"].items():
        for key, name in (("lora", "原 LoRA"), ("current", title)):
            r = group[key]
            eos = r["first_token_eos"] if r["trace_count"] else "无记录"
            lines.append(f"|{s.upper()}|{name}|{r['calls']}/{r['total']}|{r['empty_text']}|{eos}|"
                         f"{r['truncated']}|{r['valid']}|{r['exact']}/{r['total']}|")
    if "a" in report["stages"]:
        lines.extend(["", "## A　单点定位", ""])
        for key, name in (("lora", "原 LoRA"), ("current", title)):
            r = report["stages"]["a"][key]
            lines.append(f"- {name}严格行号正确 {r['row_ok']}/{r['total']}，列号正确 {r['col_ok']}/{r['total']}。"
                         f"另查原文可读出 {r['readable_rc']} 对行列，其中 {r['diagnostic_rc_ok']} 对正确，"
                         f"{r['out_of_range']} 对越界，{r['step_as_row']} 次行号等于步号。")
        lines.append("原文诊断只取唯一明确的行列对，不改变严格评分。越界和行号等于步号可重叠。")
    d = report["stages"]["d"]
    lines.extend(["", "## D　单独给定正确批次序列", "",
                  f"已配对 {d['paired']} 题。原为空文本而本轮有文字 {d['empty_to_text']} 题，"
                  f"其中严格有效 {d['empty_to_valid']} 题。"])
    for key, name in (("lora", "原 LoRA"), ("current", title)):
        r = d[key]
        v = r["violation"]
        lines.append(f"- {name}结论正确 {r['verdict_ok']}/{r['total']}，成对结论均对 "
                     f"{r['pairs_verdict_ok']}/{r['pairs']}。首违正确 {r['first_ok']}/{v}，"
                     f"首违和有效证据 {r['evidence_ok']}/{v}，首违和最早证据 {r['earliest_ok']}/{v}。"
                     f"误报 {r['false_alarm']}，漏判 {r['miss']}，无效回答 {r['invalid']}。"
                     f"按相同输入分组，严格全对 {r['unique_exact']}/{r['unique']} 组。")
    judged = [pair for pair in pairs if pair["stage"] == "d"]
    if judged:
        lines.extend(["", "### D 逐题核对", "", "违规时依次显示首违步和最早证据步。", "",
                      f"|题号|标准答案|原 LoRA|{title}|", "|---|---|---|---|"])
        for pair in judged:
            row = pair["current"]
            lines.append(f"|{pair['id']}|{_steps(row['expected'])}|{_answer(pair['lora'])}|{_answer(row)}|")
    lines.extend(["", "空文本按跳过特殊 token 后的解码结果统计。原实验未保存 token ID，无法追认其停止原因。"
                  "仅新调用保存完整生成 ID 和含特殊标记的文本。无效回答不计作误报、漏判或正确。"
                  "有文字、格式有效和答案正确分别统计。"])
    save(exp.root / "pairs.jsonl", "".join(compact(r) + "\n" for r in pairs))
    save(exp.root / "report.json", json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    save(exp.root / "report.md", "\n".join(lines) + "\n")
    print("\n".join(lines))
    print(exp.root / "report.md")
    return report
