"""Paired CPU scoring. An invalid answer never becomes a compliant/violation decision."""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict

from .ijk import K_PAIRS, SIZES, position
from .local import MODELS
from .probes import STEPS_BY_CASE
from .protocol import compact
from .runner import digest, save


def _control(ref, stage, key):
    if stage == "k":
        return None
    old = "f" if stage == "i" else "h"
    result = ref.answers[old][key]["result"]
    parsed = result["parsed"]
    answer = None
    if parsed is not None:
        answer = ({"position": position(*parsed["rc"])} if old == "f" else
                  {"compliant": parsed["first_step"] is None})
    return dict(stage=old, status=result["status"], prediction=answer)


def _read_code(output):
    """Recover one position for error analysis only, even if an index exceeds 8."""
    if output.get("finish_reason") != "stop":
        return None
    codes = {(int(r), int(c)) for r, c in re.findall(
        r"(?<![A-Za-z0-9])R([0-9]{1,2})C([0-9]{1,2})(?![A-Za-z0-9])", output["text"], re.I)}
    return next(iter(codes)) if len(codes) == 1 else None


def _detail(suite, run, stage, key, query):
    saved = run.answers[stage].get(key, {})
    result = saved.get("result", {})
    out = saved.get("output", {})
    trace = out.get("trace")
    pred = result.get("parsed")
    row = dict(size=run.size, stage=stage, id=key, case=query.case_id, rule=query.rule,
               prompt_sha256=digest(query.prompt), expected=query.expected, prediction=pred,
               status=result.get("status", "pending"), exact=pred == query.expected,
               candidate_exact=result.get("candidate") == query.expected,
               first_token_eos=bool(trace and trace["ids"] == [trace["eos_id"]]),
               tokens=out.get("completion_tokens"), seconds=out.get("latency_s"),
               peak_mib=out.get("peak_mib"), reference=_control(suite.reference, stage, key))
    if stage == "i":
        target = query.expected["position"]
        code = pred["position"] if pred else ""
        row.update(step=STEPS_BY_CASE[key], row_ok=code[:3] == target[:3], col_ok=code[3:] == target[3:])
        rc = _read_code(out)
        row.update(diagnostic_rc=list(rc) if rc else None,
                   readable=rc is not None, diagnostic_col_ok=bool(rc and rc[1] == int(target[4:])),
                   out_of_range=bool(rc and any(x < 1 or x > 8 for x in rc)),
                   step_as_row=bool(rc and rc[0] == row["step"]))
    if stage == "k":
        a, b = K_PAIRS[key]
        row.update(earlier=a, later=b, relation="down" if b < a else "up" if b > a else "equal")
    return row


def _groups(rows, field):
    groups = defaultdict(list)
    for row in rows:
        groups[row[field]].append(row)
    return groups


def _score(stage, rows):
    statuses = Counter(r["status"] for r in rows)
    done = [r for r in rows if r["status"] != "pending"]
    stats = dict(total=len(rows), calls=len(done), valid=statuses["ok"], invalid=len(done)-statuses["ok"],
                 pending=statuses["pending"], statuses=dict(statuses), exact=sum(r["exact"] for r in rows),
                 first_token_eos=sum(r["first_token_eos"] for r in done),
                 candidate_exact=sum(r["candidate_exact"] for r in done))
    if stage != "k":
        def old_ok(r):
            return r["reference"]["prediction"] == r["expected"]
        stats.update(reference_exact=sum(map(old_ok, rows)), gained=sum(r["exact"] and not old_ok(r) for r in done),
                     lost=sum(old_ok(r) and not r["exact"] for r in done))
    if stage == "i":
        for name in ("row_ok", "col_ok", "readable", "diagnostic_col_ok", "out_of_range", "step_as_row"):
            stats[name] = sum(r[name] for r in rows)
        return stats
    good = [r for r in rows if r["expected"]["compliant"]]
    bad = [r for r in rows if not r["expected"]["compliant"]]
    ok = sum(r["exact"] for r in good)
    hit = sum(r["exact"] for r in bad)
    stats.update(compliant=len(good), compliant_ok=ok, violations=len(bad), violation_ok=hit,
                 false_alarm=sum(r["prediction"] == {"compliant": False} for r in good),
                 miss=sum(r["prediction"] == {"compliant": True} for r in bad),
                 predicted_violation=sum(r["prediction"] == {"compliant": False} for r in done),
                 balanced_accuracy=round((ok/len(good) + hit/len(bad))/2, 6) if len(done) == len(rows) else None)
    if stage == "j":
        pairs = _groups(rows, "case")
        unique = _groups(rows, "prompt_sha256")
        stats.update(pairs=len(pairs), pairs_ok=sum(all(r["exact"] for r in g) for g in pairs.values()),
                     unique=len(unique), unique_ok=sum(all(r["exact"] for r in g) for g in unique.values()))
    else:
        by_pair = {(r["earlier"], r["later"]): r["exact"] for r in rows}
        stats.update(equal_ok=sum(r["exact"] for r in rows if r["relation"] == "equal"),
                     up_ok=sum(r["exact"] for r in rows if r["relation"] == "up"),
                     reversed_pairs_ok=sum(ok and by_pair[b, a] for (a, b), ok in by_pair.items() if a < b))
    return stats


def results(suite):
    models, details, pairs = {}, [], []
    index = defaultdict(dict)
    for size, run in suite.runs.items():
        stages = {}
        for stage, pool in suite.queries.items():
            rows = [_detail(suite, run, stage, k, q) for k, q in pool.items()]
            stages[stage] = _score(stage, rows)
            for row in rows:
                index[stage, row["id"]][size] = row
                if row["status"] != "pending":
                    details.append(row)
        saved = [r for r in details if r["size"] == size]
        models[size] = dict(model=MODELS[size], stages=stages, calls=len(saved),
                            planned=sum(s["total"] for s in stages.values()),
                            seconds=round(sum(r["seconds"] for r in saved), 2),
                            peak_mib=max((r["peak_mib"] for r in saved), default=0))
    comparison = {}
    for stage, pool in suite.queries.items():
        matched = [index[stage, key] for key in pool if all(
            r["status"] != "pending" for r in index[stage, key].values())]
        comparison[stage] = dict(paired=len(matched),
                                 only_17=sum(r["1.7b"]["exact"] and not r["4b"]["exact"] for r in matched),
                                 only_4=sum(r["4b"]["exact"] and not r["1.7b"]["exact"] for r in matched),
                                 both_ok=sum(all(v["exact"] for v in r.values()) for r in matched))
        pairs.extend(matched)
    total = sum(m["planned"] for m in models.values())
    info = dict(profile="base", planned=total, calls=len(details), pending=total-len(details),
                complete=len(details) == total, paired=len(pairs), models=models, comparison=comparison,
                reference_sha256=suite.reference_sha256, queries_sha256=suite.queries_sha256)
    return info, details, pairs


def _show(obj):
    if obj is None:
        return "无效"
    if "position" in obj:
        return obj["position"]
    return "合规" if obj["compliant"] else "违规"


def write_report(suite):
    r, details, pairs = results(suite)
    lines = ["# I / J / K 同题对照", "",
             f"已保存 {r['calls']}/{r['planned']} 次调用，剩余 {r['pending']}，两模型已配对 {r['paired']}/52 题。",
             f"模型为 {MODELS['1.7b']} 和 {MODELS['4b']}，均未加载 LoRA。两款模型的版本也有差异。",
             "未完成题仍在计划分母中。无效回答不得分，单列统计。", "",
             "|模型|实验|已跑|有效|无效|严格全对|", "|---|---|---:|---:|---:|---:|"]
    for size, model in r["models"].items():
        for s, a in model["stages"].items():
            lines.append(f"|{size}|{s.upper()}|{a['calls']}|{a['valid']}|{a['invalid']}|{a['exact']}/{a['total']}|")
    i, j = (r["models"]["1.7b"]["stages"][s] for s in "ij")
    lines.extend(["", f"上轮 1.7B 的 F 行列全对 {i['reference_exact']}/12，H 的合规结论正确 {j['reference_exact']}/24。",
                  "I 测位置编码查找，J 只测合规结论。本轮均不要求定位首违步。", "",
                  "|模型|I 行对|I 列对|J 合规答对|J 违规答对|J 误报|J 漏判|J 两题都对|J 同输入全对|",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for size, m in r["models"].items():
        i, j = (m["stages"][s] for s in "ij")
        lines.append(f"|{size}|{i['row_ok']}/12|{i['col_ok']}/12|{j['compliant_ok']}/12|{j['violation_ok']}/12|"
                     f"{j['false_alarm']}|{j['miss']}|{j['pairs_ok']}/{j['pairs']}|{j['unique_ok']}/{j['unique']}|")
    lines.append("")
    for size, m in r["models"].items():
        i = m["stages"]["i"]
        lines.append(f"- {size} 在 I 的原文中能读出 {i['readable']} 个唯一位置，列号正确 {i['diagnostic_col_ok']} 个，"
                     f"越界 {i['out_of_range']} 个，行号等于步号 {i['step_as_row']} 个。原文诊断不计入严格分数。")
    lines.extend(["", "## K 两步先后关系", "",
                  "|模型|逆序答对|未逆序答对|同批答对|升序答对|正反顺序都对|平衡准确率|",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for size, m in r["models"].items():
        k = m["stages"]["k"]
        bal = "待跑完" if k["balanced_accuracy"] is None else f"{k['balanced_accuracy']:.1%}"
        lines.append(f"|{size}|{k['violation_ok']}/6|{k['compliant_ok']}/10|{k['equal_ok']}/4|{k['up_ok']}/6|"
                     f"{k['reversed_pairs_ok']}/6|{bal}|")
    lines.extend(["", "始终判合规可答对 10/16，平衡准确率为 50%。平衡准确率取逆序和未逆序两类正确率的平均值。",
                  "", "## 同题对比", "", "|实验|已配对|仅 1.7B 对|仅 4B 对|两个都对|", "|---|---:|---:|---:|---:|"])
    for stage, c in r["comparison"].items():
        lines.append(f"|{stage.upper()}|{c['paired']}|{c['only_17']}|{c['only_4']}|{c['both_ok']}|")
    lookup = {(v["stage"], v["id"], v["size"]): _show(v["prediction"]) for v in details}
    lines.extend(["", "K 题号末两位依次表示先操作和后操作的批次。", "",
                  "|实验|题号|标准答案|1.7B|4B|", "|---|---|---|---|---|"])
    for s, pool in suite.queries.items():
        for key, q in pool.items():
            answers = "|".join(lookup.get((s, key, size), "待跑") for size in SIZES)
            lines.append(f"|{s.upper()}|{key}|{_show(q.expected)}|{answers}|")
    for name, rows in (("details", details), ("pairs", pairs)):
        save(suite.root / (name + ".jsonl"), "".join(compact(row) + "\n" for row in rows))
    save(suite.root / "report.md", "\n".join(lines) + "\n")
    save(suite.root / "report.json", json.dumps(r, ensure_ascii=False, indent=2) + "\n")
    return r
