"""Score against original events, including unsuccessful attempts in denominators."""
from __future__ import annotations

import json
from collections import Counter, defaultdict

from boltcheck.rectgrid import Layout

from .diagnostics import diagnose
from .protocol import EXTRA, STEPS, TEXT, compact
from .runner import DEPENDENCIES, items, save

NAMES = {"standard": "两张标准表", "pipeline": "两张模型表",
         "model_order": "模型步骤表＋标准分区表", "model_zone": "标准步骤表＋模型分区表"}


def _counts(pool, records):
    counts = Counter(r["status"] for r in records.values())
    return dict(total=len(pool), pending=len(pool)-len(records), invalid=counts["invalid"],
                skipped=counts["skipped"], calls=counts["ok"]+counts["invalid"])


def _metrics(rows):
    result = dict(total=len(rows), violations=sum(r["expected"]["verdict"] == "不合规" for r in rows))
    for k in ("verdict_ok", "first_ok", "location_ok", "evidence_ok", "earliest_ok",
              "false_alarm", "miss", "review"):
        result[k] = sum(r[k] for r in rows)
    return result


def _groups(rows, field):
    groups = defaultdict(list)
    for row in rows:
        groups[row[field]].append(row)
    return {k: _metrics(v) for k, v in sorted(groups.items())}


def _detail(data, stage, case, q, records):
    zone = data["zones"][q["zone"]]
    label = q["expected"]
    key = q["id"]
    rec = records[stage].get(key, {})
    pred = rec.get("parsed") or {}
    i, j = pred.get("first_step"), pred.get("evidence_step")
    verdict = pred.get("verdict")
    first = (i is not None and i == label["first_step"])
    rc = pred.get("first_rc")
    order_model = records["restore"].get(case["id"], {}).get("parsed")
    zone_model = records["zone"].get(q["zone"], {}).get("parsed")
    deps = DEPENDENCIES[stage]
    board = Layout.from_case(case)

    def rank(k):
        r, c = board.rc_of(case["coords"][k-1])
        return zone["grid"][r-1][c-1]

    transfer = ("换板" if case["shape"] in ("4x12", "8x6") else "原板") + (
        "换规则" if zone["rule"] == "col" else "原规则")
    return dict(stage=stage, id=key, case_id=case["id"], shape=case["shape"], zone_id=q["zone"],
                rule=zone["rule"], text=TEXT[zone["rule"]][data["split"]][zone["wording"]],
                transfer=transfer, status=rec.get("status", "pending"), blocked=rec.get("blocked", []),
                model_inputs_wrong=([case["id"]] if "restore" in deps and order_model != case["grid"] else [])
                + ([q["zone"]] if "zone" in deps and zone_model != zone["grid"] else []),
                expected=label, prediction=pred or None,
                expected_xy=case["coords"][label["first_step"]-1] if label["first_step"] else None,
                selected_step_xy=case["coords"][i-1] if i else None,
                reported_xy=list(board.coord_of(*rc)) if rc else None,
                verdict_ok=verdict == label["verdict"], first_ok=first,
                location_ok=first and rc == label["first_rc"],
                evidence_ok=first and j > i and rank(j) < rank(i),
                earliest_ok=first and j == label["evidence_step"],
                false_alarm=label["verdict"] == "合规" and verdict == "不合规",
                miss=label["verdict"] == "不合规" and verdict == "合规",
                review=verdict == "待核对")


def summarize(data, records):
    stages = {}
    detail = []
    for stage in STEPS + EXTRA:
        saved = records[stage]
        if not saved and stage in EXTRA:
            continue
        pool = items(data, stage)
        stat = stages[stage] = _counts(pool, saved)
        if stage in ("restore", "zone"):
            matches = {}
            same_shape = 0
            groups = defaultdict(list)
            for key, (obj, _) in pool.items():
                pred = saved.get(key, {}).get("parsed")
                matches[key] = pred == obj["grid"]
                if pred and (len(pred), len(pred[0])) == (len(obj["grid"]), len(obj["grid"][0])):
                    same_shape += 1
                if stage == "zone":
                    groups[obj["shape"] + "-" + obj["rule"]].append(matches[key])
            stat.update(exact=sum(matches.values()), shape_ok=same_shape,
                        failed_ids=sorted(k for k in saved if not matches[k]))
            if groups:
                stat.update(groups_ok=sum(all(g) for g in groups.values()), groups=len(groups))
            continue
        rows = [_detail(data, stage, c, q, records) for c, q in pool.values()]
        detail.extend(rows)
        pairs = defaultdict(list)
        for row in rows:
            pairs[row["case_id"]].append(row["verdict_ok"])
        stat.update(_metrics(rows), pairs_ok=sum(all(v) for v in pairs.values()), pairs=len(pairs),
                    by_shape=_groups(rows, "shape"), by_rule=_groups(rows, "rule"))
        if data["split"] == "test":
            stat["by_transfer"] = _groups(rows, "transfer")
    outputs = [r["output"] for s in records.values() for r in s.values() if r["output"]]
    result = dict(split=data["split"], stages=stages, complete=all(stages[s]["pending"] == 0 for s in STEPS),
                  planned=sum(stages[s]["total"] for s in STEPS), calls=sum(stages[s]["calls"] for s in STEPS),
                  skipped=sum(stages[s]["skipped"] for s in STEPS),
                  generation_s=round(sum(x["latency_s"] for x in outputs), 2),
                  peak_mib=max((x["peak_mib"] for x in outputs), default=0))
    return result, detail


def pilot_zones(data, records):
    lines = ["", "## 逐张核对分区表", "", "左侧是标准批次，右侧是模型批次。星号标出填错的位置。"]
    for key, z in data["zones"].items():
        rec = records["zone"].get(key, {})
        lines.extend(["", f"### {key}", "", TEXT[z["rule"]]["pilot"][z["wording"]], ""])
        if not rec.get("parsed"):
            lines.append(rec.get("error") or "尚未运行。")
            continue
        lines.append("```text")
        for truth, pred in zip(z["grid"], rec["parsed"]):
            left = " ".join(map(str, truth))
            right = " ".join(f"{b:2}{'*' if a != b else ' '}" for a, b in zip(truth, pred))
            lines.append(f"{left}    |  {right}".rstrip())
        lines.append("```")
    return lines


def write_report(data, records, run):
    result, rows = summarize(data, records)
    meta = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    result["manifest"] = meta
    stages = result["stages"]
    a, b = stages["restore"], stages["zone"]
    lines = [f"# 螺栓三阶段实验 · {run.name}", "",
             "主试验已完成。" if result["complete"] else "**主试验尚未完成，以下是进度，待运行题目暂未得分。**",
             f"主试验计划 {result['planned']} 题，实际调用 {result['calls']} 次，跳过 {result['skipped']} 题。",
             f"累计生成耗时 {result['generation_s']} 秒，进程显存峰值 {result['peak_mib']} MiB，含已执行的补充对照。",
             "", f"- 步骤表整表正确 {a['exact']}/{a['total']}，尺寸正确 {a['shape_ok']}/{a['total']}，"
             f"无效 {a['invalid']}，待运行 {a['pending']}。",
             f"- 分区表整表正确 {b['exact']}/{b['total']}，同一尺寸与规则的全部说法均正确 "
             f"{b['groups_ok']}/{b['groups']} 组，无效 {b['invalid']}，待运行 {b['pending']}。",
             f"- 已答但未通过的分区表 {'、'.join(b['failed_ids']) or '无'}。", "",
             "|判步输入|结论正确|一对都对|首违步|首违和行列|首违和有效证据|首违和最早证据|误报|漏判|待核对|无效|跳过|待运行|",
             "|---|" + "---:|" * 12]
    for stage, name in NAMES.items():
        if stage not in stages:
            continue
        s = stages[stage]
        v, n = s["violations"], s["total"]
        lines.append(f"|{name}|{s['verdict_ok']}/{n}|{s['pairs_ok']}/{s['pairs']}|"
                     f"{s['first_ok']}/{v}|{s['location_ok']}/{v}|{s['evidence_ok']}/{v}|"
                     f"{s['earliest_ok']}/{v}|{s['false_alarm']}/{n-v}|{s['miss']}/{v}|"
                     f"{s['review']}|{s['invalid']}|{s['skipped']}|{s['pending']}|")
    lines += ["", "分母保留所有计划题。首违、位置、证据只统计真实违规题。文字原因需人工复核。"]
    if data["split"] == "test":
        lines += ["", "## 按本轮微调涉及的板型和规则分组", "",
                  "|输入|分组|结论正确|首违与位置正确|", "|---|---|---:|---:|"]
        for stage, name in NAMES.items():
            for group, g in stages.get(stage, {}).get("by_transfer", {}).items():
                lines.append(f"|{name}|{group}|{g['verdict_ok']}/{g['total']}|{g['location_ok']}/{g['violations']}|")
    if data["split"] == "pilot":
        lines += pilot_zones(data, records)
    lines += ["", "## 两张模型表下需要复查的题", "",
              "|题号|分区题|标准首违步|模型首违步|该步原坐标|模型自报坐标|结果|有误或缺失的上游表|",
              "|---|---|---:|---:|---|---|---|---|"]
    for r in rows:
        if r["stage"] != "pipeline" or r["status"] == "pending":
            continue
        if r["verdict_ok"] and (not r["expected_xy"] or r["location_ok"] and r["earliest_ok"]):
            continue
        pred = r["prediction"] or {}
        lines.append(f"|{r['id']}|{r['zone_id']}|{r['expected']['first_step'] or '-'}|{pred.get('first_step') or '-'}|"
                     f"{r['selected_step_xy'] or '-'}|{r['reported_xy'] or '-'}|{pred.get('verdict', r['status'])}|"
                     f"{', '.join(r['model_inputs_wrong']) or '-'}|")
    diagnostics = diagnose(data, records)
    lines += ["", "## 错误诊断", "", "按题列出首个不一致项，严格分数保持不变。旧格式或解释文字不会被自动补成正确答案。"]
    for stage, counts in diagnostics["counts"].items():
        lines.append(f"- {stage}  " + "，".join(f"{k} {v}" for k, v in sorted(counts.items())))
    save(run / "diagnostics.json", json.dumps(diagnostics, ensure_ascii=False, indent=2) + "\n")
    save(run / "details.jsonl", "".join(compact(r) + "\n" for r in rows))
    save(run / "report.json", json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    save(run / "report.md", "\n".join(lines) + "\n")
    print("\n".join(lines[:13]))
    print(run / "report.md")
    return result
