"""Score the R/S trials and compare them with the frozen 6001 P records."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from boltcheck.rectgrid import first_inversion

from .local import MODELS
from .location import SIZES
from .location_report import score_prediction
from .opq_report import _loc_score, _summarize
from .protocol import compact
from .rs import METHODS, VERSION
from .runner import save


@dataclass(frozen=True)
class Baseline:
    rows: dict
    configs: dict
    hashes: dict


def load_baseline(path, suite):
    files = {name: (path / name).read_bytes() for name in ("report.json", "details.jsonl")}
    report = json.loads(files["report.json"])
    if (report.get("complete") is not True or report.get("done") != 432
            or report.get("paired") != 216 or report.get("cases_sha256") != suite.cases_sha256):
        raise ValueError("P 参照不完整或与本轮题集不同")
    rows = {size: {} for size in SIZES}
    for line in files["details.jsonl"].splitlines():
        row = json.loads(line)
        if row["method"] != "p":
            continue
        key, size = row["id"], row["size"]
        trial = suite.trials[key]
        if (key in rows[size] or row["status"] == "pending"
                or (row["expected_first"], row["expected_witness"]) != (trial.first, trial.witness)):
            raise ValueError(f"P 参照不匹配 {size} {key}")
        rows[size][key] = row
    if any(pool.keys() != suite.trials.keys() for pool in rows.values()):
        raise ValueError("P 参照缺少题号")
    configs = {}
    for size in SIZES:
        manifest = json.loads((path / size / "manifest.json").read_text(encoding="utf-8"))
        if manifest["cases_sha256"] != suite.cases_sha256 or manifest["version"] != "pilot-opq-v1":
            raise ValueError(f"P 模型清单不匹配 {size}")
        configs[size] = manifest["config"]
    return Baseline(rows, configs, {k: hashlib.sha256(v).hexdigest() for k, v in files.items()})


def detail(run, method, key, trial):
    status, pred, visited, _ = run.search(method, key)
    row = score_prediction(run, method, key, trial, status, pred)
    gate = run.answers["gate"].get(key, {})
    gate_result = gate.get("result", {})
    row["gate_status"] = gate_result.get("status", "pending")
    row["gate_prediction"] = gate_result.get("parsed")
    row["gate_ok"] = row["gate_prediction"] == {"compliant": trial.first is None}
    row["gate_latency_s"] = gate.get("output", {}).get("latency_s")
    path = []
    for query in visited:
        saved = run.answers[method][query]
        result = saved["result"]
        expected = run.queries[method][query].expected
        path.append(dict(mid=int(query.rsplit("-", 1)[1]), status=result["status"],
                         answer=(result["parsed"] or {}).get("compliant"),
                         expected=expected["compliant"], correct=result["parsed"] == expected,
                         latency_s=saved["output"]["latency_s"],
                         record=f"{run.size}/{method}/{query}.json"))
    row["path"] = path
    row["first_wrong_round"] = next((i for i, step in enumerate(path, 1) if not step["correct"]), None)
    inv = first_inversion(trial.seq)
    row["rule_first"] = inv[0] + 1 if inv else None
    row["rule_witness"] = inv[1] + 1 if inv else None
    row["gate_rule_first"] = row["rule_first"] if row["gate_prediction"] == {"compliant": False} else None
    return row


def first_round(rows):
    """Normalize both protocols to 'a violation exists in steps 1..32'."""
    counts = dict(tp=0, fp=0, fn=0, tn=0, invalid=0, not_asked=0, asked=0)
    for row in rows:
        if not row["path"]:
            counts["not_asked"] += 1
            continue
        step = row["path"][0]
        if step["mid"] != 32:
            raise ValueError("二分首轮必须查询 32")
        counts["asked"] += 1
        if step["answer"] is None:
            counts["invalid"] += 1
            continue
        positive = step["answer"] if row["method"] == "p" else not step["answer"]
        truth = row["expected_first"] is not None and row["expected_first"] <= 32
        label = ("t" if positive == truth else "f") + ("p" if positive else "n")
        counts[label] += 1
    return counts


def outcomes(before, after):
    matched = [(x, y) for x, y in zip(before, after, strict=True)
               if y["status"] != "pending" and x["status"] != "pending" and y["expected_first"] is not None]
    if any(x["id"] != y["id"] for x, y in matched):
        raise ValueError("同题对照未按题号对齐")
    return dict(scored=len(matched), gained=sum(not x["first_ok"] and y["first_ok"] for x, y in matched),
                lost=sum(x["first_ok"] and not y["first_ok"] for x, y in matched),
                both=sum(x["first_ok"] and y["first_ok"] for x, y in matched))


def metrics(rows):
    score = _summarize(rows, _loc_score)
    score["first_round"] = first_round(rows)
    score["step64"] = sum(x["first_step"] == 64 for x in rows)
    return score


def results(suite, baseline):
    models, details, by_pair = {}, [], {}
    final_counts = {}
    for size, run in suite.runs.items():
        before = [baseline.rows[size][key] for key in suite.trials]
        trial_rows = {m: [detail(run, m, k, t) for k, t in suite.trials.items()] for m in METHODS}
        final_counts[size] = trial_rows
        common = [i for i, x in enumerate(before) if x["path"] and all(trial_rows[m][i]["path"] for m in METHODS)]
        shared_gate = trial_rows["r"]
        changes = [dict(id=old["id"], p=old["gate_prediction"], rs=new["gate_prediction"],
                        p_status=old["gate_status"], rs_status=new["gate_status"])
                   for old, new in zip(before, shared_gate, strict=True)
                   if new["gate_status"] != "pending"
                   and (old["gate_prediction"], old["gate_status"]) != (new["gate_prediction"], new["gate_status"])]
        methods = {}
        for m, group in trial_rows.items():
            methods[m] = metrics(group)
            methods[m]["vs_p"] = outcomes(before, group)
            for row in group:
                if row["status"] != "pending":
                    details.append(row)
                    by_pair.setdefault((m, row["id"]), {})[size] = row
        calls = {stage: len(pool) for stage, pool in run.answers.items()}
        saved = [row["output"] for pool in run.answers.values() for row in pool.values()]
        models[size] = dict(model=MODELS[size], methods=methods, baseline_p=metrics(before),
                            gate_differences=changes,
                            first_round_common={m: first_round([rows[i] for i in common])
                                                for m, rows in {"p": before, **trial_rows}.items()},
                            cases={key: {m: rows[idx] for m, rows in {"p": before, **trial_rows}.items()}
                                   for idx, key in enumerate(suite.trials)
                                   if key in ("pilot-0008-2", "nested-01-1")},
                            s_vs_r=outcomes(trial_rows["r"], trial_rows["s"]),
                            calls=sum(calls.values()), calls_by_stage=calls,
                            done=sum(stat["done"] for stat in methods.values()),
                            seconds=round(sum(x["latency_s"] for x in saved), 2),
                            peak_mib=max((x["peak_mib"] for x in saved), default=0))
    pairs = [p for p in by_pair.values() if len(p) == len(SIZES)]
    total = len(suite.trials) * len(SIZES) * len(METHODS)
    comparison = {m: outcomes(final_counts["1.7b"][m], final_counts["4b"][m]) for m in METHODS}
    return dict(profile="base", version=VERSION, primary="4b", complete=len(details) == total,
                planned=total, done=len(details), pending=total-len(details), paired=len(pairs),
                calls=sum(model["calls"] for model in models.values()), models=models, comparison=comparison,
                cases_sha256=suite.cases_sha256, queries_sha256=suite.queries_sha256,
                baseline_sha256=baseline.hashes), details, pairs


def path_text(row):
    parts = []
    for step in row["path"]:
        value = step["answer"]
        if value is None:
            decision = "无效"
        else:
            decision = "有" if (value if row["method"] == "p" else not value) else "无"
        parts.append(f"{step['mid']} {decision}")
    target = row["first_step"] or ("合规" if row["status"] == "ok" else row["status"])
    return f"{' → '.join(parts) or '未进入二分'} → {target}"


def write_report(suite, baseline):
    report, details, pairs = results(suite, baseline)
    lines = ["# R、S 首次违规定位", "",
             f"完成 {report['done']}/{report['planned']}，配对 {report['paired']}/144，"
             f"待跑 {report['pending']}，推理调用 {report['calls']} 次。P 使用既有记录。", "",
             "|模型|方法|首问正确|首违|原 LMN|新增 nested|误报|漏判|无效|报 64|",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for size, model in report["models"].items():
        for method, r in {"p": model["baseline_p"], **model["methods"]}.items():
            lines.append(f"|{size}|{method.upper()}|{r['gate_ok']}/72|{r['first_ok']}/36|"
                         f"{r['lmn']['first_ok']}/24|{r['splits']['nested']['first_ok']}/12|"
                         f"{r['false_alarm']}/36|{r['miss']}|{r['invalid']}|{r['step64']}|")
    lines += ["", "## 首轮判断和首次出错", "",
              "首轮阳性统一为前 32 步存在违规。未进入二分的题单列。后续各轮按各自路径统计。",
              "", "|模型|方法|TP|FP|FN|TN|无效|未问|第 1 至 6 轮首次出错|",
              "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for size, model in report["models"].items():
        for method, r in {"p": model["baseline_p"], **model["methods"]}.items():
            cells = "|".join(str(r["first_round"][k]) for k in ("tp", "fp", "fn", "tn", "invalid", "not_asked"))
            errors = "、".join(str(x["first_error"]) for x in r["rounds"])
            lines.append(f"|{size}|{method.upper()}|{cells}|{errors}|")
    lines += ["", "## 同题差异和程序对照", ""]
    for size, model in report["models"].items():
        for method, r in model["methods"].items():
            delta = r["vs_p"]
            lines.append(f"- {size} {method.upper()} 相对 P 新命中 {delta['gained']}，丢失命中 {delta['lost']}。"
                         f"纯程序回查 {r['rule_first_ok']}/36，首问加程序回查 {r['gate_rule_first_ok']}/36。")
        gate_ids = "、".join(x["id"] for x in model["gate_differences"]) or "无"
        lines.append(f"- {size} 本轮共用首问与 P 首问不同的题号为 {gate_ids}。")
    lines += ["", "## 指定题目", ""]
    for size, model in report["models"].items():
        for key, group in model["cases"].items():
            ref = group["p"]
            lines.append(f"- {size} {key} 标准首违 {ref['expected_first']}，证据 {ref['expected_witness']}。")
            for method, row in group.items():
                gate = row["gate_prediction"]
                verdict = ("合规" if gate["compliant"] else "违规") if gate else row["gate_status"]
                lines.append(f"  - {method.upper()} 首问{verdict}。{path_text(row)}。")
    lines += ["", "S 使用已知批次重排每轮后缀。模型输出由各自路径使用，程序回查单列。"]
    for name, rows in (("details", details), ("pairs", pairs)):
        save(suite.root / (name + ".jsonl"), "".join(compact(row) + "\n" for row in rows))
    save(suite.root / "report.md", "\n".join(lines) + "\n")
    save(suite.root / "report.json", json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report
