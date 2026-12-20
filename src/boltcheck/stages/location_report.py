"""Score the first offending action separately from its later evidence."""
from __future__ import annotations

import json
from collections import Counter, defaultdict

from boltcheck.rectgrid import Layout

from .local import MODELS
from .location import METHODS, SIZES
from .protocol import compact
from .runner import save


def _outcome(run, method, key):
    result = run.answers[method].get(key, {}).get("result")
    if method == "m":
        gate = run.answers["gate"].get(key, {}).get("result")
        if gate is None:
            return "pending", None
        if gate["parsed"] is None:
            return "gate_" + gate["status"], None
        if gate["parsed"]["compliant"]:
            return "ok", {"first_step": None}
    return (result["status"], result["parsed"]) if result else ("pending", None)


def _detail(run, method, key, trial):
    status, pred = _outcome(run, method, key)
    return score_prediction(run, method, key, trial, status, pred)


def score_prediction(run, method, key, trial, status, pred):
    ok = status == "ok"
    i = pred["first_step"] if ok else None
    j = pred.get("evidence_step") if ok else None
    gold, evidence = trial.first, trial.witness
    # Read-only verification of the reported step. Never replace a model prediction.
    check = next((k for k in range(i+1, len(trial.seq)+1)
                  if trial.seq[k-1] < trial.seq[i-1]), None) if i else None
    rc = trial.cells[i-1] if i else None
    expected_rc = trial.cells[gold-1] if gold else None
    located = gold is not None and i == gold
    row = dict(id=key, pair=trial.pair, split=trial.split, rule=trial.rule, size=run.size,
               method=method, status=status, expected_first=gold, expected_witness=evidence,
               expected_rc=expected_rc, first_step=i, mapped_rc=rc,
               mapped_xy=list(Layout(8, 8).coord_of(*rc)) if rc else None,
               verified_witness=check, model_witness=j,
               first_ok=located, position_ok=located and rc == expected_rc,
               exact=ok and i == gold, verdict_ok=ok and (i is None) == (gold is None),
               false_alarm=gold is None and i is not None, miss=ok and gold is not None and i is None,
               unsupported=i is not None and check is None,
               witness_as_first=gold is not None and i == evidence,
               error_steps=i-gold if i and gold else None)
    if method == "n":
        row["joint_exact"] = row["exact"] and j == evidence
        row["evidence_valid"] = located and j > i and trial.seq[j-1] < trial.seq[i-1]
        row["earliest_ok"] = located and j == evidence
    if method in ("m", "p"):
        gate = run.answers["gate"].get(key, {}).get("result", {})
        row["gate_status"] = gate.get("status", "pending")
        row["gate_prediction"] = gate.get("parsed")
        row["gate_ok"] = gate.get("parsed") == {"compliant": gold is None}
    return row


def score_rows(rows):
    counts = Counter(r["status"] for r in rows)
    n = len(rows)
    cases = defaultdict(list)
    for r in rows:
        cases[r["pair"]].append(r)
    out = dict(total=n, done=n-counts["pending"], valid=counts["ok"], statuses=dict(counts),
               invalid=n-counts["pending"]-counts["ok"], pending=counts["pending"],
               violations=sum(r["expected_first"] is not None for r in rows),
               pairs=len(cases), pairs_ok=sum(all(r["exact"] for r in pair) for pair in cases.values()))
    for field in ("exact", "verdict_ok", "first_ok", "position_ok", "false_alarm", "miss",
                  "unsupported", "witness_as_first", "gate_ok", "joint_exact", "evidence_valid", "earliest_ok"):
        if field in rows[0]:
            out[field] = sum(r[field] for r in rows)
    out["first_one"] = sum(r["first_step"] == 1 for r in rows)
    out["compliant_ok"] = out["exact"] - out["first_ok"]
    if "gate_ok" in rows[0]:
        out["gate_invalid"] = sum(r["gate_status"] not in ("ok", "pending") for r in rows)
        out["routed"] = sum(r["gate_prediction"] == {"compliant": False} for r in rows)
        out["routed_violations"] = sum(r["expected_first"] is not None and r["gate_ok"] for r in rows)
    delayed = [r for r in rows if r["expected_first"] and r["expected_witness"] > r["expected_first"] + 1]
    out["delayed"] = len(delayed)
    out["delayed_first_ok"] = sum(r["first_ok"] for r in delayed)
    return out


def results(suite):
    models, details, index = {}, [], {}
    for size, run in suite.runs.items():
        scores = {}
        for method in METHODS:
            rows = [_detail(run, method, k, t) for k, t in suite.trials.items()]
            scores[method] = score_rows(rows)
            scores[method]["splits"] = {s: score_rows([r for r in rows if r["split"] == s]) for s in ("pilot", "swap")}
            for r in rows:
                if r["status"] != "pending":
                    details.append(r)
                    index[size, method, r["id"]] = r
        saved = [row["output"] for group in run.answers.values() for row in group.values()]
        models[size] = dict(model=MODELS[size], methods=scores, calls=len(saved),
                            calls_by_stage={s: len(pool) for s, pool in run.answers.items()},
                            done=sum(m["done"] for m in scores.values()),
                            seconds=round(sum(out["latency_s"] for out in saved), 2),
                            peak_mib=max((out["peak_mib"] for out in saved), default=0))
    pairs, comparison = [], {}
    for method in METHODS:
        matched = [{s: index[s, method, k] for s in SIZES} for k in suite.trials
                   if all((s, method, k) in index for s in SIZES)]
        pairs.extend(matched)
        violations = [p for p in matched if p["4b"]["expected_first"] is not None]
        comparison[method] = dict(paired=len(matched), violations=len(violations),
            only_4=sum(p["4b"]["first_ok"] and not p["1.7b"]["first_ok"] for p in violations),
            only_17=sum(p["1.7b"]["first_ok"] and not p["4b"]["first_ok"] for p in violations),
            both_ok=sum(all(r["first_ok"] for r in p.values()) for p in violations))
    total = len(suite.trials)*len(METHODS)*len(SIZES)
    return dict(profile="base", primary="4b", planned=total, done=len(details), pending=total-len(details),
                complete=len(details) == total, paired=len(pairs), calls=sum(m["calls"] for m in models.values()),
                models=models, comparison=comparison, cases_sha256=suite.cases_sha256,
                queries_sha256=suite.queries_sha256), details, pairs


def _cell(row):
    if row["status"] != "ok":
        return row["status"]
    i, j = row["first_step"], row["model_witness"]
    if i is None:
        return "合规"
    return f"{i}/{j}" if j else str(i)


def write_report(suite):
    report, details, pairs = results(suite)
    lines = ["# 首次违规定位 · 4B 主测与 1.7B 对照", "",
             f"已完成 {report['done']}/{report['planned']} 个方法结果，跨模型配对 {report['paired']}/144，"
             f"实际调用 {report['calls']} 次。待运行 {report['pending']}。", "",
             "主指标为真实违规题中的首违步精确命中数。无效和未完成题保留在计划分母中。"
             "合规题另计误报。两题均对要求同一对中的合规判断与违规定位同时正确。", "",
             "|模型|方法|首违命中|原题命中|新题命中|合规答对|误报|漏判|无效|误取证据步|两题均对|",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for size, model in report["models"].items():
        for method, r in model["methods"].items():
            a, b = (r["splits"][k] for k in ("pilot", "swap"))
            lines.append(f"|{size}|{method.upper()}|{r['first_ok']}/{r['violations']}|"
                         f"{a['first_ok']}/{a['violations']}|{b['first_ok']}/{b['violations']}|"
                         f"{r['compliant_ok']}/{r['total']-r['violations']}|{r['false_alarm']}|{r['miss']}|"
                         f"{r['invalid']}|{r['witness_as_first']}|{r['pairs_ok']}/{r['pairs']}|")
    lines.extend(["", "L 单独报首违步。M 先判合规性，仅对本模型判违规的题追问首违。N 同时报首违和最早证据步。",
                  "", "## 位置与证据检查", "",
                  "隔步证据指首违和最早证据之间至少有一次其他操作。无证据指模型报告的步号之后没有更小批次。",
                  "", "|模型|方法|隔步证据题首违命中|映射到正确螺栓|报第 1 步|无证据|",
                  "|---|---|---:|---:|---:|---:|"])
    for size, model in report["models"].items():
        for method, r in model["methods"].items():
            lines.append(f"|{size}|{method.upper()}|{r['delayed_first_ok']}/{r['delayed']}|"
                         f"{r['position_ok']}/{r['violations']}|{r['first_one']}|{r['unsupported']}|")
    lines.append("")
    for size, model in report["models"].items():
        m, n = (model["methods"][s] for s in ("m", "n"))
        lines.append(f"- {model['model']} 的 M 首问答对 {m['gate_ok']}/{m['total']}，判违规 {m['routed']} 题，"
                     f"其中实际违规 {m['routed_violations']} 题，命中首违 {m['first_ok']} 题。"
                     f"N 的首违与有效证据同时正确 {n['evidence_valid']}/{n['violations']}，"
                     f"首违与最早证据同时正确 {n['earliest_ok']}/{n['violations']}。")
    lines.extend(["", "## 真实违规题同题比较", "",
                  "|方法|已配对违规题|仅 4B 命中|仅 1.7B 命中|均命中|", "|---|---:|---:|---:|---:|"])
    for method, c in report["comparison"].items():
        lines.append(f"|{method.upper()}|{c['violations']}|{c['only_4']}|{c['only_17']}|{c['both_ok']}|")
    lookup = {(r["size"], r["method"], r["id"]): _cell(r) for r in details}
    lines.extend(["", "## 逐题核对", "",
                  "标准与 N 列按首违步/证据步显示。行列从 1 开始，位置由事件表映射。", "",
                  "|题号|标准|标准行列|4B L|4B M|4B N|1.7B L|1.7B M|1.7B N|",
                  "|---|---|---|---|---|---|---|---|---|"])
    for key, t in suite.trials.items():
        gold = f"{t.first}/{t.witness}" if t.first else "合规"
        rc = compact(t.cells[t.first-1]) if t.first else "—"
        cells = "|".join(lookup.get((s, m, key), "待跑") for s in SIZES for m in METHODS)
        lines.append(f"|{key}|{gold}|{rc}|{cells}|")
    for name, rows in (("details", details), ("pairs", pairs)):
        save(suite.root / (name + ".jsonl"), "".join(compact(r) + "\n" for r in rows))
    save(suite.root / "report.md", "\n".join(lines) + "\n")
    save(suite.root / "report.json", json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report
