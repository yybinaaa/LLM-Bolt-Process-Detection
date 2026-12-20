"""Report diagnostic O separately from end-to-end P/Q and deterministic controls."""
from __future__ import annotations

import json
from collections import Counter, defaultdict

from boltcheck.rectgrid import first_inversion

from .local import MODELS
from .location import SIZES
from .location_report import score_prediction, score_rows
from .opq import METHODS, PROMPT_VERSION
from .opq_cases import SPLITS, intervals
from .protocol import compact
from .runner import save


def _choice(suite, run, key, opt):
    trial = suite.trials[opt["trial"]]
    result = run.answers["o"].get(key, {}).get("result", {})
    choice = (result.get("parsed") or {}).get("choice")
    target = suite.queries["o"][key].expected["choice"]
    chosen = opt["steps"]["AB".index(choice)] if choice else None
    return dict(id=key, size=run.size, method="o", split=trial.split, **opt,
                status=result.get("status", "pending"), choice=choice, expected_choice=target,
                chosen_step=chosen, expected_first=trial.first, expected_witness=trial.witness,
                correct=choice == target, picked_smaller=chosen == min(opt["steps"]),
                smaller_correct=trial.first == min(opt["steps"]))


def _choice_stats(rows):
    counts = Counter(r["status"] for r in rows)
    return dict(total=len(rows), done=len(rows)-counts["pending"], pending=counts["pending"],
                invalid=len(rows)-counts["pending"]-counts["ok"], statuses=dict(counts),
                correct=sum(r["correct"] for r in rows), picked_a=sum(r["choice"] == "A" for r in rows),
                picked_smaller=sum(r["picked_smaller"] for r in rows),
                smaller_baseline=sum(r["smaller_correct"] for r in rows))


def _o_score(rows):
    stats = _choice_stats(rows)
    stats["groups"] = {k: _choice_stats([r for r in rows if r["kind"] == k])
                       for k in ("witness", "earlier", "later")}
    stats["groups"]["foil"] = _choice_stats([r for r in rows if r["kind"] != "witness"])
    per_trial = defaultdict(list)
    for r in rows:
        per_trial[r["trial"]].append(r["correct"])
    stats["both_ok"] = sum(all(v) for v in per_trial.values())
    stats["violations"] = len(per_trial)
    return stats


def _binary(run, key, trial):
    status, pred, visited, _ = run.search(key)
    row = score_prediction(run, "p", key, trial, status, pred)
    trace = []
    for q in visited:
        result = run.answers["p"][q]["result"]
        expected = run.queries["p"][q].expected
        trace.append(dict(mid=int(q.rsplit("-", 1)[1]), status=result["status"],
                          answer=(result["parsed"] or {}).get("has_violation"),
                          expected=expected["has_violation"], correct=result["parsed"] == expected))
    row["path"] = trace
    row["first_wrong_round"] = next((i for i, x in enumerate(trace, 1) if not x["correct"]), None)
    # Standalone rule control and gate + rule control, never fed back into P.
    pair = first_inversion(trial.seq)
    row["rule_first"] = pair[0]+1 if pair else None
    row["rule_witness"] = pair[1]+1 if pair else None
    row["gate_rule_first"] = row["rule_first"] if row["gate_prediction"] == {"compliant": False} else None
    return row


def _compressed(run, key, trial):
    result = run.answers["q"].get(key, {}).get("result", {})
    row = score_prediction(run, "q", key, trial, result.get("status", "pending"), result.get("parsed"))
    starts = [a for a, _, _ in intervals(trial.seq)]
    row["intervals"] = len(starts)
    row["nonstart"] = row["first_step"] is not None and row["first_step"] not in starts
    return row


def _loc_score(rows):
    stats = score_rows(rows)
    stats["late"] = sum((r["error_steps"] or 0) > 0 for r in rows)
    stats["early"] = sum((r["error_steps"] or 0) < 0 for r in rows)
    if rows[0]["method"] == "q":
        stats["nonstart"] = sum(r["nonstart"] for r in rows)
        stats["intervals"] = sum(r["intervals"] for r in rows)
        return stats
    stats["rounds"] = []
    for i in range(6):
        reached = [r for r in rows if len(r["path"]) > i]
        stats["rounds"].append(dict(round=i+1, asked=len(reached),
            correct=sum(r["path"][i]["correct"] for r in reached),
            first_error=sum(r["first_wrong_round"] == i+1 for r in reached if r["expected_first"])))
    stats["rule_first_ok"] = sum(r["expected_first"] is not None and r["rule_first"] == r["expected_first"]
                                 for r in rows)
    stats["gate_rule_first_ok"] = sum(r["expected_first"] is not None and
                                      r["gate_rule_first"] == r["expected_first"] for r in rows)
    stats["gate_fp"] = sum(r["expected_first"] is None and r["gate_prediction"] == {"compliant": False}
                           for r in rows)
    return stats


def _summarize(rows, score):
    stats = score(rows)
    stats["splits"] = {s: score([r for r in rows if r["split"] == s]) for s in SPLITS}
    stats["lmn"] = score([r for r in rows if r["split"] in ("pilot", "swap")])
    return stats


def results(suite):
    models, details, paired = {}, [], defaultdict(dict)
    for size, run in suite.runs.items():
        methods = {}
        pools = {"o": [_choice(suite, run, k, opt) for k, opt in suite.options.items()],
                 "p": [_binary(run, k, t) for k, t in suite.trials.items()],
                 "q": [_compressed(run, k, t) for k, t in suite.trials.items()]}
        for method, rows in pools.items():
            methods[method] = _summarize(rows, _o_score if method == "o" else _loc_score)
            for r in rows:
                if r["status"] != "pending":
                    details.append(r)
                    paired[method, r["id"]][size] = r
        saved = [r["output"] for pool in run.answers.values() for r in pool.values()]
        models[size] = dict(model=MODELS[size], methods=methods, calls=len(saved),
                            calls_by_stage={s: len(pool) for s, pool in run.answers.items()},
                            done=sum(m["done"] for m in methods.values()),
                            seconds=round(sum(out["latency_s"] for out in saved), 2),
                            peak_mib=max((out["peak_mib"] for out in saved), default=0))
    pairs = [p for p in paired.values() if len(p) == len(SIZES)]
    comparison = {}
    for m in METHODS:
        matched = [p for p in pairs if p["4b"]["method"] == m]
        bad = [p for p in matched if p["4b"]["expected_first"] is not None]
        metric = "correct" if m == "o" else "first_ok"
        outcomes = Counter((p["4b"][metric], p["1.7b"][metric]) for p in bad)
        comparison[m] = dict(paired=len(matched), scored=len(bad), only_4=outcomes[True, False],
                             only_17=outcomes[False, True], both_ok=outcomes[True, True])
    total = sum(r["total"] for model in models.values() for r in model["methods"].values())
    return dict(profile="base", primary="4b", version=PROMPT_VERSION, planned=total,
                done=len(details), pending=total-len(details), complete=len(details) == total,
                paired=len(pairs), calls=sum(m["calls"] for m in models.values()), models=models,
                comparison=comparison, cases_sha256=suite.cases_sha256,
                queries_sha256=suite.queries_sha256), details, pairs


def _display(r):
    if r["status"] != "ok":
        return r["status"]
    if r["method"] == "o":
        return str(r["chosen_step"])
    return str(r["first_step"] or "合规")


def write_report(suite):
    report, details, pairs = results(suite)
    lines = ["# O、P、Q 首次违规定位", "",
             f"完成 {report['done']}/{report['planned']}，配对 {report['paired']}/216，"
             f"待跑 {report['pending']}，实际调用 {report['calls']} 次。无效和待跑均保留在计划分母中。",
             "", "## O 候选辨别", "",
             "每条违规序列两道题。干扰组的正确步号一半较早，一半较晚。只选较小步号能答对全部证据题。",
             "", "|模型|首违与证据|干扰组|较早正常步干扰|较晚违规步干扰|两问均对|选 A|无效|",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for size, model in report["models"].items():
        o = model["methods"]["o"]
        cells = "|".join(f"{o['groups'][k]['correct']}/{o['groups'][k]['total']}"
                         for k in ("witness", "foil", "earlier", "later"))
        lines.append(f"|{size}|{cells}|{o['both_ok']}/36|{o['picked_a']}|{o['invalid']}|")
    lines += ["", "## P 全序列二分与 Q 区间定位", "",
              "|模型|方法|首违|原 LMN|多处乱序|对调|新增多次下降|合规答对|误报|漏判|无效|误取证据|",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for size, model in report["models"].items():
        for m in ("p", "q"):
            r = model["methods"][m]
            cells = "|".join(f"{r['splits'][k]['first_ok']}/12" for k in SPLITS)
            lines.append(f"|{size}|{m.upper()}|{r['first_ok']}/36|{r['lmn']['first_ok']}/24|{cells}|"
                         f"{r['compliant_ok']}/36|{r['false_alarm']}|{r['miss']}|{r['invalid']}|"
                         f"{r['witness_as_first']}|")
    lines += ["", "## P 分轮检查和程序对照", ""]
    for size, model in report["models"].items():
        p = model["methods"]["p"]
        errors = "、".join(str(x["first_error"]) for x in p["rounds"])
        lines.append(f"- {size} 首问正确 {p['gate_ok']}/72，原 LMN {p['lmn']['gate_ok']}/48，"
                     f"首问误报 {p['gate_fp']}，进入二分 {p['routed']} 条。违规题第 1 至 6 问首次出错数为 {errors}。"
                     f"首问后改由程序回查命中 {p['gate_rule_first_ok']}/36，纯程序回查 {p['rule_first_ok']}/36。")
    lines += ["", "程序对照使用已知批次，单独计分。下表 O 显示证据题和干扰题所选步号，P、Q 显示定位结果。",
              "", "|题号|首违/证据|4B O|4B P|4B Q|1.7B O|1.7B P|1.7B Q|",
              "|---|---|---|---|---|---|---|---|"]
    lookup = {(r["size"], r["method"], r["id"]): _display(r) for r in details}
    for key, t in suite.trials.items():
        cells = [key, f"{t.first}/{t.witness}" if t.first else "合规"]
        for size in SIZES:
            cells.append("/".join(lookup.get((size, "o", key+s), "待跑") for s in ("-w", "-f"))
                         if t.first else "—")
            cells.extend(lookup.get((size, m, key), "待跑") for m in ("p", "q"))
        lines.append("|" + "|".join(cells) + "|")
    for name, rows in (("details", details), ("pairs", pairs)):
        save(suite.root / (name + ".jsonl"), "".join(compact(r) + "\n" for r in rows))
    save(suite.root / "report.md", "\n".join(lines) + "\n")
    save(suite.root / "report.json", json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report
