"""Derive the three fixed training schedules from a frozen T/U/V ledger."""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter

from .protocol import compact
from .runner import save
from .tuv_data import SEED, VERSION, audit, build_sequences, encode_jsonl
from .tuv_protocol import VERSION as PROMPT_VERSION
from .tuv_protocol import choice_prompt, evidence_prompt, gate_prompt, main_prompt


def _record(row, task, prompt, answer, **meta):
    return dict(id=row["id"], family=row["family"], task=task, prompt=prompt,
                response=compact(answer), **meta)


def _offending_steps(seq):
    return [i for i, value in enumerate(seq[:-1], 1) if min(seq[i:]) < value]


def _pick(pool, count, rng):
    if len(pool) < count:
        raise ValueError(f"辅助题配额不足，所需 {count}，可用 {len(pool)}")
    return rng.sample(pool, count)


def auxiliary_tasks(rows):
    rng = random.Random(SEED+7)
    by_id = {row["id"]: row for row in rows}
    if len(by_id) != 5000:
        raise ValueError("V 辅助题要求 5000 条不同训练序列")
    compliant = [row["id"] for row in rows if row["target"]["compliant"]]
    bad = [row["id"] for row in rows if not row["target"]["compliant"]]
    later = {k: [i for i in _offending_steps(by_id[k]["sequence"])
                 if i > by_id[k]["target"]["first_step"] and i != by_id[k]["target"]["evidence_step"]]
             for k in bad}
    late_keys = _pick([k for k in bad if later[k]], 250, rng)
    reserved = set(late_keys)
    early_keys = _pick([k for k in bad if k not in reserved and by_id[k]["target"]["first_step"] > 1], 500, rng)
    reserved.update(early_keys)
    witness_keys = _pick([k for k in bad if k not in reserved], 250, rng)
    aux = {}
    for kind, keys in (("earlier", early_keys), ("later", late_keys), ("witness", witness_keys)):
        for idx, key in enumerate(keys):
            row = by_id[key]
            i, j = row["target"]["first_step"], row["target"]["evidence_step"]
            if kind == "earlier":
                foil = rng.randrange(1, i)
            else:
                foil = rng.choice(later[key]) if kind == "later" else j
            a, b = (i, foil) if idx % 2 == 0 else (foil, i)
            ans = "A" if a == i else "B"
            aux[key] = _record(row, "choice", choice_prompt(row["sequence"], a, b), {"choice": ans},
                               foil_kind=kind, candidates=[a, b])
    bad_remaining = [k for k in bad if k not in aux]
    gate_keys = set(_pick(compliant, 1000, rng) + _pick(bad_remaining, 1000, rng))
    for key in sorted(gate_keys):
        row = by_id[key]
        aux[key] = _record(row, "gate", gate_prompt(row["sequence"]),
                           {"compliant": row["target"]["compliant"]})
    idx = 0
    for key, row in by_id.items():
        if key in aux:
            continue
        seq = row["sequence"]
        if row["target"]["compliant"]:
            step = rng.randrange(1, 65)
        else:
            eligible = _offending_steps(seq)
            step = rng.choice(eligible[1:]) if idx % 2 and len(eligible) > 1 else eligible[0]
            idx += 1
        witness = next((j for j in range(step+1, len(seq)+1) if seq[j-1] < seq[step-1]), None)
        aux[key] = _record(row, "evidence", evidence_prompt(seq, step), {"evidence_step": witness},
                           given_step=step)
    return aux


def derive_rows(rows):
    rng = random.Random(SEED+8)
    aux = auxiliary_tasks(rows)
    stratified = {}
    for key, entry in aux.items():
        stratified.setdefault(entry["task"], []).append(key)
    aux_exposure = {}
    for keys in stratified.values():
        rng.shuffle(keys)
        aux_exposure.update({key: i % 3 for i, key in enumerate(keys)})

    datasets = {g: [] for g in ("t", "u", "v")}
    for exposure in range(3):
        ordered = list(rows)
        rng.shuffle(ordered)
        for row in ordered:
            seq, target = row["sequence"], row["target"]
            main = _record(row, "main", main_prompt(seq), target)
            structured = _record(row, "main_bounds", main_prompt(seq, bounds=True),
                                 {"bounds": row["bounds"], **target})
            variant = aux[row["id"]] if aux_exposure[row["id"]] == exposure else main
            for group, item in (("t", main), ("u", structured), ("v", variant)):
                datasets[group].append(dict(item, exposure=exposure+1))
    return datasets


def freeze_ledger(root):
    names = ("train", "validation", "test", "opq")
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        summary = json.loads(manifest_path.read_text(encoding="utf-8"))
        if summary["version"] != VERSION:
            raise ValueError("数据版本不相符，请使用独立目录")
        splits = {}
        for name in names:
            body = (root / (name + ".jsonl")).read_bytes()
            if hashlib.sha256(body).hexdigest() != summary["sha256"][name]:
                raise ValueError(f"已冻结切分发生变化 {name}")
            splits[name] = [json.loads(line) for line in body.splitlines()]
    else:
        splits = build_sequences()
        summary = audit(splits)
        for name in names:
            save(root / (name + ".jsonl"), encode_jsonl(splits[name]), immutable=True)
        save(manifest_path, json.dumps(summary, ensure_ascii=False, indent=2) + "\n", immutable=True)
    return splits, summary


def freeze_training(root, splits, summary):
    rows = derive_rows(splits["train"])
    train_report = dict(version=VERSION, prompts=PROMPT_VERSION, ledger=summary["sha256"], groups={})
    for group, records in rows.items():
        text = encode_jsonl(records)
        counts = Counter(row["task"] for row in records)
        per_exposure = {k: dict(Counter(row["task"] for row in records if row["exposure"] == k))
                        for k in (1, 2, 3)}
        train_report["groups"][group] = dict(total=len(records), tasks=dict(counts), by_exposure=per_exposure,
                                             sha256=hashlib.sha256(text.encode("utf-8")).hexdigest())
        save(root / f"train-{group}.jsonl", text, immutable=True)
    save(root / "training-manifest.json", json.dumps(train_report, ensure_ascii=False, indent=2) + "\n",
         immutable=True)
    return train_report
