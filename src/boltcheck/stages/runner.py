"""Run independent, resumable questions. The backend only receives the task and prompt."""
from __future__ import annotations

import hashlib
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from . import VERSION
from .protocol import (EXTRA, LIMITS, PROMPT_VERSION, STEPS, TEXT, compact, judge_prompt,
                       parse, restore_prompt, task_type, zone_prompt)

DEPENDENCIES = {
    "standard": (), "model_order": ("restore",), "model_zone": ("zone",),
    "pipeline": ("restore", "zone"),
}


def digest(obj):
    return hashlib.sha256(compact(obj).encode("utf-8")).hexdigest()


def save(path: Path, content: str, *, immutable=False):
    """Publish only complete UTF-8 files. Never replace a different experiment or answer."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = content.encode("utf-8")
    if immutable and path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"文件与本次配置不一致，请保留原文件并另选 --tag 或新版本目录。{path}")
        return
    tmp = path.with_suffix("." + uuid4().hex + ".tmp")
    try:
        tmp.write_bytes(raw)
        if immutable:
            os.link(tmp, path)
        else:
            os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def prepare(data, directory):
    path = directory / (data["split"] + ".json")
    save(path, compact(data) + "\n", immutable=True)
    print(f"{path}  序列 {len(data['cases'])}  分区 {len(data['zones'])}  判步/组 {2*len(data['cases'])}")
    return path


def manifest(data, config):
    return dict(version=VERSION, prompt_version=PROMPT_VERSION, split=data["split"],
                seed=data["seed"], dataset_sha256=digest(data), rules_sha256=digest(TEXT),
                limits=LIMITS, config=config)


def items(data, stage):
    if stage == "restore":
        return {c["id"]: (c, None) for c in data["cases"]}
    if stage == "zone":
        return {key: (z, None) for key, z in data["zones"].items()}
    return {q["id"]: (c, q) for c in data["cases"] for q in c["tasks"]}


def question(data, stage, obj, q, records):
    """Return a prompt or explicit dependencies that prevent this particular call."""
    if stage == "restore":
        return restore_prompt(obj["coords"], data["split"] == "pilot"), []
    if stage == "zone":
        text = TEXT[obj["rule"]][data["split"]][obj["wording"]]
        return zone_prompt(obj["shape"], text), []
    grids = {"restore": obj["grid"], "zone": data["zones"][q["zone"]]["grid"]}
    blocked = []
    for dep in DEPENDENCIES[stage]:
        key = obj["id"] if dep == "restore" else q["zone"]
        record = records[dep].get(key)
        if record is None:
            raise ValueError(f"请先完成 {dep}，缺少 {key}。也可用 all 自动续跑。")
        grid = record["parsed"]
        if grid is None or (len(grid), len(grid[0])) != (len(obj["grid"]), len(obj["grid"][0])):
            blocked.append(f"{dep}/{key}")
        grids[dep] = grid
    if blocked:
        return None, blocked
    return judge_prompt(grids["restore"], grids["zone"]), []


def read_records(data, run):
    """Reject damaged answers, stale prompts and incomplete parent chains before reuse."""
    records = {s: {} for s in STEPS + EXTRA}
    for stage in records:
        for key, (obj, q) in items(data, stage).items():
            path = run / stage / (key + ".json")
            if not path.exists():
                continue
            rec = json.loads(path.read_text(encoding="utf-8"))
            checksum = rec.pop("sha256", None)
            prompt, blocked = question(data, stage, obj, q, records)
            if (checksum != digest(rec) or rec.get("stage") != stage or rec.get("id") != key
                    or rec.get("prompt") != prompt or rec.get("blocked") != blocked):
                raise ValueError(f"记录损坏或输入变更，请另选 --tag，保留原文件。{path}")
            records[stage][key] = rec
    return records


def interpret(output, stage, shape, pilot):
    """Use the same strict contract for a fresh call and a replay of archived text."""
    try:
        if output["finish_reason"] != "stop":
            raise ValueError("生成被截断或异常结束")
        value = parse(output["text"], task_type(stage), shape, pilot)
        return dict(status="ok", parsed=value, error=None)
    except (ValueError, RecursionError) as exc:
        return dict(status="invalid", parsed=None, error=str(exc))


def capture(path, stage, key, shape, prompt, blocked, backend, limit, *, pilot):
    """Persist a single immutable response after a successful backend call."""
    rec = dict(id=key, stage=stage, prompt=prompt, blocked=blocked, parsed=None,
               status="skipped", output=None, error=None)
    if not blocked:
        out = backend(task_type(stage), prompt, limit)
        rec["output"] = out
        rec.update(interpret(out, stage, shape, pilot))
    rec["time_utc"] = datetime.now(timezone.utc).isoformat()
    save(path, compact(dict(rec, sha256=digest(rec))) + "\n", immutable=True)
    return rec


def execute(data, run: Path, config, backend, action):
    """Stop on runtime errors, count malformed generations as completed failed attempts."""
    save(run / "manifest.json", compact(manifest(data, config)) + "\n", immutable=True)
    records = read_records(data, run)
    stages = STEPS if action in ("all", "smoke") else EXTRA if action == "diagnose" else (action,)
    first = data["cases"][0]
    one = first["tasks"][0]
    for stage in stages:
        pool = items(data, stage)
        keys = list(pool)
        random.Random(f"{data['seed']}-{stage}").shuffle(keys)
        if action == "smoke":
            keys = [{"restore": first["id"], "zone": one["zone"]}.get(stage, one["id"])]
        task = task_type(stage)
        for idx, key in enumerate(keys, 1):
            if key in records[stage]:
                continue
            obj, q = pool[key]
            prompt, blocked = question(data, stage, obj, q, records)
            path = run / stage / (key + ".json")
            rec = capture(path, stage, key, obj["shape"], prompt, blocked, backend, LIMITS[task],
                          pilot=data["split"] == "pilot")
            records[stage][key] = rec
            print(f"{stage} {idx}/{len(keys)}  {key}  {rec['status']}  {rec['error'] or ','.join(blocked)}",
                  flush=True)
        print(f"{stage} 已记录 {len(records[stage])}/{len(pool)}", flush=True)
    return records
