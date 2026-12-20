"""Select checkpoints by validation and score each fixed test setting once."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from boltcheck.inference import Perf, generate, load_model, load_tokenizer
from boltcheck.stages.local import MODELS
from boltcheck.stages.runner import digest, save
from boltcheck.stages.tuv_checkpoint import verify_checkpoint
from boltcheck.stages.tuv_data import encode_jsonl
from boltcheck.stages.tuv_protocol import VERSION as PROMPT_VERSION
from boltcheck.stages.tuv_protocol import main_prompt, parse_final
from boltcheck.stages.tuv_score import best_checkpoint, improvements, score_row, summarize
from tools.tuv_fit import WORK, immutable_json, open_data, read_json, read_rows

SETTINGS = ("b0", "b0-u", "t", "u", "v")
SIZES = ("4b", "1.7b")
TESTS = ("test", "opq")
EXAMPLES = ("pilot-0008-2", "nested-01-1", "swap-09-1")


def adapter_hashes(adapter):
    if adapter is None:
        return {}
    out = {}
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        with (adapter/name).open("rb") as handle:
            out[name] = hashlib.file_digest(handle, "sha256").hexdigest()
    return out


def evaluate(args, snapshot, config, setting, split, adapter=None):
    ledger, _ = open_data(args.data)
    expected_hash = ledger["sha256"][split]
    trials = read_rows(args.data, f"{split}.jsonl", expected_hash)
    dest = args.out/"eval"/args.size/setting/split
    if split == "validation":
        dest = dest / adapter.name
    hashes = adapter_hashes(adapter)
    use_bounds = setting in ("b0-u", "u")
    limit = config["max_new_tokens"]
    control = dict(size=args.size, snapshot=snapshot.name, setting=setting, split=split,
                   adapter=adapter.name if adapter else None, adapter_sha256=hashes,
                   data_sha256=expected_hash, prompt_version=PROMPT_VERSION,
                   thinking=False, do_sample=False, max_new_tokens=limit, precision="nf4-bf16-double")
    immutable_json(dest/"manifest.json", control)
    model, tokenizer, perf = None, None, Perf()
    scored = []
    try:
        for case in trials:
            key = case["id"]
            prompt = main_prompt(case["sequence"], bounds=use_bounds)
            path = dest/"raw"/f"{key}.json"
            if path.exists():
                saved = read_json(path)
                sha = saved.pop("sha256")
                if (digest(saved) != sha or saved["id"] != key or saved["prompt"] != prompt
                        or saved["parse"] != parse_final(saved["output"], bounds=use_bounds)):
                    raise ValueError(f"已存逐题记录不匹配 {path}")
            else:
                if model is None:
                    tokenizer = load_tokenizer(snapshot, offline=True)
                    model = load_model(snapshot, adapter, offline=True)
                import torch
                torch.cuda.reset_peak_memory_stats()
                out = generate(model, tokenizer, prompt, limit, perf, trace_tokens=True)
                out["peak_mib"] = round(torch.cuda.max_memory_allocated()/2**20, 1)
                saved = dict(id=key, prompt=prompt, output=out, parse=parse_final(out, bounds=use_bounds))
                save(path, json.dumps(dict(saved, sha256=digest(saved)), ensure_ascii=False) + "\n", immutable=True)
            scored.append(score_row(case, saved["parse"], saved["output"], setting))
            if len(scored) % 50 == 0:
                print(f"{args.size} {setting} {split} {len(scored)}/{len(trials)}", flush=True)
    finally:
        if model is not None:
            del model, tokenizer
            gc.collect()
            torch.cuda.empty_cache()
    rows = [dict(r, size=args.size) for r in scored]
    unexpected = {p.stem for p in (dest/"raw").glob("*.json")} - {r["id"] for r in rows}
    if unexpected or len(rows) != len({r["id"] for r in rows}):
        raise ValueError("逐题结果包含重复或未知题号")
    save(dest/"details.jsonl", encode_jsonl(rows), immutable=True)
    summary = dict(control=control, **summarize(rows))
    immutable_json(dest/"summary.json", summary)
    return summary


def select(args, snapshot, config):
    if args.setting in ("b0","b0-u"):
        raise ValueError("基础模型没有候选检查点")
    root = args.out/"fit"/args.size/args.setting
    fit = read_json(root/"summary.json")
    if fit["optimizer_steps"] != 1875 or fit["exposures"] != 15000:
        raise ValueError("仅从正式训练检查点选择权重")
    steps = {int(name.rsplit("-",1)[1]): root/name for name in fit["checkpoints"]}
    if set(steps) != {625,1250,1875}:
        raise ValueError("检查点保存节奏与验收不一致")
    for checkpoint in steps.values():
        verify_checkpoint(checkpoint)
    scores = {step: evaluate(args, snapshot, config, args.setting, "validation", adapter)
              for step,adapter in sorted(steps.items())}
    best = best_checkpoint(scores)
    row = dict(selected_step=best, adapter=steps[best].name, adapter_sha256=adapter_hashes(steps[best]),
               rule=["max_first_ok","min_false_alarm","max_joint_ok","earlier_step"],
               validation={str(step): {k:s[k] for k in ("first_ok","joint_ok","false_alarm","invalid")}
                           for step,s in scores.items()})
    immutable_json(args.out/"selection"/args.size/f"{args.setting}.json", row)
    return row


def formal(args, snapshot, config):
    adapter = None
    if args.setting in ("t","u","v"):
        selected = read_json(args.out/"selection"/args.size/f"{args.setting}.json")
        adapter = args.out/"fit"/args.size/args.setting/selected["adapter"]
        if adapter_hashes(adapter) != selected["adapter_sha256"]:
            raise ValueError("最优适配器与选择记录不相符")
    return {split: evaluate(args, snapshot, config, args.setting, split, adapter) for split in TESTS}


def report(root):
    size_rows = {}
    all_rows = {}
    for size in SIZES:
        size_rows[size], all_rows[size] = {}, {}
        for setting in SETTINGS:
            size_rows[size][setting], all_rows[size][setting] = {}, {}
            for split in TESTS:
                dest = root/"eval"/size/setting/split
                path = dest/"summary.json"
                if not path.exists():
                    continue
                info = read_json(path)
                completed = [json.loads(line) for line in (dest/"details.jsonl").read_bytes().splitlines()]
                if len(completed) != info["total"] or summarize(completed) != {k:v for k,v in info.items() if k!="control"}:
                    raise ValueError(f"明细与汇总不一致 {dest}")
                size_rows[size][setting][split] = info
                all_rows[size][setting][split] = completed
        for setting in ("t","u","v"):
            baseline = "b0-u" if setting == "u" else "b0"
            for split in TESTS:
                if split in all_rows[size][setting] and split in all_rows[size][baseline]:
                    size_rows[size][setting][split]["vs_base"] = improvements(
                        all_rows[size][baseline][split], all_rows[size][setting][split])
    complete = sum(len(s) for modes in size_rows.values() for s in modes.values())
    info = dict(complete=complete == 20, completed_evaluations=complete, planned_evaluations=20,
                models=size_rows, selections={s: {g: read_json(root/"selection"/s/f"{g}.json")
                       for g in ("t","u","v") if (root/"selection"/s/f"{g}.json").exists()} for s in SIZES})
    lines = ["# T、U、V 首违定位", "", f"完成 {complete}/20 个设置与题集组合。", ""]
    for split, label in (("test", "独立测试"), ("opq", "OPQ 固定回归")):
        lines += [f"## {label}", "", "|模型|设置|首违|首违与证据|合规误报|漏判|合规判断|无效|新增/丢失命中|",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for size, modes in size_rows.items():
            for setting, subsets in modes.items():
                if split not in subsets:
                    continue
                s = subsets[split]
                delta = s.get("vs_base")
                change = f"{delta['gained']}/{delta['lost']}" if delta else "—"
                lines.append(f"|{size}|{setting.upper()}|{s['first_ok']}/{s['violations']}|"
                             f"{s['joint_ok']}/{s['violations']}|{s['false_alarm']}/{s['compliant']}|"
                             f"{s['missed']}/{s['violations']}|{s['verdict_ok']}/{s['total']}|{s['invalid']}|{change}|")
        lines += ["", "|模型|设置|真实首违位置|命中|报早|报晚|晚 1 步|漏判|无效|",
                  "|---|---|---|---:|---:|---:|---:|---:|---:|"]
        for size, modes in size_rows.items():
            for setting, subsets in modes.items():
                for band, s in subsets.get(split, {}).get("positions", {}).items():
                    lines.append(f"|{size}|{setting.upper()}|{band}|{s['hit']}/{s['total']}|{s['early']}|"
                                 f"{s['late']}|{s['late_by_one']}|{s['missed']}|{s['invalid']}|")
        lines.append("")
    lines += ["## 固定样例", "", "|模型|设置|题号|真首违/证据|预测首违/证据|有效性|", "|---|---|---|---:|---:|---|"]
    for size, modes in all_rows.items():
        for setting, subsets in modes.items():
            for r in subsets.get("opq", []):
                if r["id"] in EXAMPLES:
                    lines.append(f"|{size}|{setting.upper()}|{r['id']}|{r['expected_first']}/{r['expected_evidence']}|"
                                 f"{r['first_step']}/{r['evidence_step']}|{r['status']}|")
    lines += ["", "R/S 使用多轮调用和程序预处理。回归表只统计本轮单次输出。",
              "原始输入与完整逐题生成保存在 6001。"]
    save(root/"report.json", json.dumps(info, ensure_ascii=False, indent=2) + "\n")
    save(root/"report.md", "\n".join(lines) + "\n")
    return {k:info[k] for k in ("complete","completed_evaluations","planned_evaluations")}


def main():
    p = argparse.ArgumentParser(description="T/U/V 验证选权与一次性正式评测")
    p.add_argument("action", choices=("select","evaluate","report"))
    p.add_argument("--size", choices=SIZES)
    p.add_argument("--setting", choices=SETTINGS)
    p.add_argument("--data", type=Path, default=WORK/"data")
    p.add_argument("--out", type=Path, default=WORK)
    args = p.parse_args()
    if args.action == "report":
        print(report(args.out))
        return
    if args.size is None or args.setting is None:
        p.error("指定 --size 与 --setting")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    from huggingface_hub import snapshot_download
    snapshot = Path(snapshot_download(MODELS[args.size], local_files_only=True))
    config = read_json(ROOT/"configs"/"tuv-v1.json")
    result = (select if args.action == "select" else formal)(args, snapshot, config)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
