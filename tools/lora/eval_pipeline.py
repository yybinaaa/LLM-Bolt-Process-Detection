"""第 5 组（pipeline）评测：先复原，再按模型自己的矩阵判断。

同时统计“模型复原 + 程序判断”的混合结果，看复原误差是否影响程序判步。
用法：
  python tools/lora/eval_pipeline.py --adapter runs/lora/adapter_pipeline_1.7b --out 1.7b
  python tools/lora/eval_pipeline.py --model Qwen/Qwen3-4B-Instruct-2507 --adapter runs/lora/adapter_pipeline_4b --out 4b
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT / "runs" / "lora"
sys.path.insert(0, str(ROOT / "src"))

from boltcheck.dataset import load_dataset  # noqa: E402
from boltcheck.evaluate import compute_metrics, score_row  # noqa: E402
from boltcheck.parse import parse_output  # noqa: E402
from boltcheck.prompts import build_judge_prompt, build_prompt  # noqa: E402
from boltcheck.rules import judge_matrix  # noqa: E402

TEST_IDS = ["v1.1-0001", "v1.1-0002", "v1.1-0003", "v1.1-0004", "v1.1-0005",
            "v1.1-0006", "v1.1-0007", "v1.1-0008", "v1.1-0015", "v1.1-0019"]


def chat_prompt(tokenizer, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def generate(model, tokenizer, prompt: str, max_new: int) -> str:
    inputs = tokenizer(chat_prompt(tokenizer, prompt), return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=max_new, do_sample=False,
            pad_token_id=tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-new-restore", type=int, default=1200)
    parser.add_argument("--max-new-judge", type=int, default=768)
    args = parser.parse_args()

    samples = {s["id"]: s for s in load_dataset(ROOT / "data" / "v1.1")}
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model, quantization_config=bnb, device_map={"": 0}, torch_dtype=torch.bfloat16
    )
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    rows, results = [], []
    for i, sid in enumerate(TEST_IDS, start=1):
        s = samples[sid]
        t1 = generate(model, tokenizer, build_prompt("restore", s), args.max_new_restore)
        p1 = parse_output(t1, "restore")
        t2 = None
        if p1.matrix_shape_ok:
            t2 = generate(model, tokenizer, build_judge_prompt(p1.matrix), args.max_new_judge)
        out = {
            "sample_id": sid, "repeat": 0, "error": None,
            "stage1": {"text": t1, "finish_reason": "stop"},
            "stage2": {"text": t2, "finish_reason": "stop"} if t2 is not None else None,
        }
        row = score_row(s, out, "pipeline")
        rows.append(row)

        program = None
        if p1.matrix_shape_ok:
            try:
                j = judge_matrix(p1.matrix)
                program = {"verdict": j.verdict, "step": j.first_violation_step, "coord": j.first_violation_coordinate}
            except ValueError:
                program = None
        if program is None:
            hybrid_ok = False
        else:
            hybrid_ok = program["verdict"] == s["verdict"] and (
                s["compliant"] or program["step"] == s["first_violation_step"]
            )
        results.append({
            "id": sid, "matrix_ok": p1.matrix_valid, "matrix_whole": row.get("whole_ok"),
            "format_valid": row["format_valid"], "verdict": row.get("verdict"),
            "first_step": parse_output(t2, "judge").first_step if t2 else None,
            "conclusion_ok": row.get("conclusion_ok"), "self_consistency": row.get("consistent"),
            "program": program, "hybrid_on_restored_ok": hybrid_ok,
            "stage1_text": t1, "stage2_text": t2,
        })
        print(f"[{i}/10] {sid} matrix_ok={p1.matrix_valid} whole={row.get('whole_ok')} "
              f"verdict={row.get('verdict')} step={results[-1]['first_step']} "
              f"conclusion={row.get('conclusion_ok')} hybrid={hybrid_ok}")

    metrics = compute_metrics(rows, "pipeline")
    summary = {k: v for k, v in metrics.items() if v is not None}
    hybrid_acc = sum(r["hybrid_on_restored_ok"] for r in results) / len(results)
    payload = {"name": args.out, "adapter": args.adapter, "metrics": summary,
               "hybrid_on_restored_acc": hybrid_acc, "results": results}
    (WORK / f"eval_pipeline_{args.out}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n== metrics ==")
    for k in ("format_valid_rate", "matrix_whole_acc", "verdict_acc", "detection_rate",
              "false_alarm_rate", "first_step_acc", "first_coord_acc", "self_consistency_rate"):
        if k in summary:
            print(f"{k}: {summary[k] * 100:.1f}%")
    print(f"hybrid_on_restored_acc: {hybrid_acc * 100:.1f}%")


if __name__ == "__main__":
    main()
