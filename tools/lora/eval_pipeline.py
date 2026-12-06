"""第 5 组（pipeline）评测：先复原，再按模型自己的矩阵判断。

同时统计“模型复原 + 程序判断”的混合结果，看复原误差是否影响程序判步。
用法：
  python tools/lora/eval_pipeline.py --adapter runs/lora/adapter_pipeline_1.7b --out 1.7b
  python tools/lora/eval_pipeline.py --model Qwen/Qwen3-4B-Instruct-2507 --adapter runs/lora/adapter_pipeline_4b --out 4b
  # 独立评测集（200 条，未参与训练）：
  python tools/lora/eval_pipeline.py --adapter runs/lora/adapter_pipeline_1.7b --out 1.7b --data data/v1.2-eval
  python tools/lora/eval_pipeline.py --model Qwen/Qwen3-0.6B --out 0.6b-base --data data/v1.2-eval
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT / "runs" / "lora"
sys.path.insert(0, str(ROOT / "src"))

from boltcheck.dataset import dataset_sha256  # noqa: E402
from boltcheck.evaluate import compute_metrics, score_row  # noqa: E402
from boltcheck.parse import parse_output  # noqa: E402
from boltcheck.prompts import PROMPT_VERSION, build_judge_prompt, build_prompt  # noqa: E402
from boltcheck.rules import judge_matrix  # noqa: E402

sys.path.insert(0, str(HERE))
from eval_common import Perf, add_eval_args, data_tag, select_eval_samples  # noqa: E402

def chat_prompt(tokenizer, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def generate(model, tokenizer, prompt: str, max_new: int, perf: Perf) -> dict:
    import torch

    inputs = tokenizer(chat_prompt(tokenizer, prompt), return_tensors="pt").to(model.device)
    input_tokens = inputs["input_ids"].shape[1]
    perf.start()
    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=max_new, do_sample=False,
            pad_token_id=tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id,
        )
    tokens = out[0][input_tokens:]
    perf.stop(len(tokens))
    truncated = len(tokens) == max_new and tokens[-1].item() != tokenizer.eos_token_id
    return {
        "text": tokenizer.decode(tokens, skip_special_tokens=True),
        "finish_reason": "length" if truncated else "stop",
        "latency_s": perf.latencies[-1],
        "completion_tokens": len(tokens),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--adapter", help="LoRA 适配器路径，省略时评测基础模型")
    parser.add_argument("--precision", choices=("bf16", "nf4"),
                        help="基础权重精度；有适配器时默认 NF4，否则默认 BF16")
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-new-restore", type=int, default=1200)
    parser.add_argument("--max-new-judge", type=int, default=768)
    add_eval_args(parser)
    args = parser.parse_args()
    if min(args.max_new_restore, args.max_new_judge) < 1:
        parser.error("--max-new-restore 和 --max-new-judge 必须为正整数")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    chosen = select_eval_samples(args.data, args.ids, args.limit)
    if not chosen:
        parser.error("评测样本不能为空")
    precision = args.precision or ("nf4" if args.adapter else "bf16")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    quantization = {}
    if precision == "nf4":
        quantization["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(
        args.model, device_map={"": 0}, torch_dtype=torch.bfloat16, **quantization,
    )
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    perf = Perf()
    restore_rows, rows, results = [], [], []
    for i, s in enumerate(chosen, start=1):
        sid = s["id"]
        stage1 = generate(model, tokenizer, build_prompt("restore", s), args.max_new_restore, perf)
        p1 = parse_output(stage1["text"], "restore")
        restore_rows.append(score_row(s, stage1, "restore"))
        stage2 = None
        if p1.matrix_shape_ok:
            stage2 = generate(model, tokenizer, build_judge_prompt(p1.matrix), args.max_new_judge, perf)
        stages = [stage1, stage2] if stage2 else [stage1]
        out = {
            "sample_id": sid, "repeat": 0, "error": None,
            "stage1": stage1, "stage2": stage2,
            "finish_reason": "length" if any(st["finish_reason"] == "length" for st in stages) else "stop",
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
        hybrid_ok = program is not None and program["verdict"] == s["verdict"] and (
            s["compliant"] or program["step"] == s["first_violation_step"]
        )
        hybrid_exact = hybrid_ok and program["coord"] == s["first_violation_coordinate"]
        results.append({
            "id": sid, "matrix_ok": p1.matrix_valid, "matrix_whole": row.get("whole_ok"),
            "format_valid": row["format_valid"], "verdict": row.get("verdict"),
            "first_step": parse_output(stage2["text"], "judge").first_step if stage2 else None,
            "conclusion_ok": row.get("conclusion_ok"), "self_consistency": row.get("consistent"),
            "program": program, "hybrid_on_restored_ok": hybrid_ok, "hybrid_on_restored_exact": hybrid_exact,
            "stage1_text": stage1["text"], "stage2_text": stage2["text"] if stage2 else None,
            "stage1_latency_s": stage1["latency_s"], "stage2_latency_s": stage2["latency_s"] if stage2 else None,
            "stage1_finish_reason": stage1["finish_reason"],
            "stage2_finish_reason": stage2["finish_reason"] if stage2 else None,
            "restore_errors": p1.errors, "pipeline_errors": row["errors"],
        })
        print(f"[{i}/{len(chosen)}] {sid} matrix_ok={p1.matrix_valid} whole={row.get('whole_ok')} "
              f"verdict={row.get('verdict')} step={results[-1]['first_step']} "
              f"conclusion={row.get('conclusion_ok')} hybrid_exact={hybrid_exact}", flush=True)

    metrics = compute_metrics(rows, "pipeline")
    summary = {k: v for k, v in metrics.items() if v is not None}
    hybrid_acc = sum(r["hybrid_on_restored_ok"] for r in results) / len(results)
    hybrid_exact_acc = sum(r["hybrid_on_restored_exact"] for r in results) / len(results)
    payload = {"name": args.out, "model": args.model, "adapter": args.adapter, "data": args.data,
               "precision": precision, "prompt_version": PROMPT_VERSION, "data_sha256": dataset_sha256(ROOT / args.data),
               "max_new_restore": args.max_new_restore, "max_new_judge": args.max_new_judge,
               "n": len(chosen), "metrics": summary, "restore_metrics": compute_metrics(restore_rows, "restore"),
               "hybrid_on_restored_acc": hybrid_acc, "hybrid_on_restored_exact_acc": hybrid_exact_acc,
               "perf": perf.summary(), "results": results}
    out_path = WORK / f"eval_pipeline_{args.out}{data_tag(args.data)}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n== metrics ==")
    for k in ("format_valid_rate", "matrix_whole_acc", "verdict_acc", "detection_rate",
              "false_alarm_rate", "first_step_acc", "first_coord_acc", "self_consistency_rate"):
        if k in summary:
            print(f"{k}: {summary[k] * 100:.1f}%")
    print(f"hybrid_on_restored_acc: {hybrid_acc * 100:.1f}%")
    print(f"hybrid_on_restored_exact_acc: {hybrid_exact_acc * 100:.1f}%")
    print("perf（实际执行的模型调用）:", json.dumps(payload["perf"], ensure_ascii=False))
    print("written:", out_path)


if __name__ == "__main__":
    main()
