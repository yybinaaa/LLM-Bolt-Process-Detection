"""在固定 10 条上评测第 4 组（judge）模型。

用法：
  python tools/lora/eval_judge.py --out base
  python tools/lora/eval_judge.py --adapter runs/lora/adapter_cot --out cot
  # 独立评测集（200 条，未参与训练）：
  python tools/lora/eval_judge.py --adapter runs/lora/adapter_cot --out cot --data data/v1.2-eval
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

from boltcheck.evaluate import compute_metrics, score_row  # noqa: E402
from boltcheck.parse import parse_output  # noqa: E402
from boltcheck.prompts import build_judge_prompt  # noqa: E402

sys.path.insert(0, str(HERE))
from eval_common import Perf, add_eval_args, data_tag, select_eval_samples  # noqa: E402

MAX_NEW = 768


def chat_prompt(tokenizer, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--adapter", default="")
    parser.add_argument("--out", default="base")
    add_eval_args(parser)
    args = parser.parse_args()

    chosen = select_eval_samples(args.data, args.ids, args.limit)
    samples = {s["id"]: s for s in chosen}
    rows = [{"id": s["id"], "prompt": build_judge_prompt(s["order_matrix"])} for s in chosen]  # 与 judge_test.jsonl 相同

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model, quantization_config=bnb, device_map={"": 0}, torch_dtype=torch.bfloat16
    )
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    results, score_rows = [], []
    perf = Perf()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for i, row in enumerate(rows, start=1):
        text_prompt = chat_prompt(tokenizer, row["prompt"])
        inputs = tokenizer(text_prompt, return_tensors="pt").to(model.device)
        perf.start()
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        perf.stop(out.shape[1] - inputs["input_ids"].shape[1])
        text = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        parsed = parse_output(text, "judge")
        sample = samples[row["id"]]
        score = score_row(sample, {"text": text, "finish_reason": "stop"}, "judge")
        score_rows.append(score)
        results.append({
            "id": row["id"],
            "verdict": parsed.verdict,
            "first_step": parsed.first_step,
            "format_valid": parsed.format_valid,
            "verdict_ok": score.get("verdict_ok"),
            "conclusion_ok": score.get("conclusion_ok"),
            "errors": parsed.errors,
            "text": text,
        })
        print(f"[{i}/{len(rows)}] {row['id']} verdict={parsed.verdict} step={parsed.first_step} "
              f"conclusion_ok={score.get('conclusion_ok')}")

    metrics = compute_metrics(score_rows, "judge")
    summary = {k: v for k, v in metrics.items() if v is not None}
    payload = {"name": args.out, "model": args.model, "adapter": args.adapter or None, "data": args.data,
               "n": len(rows), "metrics": summary, "perf": perf.summary(), "results": results}
    out_path = WORK / f"eval_{args.out}{data_tag(args.data)}.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n== metrics ==")
    for k in (
        "format_valid_rate", "verdict_acc", "detection_rate", "false_alarm_rate",
        "first_step_acc", "first_coord_acc", "block_max_acc", "block_max_whole_acc",
        "block_copy_acc", "block_max_copy_consistent_rate",
    ):
        if k in summary:
            print(f"{k}: {summary[k] * 100:.1f}%")
    print("perf:", json.dumps(payload["perf"], ensure_ascii=False))
    print("written:", out_path)


if __name__ == "__main__":
    main()
