"""复原稳健性评测（方案 v1.19，issue #36）：模型只做复原，判断与定位由程序完成；同时给出聚类排表对照。

用法：
  # 现有 1.7B 复原 LoRA（只在规整 8×8 上训练过）直接评测
  python tools/lora/eval_robust.py --adapter runs/lora/adapter_pipeline_1.7b --out 1.7b-v1 --limit 30
  # 在 v2.0-robust 训练集上重新微调后的适配器
  python tools/lora/eval_robust.py --adapter runs/lora/adapter_robust_1.7b --out 1.7b-robust
  # 未微调基础模型
  python tools/lora/eval_robust.py --model Qwen/Qwen3-0.6B --out 0.6b-base --limit 10
输出：runs/lora/eval_robust_<out>.json（逐条输出、分组指标、耗时显存、聚类对照）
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
sys.path.insert(0, str(HERE))

from boltcheck import robust  # noqa: E402
from eval_common import Perf  # noqa: E402


def chat_prompt(tokenizer, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--adapter", default="")
    parser.add_argument("--data", default="data/v2.0-robust-test")
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-new", type=int, default=640)
    parser.add_argument("--bf16", action="store_true", help="不量化，按 BF16 加载（0.6B 等小模型可用）")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    samples = robust.load_dataset(ROOT / args.data)
    if args.ids:
        wanted = set(args.ids)
        samples = [s for s in samples if s["id"] in wanted]
    if args.limit:
        samples = samples[: args.limit]

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs = {"device_map": {"": 0}, "torch_dtype": torch.bfloat16}
    if not args.bf16:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    perf = Perf()
    rows, base_rows, results = [], [], []
    for i, s in enumerate(samples, start=1):
        inputs = tokenizer(chat_prompt(tokenizer, robust.build_restore_prompt(s)), return_tensors="pt").to(model.device)
        perf.start()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=args.max_new, do_sample=False,
                                 pad_token_id=tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id)
        n_new = out.shape[1] - inputs["input_ids"].shape[1]
        perf.stop(n_new)
        text = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        parsed = robust.parse_restore(text)
        row = robust.score(s, parsed)
        rows.append(row)
        base_rows.append(robust.score(s, robust.cluster_restore(s["coords"])))
        results.append({**row, "truncated": n_new >= args.max_new, "parse_error": parsed["error"], "text": text})
        print(f"[{i}/{len(samples)}] {s['id']} {s['groups']} layout={row['layout_ok']} exact={row['grid_exact']} "
              f"cell={row['cell_acc']:.2f} verdict={row['pred_verdict']}/{s['verdict']}")

    agg, base = robust.aggregate(rows), robust.aggregate(base_rows)
    payload = {"name": args.out, "model": args.model, "adapter": args.adapter or None, "data": args.data,
               "prompt_version": robust.ROBUST_PROMPT_VERSION, "n": len(samples), "aggregate": agg,
               "cluster_baseline": base, "perf": perf.summary(), "results": results}
    out_path = WORK / f"eval_robust_{args.out}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print()
    print(robust.format_report(agg, f"模型复原 + 程序判断：{args.out}"))
    print(robust.format_report(base, "聚类排表对照（同一批样本）"))
    print("perf:", json.dumps(payload["perf"], ensure_ascii=False))
    print("written:", out_path)


if __name__ == "__main__":
    main()
