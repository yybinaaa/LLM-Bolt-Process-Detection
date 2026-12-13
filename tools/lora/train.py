"""Qwen3-1.7B 第 4 组（judge）QLoRA 训练。

在 8GB 显卡上用 4-bit QLoRA；提示词与评测程序一致，目标 JSON 由规则程序生成。
用法：python tools/lora/train.py --data runs/lora/judge_cot_train.jsonl --out runs/lora/adapter_cot --epochs 8
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT / "runs" / "lora"
MAX_LEN = 2048


sys.path.insert(0, str(ROOT / "src"))
from boltcheck.inference import chat_prompt, load_tokenizer, nf4_config  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--data", default=str(WORK / "judge_train.jsonl"))
    parser.add_argument("--epochs", type=float, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-len", type=int, default=MAX_LEN)
    parser.add_argument("--val-data", help="可选验证集 JSONL；给出时每个 epoch 计算验证损失并保留最优适配器")
    parser.add_argument("--resume-from-checkpoint", help="从 Trainer 保存的 checkpoint 续训")
    parser.add_argument("--out", default=str(WORK / "adapter"))
    args = parser.parse_args()

    tokenizer = load_tokenizer(args.model)
    tokenizer.padding_side = "right"

    rows = [json.loads(line) for line in Path(args.data).read_text(encoding="utf-8").splitlines() if line.strip()]

    def encode(row: dict) -> dict:
        prompt_text = chat_prompt(tokenizer, row["prompt"])
        full_text = prompt_text + row["target"] + tokenizer.eos_token
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        input_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"][:args.max_len]
        labels = [-100] * min(len(prompt_ids), len(input_ids)) + input_ids[len(prompt_ids):]
        return {"input_ids": input_ids, "labels": labels, "attention_mask": [1] * len(input_ids)}

    encoded = [encode(r) for r in rows]
    lengths = [len(r["input_ids"]) for r in encoded]
    print(f"train={len(encoded)} max_len={max(lengths)} mean_len={sum(lengths)/len(lengths):.0f}")
    dataset = Dataset.from_list(encoded)
    val_dataset = None
    if args.val_data:
        val_rows = [json.loads(line) for line in Path(args.val_data).read_text(encoding="utf-8").splitlines() if line.strip()]
        val_dataset = Dataset.from_list([encode(r) for r in val_rows])
        print(f"val={len(val_dataset)}")

    bnb = nf4_config()
    model = AutoModelForCausalLM.from_pretrained(
        args.model, quantization_config=bnb, device_map={"": 0}, torch_dtype=torch.bfloat16
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    training = TrainingArguments(
        output_dir=str(Path(args.out).parent / f"checkpoints_{Path(args.out).name}"),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        logging_steps=5,
        save_strategy="epoch" if val_dataset else "no",
        eval_strategy="epoch" if val_dataset else "no",
        load_best_model_at_end=bool(val_dataset),
        metric_for_best_model="eval_loss" if val_dataset else None,
        greater_is_better=False if val_dataset else None,
        per_device_eval_batch_size=1,
        bf16=True,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        report_to=[],
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=training,
        train_dataset=dataset,
        eval_dataset=val_dataset,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100),
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    print("saved adapter to", args.out)


if __name__ == "__main__":
    main()
