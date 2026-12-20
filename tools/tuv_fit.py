"""Validate complete training encodings and train independent T/U/V adapters."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from boltcheck.inference import Perf, chat_prompt, generate, load_model, load_tokenizer, nf4_config
from boltcheck.stages.local import MODELS
from boltcheck.stages.runner import save
from boltcheck.stages.tuv_protocol import main_prompt, parse_final

WORK = ROOT / "runs" / "three_stage" / "tuv-v1"
REQUIRED_TRAIN = 15000


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def immutable_json(path, obj):
    save(path, json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n", immutable=True)


def read_rows(data, file, expected_sha):
    src = (data / file).read_bytes()
    if hashlib.sha256(src).hexdigest() != expected_sha:
        raise ValueError(f"冻结文件哈希不一致 {file}")
    return [json.loads(row) for row in src.splitlines()]


class Encoding:
    def __init__(self, tokenizer, config):
        self.tokenizer = tokenizer
        self.limit = config["max_length"]
        self.generation_limit = config["max_new_tokens"]
        self.prompts = {}
        self.answers = {}

    def ids(self, row):
        text, answer = row["prompt"], row["response"]
        if text not in self.prompts:
            self.prompts[text] = self.tokenizer(chat_prompt(self.tokenizer, text))["input_ids"]
        if answer not in self.answers:
            ids = self.tokenizer(answer, add_special_tokens=False)["input_ids"]
            eos = self.tokenizer.eos_token_id
            if not ids or eos is None or eos in ids or self.tokenizer.decode(ids, skip_special_tokens=False) != answer:
                raise ValueError(f"回答或 EOS 往返不一致 {row['id']}")
            self.answers[answer] = [*ids, eos]
        prefix, target = self.prompts[text], self.answers[answer]
        if len(prefix) + len(target) > self.limit or len(target) > self.generation_limit:
            raise ValueError(f"超出上下文或生成上限 {row['id']}")
        return prefix, target

    def features(self, row):
        prefix, target = self.ids(row)
        tokens = prefix + target
        return dict(input_ids=tokens, labels=[-100]*len(prefix)+target, attention_mask=[1]*len(tokens))

    def check(self, records):
        lens = [(len(x), len(y)) for x, y in map(self.ids, records)]
        return dict(records=len(lens), max_prompt=max(x for x, _ in lens),
                    max_supervised=max(y for _, y in lens), max_total=max(x+y for x, y in lens),
                    supervised_tokens=sum(y for _, y in lens), input_tokens=sum(x+y for x, y in lens))


def open_data(data):
    ledger = read_json(data/"manifest.json")
    training = read_json(data/"training-manifest.json")
    if training["ledger"] != ledger["sha256"]:
        raise ValueError("底层序列与训练派生版本不一致")
    return ledger, training


def audit_tokens(size, snapshot, encoder, data, output):
    ledger, training = open_data(data)
    summary = dict(size=size, snapshot=snapshot.name, ledger=ledger["sha256"], max_length=encoder.limit,
                   max_new_tokens=encoder.generation_limit, train={}, evaluation={})
    for group in "tuv":
        meta = training["groups"][group]
        records = read_rows(data, f"train-{group}.jsonl", meta["sha256"])
        if len(records) != REQUIRED_TRAIN:
            raise ValueError("训练曝光次数不符")
        summary["train"][group] = encoder.check(records)
        summary["train"][group]["sha256"] = meta["sha256"]
    for split in ("validation", "test", "opq"):
        rows = read_rows(data, f"{split}.jsonl", ledger["sha256"][split])
        enc_stats = {}
        for group in ("direct", "bounds"):
            use_bounds = group == "bounds"
            recs = [dict(id=r["id"], prompt=main_prompt(r["sequence"], bounds=use_bounds),
                         response=json.dumps({"bounds": r["bounds"], **r["target"]} if use_bounds else r["target"],
                                             separators=(",", ":"), ensure_ascii=False)) for r in rows]
            enc_stats[group] = encoder.check(recs)
        summary["evaluation"][split] = enc_stats
    immutable_json(output / f"token-audit-{size}.json", summary)
    return summary


def _fit(args, snapshot, encoder, config):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed

    ledger, training = open_data(args.data)
    meta = training["groups"][args.group]
    audit = read_json(args.out / f"token-audit-{args.size}.json")
    if (audit["snapshot"] != snapshot.name or audit["ledger"] != ledger["sha256"]
            or (audit["max_length"], audit["max_new_tokens"]) != (encoder.limit, encoder.generation_limit)
            or audit["train"][args.group]["sha256"] != meta["sha256"]):
        raise ValueError("长度核验与当前模型或数据不匹配")
    records = read_rows(args.data, f"train-{args.group}.jsonl", meta["sha256"])
    if len(records) != REQUIRED_TRAIN:
        raise ValueError("训练曝光次数不符")
    micro, accumulation = config["micro_batch"], config["gradient_accumulation"]
    effective = micro*accumulation
    every, remainder = divmod(config["exposures_per_checkpoint"], effective)
    if remainder or len(records) % effective:
        raise ValueError("检查点间隔或数据量无法整除有效 batch")
    smoke = args.action == "smoke"
    if smoke:
        records = records[:2*effective]
        every = 2
    requested_steps = len(records)//effective
    dest = args.out / ("smoke" if smoke else "fit") / args.size / args.group
    packages = {x: version(x) for x in ("torch", "transformers", "peft", "accelerate", "bitsandbytes", "datasets")}
    manifest = dict(size=args.size, group=args.group, checkpoint_steps=every, optimizer_steps=requested_steps,
                    effective_batch=effective, gpu=torch.cuda.get_device_name(0), data_sha256=meta["sha256"],
                    ledger=ledger["sha256"], snapshot=snapshot.name, config=config, packages=packages,
                    mode=args.action)
    immutable_json(dest/"manifest.json", manifest)
    existing = sorted(dest.glob("checkpoint-*"), key=lambda p: int(p.name.rsplit("-",1)[1]))
    completed = dest/"summary.json"
    if completed.exists():
        summary = read_json(completed)
        if summary["optimizer_steps"] != requested_steps or any(not (dest/name/"adapter_model.safetensors").is_file()
                 for name in summary["checkpoints"]):
            raise ValueError("已有训练完成记录与适配器不一致")
        return summary
    resume_files = ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json",
                    "optimizer.pt", "scheduler.pt")
    resume = next((p for p in reversed(existing) if all((p/name).is_file() for name in resume_files)), None)
    if existing and not args.resume:
        raise ValueError("已有训练检查点，续训需显式指定 --resume")
    if existing and resume is None:
        raise ValueError("已有不完整检查点，无法验证续训状态")

    feats = []
    for row in records:
        prefix, target = encoder.ids(row)
        features = encoder.features(row)
        if (features["labels"][:len(prefix)] != [-100]*len(prefix)
                or features["labels"][len(prefix):] != target or target[-1] != encoder.tokenizer.eos_token_id):
            raise ValueError(f"回答掩码或末尾 EOS 异常 {row['id']}")
        feats.append(features)
    supervised = sum(sum(x != -100 for x in f["labels"]) for f in feats)
    dataset = Dataset.from_list(feats)
    del feats
    set_seed(config["seed"])
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    model = AutoModelForCausalLM.from_pretrained(str(snapshot), quantization_config=nf4_config(),
                                                device_map={"":0}, dtype=torch.bfloat16, local_files_only=True)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(**config["lora"], bias="none", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    train_args = TrainingArguments(
        output_dir=str(dest), per_device_train_batch_size=micro, gradient_accumulation_steps=accumulation,
        num_train_epochs=1, learning_rate=config["learning_rate"], lr_scheduler_type=config["scheduler"],
        warmup_steps=min(config["warmup_steps"], max(0, requested_steps-1)), logging_steps=1 if smoke else 10,
        save_steps=every, save_strategy="steps", eval_strategy="no", bf16=True, gradient_checkpointing=True,
        optim=config["optimizer"], report_to=[], remove_unused_columns=False, seed=config["seed"],
        data_seed=config["seed"], disable_tqdm=True,
    )
    trainer = Trainer(model=model, args=train_args, train_dataset=dataset,
                      data_collator=DataCollatorForSeq2Seq(encoder.tokenizer, padding=True, label_pad_token_id=-100))
    execution = trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    if trainer.state.global_step != requested_steps:
        raise ValueError(f"优化步数不符 {trainer.state.global_step}/{requested_steps}")
    paths = [dest / f"checkpoint-{i}" for i in range(every, requested_steps+1, every)]
    if any(not (p/"adapter_model.safetensors").is_file() for p in paths):
        raise ValueError("缺少预定检查点")
    summary = dict(manifest=manifest, optimizer_steps=trainer.state.global_step, exposures=len(records),
                   supervised_tokens=supervised, checkpoints=[p.name for p in paths],
                   checkpoint_bytes={p.name: sum(x.stat().st_size for x in p.rglob("*") if x.is_file())
                                     for p in paths},
                   seconds=round(time.monotonic()-started, 2), trainer_metrics=execution.metrics,
                   peak_mib=round(torch.cuda.max_memory_allocated()/2**20, 1), resumed=bool(resume))
    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()
    if smoke:
        example = read_rows(args.data, "opq.jsonl", ledger["sha256"]["opq"])
        row = next(r for r in example if r["id"] == "pilot-0008-2")
        loaded = load_model(snapshot, paths[-1], offline=True)
        output = generate(loaded, encoder.tokenizer, main_prompt(row["sequence"], bounds=args.group == "u"),
                          config["max_new_tokens"], Perf())
        summary["load_smoke"] = dict(finish_reason=output["finish_reason"], latency_s=output["latency_s"],
                                     parsed=parse_final(output, bounds=args.group == "u"))
    immutable_json(completed, summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description="T/U/V 长度审计与独立 QLoRA")
    parser.add_argument("action", choices=("audit", "smoke", "train"))
    parser.add_argument("--size", required=True, choices=tuple(x for x in MODELS if x in ("4b", "1.7b")))
    parser.add_argument("--group", choices=("t","u","v"), default="u")
    parser.add_argument("--data", type=Path, default=WORK/"data")
    parser.add_argument("--out", type=Path, default=WORK)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
    from huggingface_hub import snapshot_download
    snapshot = Path(snapshot_download(MODELS[args.size], local_files_only=True))
    tokenizer = load_tokenizer(snapshot, offline=True)
    tokenizer.padding_side = "right"
    config = read_json(ROOT/"configs"/"tuv-v1.json")
    encoder = Encoding(tokenizer, config)
    summary = (audit_tokens(args.size, snapshot, encoder, args.data, args.out) if args.action == "audit"
               else _fit(args, snapshot, encoder, config))
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
