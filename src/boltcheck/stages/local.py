"""Offline Qwen inference. Preflight checks files and the tokenizer without loading weights."""
from __future__ import annotations

import gc
import hashlib
import json
import os
from importlib.metadata import version
from pathlib import Path

from boltcheck.inference import Perf, chat_prompt, generate, load_model, load_tokenizer, nf4_config

MODELS = {"0.6b": "Qwen/Qwen3-0.6B", "1.7b": "Qwen/Qwen3-1.7B",
          "4b": "Qwen/Qwen3-4B-Instruct-2507"}


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def adapter_paths(root, size, profile, weights):
    if profile == "base":
        return {}
    if profile == "pipeline":
        return {"shared": root / "runs" / "lora" / f"adapter_pipeline_{size}"}
    base = root / "runs" / "three_stage" / "adapters" / f"{size}-{weights}"
    if profile == "joint":
        return {"shared": base / "joint"}
    return {t: base / t for t in ("restore", "zone", "judge")}


def checked_file(path):
    if not path.is_file() or not path.stat().st_size:
        raise FileNotFoundError(f"缺少本地文件或文件为空。{path}")
    return path


class LocalQwen:
    def __init__(self, root: Path, size, profile, weights, *, trace_tokens=False):
        self.trace_tokens = trace_tokens
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                          HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
        import torch
        from huggingface_hub import snapshot_download
        if profile != "base":
            import peft  # noqa: F401  Check adapter support before a run starts.

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("需要支持 BF16 的 CUDA 显卡。请检查 .venv-train 和显卡驱动。")
        name = MODELS[size]
        self.snapshot = Path(snapshot_download(name, local_files_only=True))
        for f in ("config.json", "tokenizer_config.json", "tokenizer.json"):
            checked_file(self.snapshot / f)
        index = self.snapshot / "model.safetensors.index.json"
        shards = (set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
                  if index.is_file() else {"model.safetensors"})
        files = {s: checked_file(self.snapshot / s).stat().st_size for s in sorted(shards)}
        self.adapters = adapter_paths(root, size, profile, weights)
        hashes = {}
        for task, folder in self.adapters.items():
            cfg = checked_file(folder / "adapter_config.json")
            if json.loads(cfg.read_text(encoding="utf-8"))["base_model_name_or_path"] != name:
                raise ValueError(f"LoRA 与基础模型不匹配。{cfg}")
            hashes[task] = dict(folder=folder.relative_to(root).as_posix(), config=file_hash(cfg),
                                sha256=file_hash(checked_file(folder / "adapter_model.safetensors")))
        self.tokenizer = load_tokenizer(self.snapshot, offline=True)
        if not chat_prompt(self.tokenizer, "自检"):
            raise ValueError("聊天模板不可用")
        nf4_config()  # validate the quantization dependency before loading any weights
        self.config = dict(model=name, profile=profile, snapshot=self.snapshot.name, files=files,
                           adapters=hashes, precision="nf4-bf16-double", do_sample=False, thinking=False,
                           gpu=torch.cuda.get_device_name(0),
                           packages={x: version(x) for x in ("torch", "transformers", "peft",
                                                             "bitsandbytes", "accelerate")})
        self.model = None
        self.active = None
        self.perf = Perf()

    def __call__(self, task, prompt, limit):
        import torch

        adapter = self.adapters.get(task, self.adapters.get("shared"))
        if self.model is None or adapter != self.active:
            self.model = None
            gc.collect()
            torch.cuda.empty_cache()
            print(f"正在加载 {self.config['model']}  {adapter or 'base'}", flush=True)
            self.model = load_model(self.snapshot, adapter, offline=True)
            self.active = adapter
        torch.cuda.reset_peak_memory_stats()
        out = generate(self.model, self.tokenizer, prompt, limit, self.perf, trace_tokens=self.trace_tokens)
        out["peak_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        return out
