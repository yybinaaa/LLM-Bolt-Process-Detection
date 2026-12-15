"""Shared Qwen / LoRA runtime. CPU-only commands never import the training stack."""
from __future__ import annotations

import time


def load_tokenizer(name, *, offline=False):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(name), local_files_only=offline, trust_remote_code=not offline)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def nf4_config():
    import torch
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
    )


def load_model(name, adapter=None, *, nf4=True, offline=False):
    import torch
    from transformers import AutoModelForCausalLM

    options = {"device_map": {"": 0}, "torch_dtype": torch.bfloat16, "local_files_only": offline}
    if nf4:
        options["quantization_config"] = nf4_config()
    model = AutoModelForCausalLM.from_pretrained(str(name), **options)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter), local_files_only=offline)
    return model.eval()


class Perf:
    """每条耗时、生成 token 数，以及 PyTorch 显存峰值（只含本进程，不含驱动和其他程序）。"""

    def __init__(self) -> None:
        self.latencies: list[float] = []
        self.new_tokens: list[int] = []
        self._t = 0.0

    def start(self) -> None:
        self._t = time.perf_counter()

    def stop(self, n_new_tokens: int) -> None:
        self.latencies.append(time.perf_counter() - self._t)
        self.new_tokens.append(int(n_new_tokens))

    def summary(self) -> dict:
        out: dict = {}
        if self.latencies:
            lat = sorted(self.latencies)
            out["latency_mean_s"] = sum(lat) / len(lat)
            out["latency_p50_s"] = lat[len(lat) // 2]
            out["latency_max_s"] = lat[-1]
            out["new_tokens_mean"] = sum(self.new_tokens) / len(self.new_tokens)
        try:
            import torch
            if torch.cuda.is_available():
                out["torch_peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
                out["torch_peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
                out["gpu_name"] = torch.cuda.get_device_name(0)
        except ImportError:
            pass
        return out


def chat_prompt(tokenizer, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def generate(model, tokenizer, prompt: str, max_new: int, perf: Perf, *, trace_tokens=False) -> dict:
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
    result = {
        "text": tokenizer.decode(tokens, skip_special_tokens=True),
        "finish_reason": "length" if truncated else "stop",
        "latency_s": perf.latencies[-1],
        "completion_tokens": len(tokens),
    }
    if trace_tokens:
        # Only generated IDs. Decoding with skip_special_tokens=True can hide an immediate EOS.
        ids = tokens.tolist()
        eos = tokenizer.eos_token_id
        result["trace"] = {
            "ids": ids, "eos_id": eos,
            "raw_text": tokenizer.decode(ids, skip_special_tokens=False),
            "stop": "eos" if ids and ids[-1] == eos else "limit" if truncated else "other",
        }
    return result
