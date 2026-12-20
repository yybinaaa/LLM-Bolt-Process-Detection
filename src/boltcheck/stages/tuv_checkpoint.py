"""Seal finished checkpoints and verify their files before reuse."""
from __future__ import annotations

import hashlib
import json
from uuid import uuid4

from .runner import save

MARKER = "tuv-complete.json"
FILES = ("adapter_config.json", "adapter_model.safetensors", "optimizer.pt",
         "scheduler.pt", "rng_state.pth", "trainer_state.json")


def _step(path):
    return int(path.name.removeprefix("checkpoint-"))


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _fingerprint(path):
    if not path.is_file() or path.is_symlink() or not path.stat().st_size:
        raise ValueError(f"检查点文件缺失或为空 {path.name}")
    with path.open("rb") as handle:
        return dict(bytes=path.stat().st_size, sha256=hashlib.file_digest(handle, "sha256").hexdigest())


def _file_map(path):
    return {name: _fingerprint(path / name) for name in FILES}


def seal_checkpoint(path, expected_step):
    """Validate the files written by Trainer in this process, then publish a marker."""
    import torch
    from safetensors import safe_open

    step = _step(path)
    if step != expected_step or _json(path / "trainer_state.json")["global_step"] != step:
        raise ValueError(f"Trainer 步号与目录不符 {path.name}")
    if not _json(path / "adapter_config.json").get("target_modules"):
        raise ValueError("适配器结构不完整")
    with safe_open(path / "adapter_model.safetensors", framework="pt", device="cpu") as weights:
        if not weights.keys() or any(not weights.get_slice(k).get_shape() for k in weights.keys()):
            raise ValueError("适配器权重为空或不完整")
    optimizer = torch.load(path / "optimizer.pt", map_location="cpu", weights_only=True)
    schedule = torch.load(path / "scheduler.pt", map_location="cpu", weights_only=True)
    opt_steps = {int(x["step"]) for x in optimizer["state"].values()}
    if not optimizer["param_groups"] or opt_steps != {step} or schedule["last_epoch"] != step:
        raise ValueError("优化器或学习率调度步号与 Trainer 不一致")
    # This is the randomly generated state from this Trainer save, never from a downloaded checkpoint.
    rng = torch.load(path / "rng_state.pth", map_location="cpu", weights_only=False)
    if not {"python", "numpy", "cpu", "cuda"} <= rng.keys() or any(not rng[k].numel() for k in ("cpu", "cuda")):
        raise ValueError("随机数状态不完整")
    marker = dict(global_step=step, training_manifest=_fingerprint(path.parent / "manifest.json"),
                  files=_file_map(path))
    save(path / MARKER, json.dumps(marker, sort_keys=True, indent=2) + "\n", immutable=True)
    return marker


def verify_checkpoint(path):
    marker = _json(path / MARKER)
    step = _step(path)
    if (marker["global_step"] != step or _json(path / "trainer_state.json")["global_step"] != step
            or marker["training_manifest"] != _fingerprint(path.parent / "manifest.json")
            or marker["files"] != _file_map(path)):
        raise ValueError(f"检查点文件或步号与完整性标记不符 {path.name}")
    return marker


def prepare_resume(root, resume_requested):
    checkpoints = sorted((p for p in root.glob("checkpoint-*")
                          if p.is_dir() and p.name.removeprefix("checkpoint-").isdigit()), key=_step)
    if checkpoints and not resume_requested:
        raise ValueError("已有训练检查点，续训需显式指定 --resume")
    valid = []
    for path in checkpoints:
        try:
            verify_checkpoint(path)
        except (OSError, ValueError, KeyError) as exc:
            hold = root / "incomplete"
            hold.mkdir(exist_ok=True)
            preserved = hold / f"{path.name}-{uuid4().hex[:12]}"
            path.rename(preserved)
            print(f"已保留但不采用未核验的检查点 {preserved.name}（{exc}）", flush=True)
        else:
            valid.append(path)
    return valid[-1] if valid else None


class CachedFlops:
    """Keep Trainer's FLOP formula without traversing the model on every microbatch."""

    def cache_flops_model(self):
        self._flops_input_name = getattr(self.model, "main_input_name", "input_ids")
        self._flops_parameters = (self.model.num_parameters(exclude_embeddings=True)
                                  if hasattr(self.model, "num_parameters") else 0)

    def floating_point_ops(self, inputs):
        key = self._flops_input_name
        return 6 * inputs[key].numel() * self._flops_parameters if key in inputs else 0
