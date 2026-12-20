"""Tests for cached FLOP accounting and durable resume validation."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from boltcheck.stages.tuv_checkpoint import CachedFlops, prepare_resume, seal_checkpoint, verify_checkpoint


class ParamModel:
    calls = 0

    def num_parameters(self, *, exclude_embeddings=False):
        assert exclude_embeddings
        self.calls += 1
        return 15


class CheckpointTests(unittest.TestCase):
    def test_cached_flops_uses_original_formula(self):
        trainer = CachedFlops()
        trainer.model = ParamModel()
        trainer.cache_flops_model()
        for width in (3, 8, 11):
            self.assertEqual(trainer.floating_point_ops({"input_ids":torch.ones((2, width))}), 6*2*width*15)
        self.assertEqual(trainer.floating_point_ops({}), 0)
        self.assertEqual(trainer.model.calls, 1)

    def test_incomplete_or_corrupt_directory_is_not_resumed(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            (root/"manifest.json").write_text('{"run":"test"}', encoding="utf-8")
            older = root/"checkpoint-625"
            newer = root/"checkpoint-1250"
            for step, folder in ((625, older),(1250, newer)):
                folder.mkdir()
                (folder/"trainer_state.json").write_text(json.dumps({"global_step":step}), encoding="utf-8")
                (folder/"adapter_config.json").write_text('{"target_modules":["q_proj"]}', encoding="utf-8")
                save_file({"layer.lora_A":torch.ones((1, 1))}, folder/"adapter_model.safetensors")
                torch.save({"param_groups":[{}], "state":{0:{"step":step}}}, folder/"optimizer.pt")
                torch.save({"last_epoch":step}, folder/"scheduler.pt")
                torch.save(dict(python=(), numpy=(), cpu=torch.ones(1), cuda=torch.ones(1)), folder/"rng_state.pth")
                seal_checkpoint(folder, step)
            self.assertEqual(verify_checkpoint(newer)["global_step"], 1250)
            torch.save({"last_epoch":1249}, newer/"scheduler.pt")
            with self.assertRaises(ValueError):
                verify_checkpoint(newer)
            self.assertEqual(prepare_resume(root, True), older)
            self.assertEqual(len(list((root/"incomplete").glob("checkpoint-1250-*"))), 1)
