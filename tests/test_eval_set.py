"""独立评测集 v1.2-eval 与 LoRA 评测脚本的选样（方案 v1.17）。"""
import sys
from pathlib import Path

from boltcheck.dataset import generate, load_config, load_dataset, verify

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "lora"))
from eval_common import V11_TEST_IDS, data_tag, select_eval_samples  # noqa: E402


def _key(s):
    return tuple(map(tuple, s["coords"]))


def test_eval_set_is_valid_and_balanced():
    assert verify(ROOT / "data" / "v1.2-eval") == []
    ev = load_dataset(ROOT / "data" / "v1.2-eval")
    assert len(ev) == 200 and sum(s["compliant"] for s in ev) == 100
    assert load_config(ROOT / "configs" / "dataset_v1.2-eval.toml")["seed"] != load_config(ROOT / "configs" / "dataset_v1.1.toml")["seed"]


def test_eval_set_disjoint_from_training_sources():
    """与 v1.1（190 条训练 + 10 条试看）和 build_big_data.py 的 2000 条合成数据都没有相同序列。"""
    cfg = {"version": "sft-v1", "seed": 20261128, "n_compliant": 1000, "min_per_group": 200,
           "min_boundary_hard": 200, "max_attempts": 50000,
           "methods": {"swap": 334, "insert": 333, "block": 333},
           "targets": {"boundary": 70, "cross": 80, "back": 80},
           "perturb": {"extra_min": 1, "extra_max": 2, "block_k_min": 2, "block_k_max": 6}}
    train = {_key(s) for s in load_dataset(ROOT / "data" / "v1.1")} | {_key(r) for r in generate(cfg)}
    assert not any(_key(s) in train for s in load_dataset(ROOT / "data" / "v1.2-eval"))


def test_lora_eval_sample_selection():
    assert [s["id"] for s in select_eval_samples("data/v1.1")] == V11_TEST_IDS  # 默认与已登记试看相同
    assert len(select_eval_samples("data/v1.2-eval")) == 200
    assert len(select_eval_samples("data/v1.2-eval", limit=20)) == 20
    assert data_tag("data/v1.1") == "" and data_tag("data/v1.2-eval") == "_v1.2-eval"
