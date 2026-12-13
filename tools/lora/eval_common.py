"""LoRA 评测脚本共用：选择评测样本、记录耗时与显存（方案 v1.17）。

默认仍是 v1.1 的固定 10 条（与已登记的试看可比）；指定 --data data/v1.2-eval 时默认用该数据集的全部样本。
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from boltcheck.inference import Perf  # noqa: E402,F401

V11_TEST_IDS = ["v1.1-0001", "v1.1-0002", "v1.1-0003", "v1.1-0004", "v1.1-0005",
                "v1.1-0006", "v1.1-0007", "v1.1-0008", "v1.1-0015", "v1.1-0019"]
DEFAULT_DATA = "data/v1.1"


def add_eval_args(parser) -> None:
    parser.add_argument("--data", default=DEFAULT_DATA,
                        help="评测数据集目录；默认 data/v1.1（只用固定 10 条），独立评测用 data/v1.2-eval")
    parser.add_argument("--ids", nargs="+", help="只评这些样本（保持数据集顺序）")
    parser.add_argument("--limit", type=int, help="只评前 N 条（与 --ids 同用时先按 ID 再取前 N 条）")


def select_eval_samples(data: str, ids: list[str] | None = None, limit: int | None = None) -> list[dict]:
    """v1.1 默认只取固定 10 条（其余 190 条用于训练）；其他数据集默认全部。"""
    from boltcheck.dataset import load_dataset, select_samples

    path = Path(data) if Path(data).is_absolute() else ROOT / data
    samples = load_dataset(path)
    if ids is None and Path(data).name == "v1.1":
        ids = V11_TEST_IDS
    return select_samples(samples, limit, ids)


def data_tag(data: str) -> str:
    """输出文件名里的数据集标记：v1.1 不加（与已登记文件名一致），其他加 _<版本>。"""
    name = Path(data).name
    return "" if name == "v1.1" else f"_{name}"
