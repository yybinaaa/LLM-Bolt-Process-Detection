"""构建复原稳健性（v2.0-robust）的 LoRA 训练数据（方案 v1.19，issue #36）。

训练集按 configs/dataset_v2.0-robust-train.toml 在本地生成（不进仓库），与评测集 v2.0-robust-test 换了随机种子、
没有相同序列。目标为 {"rows","cols","grid"}，由程序生成，不调用大模型。

用法：python tools/lora/build_robust_restore_data.py
输出：runs/robust/v2.0-robust-train/（数据集）、runs/lora/robust_restore_train.jsonl（训练对）
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from boltcheck import robust  # noqa: E402


def target_for(sample: dict) -> str:
    return json.dumps({"rows": sample["rows"], "cols": sample["cols"], "grid": sample["grid"]},
                      ensure_ascii=False, separators=(",", ":"))


def main() -> None:
    cfg = robust.load_config(ROOT / "configs" / "dataset_v2.0-robust-train.toml")
    data_dir = ROOT / "runs" / "robust" / cfg["version"]
    train = robust.generate(cfg)
    robust.write_dataset(train, cfg, data_dir)

    test = robust.load_dataset(ROOT / "data" / "v2.0-robust-test")
    key = lambda r: (r["rows"], r["cols"], tuple(map(tuple, r["event_cells"])))  # noqa: E731
    overlap = {key(r) for r in train} & {key(r) for r in test}
    assert not overlap, f"训练集与评测集有 {len(overlap)} 条相同序列"

    out = ROOT / "runs" / "lora" / "robust_restore_train.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for s in train:
            f.write(json.dumps({"id": s["id"], "prompt": robust.build_restore_prompt(s), "target": target_for(s)},
                               ensure_ascii=False) + "\n")
    print(f"训练样本 {len(train)} 条 -> {out}")
    print(json.dumps(robust.summarize(train), ensure_ascii=False))


if __name__ == "__main__":
    main()
