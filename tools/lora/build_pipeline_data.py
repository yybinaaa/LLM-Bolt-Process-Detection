"""第 5 组（pipeline）训练数据：复原 + 判断两个任务合并。

复原：坐标序列 -> cells（64 格）
判断：标准矩阵 -> 过程监督文本 + JSON
训练集用 v1.1 的 190 条，固定 10 条测试样本不参与训练。
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

from boltcheck.dataset import load_dataset
from boltcheck.prompts import build_judge_prompt, build_prompt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT / "runs" / "lora"
sys.path.insert(0, str(HERE))
from build_judge_cot_data import target_for as judge_target  # noqa: E402

TEST_IDS = {
    "v1.1-0001", "v1.1-0002", "v1.1-0003", "v1.1-0004", "v1.1-0005",
    "v1.1-0006", "v1.1-0007", "v1.1-0008", "v1.1-0015", "v1.1-0019",
}


def restore_target(matrix: list[list[int]]) -> str:
    cells = {f"({10 * c},{10 * r})": matrix[r - 1][c - 1] for r in range(1, 9) for c in range(1, 9)}
    return json.dumps({"cells": cells}, ensure_ascii=False, separators=(",", ":"))


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    samples = load_dataset(ROOT / "data" / "v1.1")
    rows = []
    for s in samples:
        if s["id"] in TEST_IDS:
            continue
        rows.append({
            "id": s["id"], "task": "restore",
            "prompt": build_prompt("restore", s),
            "target": restore_target(s["order_matrix"]),
        })
        text, _ = judge_target(s)
        rows.append({
            "id": s["id"], "task": "judge",
            "prompt": build_judge_prompt(s["order_matrix"]),
            "target": text,
        })
    random.Random(0).shuffle(rows)
    (WORK / "pipeline_train.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    print("rows", len(rows), "restore", sum(r["task"] == "restore" for r in rows),
          "judge", sum(r["task"] == "judge" for r in rows))
    print("restore target sample:", rows[0]["target"][:180])


if __name__ == "__main__":
    main()
