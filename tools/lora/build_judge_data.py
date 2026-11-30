"""构建第 4 组（judge）的 LoRA 训练/测试数据。

输入为标准步骤矩阵的提示词（build_judge_prompt），目标为提示词要求的 JSON。
标签由规则程序生成，不调用大模型。
"""

from __future__ import annotations

import json
from pathlib import Path

from boltcheck.dataset import load_dataset
from boltcheck.prompts import build_judge_prompt
from boltcheck.rules import block_maxima, block_slices, judge_matrix

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "runs" / "lora"
TEST_IDS = [
    "v1.1-0001", "v1.1-0002", "v1.1-0003", "v1.1-0004", "v1.1-0005",
    "v1.1-0006", "v1.1-0007", "v1.1-0008", "v1.1-0015", "v1.1-0019",
]


def target_for(sample: dict) -> str:
    m = sample["order_matrix"]
    blocks = block_slices(m)
    ordered = {k: blocks[k] for k in ("center6", "center4", "center2")}
    m1, m2, m3 = block_maxima(m)
    if sample["compliant"]:
        reason = f"center2 最大值为 {m1}，center4 最大值为 {m2}，center6 最大值为 {m3}，依次为 4、16、36，合规。"
    else:
        step = sample["first_violation_step"]
        x, y = sample["first_violation_coordinate"]
        reason = (
            f"center2 最大值为 {m1}，center4 最大值为 {m2}，center6 最大值为 {m3}；"
            f"区块外比最大数小的最小步为第 {step} 步，位于 ({x},{y})。"
        )
    obj = {
        "blocks": ordered,
        "block_max": [m1, m2, m3],
        "verdict": sample["verdict"],
        "first_violation_step": sample["first_violation_step"],
        "first_violation_coordinate": sample["first_violation_coordinate"],
        "reason": reason,
    }
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    samples = load_dataset(ROOT / "data" / "v1.1")
    train, test = [], []
    for s in samples:
        rec = {
            "id": s["id"],
            "prompt": build_judge_prompt(s["order_matrix"]),
            "target": target_for(s),
            "compliant": s["compliant"],
            "first_violation_step": s["first_violation_step"],
        }
        (test if s["id"] in TEST_IDS else train).append(rec)
    assert len(test) == 10 and len(train) == 190, (len(train), len(test))
    assert sum(r["compliant"] for r in train) == 95
    for name, rows in (("judge_train.jsonl", train), ("judge_test.jsonl", test)):
        (OUT / name).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
        )
    print(f"train={len(train)} test={len(test)}")
    print("sample target:", test[0]["target"][:200])


if __name__ == "__main__":
    main()
