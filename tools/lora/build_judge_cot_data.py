"""第 4 组 judge 的过程监督数据：目标 = 简短扫描过程 + 最终 JSON。

扫描过程只复述规则程序实际算出的候选最小步，用于教会模型“在区块外找更小的数、
再回到矩阵定位坐标”。测试集仍用 judge_test.jsonl，保持和第一轮一致。
"""

from __future__ import annotations

import json
from pathlib import Path

from boltcheck.dataset import load_dataset
from boltcheck.grid import coord_of
from boltcheck.prompts import build_judge_prompt
from boltcheck.rules import BLOCKS, block_maxima, block_slices

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "runs" / "lora"
TEST_IDS = {
    "v1.1-0001", "v1.1-0002", "v1.1-0003", "v1.1-0004", "v1.1-0005",
    "v1.1-0006", "v1.1-0007", "v1.1-0008", "v1.1-0015", "v1.1-0019",
}


def outside_min(matrix: list[list[int]], rows: range, maxv: int) -> tuple[int, int, int] | None:
    best = None
    for r in range(1, 9):
        for c in range(1, 9):
            if r in rows and c in rows:
                continue
            v = matrix[r - 1][c - 1]
            if v < maxv and (best is None or v < best[0]):
                best = (v, r, c)
    return best


def target_for(sample: dict) -> tuple[str, int | None]:
    m = sample["order_matrix"]
    blocks = block_slices(m)
    ordered = {k: blocks[k] for k in ("center6", "center4", "center2")}
    m1, m2, m3 = block_maxima(m)
    expected = [4, 16, 36]
    labels = ["center2", "center4", "center6"]
    maxima = [m1, m2, m3]

    if sample["compliant"]:
        text = (
            f"区块最大数：center2={m1}，center4={m2}，center6={m3}，"
            f"依次等于 4、16、36，各层都在外层之前完成，合规。"
        )
        obj = {
            "blocks": ordered, "block_max": maxima, "verdict": "合规",
            "first_violation_step": None, "first_violation_coordinate": None,
            "reason": f"center2 最大值为 {m1}，center4 最大值为 {m2}，center6 最大值为 {m3}，依次为 4、16、36，合规。",
        }
        return text + "\n" + json.dumps(obj, ensure_ascii=False, separators=(",", ":")), None

    parts = [f"区块最大数：center2={m1}，center4={m2}，center6={m3}。"]
    candidates: list[tuple[int, str]] = []
    for (_, rows, _), name, maxv, exp in zip(BLOCKS, labels, maxima, expected):
        if maxv <= exp:
            parts.append(f"{name} 已达到 {exp}，没有超出。")
            continue
        found = outside_min(m, rows, maxv)
        if found is None:
            parts.append(f"{name} 超过 {exp}，但外侧没有更小的数。")
            continue
        v, r, c = found
        candidates.append((v, name))
        parts.append(f"{name} 超过 {exp}，外侧小于 {maxv} 的最小数是 {v}。")
    step = min(v for v, _ in candidates) if candidates else sample["first_violation_step"]
    assert step == sample["first_violation_step"], (sample["id"], step, sample["first_violation_step"])
    coord = None
    for r in range(1, 9):
        for c in range(1, 9):
            if m[r - 1][c - 1] == step:
                coord = list(coord_of(r, c))
    x, y = coord
    parts.append(f"综合最小为第 {step} 步，位于 ({x},{y})。")
    text = "\n".join(parts)
    obj = {
        "blocks": ordered, "block_max": maxima, "verdict": sample["verdict"],
        "first_violation_step": step, "first_violation_coordinate": coord,
        "reason": (
            f"center2 最大值为 {m1}，center4 最大值为 {m2}，center6 最大值为 {m3}；"
            f"区块外比最大数小的最小步为第 {step} 步，位于 ({x},{y})。"
        ),
    }
    return text + "\n" + json.dumps(obj, ensure_ascii=False, separators=(",", ":")), step


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    samples = load_dataset(ROOT / "data" / "v1.1")
    train = []
    for s in samples:
        if s["id"] in TEST_IDS:
            continue
        target, _ = target_for(s)
        train.append({"id": s["id"], "prompt": build_judge_prompt(s["order_matrix"]), "target": target,
                      "compliant": s["compliant"], "first_violation_step": s["first_violation_step"]})
    assert len(train) == 190
    (OUT / "judge_cot_train.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train), encoding="utf-8"
    )
    print("train", len(train))
    bad = [r for r in train if not r["compliant"]][:2]
    for r in bad:
        print("\n---", r["id"], "---\n", r["target"][:600])


if __name__ == "__main__":
    main()
