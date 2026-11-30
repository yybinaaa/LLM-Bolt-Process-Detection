"""生成第 2 项用的大规模合成训练集（第 4 组 judge，普通 JSON 目标）。"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

from boltcheck.dataset import generate, load_dataset, write_dataset
from boltcheck.prompts import build_judge_prompt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT / "runs" / "lora"
sys.path.insert(0, str(HERE))
from build_judge_data import target_for  # noqa: E402

TEST_IDS = {
    "v1.1-0001", "v1.1-0002", "v1.1-0003", "v1.1-0004", "v1.1-0005",
    "v1.1-0006", "v1.1-0007", "v1.1-0008", "v1.1-0015", "v1.1-0019",
}


def main() -> None:
    cfg = {
        "version": "sft-v1",
        "seed": 20261128,
        "n_compliant": 1000,
        "min_per_group": 200,
        "min_boundary_hard": 200,
        "max_attempts": 50000,
        "methods": {"swap": 334, "insert": 333, "block": 333},
        "targets": {"boundary": 70, "cross": 80, "back": 80},
        "perturb": {"extra_min": 1, "extra_max": 2, "block_k_min": 2, "block_k_max": 6},
    }
    WORK.mkdir(parents=True, exist_ok=True)
    out_dir = WORK / "sft_data"
    records = generate(cfg)
    write_dataset(records, cfg, out_dir)
    print("generated", len(records))

    v11 = load_dataset(ROOT / "data" / "v1.1")
    test_seqs = {tuple(map(tuple, s["coords"])) for s in v11 if s["id"] in TEST_IDS}
    usable = [r for r in records if tuple(map(tuple, r["coords"])) not in test_seqs]
    rng = random.Random(0)
    compliant = [r for r in usable if r["compliant"]]
    noncompliant = [r for r in usable if not r["compliant"]]
    picked = rng.sample(compliant, 500) + rng.sample(noncompliant, 500)
    original = [s for s in v11 if s["id"] not in TEST_IDS]

    rows = []
    for r in picked + original:
        rows.append({
            "id": r["id"],
            "prompt": build_judge_prompt(r["order_matrix"]),
            "target": target_for(r),
            "compliant": r["compliant"],
            "first_violation_step": r["first_violation_step"],
        })
    rng.shuffle(rows)
    (WORK / "judge_big_train.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    print("train", len(rows), "compliant", sum(r["compliant"] for r in rows))


if __name__ == "__main__":
    main()
