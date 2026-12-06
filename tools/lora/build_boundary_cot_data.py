"""为第 4 组生成边界难例过程监督数据及可复现清单。"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

from boltcheck.dataset import (
    compliant_sequence,
    dataset_sha256,
    dumps_jsonl,
    load_dataset,
    make_record,
    sha256_text,
)
from boltcheck.grid import LAYER_BOUNDARIES, rc_of, sequence_from_matrix
from boltcheck.perturb import METHODS, random_perturbation
from boltcheck.prompts import build_judge_prompt
from boltcheck.rules import BLOCK_KEYS, BLOCKS, block_maxima

from build_judge_data import TEST_IDS, target_for as json_target

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "runs" / "lora"
VERSION = "sft-boundary-v1"
SEED = 20261201
PAIRS_PER_CASE = 4


def make_pair(rng: random.Random, used: set, boundary: int, method: str, first_step: int) -> tuple[dict, dict]:
    for _ in range(100):
        compliant = compliant_sequence(rng)
        perturbed = random_perturbation(
            compliant, method, rng,
            src_range=(boundary + 1, boundary + 3),
            dst_range=(first_step, first_step),
            k_range=(2, 3),
        )
        if perturbed is None:
            continue
        noncompliant, perturbation = perturbed
        keys = (tuple(compliant), tuple(noncompliant))
        if any(key in used for key in keys):
            continue
        invalid = make_record(noncompliant, [perturbation], method)
        if invalid["groups"]["boundary_hard"] and invalid["first_violation_step"] == first_step:
            used.update(keys)
            return make_record(compliant, [], "none"), invalid
    raise RuntimeError(f"未能生成边界 {boundary}、构造 {method}、首违步 {first_step} 的新样本")


def build_target(sample: dict) -> str:
    matrix = sample["order_matrix"]
    candidates = []
    trace = []
    for key, (_, inner, _), last_inside in zip(BLOCK_KEYS, BLOCKS, block_maxima(matrix)):
        first_outside = min(
            step for row, steps in enumerate(matrix, start=1)
            for col, step in enumerate(steps, start=1)
            if row not in inner or col not in inner
        )
        comparison = f"{key} 区块内最后完成是第 {last_inside} 步，区块外最早操作是第 {first_outside} 步"
        if first_outside < last_inside:
            candidates.append(first_outside)
            trace.append(f"{comparison}，首违候选为第 {first_outside} 步。")
        else:
            trace.append(f"{comparison}，没有越序。")

    step = min(candidates, default=None)
    coord = sequence_from_matrix(matrix)[step - 1] if step is not None else None
    expected_coord = sample["first_violation_coordinate"]
    if step != sample["first_violation_step"] or coord != (tuple(expected_coord) if expected_coord else None):
        raise ValueError(f"{sample['id']} 的过程监督与规则标签不一致")
    if coord is None:
        trace.append("三个区块都没有首违候选，判定合规。")
    else:
        row, col = rc_of(coord)
        x, y = coord
        trace.append(f"最早的候选是第 {step} 步，在第 {row} 行第 {col} 列，坐标为 ({x},{y})。")
    return "\n".join([*trace, json_target(sample)])


def training_row(sample: dict) -> dict:
    return {
        "id": sample["id"],
        "prompt": build_judge_prompt(sample["order_matrix"]),
        "target": build_target(sample),
        "compliant": sample["compliant"],
        "first_violation_step": sample["first_violation_step"],
        "first_violation_coordinate": sample["first_violation_coordinate"],
        "boundary_hard": sample["groups"]["boundary_hard"],
        "construction": sample["construction"],
    }


def main() -> None:
    rng = random.Random(SEED)
    v11 = ROOT / "data" / "v1.1"
    evaluation = ROOT / "data" / "v1.2-eval"
    sources = [v11, evaluation]
    for path in (WORK / "sft_data", ROOT / "runs" / "lora_judge" / "sft_data"):
        if (path / "dataset.jsonl").is_file():
            sources.append(path)
    datasets = {path: load_dataset(path) for path in sources}
    used = {tuple(map(tuple, record["coords"])) for records in datasets.values() for record in records}
    evaluation_keys = {tuple(map(tuple, sample["coords"])) for sample in datasets[evaluation]}
    original = [sample for sample in datasets[v11] if sample["id"] not in TEST_IDS]
    if len(original) != 190 or any(tuple(map(tuple, sample["coords"])) in evaluation_keys for sample in original):
        raise ValueError("V1 原始训练集或独立评测划分与预期不符")
    train = [training_row(sample) for sample in original]

    for boundary in LAYER_BOUNDARIES:
        for method in METHODS:
            for first_step in range(boundary - 2, boundary + 1):
                for i in range(1, PAIRS_PER_CASE + 1):
                    pair_id = f"{VERSION}-{boundary:02d}-{method}-{first_step:02d}-{i:02d}"
                    for sample in make_pair(rng, used, boundary, method, first_step):
                        label = "ok" if sample["compliant"] else "violation"
                        sample["id"] = f"{pair_id}-{label}"
                        train.append({**training_row(sample), "pair_id": pair_id, "boundary": boundary})

    rng.shuffle(train)
    text = dumps_jsonl(train)
    pairs = Counter(row["boundary"] for row in train if "pair_id" in row and not row["compliant"])
    manifest = {
        "version": VERSION,
        "seed": SEED,
        "pairs_per_case": PAIRS_PER_CASE,
        "base_samples": len(original),
        "targeted_pairs_by_boundary": dict(sorted(pairs.items())),
        "total": len(train),
        "compliant": sum(row["compliant"] for row in train),
        "boundary_hard": sum(row["boundary_hard"] for row in train),
        "source_datasets": {path.relative_to(ROOT).as_posix(): dataset_sha256(path) for path in sources},
        "sha256": sha256_text(text),
    }
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "judge_boundary_cot_train.jsonl").write_text(text, encoding="utf-8", newline="\n")
    (WORK / "judge_boundary_cot_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
