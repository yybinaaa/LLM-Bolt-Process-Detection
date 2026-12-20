"""Freeze the T/U/V base sequences before deriving any training exposures."""
from __future__ import annotations

import hashlib
import random
from collections import Counter

from boltcheck.rectgrid import Layout, first_inversion

from .opq_cases import opq_trials
from .protocol import compact

VERSION = "tuv-data-v1"
SEED = 62041
LENGTH = 64
SOURCES = ("compliant", "single", "multi", "far", "confusing")
QUOTAS = {
    "train": (2000, 1000, 1000, 500, 500),
    "validation": (200, 100, 100, 50, 50),
    "test": (400, 200, 200, 100, 100),
}
TEST_ONLY = ("three_swaps", "double_peak")


def seq_hash(sequence):
    return hashlib.sha256(bytes(sequence)).hexdigest()


def label(sequence):
    """Verify the project's suffix-minimum rule against an independent direct scan."""
    inv = first_inversion(sequence)
    expected = next(((i, j) for i, left in enumerate(sequence)
                     for j in range(i + 1, len(sequence)) if left > sequence[j]), None)
    if inv != expected:
        raise ValueError("两套标注算法不一致")
    return dict(compliant=inv is None, first_step=inv[0] + 1 if inv else None,
                evidence_step=inv[1] + 1 if inv else None)


def bounds(sequence):
    return [[next(i for i, value in enumerate(sequence, 1) if value > g),
             max(i for i, value in enumerate(sequence, 1) if value <= g)]
            for g in (1, 2, 3)]


def _base_sequence(rng):
    cuts = [0, *sorted(rng.sample(range(1, LENGTH), 3)), LENGTH]
    counts = [b-a for a, b in zip(cuts, cuts[1:])]
    sequence = [rank for rank, n in enumerate(counts, 1) for _ in range(n)]
    return counts, sequence


def _single(base, index, rng):
    if index == 0:
        starts = [0]
    elif index == 1:
        starts = [62]
    else:
        spans = (range(0, 8), range(8, 42), range(42, 63))
        starts = [i for i in spans[index % 3] if base[i] < base[-1]]
    if not starts:
        return None
    left = rng.choice(starts)
    targets = [j for j in range(left+1, LENGTH) if base[left] < base[j]]
    if not targets:
        return None
    right = rng.choice(targets)
    sequence = base.copy()
    if index % 2:
        sequence.insert(left, sequence.pop(right))
        return "insertion", sequence
    sequence[left], sequence[right] = sequence[right], sequence[left]
    return "swap", sequence


def _multiple(base, count, rng):
    unused = set(range(LENGTH))
    seq = base.copy()
    for _ in range(count):
        pairs = [(i, j) for i in sorted(unused) for j in sorted(unused)
                 if i < j and base[i] < base[j]]
        if not pairs:
            return None
        i, j = rng.choice(pairs)
        unused.difference_update((i, j))
        seq[i], seq[j] = seq[j], seq[i]
    if sum(a > b for a, b in zip(seq, seq[1:])) < 2:
        return None
    return ("three_swaps" if count == 3 else "two_swaps"), seq


def _far(base, rng):
    starts = [i for i in range(LENGTH-8) if base[i] < base[i+1]]
    if not starts:
        return None
    i = rng.choice(starts)
    j = rng.randrange(i+8, LENGTH)
    seq = base.copy()
    seq.insert(j, seq.pop(i))
    return "late_low_insertion", seq


def _confusing(base, double, rng):
    middle_needed = 3 if double else 2
    high_needed = 2 if double else 1
    low_values = [low for low in (1, 2) if base.count(low+1) >= middle_needed
                  and base.count(low+2) >= high_needed]
    if not low_values:
        return None
    low = rng.choice(low_values)
    middle, high = low+1, low+2
    start = max(i for i, value in enumerate(base) if value == low)
    mid_end = max(i for i, value in enumerate(base) if value == middle) + 1
    if double:
        block = [middle, high, middle, high] + base[start+3:mid_end] + [low]
    else:
        first_run = rng.randrange(1, mid_end-start-1)
        split = start+1+first_run
        block = base[start+1:split] + [high] + base[split:mid_end] + [low]
    return ("double_peak" if double else "single_peak"), base[:start] + block + base[mid_end+high_needed:]


def _perturb(category, base, split, index, rng):
    unseen = split == "test" and index % 5 == 0
    if category == "compliant":
        return "none", base
    if category == "single":
        return _single(base, index, rng)
    if category == "multi":
        return _multiple(base, 3 if unseen else 2, rng)
    if category == "far":
        return _far(base, rng)
    if category == "confusing":
        return _confusing(base, unseen, rng)
    raise ValueError(category)


def _row(case_id, split, source, recipe, counts, sequence, cells):
    target = label(sequence)
    i, j = target["first_step"], target["evidence_step"]
    drops = [k for k in range(2, LENGTH+1) if sequence[k-2] > sequence[k-1]]
    return dict(id=case_id, split=split, source=source, recipe=recipe,
                family="-".join(map(str, counts)), sequence=sequence, sequence_sha256=seq_hash(sequence),
                cells=cells, target=target, bounds=bounds(sequence), drop_count=len(drops),
                first_adjacent_drop=drops[0] if drops else None, gap=j-i if i else None,
                first_rc=cells[i-1] if i else None, unseen_combo=recipe in TEST_ONLY)


def _regression():
    return [_row(k, "opq", t.split, "frozen", [t.seq.count(g) for g in (1, 2, 3, 4)],
                 t.seq, t.cells) for k, t in opq_trials().items()]


def build_sequences():
    rng = random.Random(SEED)
    cells_rng = random.Random(SEED+1)
    family_used = set()
    regression = _regression()
    visible = {x["sequence_sha256"] for x in regression}
    splits = dict(opq=regression)
    for split, counts_by_source in QUOTAS.items():
        rows = []
        for source, count in zip(SOURCES, counts_by_source, strict=True):
            for index in range(count):
                for _ in range(30000):
                    counts, base = _base_sequence(rng)
                    family = tuple(counts)
                    if family in family_used:
                        continue
                    item = _perturb(source, base, split, index, rng)
                    if item is None:
                        continue
                    recipe, sequence = item
                    if seq_hash(sequence) in visible:
                        continue
                    cells = [list(cell) for cell in Layout(8, 8).all_rc()]
                    cells_rng.shuffle(cells)
                    key = f"{split}-{len(rows)+1:05d}"
                    row = _row(key, split, source, recipe, counts, sequence, cells)
                    if [sequence.count(g) for g in (1, 2, 3, 4)] != counts:
                        raise ValueError(f"扰动修改了批次频数 {key}")
                    if row["target"]["compliant"] != (source == "compliant"):
                        raise ValueError(f"生成方式与违规标签不符 {key}")
                    if source == "far" and row["gap"] < 8:
                        raise ValueError(f"证据距离不足 {key}")
                    if source == "confusing" and row["first_adjacent_drop"] == row["target"]["evidence_step"]:
                        raise ValueError(f"首个相邻下降和证据重合 {key}")
                    family_used.add(family)
                    visible.add(row["sequence_sha256"])
                    rows.append(row)
                    break
                else:
                    raise RuntimeError(f"无法满足配额 {split}/{source}/{index}")
        rng.shuffle(rows)
        splits[split] = rows
    return splits


def encode_jsonl(rows):
    return "".join(compact(row) + "\n" for row in rows)


def _distribution(rows):
    viol = [x for x in rows if not x["target"]["compliant"]]
    first = [x["target"]["first_step"] for x in viol]
    return dict(total=len(rows), compliant=len(rows)-len(viol), violations=len(viol),
                sources=dict(Counter(x["source"] for x in rows)), recipes=dict(Counter(x["recipe"] for x in rows)),
                first_positions=dict(sorted(Counter(first).items())),
                first_bands={"1-8": sum(i <= 8 for i in first), "9-42": sum(9 <= i <= 42 for i in first),
                             "43-63": sum(i >= 43 for i in first)},
                evidence_gaps=dict(sorted(Counter(x["gap"] for x in viol).items())),
                drop_counts=dict(sorted(Counter(x["drop_count"] for x in rows).items())),
                unseen_combos=sum(x["unseen_combo"] for x in rows))


def audit(splits):
    family, visible = {}, {}
    opq_hashes = {r["sequence_sha256"] for r in splits["opq"]}
    stats = {}
    for name, quotas in QUOTAS.items():
        rows = splits[name]
        stats[name] = _distribution(rows)
        if stats[name]["sources"] != dict(zip(SOURCES, quotas, strict=True)):
            raise ValueError(f"配额不符 {name}")
        if not {1, 63} <= stats[name]["first_positions"].keys():
            raise ValueError(f"缺少端点首违题 {name}")
        for row in rows:
            key, sid = row["family"], row["sequence_sha256"]
            if family.setdefault(key, name) != name or sid in visible or sid in opq_hashes:
                raise ValueError(f"家族串集或可见序列重复 {row['id']}")
            if row["unseen_combo"] and name != "test":
                raise ValueError(f"留出组合出现在 {name}")
            visible[sid] = name
    return dict(version=VERSION, seed=SEED, splits=stats, opq_count=len(splits["opq"]),
                opq_unique=len(opq_hashes), synthetic_unique=len(visible), families=len(family),
                sha256={name: hashlib.sha256(encode_jsonl(rows).encode("utf-8")).hexdigest()
                        for name, rows in splits.items()})
