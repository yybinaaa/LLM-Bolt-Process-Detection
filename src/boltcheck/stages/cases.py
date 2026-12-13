"""Paired, complete, synthetic first-tightening events. All coordinates are (x, y)."""
from __future__ import annotations

import random
from collections import Counter

from boltcheck.rectgrid import Layout, first_inversion, grid_from_rc_events

SEED = 20261213
PAIRS = (("ring", "row"), ("row", "col"), ("col", "ring"))
TRAIN_SHAPES = ((4, 4), (6, 6), (6, 8), (8, 8))
TEST_SHAPES = ((8, 8), (6, 8), (4, 12), (8, 6))


def zones(board: Layout, rule: str) -> list[list[int]]:
    """1-based group ranks, ties allowed. The three rules are experimental."""
    def rank(r, c):
        if rule == "ring":
            return board.layer_rc(r, c)
        if rule == "row":
            return max(r - board.rows // 2, board.rows // 2 + 1 - r)
        if rule == "col":
            return max(c - board.cols // 2, board.cols // 2 + 1 - c)
        raise ValueError(rule)

    if board.rows % 2 or board.cols % 2:
        raise ValueError("These prompts require even dimensions")
    return [[rank(r, c) for c in range(1, board.cols + 1)] for r in range(1, board.rows + 1)]


def truth(order, groups):
    """Return the first offending operation and its earliest later witness."""
    by_time = sorted((step, r, c, groups[r-1][c-1])
                     for r, row in enumerate(order, 1) for c, step in enumerate(row, 1))
    ranks = [g for _, _, _, g in by_time]
    pair = first_inversion(ranks)
    if pair is not None:
        i, j = pair
        step, r, c, group = by_time[i]
        witness = by_time[j][0]
        return dict(verdict="不合规", first_step=step, first_rc=[r, c],
                    evidence_step=witness, reason=f"第{step}步已进入第{group}批，第{witness}步仍在第{ranks[j]}批。")
    return dict(verdict="合规", first_step=None, first_rc=None, evidence_step=None,
                reason="每一批都在后续批次开始前完成。")


def _one(rng, board, good, bad, seen, wanted=None):
    """Sort shuffled sites by one rule, retain cases that fail the other."""
    a, b = zones(board, good), zones(board, bad)
    seq = board.all_rc()
    for _ in range(20000):
        rng.shuffle(seq)
        seq.sort(key=lambda p: a[p[0]-1][p[1]-1])
        key = tuple(seq)
        if key in seen:
            continue
        order = grid_from_rc_events(seq, board)
        first = truth(order, b)["first_step"]
        if first is None or (wanted is not None and first != wanted):
            continue
        if wanted is not None:
            # Pilot examples in the plan cross row 3, a side column or the top row.
            r, c = seq[first-1]
            if ((good == "ring" and r != 3) or
                    (good == "row" and c not in (1, board.cols)) or
                    (good == "col" and r != 1)):
                continue
        seen.add(key)
        return [list(board.coord_of(*p)) for p in seq], order
    raise RuntimeError(f"Cannot build {board.name} {good}/{bad} step={wanted}")


def zone_id(shape, rule, wording):
    return f"{shape}-{rule}-{wording}"


def make_split(split: str, seen: set) -> dict:
    """Pilot and test include column rules. Training and validation never do."""
    offset = {"pilot": 0, "train": 1, "val": 2, "test": 3}[split]
    rng = random.Random(SEED + offset)
    supervised = split in ("train", "val")
    pairs = (("ring", "row"), ("row", "ring")) if supervised else PAIRS
    shapes = TRAIN_SHAPES if supervised else ((8, 8),) if split == "pilot" else TEST_SHAPES
    n = {"pilot": 4, "train": 30, "val": 5, "test": 8}[split]
    wordings = {"pilot": 1, "train": 4, "val": 1, "test": 4}[split]
    cases, maps = [], {}
    for dims in shapes:
        board = Layout(*dims)
        for good, bad in pairs:
            for k in range(n):
                # Within each pilot pair, cover four different first-violation steps.
                wanted = k + (5 if good == "ring" else 1) if split == "pilot" else None
                coords, grid = _one(rng, board, good, bad, seen, wanted)
                choices = []
                for rule in (good, bad):
                    word = k % wordings
                    name = zone_id(board.name, rule, word)
                    if name not in maps:
                        maps[name] = dict(shape=board.name, rule=rule, wording=word, grid=zones(board, rule))
                    expected = truth(grid, maps[name]["grid"])
                    choices.append(dict(zone=name, expected=expected))
                rng.shuffle(choices)
                cases.append(dict(shape=board.name, coords=coords, grid=grid, tasks=choices))
    rng.shuffle(cases)
    for i, case in enumerate(cases, 1):
        case["id"] = f"{split}-{i:04d}"
        for j, query in enumerate(case["tasks"], 1):
            query["id"] = f"{case['id']}-{j}"
    result = dict(split=split, seed=SEED + offset, cases=cases, zones=maps)
    validate(result)
    return result


def validate(data):
    """Check oracle with an independent invariant: first deviation from sorted ranks."""
    counts = Counter()
    for case in data["cases"]:
        layout = Layout.from_case(case)
        seq = [layout.rc_of(xy) for xy in case["coords"]]
        if sorted(seq) != layout.all_rc() or grid_from_rc_events(seq, layout) != case["grid"]:
            raise ValueError("Invalid sequence")
        for query in case["tasks"]:
            z = data["zones"][query["zone"]]
            ranks = [z["grid"][r-1][c-1] for r, c in seq]
            first = next((k for k, (a, b) in enumerate(zip(ranks, sorted(ranks)), 1) if a != b), None)
            label = query["expected"]
            if first != label["first_step"] or label["verdict"] != ("不合规" if first else "合规"):
                raise ValueError("Oracle disagreement")
            if first:
                witness = next((j+1 for j in range(first, len(ranks)) if ranks[first-1] > ranks[j]), None)
                if (list(seq[first-1]) != label["first_rc"] or witness is None
                        or witness != label["evidence_step"]):
                    raise ValueError("Invalid first violation")
            counts[case["shape"], z["rule"], bool(first)] += 1
        if {q["expected"]["verdict"] for q in case["tasks"]} != {"合规", "不合规"}:
            raise ValueError("Pair must contain opposite labels")
    for shape, rule, flag in counts:
        if counts[shape, rule, flag] != counts[shape, rule, not flag]:
            raise ValueError("Unbalanced labels")


def datasets():
    seen = set()
    return {s: make_split(s, seen) for s in ("pilot", "train", "val", "test")}
