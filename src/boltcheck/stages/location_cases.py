"""Original 8x8 pilot plus fixed matched pairs with controlled violation timing."""
from __future__ import annotations

import random
from dataclasses import dataclass

from boltcheck.rectgrid import Layout, first_inversion

from .cases import SEED, make_split
from .probes import Query, timeline_input, timeline_prompt

# Four batch sizes, 1-based boundary, delay until the displaced bolt appears.
# The neutral IDs and these parameters are never included in the model inputs.
SWAPS = (
    ((8, 17, 20, 19), 1, 1), ((11, 15, 19, 19), 1, 2),
    ((14, 19, 16, 15), 1, 5), ((16, 13, 17, 18), 1, 8),
    ((10, 11, 20, 23), 2, 1), ((13, 14, 17, 20), 2, 2),
    ((15, 17, 19, 13), 2, 5), ((19, 19, 14, 12), 2, 8),
    ((11, 15, 16, 22), 3, 8), ((15, 16, 17, 16), 3, 5),
    ((18, 19, 18, 9), 3, 2), ((20, 21, 22, 1), 3, 1),
)


@dataclass(frozen=True)
class Trial:
    pair: str
    split: str
    rule: str
    seq: list[int]
    cells: list[list[int]]
    first: int | None
    witness: int | None


def _trial(pair, split, rule, seq, cells):
    if (len(seq) != 64 or set(seq) != {1, 2, 3, 4}
            or sorted(map(tuple, cells)) != Layout(8, 8).all_rc()):
        raise ValueError(f"批次或位置不完整 {pair}")
    # Independent check against the project's suffix-minimum oracle.
    first = next((i for i, (x, y) in enumerate(zip(seq, sorted(seq)), 1) if x != y), None)
    witness = next((j for j in range(first+1, 65) if seq[j-1] < seq[first-1]), None) if first else None
    if first_inversion(seq) != ((first-1, witness-1) if first else None):
        raise ValueError(f"首违标注核对失败 {pair}")
    return Trial(pair, split, rule, seq, cells, first, witness)


def build_trials():
    pilot = make_split("pilot", set())
    trials = {}
    board = Layout(8, 8)
    for case in pilot["cases"]:
        cells = [list(board.rc_of(xy)) for xy in case["coords"]]
        for task in case["tasks"]:
            z = pilot["zones"][task["zone"]]
            seq = [z["grid"][r-1][c-1] for r, c in cells]
            t = _trial(case["id"], "pilot", z["rule"], seq, cells)
            gold = task["expected"]
            if (t.first, t.witness) != (gold["first_step"], gold["evidence_step"]):
                raise ValueError(f"原始标注不符 {task['id']}")
            trials[task["id"]] = t

    # Synthetic batch partitions only, not a claim about field installation rules.
    rng = random.Random(SEED + 100)
    for index, (counts, boundary, delay) in enumerate(SWAPS, 1):
        pair = f"swap-{index:02d}"
        cells = board.all_rc()
        rng.shuffle(cells)
        cells.sort(key=lambda p: board.layer_rc(*p))
        ranks = [b for b, n in enumerate(counts, 1) for _ in range(n)]
        zone = dict(zip(cells, ranks))
        i = sum(counts[:boundary])
        j = i + delay
        swapped = cells.copy()
        swapped[i-1], swapped[j-1] = swapped[j-1], swapped[i-1]
        versions = [cells, swapped]
        rng.shuffle(versions)
        for number, events in enumerate(versions, 1):
            t = _trial(pair, "swap", "synthetic", [zone[p] for p in events], list(map(list, events)))
            if (t.first, t.witness) != ((i, j) if events == swapped else (None, None)):
                raise ValueError(f"对调位置核对失败 {pair}")
            trials[f"{pair}-{number}"] = t
    return trials


def build_queries(trials):
    groups = {s: {} for s in ("l", "gate", "m", "n")}
    for key, t in trials.items():
        rule = timeline_input(t.seq, indexed=True)
        single = '只输出一个 JSON 对象，唯一字段 "first_step" 为最早违规的操作步号。'
        l = rule + single + '违规时填整数，合规时填 null。不要抄序列或解释。'
        m = rule + '前一轮模型判断此序列存在违规。' + single + '填整数。不要抄序列或解释。'
        groups["l"][key] = Query(t.pair, l, {"first_step": t.first}, t.rule)
        groups["gate"][key] = Query(t.pair, timeline_prompt(t.seq, indexed=True, verdict_only=True),
                                    {"compliant": t.first is None}, t.rule)
        groups["m"][key] = Query(t.pair, m, {"first_step": t.first}, t.rule)
        groups["n"][key] = Query(t.pair, timeline_prompt(t.seq, indexed=True),
                                 {"first_step": t.first, "evidence_step": t.witness}, t.rule)
    return groups
