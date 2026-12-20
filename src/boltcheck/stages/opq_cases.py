"""Frozen O/P/Q inputs. Only O supplies answer candidates to the model."""
from __future__ import annotations

import random
from itertools import groupby

from boltcheck.rectgrid import Layout

from .cases import SEED
from .location_cases import _trial, build_trials
from .probes import Query, timeline_input, timeline_prompt

SPLITS = ("pilot", "swap", "nested")
# (first step, length of the three runs before the witness).
NESTED = ((3, 1, 1, 1), (6, 2, 1, 2), (9, 1, 3, 2), (12, 3, 2, 3),
          (16, 2, 1, 2), (21, 3, 2, 3), (25, 1, 1, 1), (30, 1, 3, 2),
          (34, 3, 2, 3), (39, 1, 3, 2), (44, 2, 1, 2), (49, 1, 1, 1))


def opq_trials():
    trials = build_trials()
    rng = random.Random(SEED + 200)
    for n, (i, a, b, c) in enumerate(NESTED, 1):
        # mid -> high -> mid proves a *later* error. Only low proves the first.
        low = 1 if i <= 12 else 2
        mid, high = low + 1, low + 2
        ones = i - 1 if low == 1 else i // 2
        prefix = [1]*ones + [low]*(i-1-ones)
        seq = prefix + [mid]*a + [high]*b + [mid]*c + [low]
        seq.extend(sorted(rng.randint(low, 4) for _ in range(64-len(seq))))
        pair = f"nested-{n:02d}"
        cells = Layout(8, 8).all_rc()
        rng.shuffle(cells)
        good = _trial(pair, "nested", "synthetic", sorted(seq),
                      [p for _, p in sorted(zip(seq, cells), key=lambda item: item[0])])
        bad = _trial(pair, "nested", "synthetic", seq, cells)
        if (bad.first, bad.witness) != (i, i+a+b+c):
            raise ValueError(f"多次下降题标注错误 {pair}")
        versions = [good, bad]
        rng.shuffle(versions)
        for v, t in enumerate(versions, 1):
            trials[f"{pair}-{v}"] = t
    return trials


def candidates(trials):
    """Counterbalance label and earlier/later foils separately in each split."""
    rng = random.Random(SEED + 201)
    pairs = {}
    for split in SPLITS:
        bad = {k: t for k, t in trials.items() if t.split == split and t.first}
        later = {k: [s for s in range(t.first+1, 64)
                     if s != t.witness and min(t.seq[s:]) < t.seq[s-1]]
                 for k, t in bad.items()}
        # The earlier normal foil forces the correct answer to be the larger index.
        early = [k for k in bad if not later[k]]
        pool = [k for k in bad if bad[k].first > 1 and later[k]]
        early.extend(rng.sample(pool, 6-len(early)))
        late = [k for k in bad if k not in early]
        for kind, keys in (("witness", list(bad)), ("earlier", early), ("later", late)):
            rng.shuffle(keys)
            for idx, key in enumerate(keys):
                t = bad[key]
                other = t.witness
                if kind == "earlier":
                    other = rng.randrange(1, t.first)
                if kind == "later":
                    other = rng.choice(later[key])
                steps = [t.first, other]
                if idx % 2:
                    steps.reverse()
                suffix = "w" if kind == "witness" else "f"
                pairs[key + "-" + suffix] = dict(trial=key, kind=kind, steps=steps)
    return pairs


def intervals(seq):
    start = 1
    for rank, group in groupby(seq):
        end = start + len(list(group)) - 1
        yield start, end, rank
        start = end + 1


def compressed_prompt(seq):
    lines = [f"第{a}步 第{rank}批" if a == b else f"第{a}至{b}步 第{rank}批"
             for a, b, rank in intervals(seq)]
    return ("按操作时间排列的批次序列如下。连续同批的操作合并为区间，包含两端。\n"
            + "\n".join(lines) + "\n"
            "必须先完成较小批次，同批顺序不限。若某一步后面还有批次更小的操作，该步就违规。"
            "找到最早违规的区间，报告它的起始步号。只输出一个 JSON 对象，"
            '唯一字段 "first_step" 为原始步号整数，合规时填 null。不要解释。')


def opq_queries(trials, options):
    groups = {s: {} for s in ("o", "gate", "p", "q")}
    for key, opt in options.items():
        t = trials[opt["trial"]]
        a, b = opt["steps"]
        prompt = (timeline_input(t.seq, indexed=True)
                  + f"已知本序列存在违规。候选 A 为第{a}步，候选 B 为第{b}步。"
                  "哪一个是整条序列中最早违规的操作？"
                  '只输出一个 JSON 对象，唯一字段 "choice" 填字符串 "A" 或 "B"。不要解释。')
        groups["o"][key] = Query(t.pair, prompt, {"choice": "A" if a == t.first else "B"}, t.rule)
    for key, t in trials.items():
        groups["gate"][key] = Query(t.pair, timeline_prompt(t.seq, indexed=True, verdict_only=True),
                                    {"compliant": t.first is None}, t.rule)
        groups["q"][key] = Query(t.pair, compressed_prompt(t.seq), {"first_step": t.first}, t.rule)
        # Freeze every possible question before inference, but ask only the model's path.
        body = timeline_input(t.seq, indexed=True)
        for mid in range(1, 64):
            prompt = (body + f"只判断第1步至第{mid}步（含）中是否至少有一步违规。"
                      f"检查每一步时要一直看到第64步，第{mid}步之后出现的更小批次也算证据。"
                      '只输出一个 JSON 对象，唯一字段 "has_violation" 为布尔值，'
                      '有违规填 true，否则填 false。不要解释。')
            groups["p"][f"{key}-{mid:02d}"] = Query(t.pair, prompt,
                {"has_violation": t.first is not None and t.first <= mid}, t.rule)
    return groups
