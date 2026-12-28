"""Build paired data from unused families. Never use evaluated outputs as negatives."""
import random
from collections import Counter
from boltcheck.stages.tuv_data import _base_sequence, _perturb, seq_hash, label, TEST_ONLY
from boltcheck.stages.tuv_protocol import parse_final
from boltcheck.stages.protocol import compact


def require(ok, what):
    if not ok:
        raise ValueError(what)


def prediction(i=None, j=None):
    return dict(compliant=i is None, first_step=i, evidence_step=j)


def alternatives(seq, gold, rng):
    i, j = gold["first_step"], gold["evidence_step"]
    if not i:
        a = rng.randint(1, 63)
        return {"false_alarm": prediction(a, rng.randint(a+1, 64))}
    witnesses = {a: next((b for b in range(a+1, 65) if seq[b-1] < seq[a-1]), None)
                 for a in range(i, 64)}
    require(witnesses[i] == j, "gold")
    options = {"miss": prediction()}
    if i > 1:
        options["early"] = prediction(rng.randint(1, i-1), j)
    if i < 63:
        options["plus_one"] = prediction(i+1, witnesses[i+1] or max(j, i+2))
    later = [a for a, b in witnesses.items() if b and a > i+1 and a != j]
    if later:
        a = rng.choice(later)
        options["later_real"] = prediction(a, witnesses[a])
    if j < 64 and j != i+1:
        options["witness"] = prediction(j, witnesses[j] or j+1)
    other = next((b for b in range(j+1, 65) if seq[b-1] < seq[i-1]), None)
    if other:
        options["late_evidence"] = prediction(i, other)
    return options


def check_pair(r):
    gold = label(r["sequence"])
    for k in ("chosen", "rejected"):
        out = parse_final(dict(text=r[k], finish_reason="stop"))
        require(out["status"] == "ok" and (out["prediction"] == gold) == (k == "chosen"), r["id"])
        require(compact(out["prediction"]) == r[k], "field order")


def build(held, seed):
    rng = random.Random(seed)
    families = {r["family"] for r in held}
    seen = {r["sequence_sha256"] for r in held}
    counts, rows = Counter(), []
    schedule = [("compliant", None)]*400
    for early in (True, False):
        for source, num in (("single", 200), ("multi", 160), ("far", 120), ("confusing", 120)):
            schedule.extend([(source, early)]*num)
    rng.shuffle(schedule)
    for n, (source, early) in enumerate(schedule):
        for _ in range(30000):
            freq, base = _base_sequence(rng)
            family = "-".join(map(str, freq))
            if family in families:
                continue
            item = _perturb(source, base, "train", rng.randrange(2, 1002), rng)
            if not item:
                continue
            recipe, seq = item
            key = seq_hash(seq)
            require(recipe not in TEST_ONLY and key not in seen, "leak")
            require([seq.count(k) for k in range(1,5)] == freq and len(seq) == 64, "counts")
            gold = label(seq)
            i, j = gold["first_step"], gold["evidence_step"]
            require((i is None) == (early is None), "label")
            if i and (i <= 8) != early:
                continue
            options = alternatives(seq, gold, rng)
            # Prefer the least represented subtype, balancing ties randomly.
            kind = min(options, key=lambda k: (counts[k], rng.random()))
            record = dict(id=f"w-{n+1:04d}", source=source, recipe=recipe, family=family,
                          sequence=seq, sequence_sha256=key, kind=kind, chosen=compact(gold),
                          rejected=compact(options[kind]), first=i, gap=j-i if i else None)
            check_pair(record)
            counts[kind] += 1
            families.add(family)
            seen.add(key)
            rows.append(record)
            break
        else:
            raise RuntimeError((source, early))
    positions = Counter(x["first"] for x in rows if x["first"])
    require(len(rows) == 1600 and counts["false_alarm"] == 400 and len(counts) == 7, "quota")
    require(sum(positions.values()) == 1200 and sum(positions[k] for k in range(1,9)) == 600, "bands")
    return rows, dict(seed=seed, pairs=len(rows), kinds=dict(counts), first=dict(positions),
                      gaps=dict(Counter(r["gap"] for r in rows if r["gap"])),
                      recipes=dict(Counter(r["recipe"] for r in rows)), family_overlap=0, visible_overlap=0,
                      early=600, later=600, compliant=400, parser_checks=3200, unseen_combos=0)
