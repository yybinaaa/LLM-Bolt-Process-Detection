"""复原稳健性数据集 v2.0-robust 与通用 R×C 判断程序（方案 v1.19，issue #35）。"""
import json
import random
from pathlib import Path

import pytest

from boltcheck import robust as R
from boltcheck.dataset import load_dataset as load_v1
from boltcheck.rules import judge

ROOT = Path(__file__).resolve().parents[1]
TEST_DATA = ROOT / "data" / "v2.0-robust-test"


def _formal_first(order, lay):
    """形式化定义：某一步之后还有更内层的螺栓，该步违规。"""
    L = [lay[c] for c in order]
    for t in range(len(L)):
        if any(L[u] < L[t] for u in range(t + 1, len(L))):
            return t + 1
    return None


@pytest.mark.parametrize("shape", [(4, 4), (6, 6), (6, 8), (8, 6), (7, 8), (8, 8), (5, 7), (3, 9), (2, 6)])
def test_judge_grid_matches_formal_definition(shape):
    rows, cols = shape
    lay = R.layers(rows, cols)
    rng = random.Random(sum(shape))
    cells = list(lay)
    for _ in range(300):
        order = R._compliant_order(rng, rows, cols) if rng.random() < 0.3 else rng.sample(cells, len(cells))
        if rng.random() < 0.5:
            order = R._perturb(rng, order, rng.choice(["swap", "insert", "block"]), {})
        res = R.judge_grid(R.grid_from_events(rows, cols, order))
        want = _formal_first(order, lay)
        assert res["first_violation_step"] == want
        assert res["verdict"] == (R.COMPLIANT if want is None else R.NONCOMPLIANT)
        if want:
            assert tuple(res["first_violation_cell"]) == order[want - 1]


def test_layers_and_sizes():
    assert R.layer_sizes(8, 8) == [4, 12, 20, 28]
    assert R.layer_sizes(7, 8) == [2, 10, 18, 26]
    assert R.layer_sizes(2, 6) == [12]


def test_8x8_agrees_with_v1_rules():
    """8×8 无误差无漏检时，与 v1 的规则程序结论一致。"""
    for s in load_v1(ROOT / "data" / "v1.1")[:60]:
        cells = [(y // 10, x // 10) for x, y in s["coords"]]
        res = R.judge_grid(R.grid_from_events(8, 8, cells))
        j = judge(s["coords"])
        assert res["first_violation_step"] == j.first_violation_step


def test_missing_and_duplicates():
    # 2×2 中心块之外为第 2 层；这里用 4×4
    order = [(2, 2), (2, 3), (3, 2), (3, 3)] + [c for c in R.layers(4, 4) if R.layers(4, 4)[c] == 2]
    grid = R.grid_from_events(4, 4, order)
    assert R.judge_grid(grid)["verdict"] == R.COMPLIANT
    # 漏掉一颗外圈：没有确认的违规 -> 待核对
    g2 = R.grid_from_events(4, 4, order[:-1])
    assert R.judge_grid(g2) == {"verdict": R.NEEDS_REVIEW, "first_violation_step": None, "first_violation_cell": None, "missing": 1}
    # 重复记录只算第一次，步号仍按事件序号计
    dup = order[:5] + [order[0]] + order[5:]
    g3 = R.grid_from_events(4, 4, dup)
    assert R.judge_grid(g3)["verdict"] == R.COMPLIANT and g3[1][1] == 1 and max(v for r in g3 for v in r) == len(dup)
    # 漏掉内圈但之后有外圈先拧：已确认违规 -> 不合规
    bad = [order[4], order[0], order[1], order[2]] + order[5:]  # 外圈第 1 步，内圈 (3,3) 漏检
    res = R.judge_grid(R.grid_from_events(4, 4, bad))
    assert res["verdict"] == R.NONCOMPLIANT and res["first_violation_step"] == 1
    with pytest.raises(ValueError):
        R.judge_grid([[1, 1], [2, 3]])


def test_test_set_valid_and_balanced():
    assert R.verify(TEST_DATA) == []
    recs = R.load_dataset(TEST_DATA)
    s = R.summarize(recs)
    assert s["total"] == 420 and all(n >= 60 for n in s["layout"].values())
    assert set(s["noise"]) == {"none", "small", "large"}
    assert s["missing"]["有"] > 50 and s["duplicate"]["有"] > 50
    assert {"合规", "不合规", "待核对"} <= set(s["verdict"])
    for r in recs:
        assert len(r["coords"]) == r["rows"] * r["cols"] - r["n_missing"] + r["n_duplicate"]


def test_train_test_disjoint():
    train = R.generate(R.load_config(ROOT / "configs" / "dataset_v2.0-robust-train.toml"))
    key = lambda r: (r["rows"], r["cols"], tuple(map(tuple, r["event_cells"])))  # noqa: E731
    assert not ({key(r) for r in train} & {key(r) for r in R.load_dataset(TEST_DATA)})


def test_parse_and_score():
    s = R.load_dataset(TEST_DATA)[0]
    perfect = json.dumps({"rows": s["rows"], "cols": s["cols"], "grid": s["grid"]})
    row = R.score(s, R.parse_restore("说明文字\n" + perfect))
    assert row["grid_exact"] and row["layout_ok"] and row["verdict_ok"] and row["cell_acc"] == 1.0
    assert not R.parse_restore('{"grid": [[1, 2], [3]]}')["ok"]
    assert not R.parse_restore("没有 JSON")["ok"]
    wrong_shape = R.score(s, R.parse_restore(json.dumps({"rows": 1, "cols": 2, "grid": [[1, 2]]})))
    assert not wrong_shape["layout_ok"] and wrong_shape["cell_acc"] == 0.0


def test_cluster_baseline_perfect_without_noise():
    recs = [r for r in R.load_dataset(TEST_DATA) if r["noise"] in ("none", "small")]
    rows = [R.score(r, R.cluster_restore(r["coords"])) for r in recs]
    assert all(x["grid_exact"] for x in rows)
    agg = R.aggregate(rows)
    assert agg["overall"]["verdict_acc"] == 1.0
    assert "| 全部 |" in R.format_report(agg, "t")
