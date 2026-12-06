"""复原稳健性数据集 v2.0-robust（方案 v1.19，issue #35）。

与 v1.x 的区别：布局为任意 R×C 矩形（不告诉模型），坐标原点和间距随机、可带高斯误差，
可漏检（某颗螺栓的事件缺失）和重复操作（对已拧螺栓再记一次）。模型只负责复原，判断由本模块的程序完成。

约定
- 行号 r 自下而上对应 y 从小到大，列号 c 自左而右对应 x 从小到大，均从 1 开始。
- 步号 = 事件在输入序列中的序号（从 1 开始，重复操作也占一个步号）。
- 复原表 grid[r-1][c-1] = 该位置第一次被拧的步号；没有出现过的位置为 None。
- 分层：由中心向外的矩形圈，第 1 层为最内圈（issue #35 待确认的默认做法）。
- 判断：某一步之后还有更内层的螺栓首次被拧，该步即违规；有违规为"不合规"，
  否则若有位置缺失为"待核对"，否则"合规"。缺失螺栓的真实时间未知，所以有缺失时报告的是"首个已确认违规"。
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from boltcheck import __version__

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

Cell = tuple[int, int]  # (行, 列)，从 1 开始
Grid = list[list[int | None]]

COMPLIANT, NONCOMPLIANT, NEEDS_REVIEW = "合规", "不合规", "待核对"
ROBUST_PROMPT_VERSION = "r1"


# ---------------------------------------------------------------- 分层与判断


def layers(rows: int, cols: int) -> dict[Cell, int]:
    """由中心向外的矩形圈分层，第 1 层为最内圈。"""
    ring = {(r, c): min(r, c, rows + 1 - r, cols + 1 - c) for r in range(1, rows + 1) for c in range(1, cols + 1)}
    k_max = max(ring.values())
    return {cell: k_max + 1 - k for cell, k in ring.items()}


def layer_sizes(rows: int, cols: int) -> list[int]:
    lay = layers(rows, cols)
    return [sum(1 for v in lay.values() if v == j) for j in range(1, max(lay.values()) + 1)]


def judge_grid(grid: Grid) -> dict:
    """在复原表上判断。返回 verdict、first_violation_step、first_violation_cell、missing（缺失位置数）。"""
    rows, cols = len(grid), len(grid[0]) if grid else 0
    if rows == 0 or cols == 0 or any(len(row) != cols for row in grid):
        raise ValueError("复原表必须是非空矩形")
    lay = layers(rows, cols)
    seen = [(v, (r + 1, c + 1)) for r, row in enumerate(grid) for c, v in enumerate(row) if v is not None]
    steps = [v for v, _ in seen]
    if len(set(steps)) != len(steps):
        raise ValueError("复原表中有重复步号")
    seen.sort()
    missing = rows * cols - len(seen)
    first = None
    suffix_min = math.inf
    for v, cell in reversed(seen):  # 从后往前维护"之后出现过的最内层"
        if lay[cell] > suffix_min:
            first = (v, cell)  # 继续往前找，保留最早的一个
        suffix_min = min(suffix_min, lay[cell])
    if first is not None:
        return {"verdict": NONCOMPLIANT, "first_violation_step": first[0], "first_violation_cell": list(first[1]), "missing": missing}
    return {"verdict": NEEDS_REVIEW if missing else COMPLIANT, "first_violation_step": None, "first_violation_cell": None, "missing": missing}


def grid_from_events(rows: int, cols: int, event_cells: Sequence[Cell]) -> Grid:
    """按事件顺序得到复原表（只记第一次）。"""
    grid: Grid = [[None] * cols for _ in range(rows)]
    for step, (r, c) in enumerate(event_cells, start=1):
        if grid[r - 1][c - 1] is None:
            grid[r - 1][c - 1] = step
    return grid


# ---------------------------------------------------------------- 生成


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "rb") as f:
        return tomllib.load(f)


def _compliant_order(rng: random.Random, rows: int, cols: int) -> list[Cell]:
    lay = layers(rows, cols)
    order: list[Cell] = []
    for j in range(1, max(lay.values()) + 1):
        group = [cell for cell, v in lay.items() if v == j]
        rng.shuffle(group)
        order += group
    return order


def _has_violation(order: Sequence[Cell], lay: dict[Cell, int]) -> bool:
    suffix_min = math.inf
    for cell in reversed(order):
        if lay[cell] > suffix_min:
            return True
        suffix_min = min(suffix_min, lay[cell])
    return False


def _perturb(rng: random.Random, order: list[Cell], method: str, cfg: dict) -> list[Cell]:
    o = list(order)
    n = len(o)
    if method == "swap":
        i, j = sorted(rng.sample(range(n), 2))
        o[i], o[j] = o[j], o[i]
    elif method == "insert":
        i, j = sorted(rng.sample(range(n), 2))
        o.insert(i, o.pop(j))  # 把后面的一颗提前
    elif method == "block":
        k = rng.randint(cfg.get("block_k_min", 2), cfg.get("block_k_max", 6))
        k = min(k, n - 1)
        j = rng.randrange(1, n - k + 1)
        block = o[j:j + k]
        del o[j:j + k]
        i = rng.randrange(0, j)
        o[i:i] = block
    else:
        raise ValueError(f"未知构造方式：{method}")
    return o


def _weighted(rng: random.Random, table: dict[str, float]) -> str:
    keys = list(table)
    return rng.choices(keys, weights=[table[k] for k in keys])[0]


def make_sample(rng: random.Random, cfg: dict, layout: Cell, target: str, method: str | None) -> dict:
    rows, cols = layout
    lay = layers(rows, cols)
    noise_name = _weighted(rng, {k: v["weight"] for k, v in cfg["noise"].items()})
    sigma_rel = float(cfg["noise"][noise_name]["sigma"])
    n_missing = int(_weighted(rng, {str(k): v for k, v in cfg["missing"].items()}))
    n_dup = int(_weighted(rng, {str(k): v for k, v in cfg["duplicate"].items()}))
    spacing = rng.randint(cfg["spacing_min"], cfg["spacing_max"])
    x0, y0 = rng.randint(0, cfg["origin_max"]), rng.randint(0, cfg["origin_max"])

    for _ in range(cfg.get("max_attempts", 2000)):
        order = _compliant_order(rng, rows, cols)
        if target == NONCOMPLIANT:
            for _ in range(rng.randint(1, cfg.get("max_perturb", 2))):
                order = _perturb(rng, order, method, cfg)
            if not _has_violation(order, lay):
                continue
        missing = set(rng.sample(order, n_missing)) if n_missing else set()
        kept = [cell for cell in order if cell not in missing]
        events = list(kept)
        dup_flags = [False] * len(events)
        for _ in range(n_dup):  # 在第一次出现之后的随机位置再记一次
            i = rng.randrange(len(events))
            j = rng.randint(i + 1, len(events))
            events.insert(j, events[i])
            dup_flags.insert(j, True)
        grid = grid_from_events(rows, cols, events)
        label = judge_grid(grid)
        if target == NONCOMPLIANT and label["verdict"] != NONCOMPLIANT:
            continue  # 漏检恰好去掉了违规关系，重来
        break
    else:  # pragma: no cover
        raise RuntimeError("超过最大尝试次数")

    coords = []
    for (r, c) in events:  # 每个事件独立加误差（重复操作的两次坐标也不同）
        x = x0 + (c - 1) * spacing + rng.gauss(0, sigma_rel * spacing)
        y = y0 + (r - 1) * spacing + rng.gauss(0, sigma_rel * spacing)
        coords.append([int(round(x)), int(round(y))])
    first_step = label["first_violation_step"]
    return {
        "rows": rows,
        "cols": cols,
        "spacing": spacing,
        "origin": [x0, y0],
        "noise": noise_name,
        "noise_sigma_rel": sigma_rel,
        "n_missing": n_missing,
        "n_duplicate": n_dup,
        "coords": coords,
        "event_cells": [list(cell) for cell in events],
        "duplicate_flags": dup_flags,
        "missing_cells": sorted([list(cell) for cell in missing]),
        "grid": grid,
        "construction": method if target == NONCOMPLIANT else "compliant",
        "verdict": label["verdict"],
        "first_violation_step": first_step,
        "first_violation_cell": label["first_violation_cell"],
        "first_violation_coordinate": coords[first_step - 1] if first_step else None,
        "groups": {
            "layout": f"{rows}x{cols}",
            "noise": noise_name,
            "missing": "有" if n_missing else "无",
            "duplicate": "有" if n_dup else "无",
        },
    }


def generate(cfg: dict) -> list[dict]:
    """按布局轮流、合规/不合规各半生成；同一序列不重复。"""
    rng = random.Random(cfg["seed"])
    layouts = [tuple(x) for x in cfg["layouts"]]
    n = cfg["n_samples"]
    methods = list(cfg["methods"])
    records, seen = [], set()
    i = 0
    while len(records) < n:
        layout = layouts[i % len(layouts)]
        target = COMPLIANT if (i // len(layouts)) % 2 == 0 else NONCOMPLIANT
        method = methods[(i // (2 * len(layouts))) % len(methods)] if target == NONCOMPLIANT else None
        i += 1
        rec = make_sample(rng, cfg, layout, target, method)
        key = (rec["rows"], rec["cols"], tuple(map(tuple, rec["event_cells"])))
        if key in seen:
            continue
        seen.add(key)
        rec = {"id": f"{cfg['version']}-{len(records) + 1:04d}", **rec}
        records.append(rec)
    return records


def summarize(records: list[dict]) -> dict:
    out: dict = {"total": len(records), "verdict": dict(Counter(r["verdict"] for r in records))}
    for dim in ("layout", "noise", "missing", "duplicate"):
        out[dim] = dict(sorted(Counter(r["groups"][dim] for r in records).items()))
    out["construction"] = dict(Counter(r["construction"] for r in records))
    return out


def dumps_jsonl(records: list[dict]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in records)


def write_dataset(records: list[dict], cfg: dict, out_dir: str | Path) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    text = dumps_jsonl(records)
    (out / "dataset.jsonl").write_text(text, encoding="utf-8")
    manifest = {
        "version": cfg["version"],
        "kind": "robust",
        "generator": f"boltcheck {__version__} robust",
        "config": cfg,
        "n": len(records),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "summary": summarize(records),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def load_dataset(path: str | Path) -> list[dict]:
    lines = Path(path, "dataset.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def verify(data_dir: str | Path) -> list[str]:
    """哈希、按配置复现、标签与判断程序一致、每种布局不少于 min_per_layout 条。"""
    d = Path(data_dir)
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    text = (d / "dataset.jsonl").read_text(encoding="utf-8")
    problems = []
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != manifest["sha256"]:
        problems.append("dataset.jsonl 的哈希与清单不一致")
    if dumps_jsonl(generate(manifest["config"])) != text:
        problems.append("按清单中的配置不能复现 dataset.jsonl")
    records = load_dataset(d)
    for r in records:
        grid = grid_from_events(r["rows"], r["cols"], [tuple(c) for c in r["event_cells"]])
        lab = judge_grid(grid)
        if grid != r["grid"] or lab["verdict"] != r["verdict"] or lab["first_violation_step"] != r["first_violation_step"]:
            problems.append(f"{r['id']} 的标签与判断程序不一致")
    need = manifest["config"].get("min_per_layout", 0)
    for layout, n in Counter(r["groups"]["layout"] for r in records).items():
        if n < need:
            problems.append(f"布局 {layout} 只有 {n} 条，少于 {need}")
    return problems


# ---------------------------------------------------------------- 提示词与解析


def build_restore_prompt(sample: dict) -> str:
    lines = "\n".join(f"第{k}步：({x}, {y})" for k, (x, y) in enumerate(sample["coords"], start=1))
    return (
        "下面是工人在一块钢板上初拧高强螺栓时，按时间先后记录的螺栓位置坐标（单位任意）。\n"
        "螺栓排成一个规则的矩形阵列，但行数、列数、间距和原点都不告诉你；坐标有测量误差，"
        "可能漏记了个别螺栓，也可能把同一颗螺栓重复记录了一次。\n\n"
        f"{lines}\n\n"
        "请把这些步骤复原到阵列上：\n"
        "1. 判断阵列有几行（rows）几列（cols）。y 坐标相近的属于同一行，x 坐标相近的属于同一列。\n"
        "2. 第 1 行是 y 最小的一行，第 1 列是 x 最小的一列。\n"
        "3. grid 按行写，每行从左到右，每个格子填这颗螺栓第一次被拧的步号；重复记录只算第一次；"
        "从没出现过的位置填 null。\n\n"
        "只输出一个 JSON 对象，例如：{\"rows\": 2, \"cols\": 3, \"grid\": [[3, 1, null], [2, 5, 4]]}"
    )


_JSON_RE = re.compile(r"\{.*\}", re.S)


def parse_restore(text: str) -> dict:
    """解析 {"rows","cols","grid"}；返回 dict(ok, rows, cols, grid, error)。"""
    out = {"ok": False, "rows": None, "cols": None, "grid": None, "error": None}
    if not text:
        out["error"] = "空回复"
        return out
    if "</think>" in text:
        text = text.split("</think>")[-1]
    m = _JSON_RE.search(text)
    if not m:
        out["error"] = "没有 JSON"
        return out
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError as e:
        out["error"] = f"JSON 解析失败：{e.msg}"
        return out
    grid = obj.get("grid")
    if not (isinstance(grid, list) and grid and all(isinstance(row, list) for row in grid)):
        out["error"] = "grid 不是二维数组"
        return out
    rows, cols = len(grid), len(grid[0])
    if any(len(row) != cols for row in grid):
        out["error"] = "grid 各行长度不同"
        return out
    clean: Grid = []
    for row in grid:
        new_row = []
        for v in row:
            if v is None:
                new_row.append(None)
            elif isinstance(v, int) and not isinstance(v, bool):
                new_row.append(v)
            elif isinstance(v, str) and v.strip().isdigit():
                new_row.append(int(v))
            else:
                out["error"] = f"grid 中有非法值：{v!r}"
                return out
        clean.append(new_row)
    out.update(ok=True, rows=rows, cols=cols, grid=clean)
    if obj.get("rows") not in (None, rows) or obj.get("cols") not in (None, cols):
        out["error"] = "rows/cols 与 grid 的形状不一致（以 grid 为准）"
    return out


# ---------------------------------------------------------------- 简单程序对照：按坐标聚类排表


def _cluster_1d(values: Sequence[float], ratio: float = 0.5) -> list[int]:
    """一维聚类：排序后相邻差值大于 ratio × 最大差值处切开。返回每个值的簇号（从 0 开始，按坐标从小到大）。"""
    order = sorted(range(len(values)), key=lambda i: values[i])
    gaps = [values[order[k + 1]] - values[order[k]] for k in range(len(order) - 1)]
    labels = [0] * len(values)
    if not gaps or max(gaps) <= 0:
        return labels
    thr = ratio * max(gaps)
    cid = 0
    labels[order[0]] = 0
    for k, g in enumerate(gaps):
        if g > thr:
            cid += 1
        labels[order[k + 1]] = cid
    return labels


def cluster_restore(coords: Sequence[Sequence[float]], ratio: float = 0.5) -> dict:
    """不用模型的对照方法：x、y 分别一维聚类得到列、行，再按事件顺序填第一次出现的步号。"""
    xs = [p[0] for p in coords]
    ys = [p[1] for p in coords]
    col = _cluster_1d(xs, ratio)
    row = _cluster_1d(ys, ratio)
    rows, cols = max(row) + 1, max(col) + 1
    grid: Grid = [[None] * cols for _ in range(rows)]
    for step, (r, c) in enumerate(zip(row, col), start=1):
        if grid[r][c] is None:
            grid[r][c] = step
    return {"ok": True, "rows": rows, "cols": cols, "grid": grid, "error": None}


# ---------------------------------------------------------------- 评分


def score(sample: dict, restored: dict) -> dict:
    """对一份复原结果评分：布局、整表、逐格，以及程序在复原表上的判断与定位。"""
    row = {
        "id": sample["id"],
        "groups": sample["groups"],
        "truth_verdict": sample["verdict"],
        "format_ok": bool(restored.get("ok")),
        "layout_ok": False,
        "grid_exact": False,
        "cell_acc": 0.0,
        "verdict_ok": False,
        "first_step_ok": None,
        "first_cell_ok": None,
        "pred_verdict": None,
    }
    if not restored.get("ok"):
        return row
    grid = restored["grid"]
    truth = sample["grid"]
    row["layout_ok"] = (restored["rows"], restored["cols"]) == (sample["rows"], sample["cols"])
    if row["layout_ok"]:
        cells = [(r, c) for r in range(sample["rows"]) for c in range(sample["cols"])]
        row["cell_acc"] = sum(grid[r][c] == truth[r][c] for r, c in cells) / len(cells)
        row["grid_exact"] = grid == truth
    try:
        pred = judge_grid(grid)
    except ValueError:
        pred = None
    if pred is not None:
        row["pred_verdict"] = pred["verdict"]
        row["verdict_ok"] = pred["verdict"] == sample["verdict"]
        if sample["verdict"] == NONCOMPLIANT:
            row["first_step_ok"] = row["verdict_ok"] and pred["first_violation_step"] == sample["first_violation_step"]
            row["first_cell_ok"] = row["first_step_ok"] and row["layout_ok"] and pred["first_violation_cell"] == sample["first_violation_cell"]
    elif sample["verdict"] == NONCOMPLIANT:
        row["first_step_ok"] = row["first_cell_ok"] = False
    return row


def aggregate(rows: list[dict]) -> dict:
    """总体与分组指标。"""

    def block(rs: list[dict]) -> dict:
        n = len(rs)
        if n == 0:
            return {"n": 0}
        nc = [r for r in rs if r["truth_verdict"] == NONCOMPLIANT]
        out = {
            "n": n,
            "format_ok": sum(r["format_ok"] for r in rs) / n,
            "layout_acc": sum(r["layout_ok"] for r in rs) / n,
            "grid_exact": sum(r["grid_exact"] for r in rs) / n,
            "cell_acc": sum(r["cell_acc"] for r in rs) / n,
            "verdict_acc": sum(r["verdict_ok"] for r in rs) / n,
        }
        if nc:
            out["first_step_acc"] = sum(bool(r["first_step_ok"]) for r in nc) / len(nc)
            out["first_cell_acc"] = sum(bool(r["first_cell_ok"]) for r in nc) / len(nc)
        return out

    result = {"overall": block(rows), "by": {}}
    for dim in ("layout", "noise", "missing", "duplicate"):
        values = sorted({r["groups"][dim] for r in rows})
        result["by"][dim] = {v: block([r for r in rows if r["groups"][dim] == v]) for v in values}
    result["by"]["verdict"] = {v: block([r for r in rows if r["truth_verdict"] == v])
                               for v in (COMPLIANT, NONCOMPLIANT, NEEDS_REVIEW)}
    return result


def format_report(agg: dict, title: str) -> str:
    def pct(x):
        return "—" if x is None else f"{x * 100:.1f}%"

    cols = ["n", "layout_acc", "grid_exact", "cell_acc", "verdict_acc", "first_step_acc", "first_cell_acc"]
    head = "| 分组 | 样本 | 行列数正确 | 整表正确 | 逐格 | 判断 | 首违步 | 首违位置 |"
    lines = [f"## {title}", "", head, "|---|---:|---:|---:|---:|---:|---:|---:|"]

    def line(name, b):
        vals = [str(b.get("n", 0))] + [pct(b.get(k)) for k in cols[1:]]
        lines.append(f"| {name} | " + " | ".join(vals) + " |")

    line("全部", agg["overall"])
    for dim, sub in agg["by"].items():
        for v, b in sub.items():
            if b.get("n"):
                line(f"{dim}={v}", b)
    return "\n".join(lines) + "\n"
