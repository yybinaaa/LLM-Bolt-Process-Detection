"""Stage inputs and strict output contracts. Only prompts are sent to Qwen."""
from __future__ import annotations

import json
import random
import re

from boltcheck.parse import strip_thinking
from boltcheck.prompts import build_prompt, format_coords
from boltcheck.rectgrid import Layout

PROMPT_VERSION = "three-stage-0.1"
STEPS = ("restore", "zone", "standard", "pipeline")
EXTRA = ("model_order", "model_zone")
LIMITS = {"restore": 1200, "zone": 512, "judge": 384}

# Separating the wordings avoids inadvertently tuning on the test prompts.
TEXT = {
    "ring": {
        "pilot": ["先完成最内圈，然后一圈一圈向四周扩展。"],
        "train": ["从中央矩形向外逐圈进行。", "一圈一批，最内圈优先。",
                  "沿矩形同心圈由内到外分批。", "先中心后四周，每轮向四边扩展一圈。"],
        "val": ["按内圈、相邻外圈的顺序一圈接一圈。"],
        "test": ["先最里面的一整圈，逐批推进到板边。", "每向四面扩一圈就新开一批，从板心起。",
                 "从中央向四边逐圈做，最靠外的一圈放在最后。", "同一矩形圈同批，越靠里批次越早。"],
    },
    "row": {
        "pilot": ["先完成中间两行，然后每次向上和向下各扩展一行，两侧同批。"],
        "train": ["中间两行优先，每轮向上、下各增加一行。", "从中央两行向上下两端按行成对分批。",
                  "上下对称的两行为同批，靠中央的先做。", "从最中间的两排横排向上下逐排做，上下同批。"],
        "val": ["中间两条横排为首批，后面每批上下各推进一排。"],
        "test": ["由中间两行出发，同时朝顶边和底边逐行推进。", "先横向中央两排，随后上下各一排为一批。",
                 "离水平中线一样近的两行属同批，近的先做。", "沿上下方向由内到外编号，每批是对称的两行。"],
    },
    "col": {
        "pilot": ["先完成中间两列，然后每次向左和向右各扩展一列，两侧同批。"],
        "test": ["由中间两列出发，同时朝左边和右边逐列推进。", "先竖向中央两列，随后左右各一列为一批。",
                 "离竖直中线一样近的两列属同批，近的先做。", "沿左右方向由内到外编号，每批是对称的两列。"],
    },
}


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def task_type(stage):
    return stage if stage in ("restore", "zone") else "judge"


def restore_prompt(coords, pilot):
    if pilot:
        return build_prompt("restore", {"coords": coords})
    return ("规则矩形阵列，横坐标向右增大，纵坐标向下增大。每个孔位只记录了一次。\n"
            + format_coords(coords)
            + '\n推断行列数。按从上到下、从左到右填写各位置的操作步号，从 1 开始。'
            '只输出 JSON，字段 rows、cols 为整数，grid 为逐行的二维整数数组。')


def zone_prompt(shape, text):
    board = Layout.from_name(shape)
    return (f"钢板有{board.rows}行{board.cols}列。{text}同批内部顺序不限。"
            "把所有孔位按允许操作的批次编号，第一批填1，第二批填2，依此类推。"
            '按从上到下、从左到右排列。只输出 JSON，唯一字段 "grid" 为逐行的二维整数数组。')


def judge_prompt(order, zone):
    return (f"步骤表（格内数是操作步号）\n{compact(order)}\n"
            f"分区表（格内数是所属批次）\n{compact(zone)}\n"
            "两张表同一位置代表同一颗螺栓。行列均从1开始。必须完成较小批次后才能进入较大批次，同批不限。"
            "按步号从小到大检查，若后面还有批次更小的操作，当前步就违规。找最早违规步以及第一条能证明它的后续记录。"
            '只输出一个 JSON 对象，含 verdict（合规、不合规或待核对）、first_step（首违整数步号）、'
            'first_rc（首违所在的[行,列]）、evidence_step（后续证据步号）、reason（一句依据）。'
            '合规或待核对时三个定位字段均填 null。')


def target_grid(grid, pilot=False, zone=False):
    if pilot and not zone:
        board = Layout(len(grid), len(grid[0]))
        return {"cells": {f"({x},{y})": value for (x, y), value in
                          zip(board.all_coords(), (v for row in grid for v in row), strict=True)}}
    return {"grid": grid} if zone else {"rows": len(grid), "cols": len(grid[0]), "grid": grid}


def _object(items):
    d = dict(items)
    if len(d) != len(items):
        raise ValueError("JSON 字段重复")
    return d


def _integer(v, high):
    return type(v) is int and 1 <= v <= high


def parse(text, task, shape, pilot=False):
    """Check form without correcting wrong positions or substituting an oracle answer."""
    board = Layout.from_name(shape)
    body = strip_thinking(text)
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", body, re.S)
    obj = json.loads(fence[1] if fence else body, object_pairs_hook=_object)
    if not isinstance(obj, dict):
        raise ValueError("需要 JSON 对象")
    rows, cols = board.rows, board.cols
    if task == "judge":
        if set(obj) != {"verdict", "first_step", "first_rc", "evidence_step", "reason"}:
            raise ValueError("判步字段不完整或有额外字段")
        v, i, rc, j = (obj[k] for k in ("verdict", "first_step", "first_rc", "evidence_step"))
        if not isinstance(obj["reason"], str) or not obj["reason"].strip():
            raise ValueError("缺少文字依据")
        if v == "不合规":
            if not _integer(i, board.n_cells) or not _integer(j, board.n_cells):
                raise ValueError("首违步或证据步超出范围")
            if not (isinstance(rc, list) and len(rc) == 2 and
                    _integer(rc[0], rows) and _integer(rc[1], cols)):
                raise ValueError("行列越界")
        elif v not in ("合规", "待核对") or any(x is not None for x in (i, rc, j)):
            raise ValueError("结论和定位字段不一致")
        return obj
    if task == "restore" and pilot:
        cells = obj.get("cells")
        keys = [f"({x},{y})" for x, y in board.all_coords()]
        if set(obj) != {"cells"} or not isinstance(cells, dict) or list(cells) != keys:
            raise ValueError("cells 必须完整且按模板逐行排列")
        vals = list(cells.values())
        grid = [vals[i:i+cols] for i in range(0, len(vals), cols)]
    else:
        expected = {"grid"} if task == "zone" else {"rows", "cols", "grid"}
        if set(obj) != expected:
            raise ValueError("表格字段不匹配")
        if task == "restore":
            rows, cols = obj["rows"], obj["cols"]
            if not (_integer(rows, board.n_cells) and _integer(cols, board.n_cells)
                    and rows * cols == board.n_cells):
                raise ValueError("声明尺寸与记录总数不符")
        grid = obj["grid"]
    if not isinstance(grid, list) or len(grid) != rows or any(
            not isinstance(r, list) or len(r) != cols for r in grid):
        raise ValueError("表格行列数不符")
    flat = [x for row in grid for x in row]
    if not all(_integer(x, board.n_cells) for x in flat):
        raise ValueError("表格要求正整数")
    if task == "restore" and sorted(flat) != list(range(1, board.n_cells + 1)):
        raise ValueError("步号必须恰为 1 到记录总数的排列")
    return grid


def training_rows(data):
    """Generate each distinct zone question once. No pilot or test labels in SFT."""
    split = data["split"]
    if split not in ("train", "val"):
        raise ValueError("禁止将评测题转换为训练文件")
    result = {"restore": [], "zone": [], "judge": []}

    def add(task, key, prompt, target, shape):
        encoded = compact(target)
        # A training target must be consumable by the exact evaluation contract.
        parsed = parse(encoded, task, shape)
        if parsed != (target if task == "judge" else target["grid"]):
            raise ValueError(f"训练与推理格式不一致。{key}")
        result[task].append(dict(id=key, task=task, prompt=prompt, target=encoded))

    for name, z in data["zones"].items():
        text = TEXT[z["rule"]][split][z["wording"]]
        add("zone", name, zone_prompt(z["shape"], text), target_grid(z["grid"], zone=True), z["shape"])
    for case in data["cases"]:
        add("restore", case["id"], restore_prompt(case["coords"], False), target_grid(case["grid"]), case["shape"])
        for q in case["tasks"]:
            prompt = judge_prompt(case["grid"], data["zones"][q["zone"]]["grid"])
            add("judge", q["id"], prompt, q["expected"], case["shape"])
    result["joint"] = sum(result.values(), [])
    for rows in result.values():
        random.Random(data["seed"]).shuffle(rows)
    return result
