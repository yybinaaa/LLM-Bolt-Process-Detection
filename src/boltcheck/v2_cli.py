"""Command-line entry points for the V2 prototype."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

from boltcheck.dataset import dataset_sha256, dumps_jsonl, load_dataset
from boltcheck.v2 import Board, Event, judge_events
from boltcheck.v2_extract import benchmark, extract_event, parse_cases, parse_records, training_rows


def _write(text: str, out: Path | None) -> None:
    if out is None:
        sys.stdout.write(text)
    else:
        try:
            with out.open("x", encoding="utf-8", newline="\n") as destination:
                destination.write(text)
        except FileExistsError as exc:
            raise ValueError(f"输出文件已存在：{out}") from exc


def _write_json(data: dict, out: Path | None) -> None:
    _write(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", out)


def _board(path: Path) -> Board:
    return Board.from_json(json.loads(path.read_text(encoding="utf-8")))


def _backend(args):
    from boltcheck.runner import resolve_backend

    if args.out is not None and args.out.exists():
        raise ValueError(f"输出文件已存在：{args.out}")
    backend, info = resolve_backend("openai", args.models_config, args.model, args.profile)
    if backend.structured:
        raise ValueError("V2 事件提取请使用 v2-extract 或其他不附加 V1 JSON Schema 的配置")
    backend.check()
    return backend, info


def _judge(args) -> int:
    result = judge_events(_board(args.board), map(Event.from_json, load_dataset(args.events)), closed=args.closed)
    _write_json(result, args.out)
    return 0


def _extract(args) -> int:
    records = parse_records(load_dataset(args.records))
    backend, _ = _backend(args)
    rows = []
    for record in records:
        event, detail = extract_event(backend, record)
        if detail["error"]:
            print(f"记录 {record.id} 待核对：{detail['error']}", file=sys.stderr)
        rows.append(asdict(event))
    _write(dumps_jsonl(rows), args.out)
    return 0


def _benchmark(args) -> int:
    board = _board(args.board)
    cases = parse_cases(load_dataset(args.cases))
    fingerprints = {"board_sha256": dataset_sha256(args.board), "cases_sha256": dataset_sha256(args.cases)}
    backend, info = _backend(args)
    result = benchmark(board, cases, backend, workers=args.workers)
    _write_json({"model": info, **fingerprints, **result}, args.out)
    return 0


def _export_sft(args) -> int:
    _write(dumps_jsonl(training_rows(parse_cases(load_dataset(args.cases)))), args.out)
    return 0


def _detect(args) -> int:
    from boltcheck.v2_vision import detect_reference

    if args.out is not None and args.out.exists():
        raise ValueError(f"输出文件已存在：{args.out}")
    board = _board(args.board) if args.board is not None else None
    result = detect_reference(args.image, args.weights, board=board, confidence=args.confidence,
                              class_ids=args.class_ids, device=args.device)
    _write_json(result, args.out)
    return 0


def register_commands(subparsers) -> None:
    judge = subparsers.add_parser("v2-judge", help="匹配初拧事件并按计划施工组回放判步")
    judge.add_argument("board", type=Path, help="计划安装位 JSON")
    judge.add_argument("events", type=Path, help="标准化事件 JSONL")
    judge.add_argument("--closed", action="store_true", help="采集已结束，缺位按待核对处理")
    judge.set_defaults(func=_judge)

    extract = subparsers.add_parser("v2-extract", help="用指定模型从原始记录提取事件")
    extract.add_argument("records", type=Path, help="含 id 和 text 的记录 JSONL")
    extract.set_defaults(func=_extract)

    bench = subparsers.add_parser("v2-benchmark", help="评测事件提取、端到端判步和耗时")
    bench.add_argument("board", type=Path, help="计划安装位 JSON")
    bench.add_argument("cases", type=Path, help="包含 records 和 truth 的评测 JSONL")
    bench.add_argument("--workers", type=int, default=1, help="并发提取请求数，默认 1（顺序）")
    bench.set_defaults(func=_benchmark)

    sft = subparsers.add_parser("v2-export-sft", help="把标注训练记录转换成 LoRA 训练格式")
    sft.add_argument("cases", type=Path, help="包含 records 和 truth 的独立训练 JSONL")
    sft.set_defaults(func=_export_sft)

    detect = subparsers.add_parser("v2-detect", help="从参考图检测螺栓或孔位候选")
    detect.add_argument("image", type=Path)
    detect.add_argument("--weights", type=Path, required=True, help="已训练的本地 Ultralytics 检测权重")
    detect.add_argument("--board", type=Path, help="可选，使用同一参考图像素坐标的计划安装位 JSON")
    detect.add_argument("--class-id", dest="class_ids", type=int, action="append", help="只保留这些类别，可重复")
    detect.add_argument("--confidence", type=float, default=0.25)
    detect.add_argument("--device", help="检测设备，例如 cpu 或 0")
    detect.set_defaults(func=_detect)

    for command in (extract, bench):
        command.add_argument("--model", required=True, help="configs/models.toml 中的模型名")
        command.add_argument("--models-config", default="configs/models.toml")
        command.add_argument("--profile", default="v2-extract")
    for command in (judge, extract, bench, sft, detect):
        command.add_argument("--out", type=Path, help="新输出文件，默认打印到标准输出")
