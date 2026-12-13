"""Project-local entry point. See docs/DEEPSEEK_RUNBOOK.md for the PowerShell commands."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from boltcheck.stages.cases import datasets
from boltcheck.stages.local import LocalQwen, MODELS
from boltcheck.stages.protocol import EXTRA, STEPS, compact, training_rows
from boltcheck.stages.report import write_report
from boltcheck.stages.runner import execute, manifest, prepare, read_records, save

WORK = ROOT / "runs" / "three_stage"
DATA = WORK / "data" / "v1"
ACTIONS = ("check", "prepare", "smoke", *STEPS, "all", "report", *EXTRA, "diagnose", "sft", "train")


def label(value):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,39}", value):
        raise argparse.ArgumentTypeError("版本名请用小写英文、数字、下划线和短横线，以字母或数字开头")
    return value


def export_sft(splits):
    for name in ("train", "val"):
        for task, rows in training_rows(splits[name]).items():
            path = DATA / f"{task}_{name}.jsonl"
            save(path, "".join(compact(r) + "\n" for r in rows), immutable=True)
            print(f"{path.name}  {len(rows)} 条")
    print(DATA)


def train(args):
    """Only reachable through the explicit train action. Keep old adapters untouched."""
    base = WORK / "adapters" / f"{args.size}-{args.weights}"
    out, checkpoints = base / args.task, base / f"checkpoints_{args.task}"
    if out.exists():
        raise ValueError(f"已存在输出，请核对后换用新的 --weights。{out}")
    cmd = [sys.executable, "-B", "-X", "utf8", "-u", str(ROOT / "tools" / "lora" / "train.py"),
           "--model", MODELS[args.size], "--data", str(DATA / f"{args.task}_train.jsonl"),
           "--val-data", str(DATA / f"{args.task}_val.jsonl"), "--max-len", "2048",
           "--epochs", "3", "--out", str(out)]
    if args.resume:
        saved = [p for p in checkpoints.glob("checkpoint-*") if (p / "trainer_state.json").is_file()]
        if not saved:
            raise ValueError(f"没有可续训的检查点。{checkpoints}")
        latest = max(saved, key=lambda p: int(p.name.split("-")[-1]))
        cmd += ["--resume-from-checkpoint", str(latest)]
    elif checkpoints.exists():
        raise ValueError(f"已有检查点目录，请加 --resume 续训或换用新的 --weights。{checkpoints}")
    print(subprocess.list2cmdline(cmd), flush=True)
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               HF_HUB_DISABLE_TELEMETRY="1")
    subprocess.run(cmd, env=env, cwd=ROOT, check=True)


def load_options(path: Path):
    if sys.version_info >= (3, 11):
        import tomllib
    else:
        import tomli as tomllib

    with path.open("rb") as stream:
        options = tomllib.load(stream)
    allowed = {"suite", "profile", "size", "tag", "weights"}
    flags = []
    for key, value in options.items():
        if key not in allowed or not isinstance(value, str):
            raise ValueError(f"不支持的配置键或值类型。{key}")
        flags.append(f"--{key}={value}")
    return flags


def parse_args(argv):
    config = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    config.add_argument("--config", type=Path, help="实验 TOML 文件，命令行同名参数优先")
    known, _ = config.parse_known_args(argv)
    try:
        flags = load_options(known.config) if known.config else []
    except (ValueError, OSError) as exc:
        config.error(str(exc))
    p = argparse.ArgumentParser(parents=[config], allow_abbrev=False, description="三阶段螺栓坐标实验。all 只评测主试验，训练必须单独指定 train 和 --task。")
    p.add_argument("action", choices=ACTIONS)
    p.add_argument("--suite", choices=("pilot", "val", "test"), default="pilot")
    p.add_argument("--size", choices=MODELS, default="1.7b")
    p.add_argument("--profile", choices=("pipeline", "base", "joint", "split"), default="pipeline",
                   help="历史第 5 组 LoRA、无 LoRA、统一新 LoRA、分阶段新 LoRA")
    p.add_argument("--tag", type=label, default="v1", help="评测结果版本号")
    p.add_argument("--weights", type=label, default="v1", help="新训练的权重版本号")
    p.add_argument("--task", choices=("joint", "restore", "zone", "judge"), help="仅 train 使用")
    p.add_argument("--resume", action="store_true", help="仅 train 使用，从最新检查点续训")
    p.add_argument("--weights-root", type=Path, default=ROOT,
                   help="只读加载另一个项目目录下的 runs 权重，输出仍写入本工作树")
    args = p.parse_args(flags + list(argv))
    if args.action == "train" and not args.task:
        p.error("train 必须显式指定 --task")
    if args.action != "train" and (args.task or args.resume):
        p.error("--task 和 --resume 仅供 train 使用，评测自动续跑")
    if args.size == "0.6b" and args.profile == "pipeline" and args.action not in ("sft", "train", "prepare"):
        p.error("0.6B 没有第 5 组 LoRA。基础模型请加 --profile base")
    return args


def main():
    args = parse_args(sys.argv[1:])
    splits = datasets()
    if args.action in ("sft", "train"):
        export_sft(splits)
        if args.action == "train":
            train(args)
        return
    data = splits[args.suite]
    if args.action == "prepare":
        prepare(data, DATA)
        return
    profile = args.profile
    if profile in ("joint", "split"):
        profile += "-" + args.weights
    run = WORK / f"{args.suite}-{args.size}-{profile}-{args.tag}"
    if args.action == "report":
        path = run / "manifest.json"
        if not path.exists():
            raise SystemExit(f"找不到已有运行。请先运行 smoke 或 all，或检查参数。{run}")
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved != manifest(data, saved["config"]):
            raise SystemExit("数据或提示词版本已变化，无法合并报告。请保留原结果。")
        records = read_records(data, run)
    else:
        backend = LocalQwen(args.weights_root.resolve(), args.size, args.profile, args.weights)
        print(f"本地预检通过  {backend.config['model']}  {args.profile}  {backend.config['gpu']}")
        if args.action == "check":
            print(json.dumps(backend.config, ensure_ascii=False, indent=2))
            print("未载入模型权重，未开始推理。")
            return
        prepare(data, DATA)
        records = execute(data, run, backend.config, backend, args.action)
    write_report(data, records, run)


if __name__ == "__main__":
    main()
