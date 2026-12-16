"""Offline Qwen I/J/K trials. Plan and report remain CPU-only."""
from __future__ import annotations

import argparse
import gc
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from boltcheck.stages.ijk import BUDGETS, SIZES, IJKSuite, load_reference
from boltcheck.stages.ijk_report import results, write_report
from boltcheck.stages.local import LocalQwen

WORK = ROOT / "runs" / "three_stage"


def _preflight(suite, size):
    backend = LocalQwen(ROOT, size, "base", "v1", trace_tokens=True)
    suite.runs[size].verify_model(backend, "base")
    print(f"已核验 {backend.config['model']}，未加载 LoRA。", flush=True)
    return backend


def main():
    p = argparse.ArgumentParser(description="I/J/K 两款模型各 52 题，共 104 次调用，逐题续跑。")
    p.add_argument("action", type=str.lower, choices=("plan", "check", "quick", *BUDGETS, "all", "report"))
    p.add_argument("--size", type=str.lower, choices=("both", *SIZES), default="both", help="选择要运行的模型")
    p.add_argument("--archive-root", type=Path, default=WORK, help="存放前四轮实验的 runs/three_stage")
    p.add_argument("--tag", default="v1")
    args = p.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,39}", args.tag):
        p.error("标签仅限小写字母、数字、短横线和下划线，以字母或数字开头")
    suite = IJKSuite(load_reference(args.archive_root), WORK / ("base-ijk-" + args.tag))
    info, _, _ = results(suite)
    for size, model in info["models"].items():
        progress = "  ".join(f"{s.upper()} {r['calls']}/{r['total']}" for s, r in model["stages"].items())
        print(f"{model['model']}  {progress}")
    print(f"两模型合计待运行 {info['pending']} 题，已配对 {info['paired']}/52。", flush=True)
    if args.action == "plan":
        return
    if args.action == "report":
        if not any((run.root / "manifest.json").exists() for run in suite.runs.values()):
            p.error("当前标签尚未运行，请用 plan 查看计划。")
        write_report(suite)
    else:
        sizes = SIZES if args.size == "both" else (args.size,)
        # Preflight both configurations. LocalQwen loads weights lazily on the first question.
        backends = {size: _preflight(suite, size) for size in sizes}
        if args.action == "check":
            print("预检完成，未执行模型推理。")
            return
        stages = (args.action,) if args.action in BUDGETS else tuple(BUDGETS)
        for size in sizes:
            run = suite.runs[size]
            backend = backends.pop(size)
            try:
                for s in stages:
                    run.run(s, backend, quick=args.action == "quick")
                    info = write_report(suite)
            finally:
                del backend
                gc.collect()
        if args.action == "all" and any(info["models"][s]["calls"] != info["models"][s]["planned"] for s in sizes):
            p.error("所选模型仍有未完成题目。")
    print((suite.root / "report.md").read_text(encoding="utf8"))
    print(suite.root / "report.md")


if __name__ == "__main__":
    main()
