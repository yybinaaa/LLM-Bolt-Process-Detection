"""Run the paired R/S experiment against a completed O/P/Q baseline."""
from __future__ import annotations

import argparse
import gc
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from boltcheck.stages.local import LocalQwen
from boltcheck.stages.location import SIZES
from boltcheck.stages.rs import RsSuite
from boltcheck.stages.rs_report import load_baseline, results, write_report

WORK = ROOT / "runs" / "three_stage"


def progress(report):
    for size, model in report["models"].items():
        r, s = (model["methods"][m] for m in ("r", "s"))
        print(f"{size}  R {r['done']}/72  S {s['done']}/72  已调用 {model['calls']} 次")
    print(f"complete={report['complete']} done={report['done']}/{report['planned']} "
          f"pending={report['pending']} paired={report['paired']} calls={report['calls']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="同题 R/S 合规二分，4B 主测、1.7B 对照。")
    parser.add_argument("action", choices=("plan", "check", "quick", "all", "report"))
    parser.add_argument("--size", choices=("both", *SIZES), default="both")
    parser.add_argument("--baseline", type=Path, default=WORK / "base-opq-v1")
    parser.add_argument("--tag", default="v1")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,39}", args.tag):
        parser.error("标签限小写字母、数字、短横线和下划线")
    suite = RsSuite(WORK / f"base-rs-{args.tag}")
    baseline = load_baseline(args.baseline, suite)
    report, _, _ = results(suite, baseline)
    progress(report)
    if args.action == "plan":
        return
    if args.action == "report":
        if not report["calls"]:
            parser.error("找不到已保存的回答")
        report = write_report(suite, baseline)
    else:
        sizes = SIZES if args.size == "both" else (args.size,)
        for size in sizes:
            backend = LocalQwen(ROOT, size, "base", "v1", trace_tokens=True)
            try:
                if backend.config != baseline.configs[size]:
                    raise ValueError(f"{size} 当前模型或运行环境与 6001 的 P 清单不同")
                run = suite.runs[size]
                run.verify_model(backend, "base")
                suite.verify_pair()
                print(f"已核验 {size} 与 P 使用同一基础配置，LoRA 为空。", flush=True)
                if args.action != "check":
                    run.run_pair(backend, quick=args.action == "quick")
                    report = write_report(suite, baseline)
            finally:
                del backend
                gc.collect()
        if args.action == "check":
            print("预检通过，未执行推理。")
            return
        if args.action == "all" and any(report["models"][s]["done"] != 144 for s in sizes):
            parser.error("所选模型还有未完成题")
    progress(report)
    print(suite.root / "report.md")


if __name__ == "__main__":
    main()
