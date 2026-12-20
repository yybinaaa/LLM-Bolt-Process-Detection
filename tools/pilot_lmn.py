"""Offline L/M/N first-violation localization. No previous run directories required."""
from __future__ import annotations

import argparse
import gc
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from boltcheck.stages.local import LocalQwen
from boltcheck.stages.location import METHODS, SIZES, LocationSuite
from boltcheck.stages.location_report import results, write_report

WORK = ROOT / "runs" / "three_stage"


def _preflight(suite, size):
    backend = LocalQwen(ROOT, size, "base", "v1", trace_tokens=True)
    suite.runs[size].verify_model(backend, "base")
    print(f"已核验 {backend.config['model']}，未加载 LoRA。", flush=True)
    return backend


def main():
    p = argparse.ArgumentParser(description="首违定位。4B 主测，1.7B 同题对照。")
    p.add_argument("action", type=str.lower, choices=("plan", "check", "quick", *METHODS, "all", "report"))
    p.add_argument("--size", type=str.lower, choices=("both", *SIZES), default="both")
    p.add_argument("--tag", default="v1")
    args = p.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,39}", args.tag):
        p.error("请用小写字母或数字开头，限小写字母、数字、短横线和下划线")
    suite = LocationSuite(WORK / ("base-lmn-" + args.tag))
    info, _, _ = results(suite)
    for m in info["models"].values():
        progress = "  ".join(f"{s.upper()} {r['done']}/{r['total']}" for s, r in m["methods"].items())
        print(f"{m['model']}  {progress}  已调用 {m['calls']} 次")
    print(f"共 48 条序列，24 条违规。两模型合计还需完成 {info['pending']} 个方法结果。"
          "M 的追问次数由模型决定。", flush=True)
    if args.action == "plan":
        return
    if args.action == "report":
        if not info["calls"]:
            p.error("当前标签尚无回答，请使用 plan")
        write_report(suite)
    else:
        sizes = SIZES if args.size == "both" else (args.size,)
        backends = {size: _preflight(suite, size) for size in sizes}
        suite.verify_pair()
        if args.action == "check":
            print("预检通过，未执行模型推理。")
            return
        methods = (args.action,) if args.action in METHODS else METHODS
        for size in sizes:
            run = suite.runs[size]
            backend = backends.pop(size)
            try:
                for method in methods:
                    run.run(method, backend, quick=args.action == "quick")
                    info = write_report(suite)
            finally:
                del backend
                gc.collect()
        if args.action != "quick" and any(info["models"][s]["methods"][m]["pending"]
                                          for s in sizes for m in methods):
            p.error("所选方法还有未完成的题目，请核对逐题记录")
    print((suite.root / "report.md").read_text(encoding="utf8"))
    print(suite.root / "report.md")


if __name__ == "__main__":
    main()
