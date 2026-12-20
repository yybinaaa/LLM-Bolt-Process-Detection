"""Run O/P/Q offline, primary model first. No archived predictions needed."""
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
from boltcheck.stages.opq import METHODS, OpqSuite
from boltcheck.stages.opq_report import results, write_report

WORK = ROOT / "runs" / "three_stage"


def main():
    parser = argparse.ArgumentParser(description="4B 主测、1.7B 对照。O 候选、P 二分、Q 区间。")
    parser.add_argument("action", type=str.lower, choices=("plan", "check", "quick", *METHODS, "all", "report"))
    parser.add_argument("--size", type=str.lower, choices=("both", *SIZES), default="both")
    parser.add_argument("--tag", default="v1")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,39}", args.tag):
        parser.error("标签限小写字母、数字、短横线和下划线，以字母或数字开头")
    suite = OpqSuite(WORK / ("base-opq-" + args.tag))
    info, _, _ = results(suite)
    for model in info["models"].values():
        progress = "  ".join(f"{m.upper()} {r['done']}/{r['total']}" for m, r in model["methods"].items())
        print(f"{model['model']}  {progress}  已调用 {model['calls']} 次")
    print(f"共 72 条序列，36 条违规。两模型待完成 {info['pending']} 个结果。"
          "每条首问判违规的序列最多增加 6 次二分调用。", flush=True)
    if args.action == "plan":
        return
    if args.action == "report":
        if not info["calls"]:
            parser.error("未找到回答，请先运行 plan 检查标签")
        info = write_report(suite)
    else:
        sizes = SIZES if args.size == "both" else (args.size,)
        backends = {}
        for size in sizes:
            backends[size] = LocalQwen(ROOT, size, "base", "v1", trace_tokens=True)
            suite.runs[size].verify_model(backends[size], "base")
            print(f"已核验 {backends[size].config['model']}，未加载 LoRA。", flush=True)
        suite.verify_pair()
        if args.action == "check":
            print("预检通过，未执行推理。")
            return
        methods = (args.action,) if args.action in METHODS else METHODS
        for size in sizes:
            backend = backends.pop(size)
            try:
                for method in methods:
                    suite.runs[size].run(method, backend, quick=args.action == "quick")
                    info = write_report(suite)
            finally:
                del backend
                gc.collect()
        if args.action != "quick" and any(info["models"][s]["methods"][m]["pending"]
                                          for s in sizes for m in methods):
            parser.error("选定的实验仍有未完成题")
    print((suite.root / "report.md").read_text(encoding="utf8").split("程序对照使用")[0])
    print(f"complete={info['complete']} pending={info['pending']} calls={info['calls']}")
    print(suite.root / "report.md")


if __name__ == "__main__":
    main()
