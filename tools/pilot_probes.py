"""Run independent A/B/C/D probes, or inspect progress entirely offline."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from boltcheck.stages.local import LocalQwen
from boltcheck.stages.probes import LIMITS, ProbeRun
from boltcheck.stages.probe_report import results, write_report

WORK = ROOT / "runs" / "three_stage"


def main():
    p = argparse.ArgumentParser(description="四项能力测试。quick 7 题，all 84 题，逐题续跑。")
    p.add_argument("action", type=str.lower, choices=("plan", "check", "quick", *LIMITS, "all", "report"))
    p.add_argument("--baseline", type=Path, default=WORK / "pilot-1.7b-pipeline-baseline")
    p.add_argument("--weights-root", type=Path, default=Path.cwd(), help="原项目根目录，仅读取适配器")
    p.add_argument("--tag", default="v1")
    args = p.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,39}", args.tag):
        p.error("请使用小写英文字母、数字、短横线或下划线，以字母或数字开头")
    exp = ProbeRun(args.baseline, WORK / ("probes-1.7b-" + args.tag))
    info, _ = results(exp)
    print("  ".join(f"{s.upper()} {v['calls']}/{v['total']}" for s, v in info["stages"].items()))
    if args.action == "plan":
        print(f"待运行 {info['pending']} 题。D 有 {info['stages']['d']['unique']} 个不同输入。")
        return
    if args.action == "report":
        if not (exp.root / "manifest.json").exists():
            p.error("本标签尚未开始，请用 plan 查看题量。")
        write_report(exp)
        return
    backend = LocalQwen(args.weights_root.resolve(), "1.7b", "pipeline", "v1")
    exp.verify_model(backend, "pipeline")
    print("已核验首轮记录、模型、LoRA 和解码配置。", flush=True)
    if args.action == "check":
        print("预检完成，未执行模型推理。")
        return
    stages = (args.action,) if args.action in LIMITS else tuple(LIMITS)
    for stage in stages:
        exp.run(stage, backend, quick=args.action == "quick")
        report = write_report(exp)
    if args.action == "all" and not report["complete"]:
        p.error("存在未完成的测试题，请检查输出目录")


if __name__ == "__main__":
    main()
