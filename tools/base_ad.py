"""Run paired 1.7B A/D probes against the archived LoRA answers, offline."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from boltcheck.stages.ad_control import ADControl, results, write_report
from boltcheck.stages.local import LocalQwen
from boltcheck.stages.probes import ProbeRun

WORK = ROOT / "runs" / "three_stage"


def main():
    p = argparse.ArgumentParser(description="1.7B 基础模型 A、D 同题对照。另可单独复测两道 LoRA。")
    p.add_argument("action", type=str.lower, choices=("plan", "check", "quick", "a", "d", "all",
                                                     "report", "trace-lora", "trace-report"))
    p.add_argument("--baseline", type=Path, default=WORK / "pilot-1.7b-pipeline-baseline")
    p.add_argument("--reference", type=Path, default=WORK / "probes-1.7b-v1")
    p.add_argument("--weights-root", type=Path, default=Path.cwd(), help="原工程目录，仅 LoRA 复测读取适配器")
    p.add_argument("--tag", default="v1", help="本轮的输出标签，不影响原始对照目录")
    args = p.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,39}", args.tag):
        p.error("标签须以小写字母或数字开头，只允许小写字母、数字、短横线和下划线")
    trace_lora = args.action in ("trace-lora", "trace-report")
    root = WORK / (("ad-lora-trace-1.7b-" if trace_lora else "base-ad-1.7b-") + args.tag)
    reference = ProbeRun(args.baseline, args.reference)
    exp = ADControl(reference, root, trace_lora=trace_lora)
    info, _ = results(exp)
    print(f"Qwen3-1.7B {exp.profile}  " + "  ".join(
        f"{s.upper()} {g['current']['calls']}/{g['current']['total']}" for s, g in info["stages"].items()))
    print(f"待运行 {info['pending']} 题。D 有 {info['stages']['d']['current']['unique']} 个不同输入。")
    if args.action == "plan":
        for stage, group in info["stages"].items():
            r = group["lora"]
            print(f"原 LoRA {stage.upper()} 严格全对 {r['exact']}/{r['total']}，空文本 {r['empty_text']} 题。")
        return
    if args.action in ("report", "trace-report"):
        if not (exp.root / "manifest.json").is_file():
            p.error("本标签尚未开始，请先运行对应实验。")
        write_report(exp)
        return
    backend = LocalQwen(args.weights_root.resolve(), "1.7b", exp.profile, "v1", trace_tokens=True)
    exp.verify_model(backend, exp.profile)
    if args.action == "check":
        print("已核验首轮、原 LoRA 逐题记录及基础模型配置。未执行推理。")
        return
    stages = (args.action,) if args.action in ("a", "d") else tuple(exp.selected)
    for stage in stages:
        exp.run(stage, backend, quick=args.action == "quick")
        report = write_report(exp)
    if args.action in ("all", "trace-lora") and not report["complete"]:
        p.error("仍有未完成题，请检查逐题记录。")


if __name__ == "__main__":
    main()
