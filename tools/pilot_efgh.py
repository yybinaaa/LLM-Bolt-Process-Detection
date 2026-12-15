"""Run E/F/G/H offline, or score saved calls without importing model libraries."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from boltcheck.stages.ad_control import ADControl
from boltcheck.stages.efgh import EFGHRun, TASKS, TITLES
from boltcheck.stages.efgh_report import results, write_report
from boltcheck.stages.local import LocalQwen
from boltcheck.stages.probes import ProbeRun

WORK = ROOT / "runs" / "three_stage"


def main():
    p = argparse.ArgumentParser(description="基础模型 E/F/G/H 同题对照。quick 6 题，all 72 题，逐题续跑。")
    p.add_argument("action", type=str.lower, choices=("plan", "check", "quick", *TASKS, "all", "report"))
    p.add_argument("--baseline", type=Path, default=WORK / "pilot-1.7b-pipeline-baseline")
    p.add_argument("--probes", type=Path, default=WORK / "probes-1.7b-v1")
    p.add_argument("--reference", type=Path, default=WORK / "base-ad-1.7b-v1")
    p.add_argument("--tag", default="v1", help="仅指定本轮输出标签")
    args = p.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,39}", args.tag):
        p.error("标签仅限小写字母、数字、短横线和下划线，以字母或数字开头")
    previous = ProbeRun(args.baseline, args.probes)
    reference = ADControl(previous, args.reference)
    exp = EFGHRun(reference, WORK / ("base-efgh-1.7b-" + args.tag))
    info, _ = results(exp)
    for s, r in info["stages"].items():
        print(f"{s.upper()} {TITLES[s]}  {r['calls']}/{r['total']}  对照 {r['reference'].upper()}")
    print(f"待运行 {info['pending']} 题。G 的 24 个前缀已逐题核对，"
          f"其中 {info['stages']['g']['constant']} 个前缀只有一个批次。", flush=True)
    if args.action == "plan":
        return
    if args.action == "report":
        if not (exp.root / "manifest.json").is_file():
            p.error("本标签尚未开始，请用 plan 查看计划。")
        write_report(exp)
    else:
        backend = LocalQwen(ROOT, "1.7b", "base", "v1", trace_tokens=True)
        exp.verify_model(backend, exp.profile)
        if args.action == "check":
            print("已核验历史记录、本地基础模型和解码配置。未推理。")
            return
        stages = (args.action,) if args.action in TASKS else tuple(TASKS)
        for stage in stages:
            exp.run(stage, backend, quick=args.action == "quick")
            info = write_report(exp)
        if args.action == "all" and not info["complete"]:
            p.error("仍有题目未完成，请检查逐题记录")
    print((exp.root / "report.md").read_text(encoding="utf8"))
    print(exp.root / "report.md")


if __name__ == "__main__":
    main()
