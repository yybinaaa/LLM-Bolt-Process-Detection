"""Run only the three follow-ups against the original 1.7B pilot."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from boltcheck.stages.followup import FollowUp, TRIALS
from boltcheck.stages.followup_report import write_followup
from boltcheck.stages.local import LocalQwen

WORK = ROOT / "runs" / "three_stage"


def main():
    parser = argparse.ArgumentParser(description="1.7B 补充实验。quick 共 8 题，all 共 30 题，自动续跑。")
    parser.add_argument("action", choices=("check", "quick", *TRIALS, "all", "report"))
    parser.add_argument("--baseline", type=Path, default=WORK / "pilot-1.7b-pipeline-baseline",
                        help="已完成并校验通过的首轮目录")
    parser.add_argument("--weights-root", type=Path, default=Path.cwd(),
                        help="含 runs/lora/adapter_pipeline_1.7b 的项目根目录")
    parser.add_argument("--tag", default="v1", help="补充实验结果标签")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,39}", args.tag):
        parser.error("标签请使用小写英文、数字、短横线或下划线，以字母或数字开头")
    exp = FollowUp(args.baseline, WORK / ("followup-1.7b-" + args.tag))
    if args.action == "report":
        write_followup(exp)
        return
    trials = [args.action] if args.action in TRIALS else list(TRIALS)
    for profile in ("base", "pipeline"):
        group = [name for name in trials if TRIALS[name].profile == profile]
        if not group:
            continue
        backend = LocalQwen(args.weights_root.resolve(), "1.7b", profile, "v1")
        exp.verify_model(backend, profile)
        print(f"基线与环境一致  {profile}  {backend.config['model']}  {backend.config['gpu']}", flush=True)
        if args.action != "check":
            for name in group:
                exp.run(name, backend, quick=args.action == "quick")
        del backend
    if args.action == "check":
        print("预检通过，未执行模型推理。")
        return
    report = write_followup(exp)
    if args.action == "all" and not report["complete"]:
        parser.error("仍有计划题未运行，请核验记录")


if __name__ == "__main__":
    main()
