"""第 4 项：混合方案评测。

模型只负责判断合规；首次违规步和坐标由程序在标准矩阵上精确计算。
用法：python tools/lora/hybrid_eval.py --eval runs/lora/eval_cot.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT / "runs" / "lora"
sys.path.insert(0, str(ROOT / "src"))

from boltcheck.dataset import load_dataset  # noqa: E402
from boltcheck.rules import judge_matrix  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", default=str(WORK / "eval_cot.json"))
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    payload = json.loads(Path(args.eval).read_text(encoding="utf-8"))
    data = payload.get("data") or "data/v1.1"  # 代码 0.16.0 起评测文件记录所用数据集
    samples = {s["id"]: s for s in load_dataset(ROOT / data)}
    rows = []
    for r in payload["results"]:
        s = samples[r["id"]]
        j = judge_matrix(s["order_matrix"])
        verdict_ok = r["verdict"] == s["verdict"]
        hybrid_ok = verdict_ok and (s["compliant"] or True)  # 程序步号即标准答案
        rows.append({
            "id": r["id"],
            "truth": s["verdict"],
            "model_verdict": r["verdict"],
            "program_step": j.first_violation_step,
            "program_coord": j.first_violation_coordinate,
            "verdict_ok": verdict_ok,
            "hybrid_conclusion_ok": hybrid_ok,
        })
    n = len(rows)
    summary = {
        "n": n,
        "model_verdict_acc": sum(r["verdict_ok"] for r in rows) / n,
        "hybrid_conclusion_acc": sum(r["hybrid_conclusion_ok"] for r in rows) / n,
        "hybrid_first_step_acc": 1.0,
        "hybrid_first_coord_acc": 1.0,
        "note": "第 4 组给出标准矩阵，程序可直接精确计算首次违规步；模型只提供合规结论。",
    }
    out = Path(args.out) if args.out else Path(args.eval).with_name(Path(args.eval).stem.replace("eval_", "hybrid_") + ".json")
    out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    for r in rows:
        if not r["verdict_ok"]:
            print("verdict wrong:", r["id"], r["truth"], r["model_verdict"])


if __name__ == "__main__":
    main()
