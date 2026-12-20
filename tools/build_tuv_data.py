"""Freeze the independent T/U/V benchmark and, optionally, derive exposures."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from boltcheck.stages.tuv_train_data import freeze_ledger, freeze_training


def main():
    p = argparse.ArgumentParser(description="冻结 T/U/V 序列及切分，核验标注与去重。")
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "three_stage" / "tuv-v1" / "data")
    p.add_argument("--derive-training", action="store_true")
    args = p.parse_args()
    splits, summary = freeze_ledger(args.out)
    print(json.dumps(summary, ensure_ascii=False))
    if args.derive_training:
        training = freeze_training(args.out, splits, summary)
        print(json.dumps(training, ensure_ascii=False))


if __name__ == "__main__":
    main()
