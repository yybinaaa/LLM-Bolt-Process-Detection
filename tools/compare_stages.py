"""Read-only comparison of a completed three-stage run with the current implementation."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from boltcheck.stages.replay import compare


def main():
    parser = argparse.ArgumentParser(description="只读重放本地三阶段原始输出，核对解析、逐题评分和汇总。")
    parser.add_argument("source", type=Path, help="原始实验目录，内含 manifest.json 和已完成的 report.json")
    args = parser.parse_args()
    try:
        result = compare(args.source)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
