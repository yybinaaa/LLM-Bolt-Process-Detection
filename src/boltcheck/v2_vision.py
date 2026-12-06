"""Optional Ultralytics adapter for a single reference image."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from boltcheck.v2 import Board


def detect_reference(
    image: Path, weights: Path, *, board: Board | None = None, confidence: float = 0.25,
    class_ids: list[int] | None = None, device: str | None = None,
) -> dict:
    if not image.is_file() or not weights.is_file():
        raise ValueError("参考图和检测权重必须是已存在的本地文件")
    if not 0 < confidence <= 1 or any(i < 0 for i in class_ids or ()):
        raise ValueError("confidence 必须在 (0, 1]，class-id 必须非负")
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("参考图检测需要额外安装 ultralytics") from exc

    model = YOLO(str(weights), task="detect")
    result, = model.predict(source=str(image), conf=confidence, classes=class_ids, device=device, verbose=False)
    boxes = result.boxes
    detections = []
    if boxes is not None:
        for box, score, class_id in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist(), strict=True):
            x1, y1, x2, y2 = box
            detections.append({"class_id": int(class_id), "confidence": score, "box": box,
                               "position": [(x1 + x2) / 2, (y1 + y2) / 2]})
    height, width = result.orig_shape
    output = {"image": str(image), "weights": str(weights), "width": int(width), "height": int(height),
              "detections": detections}
    if board is not None:
        found = defaultdict(list)
        unmatched = []
        for i, item in enumerate(detections):
            site, issue = board.match(tuple(item["position"]))
            if site is None:
                unmatched.append({"detection_index": i, "reason": issue})
            else:
                found[site.bolt_id].append(i)
        output["association"] = {
            "coordinate_system": board.coordinate_system,
            "matched": {bolt_id: indices[0] for bolt_id, indices in found.items() if len(indices) == 1},
            "duplicate_candidates": {bolt_id: indices for bolt_id, indices in found.items() if len(indices) > 1},
            "missing_bolt_ids": sorted(board.sites.keys() - found.keys()),
            "unmatched": unmatched,
        }
    return output
