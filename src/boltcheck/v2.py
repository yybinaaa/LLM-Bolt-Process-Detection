"""Match observed tightening events and evaluate a planned group order."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import dist, isfinite
from typing import Iterable


OPERATIONS = ("initial_tightening", "other", "unknown")
Point = tuple[float, float]


def required_text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} 必须是非空字符串")
    return value.strip()


def _number(value: object, field: str) -> float:
    if type(value) in (int, float):
        try:
            if isfinite(value):
                return float(value)
        except OverflowError:
            pass
    raise ValueError(f"{field} 必须是有限数值")


def _point(value: object, field: str) -> Point:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{field} 必须是 [x, y]")
    return _number(value[0], field), _number(value[1], field)


@dataclass(frozen=True)
class Site:
    bolt_id: str
    group: str
    position: Point


@dataclass(frozen=True)
class Board:
    coordinate_system: str
    group_order: tuple[str, ...]
    sites: dict[str, Site]
    match_radius: float
    ambiguity_margin: float = 0

    @classmethod
    def from_json(cls, data: dict) -> Board:
        if not isinstance(data, dict):
            raise ValueError("安装位表必须是 JSON 对象")
        coord_system = required_text(data.get("coordinate_system"), "coordinate_system")
        order, rows = data.get("group_order"), data.get("sites")
        if not isinstance(order, list) or not order or not isinstance(rows, list) or not rows:
            raise ValueError("group_order 和 sites 必须是非空数组")
        groups = tuple(required_text(g, "group_order") for g in order)
        if len(groups) != len(set(groups)):
            raise ValueError("group_order 包含重复组名")
        sites = {}
        positions = set()
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("sites 每项必须是 JSON 对象")
            bolt_id = required_text(row.get("id"), "sites.id")
            group = required_text(row.get("group"), "sites.group")
            position = _point(row.get("position"), "sites.position")
            if bolt_id in sites or position in positions:
                raise ValueError(f"安装位 {bolt_id} 的编号或坐标重复")
            sites[bolt_id] = Site(bolt_id, group, position)
            positions.add(position)
        if {site.group for site in sites.values()} != set(groups):
            raise ValueError("group_order 必须恰好列出 sites 涉及的全部组")
        radius = _number(data.get("match_radius"), "match_radius")
        margin = _number(data.get("ambiguity_margin", 0), "ambiguity_margin")
        if radius <= 0 or margin < 0:
            raise ValueError("match_radius 必须大于 0，ambiguity_margin 必须非负")
        return cls(coord_system, groups, sites, radius, margin)

    def match(self, position: Point) -> tuple[Site | None, str | None]:
        distances = sorted((dist(position, site.position), bolt_id) for bolt_id, site in self.sites.items())
        nearest, bolt_id = distances[0]
        if nearest > self.match_radius:
            return None, "out_of_range"
        if len(distances) > 1 and distances[1][0] - nearest <= self.ambiguity_margin:
            return None, "ambiguous_position"
        return self.sites[bolt_id], None


@dataclass(frozen=True)
class Event:
    id: str
    time_ms: int | None
    operation: str
    bolt_id: str | None = None
    position: Point | None = None

    @classmethod
    def from_json(cls, data: dict) -> Event:
        if not isinstance(data, dict):
            raise ValueError("事件必须是 JSON 对象")
        event_id = required_text(data.get("id"), "事件 id")
        time_ms, operation = data.get("time_ms"), data.get("operation")
        if time_ms is not None and (type(time_ms) is not int or time_ms < 0):
            raise ValueError(f"{event_id} 的 time_ms 必须是非负整数或 null")
        if operation not in OPERATIONS:
            raise ValueError(f"{event_id} 的 operation 必须是 {' / '.join(OPERATIONS)}")
        bolt_id = data.get("bolt_id")
        position = data.get("position")
        return cls(event_id, time_ms, operation,
                   required_text(bolt_id, "bolt_id") if bolt_id is not None else None,
                   _point(position, "position") if position is not None else None)


def _match_event(board: Board, event: Event) -> tuple[Site | None, str | None]:
    explicit = board.sites.get(event.bolt_id) if event.bolt_id is not None else None
    if event.bolt_id is not None and explicit is None:
        return None, "unknown_bolt_id"
    if event.position is None:
        return (explicit, None) if explicit is not None else (None, "missing_position")
    nearest, issue = board.match(event.position)
    if issue:
        return None, issue
    if explicit is not None and explicit != nearest:
        return None, "id_position_conflict"
    return nearest, None


def judge_events(board: Board, events: Iterable[Event], *, closed: bool = False) -> dict:
    """Replay a snapshot. Uncertain records stop confirmation of later first violations."""
    unique: dict[str, Event] = {}
    for event in events:
        previous = unique.setdefault(event.id, event)
        if previous != event:
            raise ValueError(f"事件 {event.id} 的重复记录内容冲突")

    candidates = [event for event in unique.values() if event.operation != "other"]
    times = Counter(event.time_ms for event in candidates)
    ordered = sorted(candidates, key=lambda event: (event.time_ms is None, event.time_ms, event.id))
    remaining = {group: set() for group in board.group_order}
    for site in board.sites.values():
        remaining[site.group].add(site.bolt_id)
    group_index = {group: i for i, group in enumerate(board.group_order)}

    first_violation = None
    review = []
    trace = []
    missing_time = None in times
    blocked = missing_time
    for ordinal, event in enumerate(ordered, start=1):
        step = ordinal if not missing_time and times[event.time_ms] == 1 else None
        site, match_issue = _match_event(board, event)
        issue = match_issue
        if event.time_ms is None:
            issue = "missing_time"
        elif times[event.time_ms] > 1:
            issue = "same_time"
        elif event.operation == "unknown":
            issue = "unknown_operation"

        row = {"event_id": event.id, "time_ms": event.time_ms, "step": step,
               "bolt_id": site.bolt_id if site else None, "group": site.group if site else None}
        if issue:
            row.update(status="needs_review", reason=issue)
            review.append(event.id)
            blocked = True
        elif blocked:
            row.update(status="pending", reason="earlier_event_uncertain")
        elif site.bolt_id not in remaining[site.group]:
            row.update(status="repeat")
        else:
            prior_groups = board.group_order[:group_index[site.group]]
            missing = {group: sorted(remaining[group]) for group in prior_groups if remaining[group]}
            row.update(status="violation" if missing else "completed")
            if missing and first_violation is None:
                first_violation = {"event_id": event.id, "step": step, "time_ms": event.time_ms,
                                   "bolt_id": site.bolt_id, "position": list(site.position),
                                   "group": site.group, "unfinished_groups": missing}
            remaining[site.group].remove(site.bolt_id)
        trace.append(row)

    unfinished = {group: sorted(ids) for group, ids in remaining.items() if ids}
    if first_violation:
        status = "noncompliant"
    elif review or (closed and unfinished):
        status = "needs_review"
    elif unfinished:
        status = "in_progress"
    else:
        status = "compliant"
    return {"status": status, "first_violation": first_violation, "review_events": review,
            "unfinished_groups": unfinished, "events": trace}
