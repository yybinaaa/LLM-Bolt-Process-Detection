"""Adapter for already localized, complete event streams. No rule labels cross this boundary."""
from __future__ import annotations

from typing import Iterable

from boltcheck.rectgrid import Layout
from boltcheck.v2 import Event

from .protocol import restore_prompt


def ordered_events(board: Layout, events: Iterable[Event]) -> list[Event]:
    """Preserve source IDs and video times. Ambiguous or incomplete inputs need review."""
    relevant = [e for e in events if e.operation != "other"]
    if any(e.operation != "initial_tightening" or e.time_ms is None or e.time_ms < 0
           or e.position is None for e in relevant):
        raise ValueError("待核对：操作、时间或位置不确定")
    if len({e.id for e in relevant}) != len(relevant) or len({e.time_ms for e in relevant}) != len(relevant):
        raise ValueError("待核对：事件编号重复或时间并列")
    cells = [board.rc_of(e.position) for e in relevant]
    if len(cells) != board.n_cells or len(set(cells)) != board.n_cells:
        raise ValueError("待核对：三阶段输入要求每个位置恰有一次初拧")
    return sorted(relevant, key=lambda e: e.time_ms)


def event_prompt(board: Layout, events: Iterable[Event]) -> tuple[str, list[Event]]:
    """Only the coordinate sequence is given to the model. events[step-1] links back to video."""
    timeline = ordered_events(board, events)
    coords = [board.coord_of(*board.rc_of(e.position)) for e in timeline]
    return restore_prompt(coords, pilot=False), timeline
