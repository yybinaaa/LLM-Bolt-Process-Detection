"""任意 R×C 矩形螺栓阵列的布局、分层与坐标约定（方案 v1.18）。

与 ``grid.py`` 的 8×8 约定兼容：行号 r 自上而下、列号 c 自左向右，均从 1 开始；
第 (r, c) 个位置的坐标为 (origin_x + spacing·(c−1), origin_y + spacing·(r−1))。

分层采用由中心向外的矩形圈：一个位置到四条边的距离
d(r, c) = min(r−1, rows−r, c−1, cols−c)
越大越靠内；第 1 层是最内圈，最外层编号最大。8×8 时与 ``grid.layer_rc`` 完全相同。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

Rc = tuple[int, int]


@dataclass(frozen=True)
class Layout:
    rows: int
    cols: int
    spacing: int = 10
    origin: tuple[int, int] = (10, 10)  # 第 1 行第 1 列格子的坐标

    def __post_init__(self) -> None:
        if any(type(v) is not int or v < 1 for v in (self.rows, self.cols)):
            raise ValueError("布局的行数和列数必须为正整数")
        if type(self.spacing) is not int or self.spacing < 1:
            raise ValueError("间距必须为正整数")
        if len(self.origin) != 2 or any(type(v) is not int for v in self.origin):
            raise ValueError("原点必须是 [x, y]")

    @classmethod
    def from_name(cls, name: str, spacing: int = 10, origin: tuple[int, int] = (10, 10)) -> Layout:
        """由 "6x8" 形式的名称构造布局。"""
        try:
            rows, cols = (int(v) for v in name.lower().split("x", 1))
        except ValueError as e:
            raise ValueError(f"布局名称应形如 6x8：{name!r}") from e
        return cls(rows, cols, spacing, origin)

    @classmethod
    def from_case(cls, case: dict) -> Layout:
        """Old case files encode only the shape. Their origin and spacing are fixed."""
        return cls.from_name(case["shape"], case.get("spacing", 10), tuple(case.get("origin", (10, 10))))

    @property
    def name(self) -> str:
        return f"{self.rows}x{self.cols}"

    @property
    def n_cells(self) -> int:
        return self.rows * self.cols

    @property
    def n_layers(self) -> int:
        return (min(self.rows, self.cols) + 1) // 2

    def coord_of(self, r: int, c: int) -> tuple[int, int]:
        if not (1 <= r <= self.rows and 1 <= c <= self.cols):
            raise ValueError(f"行列号超出布局：({r}, {c}) / {self.name}")
        return (self.origin[0] + self.spacing * (c - 1), self.origin[1] + self.spacing * (r - 1))

    def rc_of(self, coord: Sequence[int]) -> Rc:
        """精确坐标 -> (行号, 列号)；坐标不在网格点上时抛错。"""
        if len(coord) != 2 or any(type(v) not in (int, float) or not float(v).is_integer() for v in coord):
            raise ValueError(f"坐标必须是 [x, y]：{coord!r}")
        dx = int(coord[0]) - self.origin[0]
        dy = int(coord[1]) - self.origin[1]
        if dx % self.spacing or dy % self.spacing:
            raise ValueError(f"坐标不在网格点上：{coord!r}")
        r, c = dy // self.spacing + 1, dx // self.spacing + 1
        if not (1 <= r <= self.rows and 1 <= c <= self.cols):
            raise ValueError(f"坐标超出布局：{coord!r} / {self.name}")
        return r, c

    def layer_rc(self, r: int, c: int) -> int:
        if not (1 <= r <= self.rows and 1 <= c <= self.cols):
            raise ValueError(f"行列号超出布局：({r}, {c}) / {self.name}")
        depth = min(r - 1, self.rows - r, c - 1, self.cols - c)
        return self.n_layers - depth

    def layer_of_coord(self, coord: Sequence[int]) -> int:
        return self.layer_rc(*self.rc_of(coord))

    def all_rc(self) -> list[Rc]:
        return [(r, c) for r in range(1, self.rows + 1) for c in range(1, self.cols + 1)]

    def all_coords(self) -> list[tuple[int, int]]:
        return [self.coord_of(r, c) for r, c in self.all_rc()]


def grid_from_rc_events(events: Iterable[Rc], layout: Layout) -> list[list[int | None]]:
    """Keep original step numbers, including gaps caused by repeated operations."""
    grid = [[None] * layout.cols for _ in range(layout.rows)]
    for step, (r, c) in enumerate(events, start=1):
        if not (1 <= r <= layout.rows and 1 <= c <= layout.cols):
            raise ValueError(f"行列号超出布局：({r}, {c}) / {layout.name}")
        if grid[r - 1][c - 1] is None:
            grid[r - 1][c - 1] = step
    return grid


def first_inversion(ranks: Sequence[int]) -> tuple[int, int] | None:
    """Zero-based indices of the first early operation and its earliest later witness."""
    first = None
    minimum = None
    for i in range(len(ranks) - 1, -1, -1):
        if minimum is not None and ranks[i] > minimum:
            first = i
        else:
            minimum = ranks[i]
    if first is None:
        return None
    second = next(j for j in range(first + 1, len(ranks)) if ranks[j] < ranks[first])
    return first, second
