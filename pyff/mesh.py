# SPDX-License-Identifier: Apache-2.0
"""Auto graded rectilinear grid v0 (ROADMAP P0 deliverable 2).

Grid rules implemented here (all unit-tested in tests/test_mesh.py):
- **Edge snapping with the 1/3–2/3 rule**: at a metal edge, one mesh line goes
  res/3 *inside* the metal and the next 2*res/3 *outside*. This centers the
  edge singularity in a cell and is the single most important trick for
  getting Z0 right on a coarse FDTD grid (openEMS community practice).
- **Smoothness**: adjacent cell size ratio <= `ratio` (default 1.5) enforced
  globally by the gap filler.
- **Max resolution** caps per axis; fixed lines are never moved, only added to.

This module is deliberately solver-agnostic: the openEMS emitter feeds the
lines to CSXCAD verbatim, and the P1 CUDA engine will consume the same grid.
Lengths are floats in the caller's unit (emitters use mm).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

DEFAULT_SMOOTH_RATIO = 1.5


# ---------------------------------------------------------------------------
# gap filling with ratio bound
# ---------------------------------------------------------------------------

def _fill_gap(left_cell: float, right_cell: float, gap: float,
              max_res: float, ratio: float) -> list[float]:
    """Interior offsets (0 < o < gap) splitting `gap` into cells that grow
    geometrically from both ends, bounded by max_res, neighbor ratio <= ratio.

    left_cell/right_cell are the cell sizes just outside the gap (0 = free).
    """
    if gap <= max_res and left_cell <= 0 and right_cell <= 0:
        return []

    # Starting sizes at each end: bounded by adjacent cell * ratio (continuity)
    start_l = min(max_res, left_cell * ratio) if left_cell > 0 else max_res
    start_r = min(max_res, right_cell * ratio) if right_cell > 0 else max_res

    # Greedy two-sided fill: always extend the smaller side, each side growing
    # geometrically by `ratio` up to max_res, until the gap is covered. Then
    # uniformly rescale so the cells fill the gap exactly: scaling preserves
    # every internal ratio, and the outer passes of smooth_mesh_lines catch
    # any marginal boundary-ratio violation the rescale introduces.
    lsizes: list[float] = []
    rsizes: list[float] = []
    cur_l, cur_r = start_l, start_r
    while sum(lsizes) + sum(rsizes) < gap:
        if cur_l <= cur_r:
            lsizes.append(cur_l)
            cur_l = min(max_res, cur_l * ratio)
        else:
            rsizes.append(cur_r)
            cur_r = min(max_res, cur_r * ratio)

    sizes = lsizes + rsizes[::-1]
    if len(sizes) < 2:
        return []  # single cell covers the gap; no interior line needed
    scale = gap / sum(sizes)
    sizes = [s * scale for s in sizes]

    offsets = []
    acc = 0.0
    for s in sizes[:-1]:
        acc += s
        offsets.append(acc)
    return offsets


def smooth_mesh_lines(lines: Iterable[float], max_res: float,
                      ratio: float = DEFAULT_SMOOTH_RATIO,
                      min_res: float = 0.0, floor: float = 0.0) -> np.ndarray:
    """openEMS-style SmoothMeshLines: keep every input line, insert lines so
    all cells <= max_res and adjacent cell ratio <= ratio (best effort where
    fixed lines force violations; those stay untouched).

    min_res merges input lines closer than min_res (duplicate cleanup).

    floor: never make a cell smaller than this to repair a ratio. Each
    repair halves a cell next to a small one, which then needs repair
    itself, down to 0.4 of the smallest input cell; with a floor the
    ratio may reach 2 between cells near the floor instead.
    """
    arr = np.unique(np.asarray(sorted(lines), dtype=float))
    if min_res > 0 and len(arr) > 1:
        merged = [arr[0]]
        for x in arr[1:]:
            if x - merged[-1] < min_res:
                # keep the earlier line; fixed lines are approximated by their
                # first representative (callers snap important lines first)
                continue
            merged.append(x)
        arr = np.asarray(merged)
    if len(arr) < 2:
        return arr

    # inserted lines from ADJACENT gap fills can collide at near-identical
    # coordinates; np.unique keeps both and the next ratio-repair pass then
    # grades against the accidental ~1e-8 cell - a cascade that collapsed
    # the CFL timestep to 1e-19 s on corridor-meshed boards. Merge inserted
    # lines closer than insert_eps to anything, never dropping an INPUT
    # line (sheet-polygon elevations must stay float-exact).
    # gap fills only ever SUBDIVIDE large gaps growing outward from their
    # smallest neighbor, so no legitimate inserted line lands closer to a
    # neighbor than the smallest input cell - but with sparse inputs the
    # min gap can exceed max_res, so bound by the target resolution too
    protected = set(arr.tolist())
    insert_eps = max(1e-9, min(0.4 * float(np.min(np.diff(arr))),
                               0.05 * max_res))

    for _pass in range(30):
        cells = np.diff(arr)
        new_lines: list[float] = []
        for i, gap in enumerate(cells):
            left = cells[i - 1] if i > 0 else 0.0
            right = cells[i + 1] if i < len(cells) - 1 else 0.0
            if gap < 2.0 * floor and gap <= max_res * (1 + 1e-9):
                continue
            if gap > max_res * (1 + 1e-9) or \
               (left > 0 and gap > left * ratio * (1 + 1e-9)) or \
               (right > 0 and gap > right * ratio * (1 + 1e-9)):
                offs = _fill_gap(left, right, gap, max_res, ratio)
                if floor > 0 and offs:
                    while len(offs) > 1 and np.min(np.diff(
                            [0.0, *offs, gap])) < floor * (1 - 1e-9):
                        n = len(offs)       # one cell fewer, same shape
                        at = np.linspace(0, n + 1, n + 1)[1:-1]
                        offs = list(np.interp(
                            at, np.arange(n + 2), [0.0, *offs, gap]))
                    if len(offs) == 1 and min(
                            offs[0], gap - offs[0]) < floor:
                        offs = [gap / 2.0]
                new_lines.extend(arr[i] + o for o in offs)
        if not new_lines:
            break
        arr = np.unique(np.concatenate([arr, np.asarray(new_lines)]))
        merged = [arr[0]]
        for x in arr[1:]:
            if x - merged[-1] < insert_eps:
                if x in protected and merged[-1] not in protected:
                    merged[-1] = x
                continue
            merged.append(x)
        arr = np.asarray(merged)
    return arr


def check_smoothness(lines: Sequence[float]) -> float:
    """Max adjacent cell ratio of a line set (diagnostics + tests)."""
    cells = np.diff(np.asarray(lines, dtype=float))
    if len(cells) < 2:
        return 1.0
    r = np.maximum(cells[1:] / cells[:-1], cells[:-1] / cells[1:])
    return float(np.max(r))


# ---------------------------------------------------------------------------
# metal edge handling
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MetalEdge:
    """An axis-perpendicular metal boundary on one grid axis.

    coord: position of the copper edge on this axis.
    inside_sign: +1 if metal lies at coord+ (edge is a *lower* metal boundary),
                 -1 if metal lies at coord- (edge is an *upper* boundary).
    """

    coord: float
    inside_sign: int


def one_third_two_third(edges: Iterable[MetalEdge], res: float) -> list[float]:
    """Mesh lines for metal edges per the 1/3-2/3 rule at resolution `res`."""
    out: list[float] = []
    for e in edges:
        out.append(e.coord + e.inside_sign * res / 3.0)
        out.append(e.coord - e.inside_sign * 2.0 * res / 3.0)
    return out


def polygon_axis_edges(outline: Sequence[tuple[float, float]],
                       axis: int) -> list[MetalEdge]:
    """Extract axis-perpendicular edges of a polygon outline (CCW, y-down
    KiCad convention) as MetalEdge entries for grid axis `axis` (0=x, 1=y).

    Only exactly axis-aligned segments produce 1/3-2/3 edges; oblique
    segments are handled by the bounding-line snap the caller adds.
    """
    n = len(outline)
    edges: list[MetalEdge] = []
    # Signed area to know orientation so the interior side is derivable
    area2 = sum(outline[i][0] * outline[(i + 1) % n][1]
                - outline[(i + 1) % n][0] * outline[i][1] for i in range(n))
    ccw = area2 > 0
    # Interior lies to the LEFT of travel for CCW outlines (shoelace-positive),
    # to the right otherwise. Left of travel (dx,dy) is the (-dy,dx) side.
    for i in range(n):
        x0, y0 = outline[i]
        x1, y1 = outline[(i + 1) % n]
        if axis == 0 and x0 == x1 and y0 != y1:
            going_up = y1 > y0
            # up + CCW -> interior at -x; down + CCW -> interior at +x
            inside_right = (going_up != ccw)
            edges.append(MetalEdge(coord=x0, inside_sign=+1 if inside_right else -1))
        elif axis == 1 and y0 == y1 and x0 != x1:
            going_right = x1 > x0
            # right + CCW -> interior at +y; left + CCW -> interior at -y
            inside_above = (going_right == ccw)
            edges.append(MetalEdge(coord=y0, inside_sign=+1 if inside_above else -1))
    return edges


# ---------------------------------------------------------------------------
# grid assembly
# ---------------------------------------------------------------------------

@dataclass
class GridSpec:
    """Resolution policy for one simulation (units = caller's, typically mm)."""

    metal_res: float          # target cell size at metal edges
    max_res: float            # background cap
    ratio: float = DEFAULT_SMOOTH_RATIO
    min_res_factor: float = 0.25   # merge lines closer than metal_res * this
    soft_res_factor: float = 1.0   # skip soft lines closer than this * metal_res
    # smallest cell wanted, as a fraction of metal_res; 0 = no floor.
    # Only add_fixed lines may still force a smaller one.
    floor_factor: float = 0.0
    # a line on every copper edge (openEMS: its ports and metal want the
    # box on the grid), or, False, none on an edge that gets its
    # 1/3-2/3 pair (GPU FDTD, where a line there undoes the pair: see
    # GridBuilder.bake_axis)
    pin_edges: bool = True


@dataclass
class GridBuilder:
    """Accumulates fixed lines + metal edges per axis, then bakes the grid."""

    spec: GridSpec
    fixed: tuple[list[float], list[float], list[float]] = field(
        default_factory=lambda: ([], [], []))
    edges: tuple[list[MetalEdge], list[MetalEdge], list[MetalEdge]] = field(
        default_factory=lambda: ([], [], []))
    soft: tuple[list[float], list[float], list[float]] = field(
        default_factory=lambda: ([], [], []))
    bbox: tuple[list[float], list[float], list[float]] = field(
        default_factory=lambda: ([], [], []))

    edge_lines: tuple[list[float], list[float], list[float]] = field(
        default_factory=lambda: ([], [], []))

    def add_edge_line(self, axis: int, *coords: float) -> None:
        """Fixed lines on a copper edge (a port's sides). Without
        spec.pin_edges, left out where the edge gets its 1/3-2/3 pair."""
        self.edge_lines[axis].extend(coords)

    def add_fixed(self, axis: int, *coords: float) -> None:
        self.fixed[axis].extend(coords)

    def add_soft(self, axis: int, *coords: float) -> None:
        """Density hints (e.g. diagonal-trace corridors): they ask that no
        gap be wide, so one is skipped when a line is already within
        metal_res * soft_res_factor. Merging them only at min_res let
        hundreds of them (every edge of every arc adds its own) fill a
        region solid: 2.5 um cells around a 150 um trace, 36 M cells and
        5 fs steps on StickHub. Unlike add_fixed, which is inviolable."""
        self.soft[axis].extend(coords)

    def add_metal_edge(self, axis: int, coord: float, inside_sign: int) -> None:
        self.edges[axis].append(MetalEdge(coord, inside_sign))

    def add_polygon(self, outline: Sequence[tuple[float, float]]) -> None:
        """Register a copper polygon: 1/3-2/3 on axis-aligned edges, plus
        bounding snap lines for oblique geometry (inviolable unless the
        spec has a floor)."""
        xs = [p[0] for p in outline]
        ys = [p[1] for p in outline]
        self.bbox[0].extend((min(xs), max(xs)))
        self.bbox[1].extend((min(ys), max(ys)))
        for axis in (0, 1):
            self.edges[axis].extend(polygon_axis_edges(outline, axis))

    def bake_axis(self, axis: int) -> np.ndarray:
        """Fixed lines are inviolable (with a floor: unless within the
        floor of another); derived 1/3-2/3 lines are merged away
        when they fall within min_res of a fixed line or of each other."""
        floor = self.spec.metal_res * self.spec.floor_factor
        # Without pin_edges: a line on an edge that has its 1/3-2/3 pair
        # puts the copper's last row of nodes on the edge, where a PEC
        # edge acts a third of a cell wider. GPU FDTD striplines read 2.5
        # to 4.6 % low with it, -1.8 to +0.2 % without (p47_sheets.json)
        paired = set() if self.spec.pin_edges else {
            round(e.coord, 9) for e in self.edges[axis]}
        bbox = [b for b in self.bbox[axis] if round(b, 9) not in paired]
        pinned = list(self.fixed[axis]) + [
            b for b in self.edge_lines[axis] if round(b, 9) not in paired]
        if floor > 0:
            # two ports a few um out of line share a line: 2.5 um between
            # one port's feed plane and another's centre set the time
            # step of a whole HackRF board. The later line gives way, by
            # less than the floor
            fixed = []
            for f in sorted(set(pinned)):
                if not fixed or f - fixed[-1] >= floor:
                    fixed.append(f)
            for b in sorted(set(bbox)):
                if all(abs(b - k) >= floor for k in fixed):
                    fixed.append(b)
            fixed.sort()
        else:
            fixed = sorted(set(pinned) | set(bbox))
        derived = sorted(one_third_two_third(self.edges[axis], self.spec.metal_res))
        if not fixed and not derived:
            return np.asarray([])
        min_res = max(self.spec.metal_res * self.spec.min_res_factor, floor)
        kept = list(fixed)
        for d in derived:
            if all(abs(d - k) >= min_res for k in kept):
                kept.append(d)
        kept_sorted = np.sort(np.asarray(kept)) if kept else np.asarray([])
        soft_res = self.spec.metal_res * self.spec.soft_res_factor
        for s in sorted(self.soft[axis]):
            i = np.searchsorted(kept_sorted, s)
            near = []
            if i > 0:
                near.append(kept_sorted[i - 1])
            if i < len(kept_sorted):
                near.append(kept_sorted[i])
            if all(abs(s - k) >= soft_res for k in near):
                kept_sorted = np.insert(kept_sorted, i, s)
        return smooth_mesh_lines(list(kept_sorted), self.spec.max_res,
                                 self.spec.ratio, floor=floor)

    def bake(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.bake_axis(0), self.bake_axis(1), self.bake_axis(2)


def open_boundary_lines(lines: Sequence[float], air: float,
                        n_absorber: int, ratio: float = 1.3) -> np.ndarray:
    """`lines` plus, at both ends, `air` of graded space and then
    `n_absorber` equal cells for an absorbing boundary to live in.

    Absorbers (PML) take their cells from INSIDE the grid they are
    given. The board mesh ends a few graded cells past the copper, so an
    absorber of fixed cell count there sits on the board itself. The
    given lines are kept exactly; outward cells grow by `ratio` up to
    the largest cell already in the grid."""
    x = np.asarray(lines, float)
    cap = float(np.max(np.diff(x)))

    def outward(cell):
        steps, total = [], 0.0
        while total < air * (1.0 - 1e-9):
            cell = min(cell * ratio, cap)
            total += cell
            steps.append(total)
        for _ in range(n_absorber):
            total += cell
            steps.append(total)
        return np.array(steps)

    return np.concatenate([x[0] - outward(x[1] - x[0])[::-1], x,
                           x[-1] + outward(x[-1] - x[-2])])
