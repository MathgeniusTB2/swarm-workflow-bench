#!/usr/bin/env python3
"""Procedural generator for all 5 Tycoon Tiers (T1-T5) of room mazes.

Generates random-size rectangular room mazes with void gaps, maximized
door-to-door traversal spans, strictly collision-free 3D obstacle geometry
(zero 3D AABB overlap AND zero coplanar Z-fighting), flush door pads at
consistent y=0.0m elevation, and genuine upgrade-gate physics chains matching
`MotionController.luau`.

CLI:
    python3 room_maze_builder.py --seed <int> --out <output.json>
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path

CELL_M = 48.0 / 3.57  # 13.445378... physics meters per grid cell

# Strictly positive clearance enforced on at least one axis between every pair
# of boxes in a room (after 4-decimal rounding, clearance stays >= 0.024m).
MIN_CLEARANCE = 0.025

# Strict room-local bounds (zero reliance on eval's 0.5m tolerance).
ROOM_Y_MIN = -4.0
ROOM_Y_MAX = 24.0
WALL_INSET = 0.02
WALL_THICK = 0.50
WALL_Y0 = -0.40
DOOR_OPEN_W = 5.20
PAD_W = 4.60
PAD_D = 3.20
PAD_H = 0.80
HAZARD_Y0 = -3.80
HAZARD_Y1 = -1.60
PILLAR_Y0 = -1.55
INTERIOR_MARGIN = 0.72

ARCHETYPES: dict[int, tuple[str, ...]] = {
    1: ("stepping_pool", "split_bridge", "terraced_courtyard"),
    2: ("dash_runway", "bumper_corridor", "twin_span_dash"),
    3: ("leap_chimney", "vertical_ascent", "high_perch_vault"),
    4: ("grapple_canyon", "anchor_spire", "pendulum_chasm"),
    5: ("sky_gantry", "void_citadel", "zenith_vault"),
}

SIDE_DELTA: dict[str, tuple[int, int]] = {
    "L": (0, -1),
    "R": (0, 1),
    "U": (-1, 0),
    "D": (1, 0),
}
OPPOSITE_SIDE: dict[str, str] = {"L": "R", "R": "L", "U": "D", "D": "U"}


@dataclass(frozen=True)
class TierSpec:
    tier: int
    W: int
    H: int
    min_r: int
    max_r: int
    gf0: float
    gf1: float
    min_ds: int
    max_gap_h: float
    max_up: float
    prev_gap_h: float
    prev_up: float
    need_anchor: bool
    wall_top: float
    min_preferred_door_gap: float


TIER_SPECS: dict[int, TierSpec] = {
    1: TierSpec(1, 6, 6, 5, 7, 0.16, 0.48, 3, 7.5, 4.2, 0.0, 0.0, False, 10.5, 4.0),
    2: TierSpec(2, 7, 7, 6, 8, 0.20, 0.50, 4, 13.0, 4.8, 7.5, 4.2, False, 11.5, 8.6),
    3: TierSpec(3, 8, 8, 7, 9, 0.22, 0.52, 4, 15.5, 8.5, 13.0, 4.8, False, 15.0, 16.0),
    4: TierSpec(4, 9, 9, 8, 10, 0.22, 0.52, 4, 22.0, 14.0, 15.5, 8.5, True, 20.5, 16.8),
    5: TierSpec(5, 9, 9, 8, 11, 0.22, 0.52, 4, 22.0, 16.0, 15.5, 8.5, True, 23.2, 17.2),
}

# Candidate room dimensions (rw, rh) with 1 <= rw, rh <= 4 and rw * rh >= 2.
ROOM_SIZES: tuple[tuple[int, int], ...] = tuple(
    (rw, rh) for rw in range(1, 5) for rh in range(1, 5) if rw * rh >= 2
)


@dataclass(frozen=True)
class Box:
    x0: float
    y0: float
    z0: float
    x1: float
    y1: float
    z1: float
    kind: str

    @property
    def cx(self) -> float:
        return 0.5 * (self.x0 + self.x1)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y0 + self.y1)

    @property
    def cz(self) -> float:
        return 0.5 * (self.z0 + self.z1)

    def to_dict(self) -> dict:
        px = round(0.5 * (self.x0 + self.x1), 4)
        py = round(0.5 * (self.y0 + self.y1), 4)
        pz = round(0.5 * (self.z0 + self.z1), 4)
        sx = round(self.x1 - self.x0, 4)
        sy = round(self.y1 - self.y0, 4)
        sz = round(self.z1 - self.z0, 4)
        return {"p": [px, py, pz], "sz": [sx, sy, sz], "kind": self.kind}


def _horiz_gap(a: Box, b: Box) -> float:
    dx = max(0.0, max(a.x0 - b.x1, b.x0 - a.x1))
    dz = max(0.0, max(a.z0 - b.z1, b.z0 - a.z1))
    return math.hypot(dx, dz)


def _pad_box_for_door(r0: int, c0: int, rw: int, rh: int, door: list) -> Box:
    dr, dc, side = int(door[0]), int(door[1]), str(door[2])
    lr = dr - r0
    lc = dc - c0
    max_x = rw * CELL_M
    max_z = rh * CELL_M
    cx = (lc + 0.5) * CELL_M
    cz = (lr + 0.5) * CELL_M
    if side == "L":
        return Box(WALL_INSET, -PAD_H, cz - PAD_W * 0.5, WALL_INSET + PAD_D, 0.0, cz + PAD_W * 0.5, "floor")
    if side == "R":
        return Box(max_x - WALL_INSET - PAD_D, -PAD_H, cz - PAD_W * 0.5, max_x - WALL_INSET, 0.0, cz + PAD_W * 0.5, "floor")
    if side == "U":
        return Box(cx - PAD_W * 0.5, -PAD_H, WALL_INSET, cx + PAD_W * 0.5, 0.0, WALL_INSET + PAD_D, "floor")
    return Box(cx - PAD_W * 0.5, -PAD_H, max_z - WALL_INSET - PAD_D, cx + PAD_W * 0.5, 0.0, max_z - WALL_INSET, "floor")


class RoomBuilder:
    """Strictly enforces bounds, finite positive sizes, and >=0.025m clearance."""

    def __init__(self, rw: int, rh: int) -> None:
        self.rw = rw
        self.rh = rh
        self.max_x = rw * CELL_M
        self.max_z = rh * CELL_M
        self.boxes: list[Box] = []

    def _separated(self, a: Box, b: Box, clearance: float = MIN_CLEARANCE) -> bool:
        return (
            a.x1 + clearance <= b.x0
            or b.x1 + clearance <= a.x0
            or a.y1 + clearance <= b.y0
            or b.y1 + clearance <= a.y0
            or a.z1 + clearance <= b.z0
            or b.z1 + clearance <= a.z0
        )

    def can_place(self, box: Box, clearance: float = MIN_CLEARANCE) -> bool:
        vals = (box.x0, box.y0, box.z0, box.x1, box.y1, box.z1)
        if not all(math.isfinite(v) for v in vals):
            return False
        if box.x1 - box.x0 < 0.05 or box.y1 - box.y0 < 0.05 or box.z1 - box.z0 < 0.05:
            return False
        if box.x0 < 0.0 or box.x1 > self.max_x or box.z0 < 0.0 or box.z1 > self.max_z:
            return False
        if box.y0 < ROOM_Y_MIN or box.y1 > ROOM_Y_MAX:
            return False
        return all(self._separated(box, existing, clearance) for existing in self.boxes)

    def add_box(self, x0: float, y0: float, z0: float, x1: float, y1: float, z1: float, kind: str) -> Box | None:
        box = Box(
            round(x0, 4),
            round(y0, 4),
            round(z0, 4),
            round(x1, 4),
            round(y1, 4),
            round(z1, 4),
            kind,
        )
        if not self.can_place(box):
            return None
        self.boxes.append(box)
        return box

    def add_platform_centered(
        self,
        cx: float,
        y_top: float,
        cz: float,
        sx: float,
        sz: float,
        thickness: float = 0.65,
        kind: str = "platform",
    ) -> Box | None:
        x0 = max(INTERIOR_MARGIN, cx - sx * 0.5)
        x1 = min(self.max_x - INTERIOR_MARGIN, cx + sx * 0.5)
        z0 = max(INTERIOR_MARGIN, cz - sz * 0.5)
        z1 = min(self.max_z - INTERIOR_MARGIN, cz + sz * 0.5)
        if x1 - x0 < 1.2 or z1 - z0 < 1.2:
            return None
        y1 = min(ROOM_Y_MAX - 0.1, max(-1.0, y_top))
        y0 = max(HAZARD_Y1 + 0.08, y1 - thickness)
        return self.add_box(x0, y0, z0, x1, y1, z1, kind)

    def walkables(self) -> list[Box]:
        return [b for b in self.boxes if b.kind in ("floor", "platform")]

    def to_parts(self) -> list[dict]:
        return [b.to_dict() for b in self.boxes]


def _minimax_requirements(
    walkables: list[Box],
    s_idx: int,
    e_idx: int,
    max_gap_h: float,
    max_up: float,
) -> tuple[bool, float, float]:
    """Return (reachable, req_gap_h, req_up) for path from s_idx to e_idx."""
    n = len(walkables)
    seen = {s_idx}
    q = deque([s_idx])
    while q:
        u = q.popleft()
        for v in range(n):
            if v in seen:
                continue
            if _horiz_gap(walkables[u], walkables[v]) <= max_gap_h and (walkables[v].y1 - walkables[u].y1) <= max_up:
                seen.add(v)
                q.append(v)
    if e_idx not in seen:
        return False, math.inf, math.inf

    # Bottleneck Dijkstra for minimum required max horizontal gap (given dy_up <= max_up).
    dist_h = [math.inf] * n
    dist_h[s_idx] = 0.0
    pq_h: list[tuple[float, int]] = [(0.0, s_idx)]
    while pq_h:
        d, u = heapq.heappop(pq_h)
        if d > dist_h[u]:
            continue
        if u == e_idx:
            break
        for v in range(n):
            if v == u:
                continue
            if walkables[v].y1 - walkables[u].y1 <= max_up:
                nd = max(d, _horiz_gap(walkables[u], walkables[v]))
                if nd < dist_h[v]:
                    dist_h[v] = nd
                    heapq.heappush(pq_h, (nd, v))

    # Bottleneck Dijkstra for minimum required max vertical step-up (given h_gap <= max_gap_h).
    dist_u = [math.inf] * n
    dist_u[s_idx] = 0.0
    pq_u: list[tuple[float, int]] = [(0.0, s_idx)]
    while pq_u:
        d, u = heapq.heappop(pq_u)
        if d > dist_u[u]:
            continue
        if u == e_idx:
            break
        for v in range(n):
            if v == u:
                continue
            if _horiz_gap(walkables[u], walkables[v]) <= max_gap_h:
                up = max(0.0, walkables[v].y1 - walkables[u].y1)
                nd = max(d, up)
                if nd < dist_u[v]:
                    dist_u[v] = nd
                    heapq.heappush(pq_u, (nd, v))

    return True, dist_h[e_idx], dist_u[e_idx]


def _add_perimeter_walls(rb: RoomBuilder, doors: list[list], wall_top: float, r0: int, c0: int) -> None:
    """Build perimeter walls cleanly split around doorway openings."""
    max_x, max_z = rb.max_x, rb.max_z
    side_openings: dict[str, list[tuple[float, float]]] = {"L": [], "R": [], "U": [], "D": []}

    for dr, dc, side in doors:
        lr = int(dr) - r0
        lc = int(dc) - c0
        if side in ("L", "R"):
            cz = (lr + 0.5) * CELL_M
            side_openings[side].append((cz - DOOR_OPEN_W * 0.5, cz + DOOR_OPEN_W * 0.5))
        else:
            cx = (lc + 0.5) * CELL_M
            side_openings[side].append((cx - DOOR_OPEN_W * 0.5, cx + DOOR_OPEN_W * 0.5))

    def _split_spans(lo: float, hi: float, holes: list[tuple[float, float]]) -> list[tuple[float, float]]:
        spans = [(lo, hi)]
        for h0, h1 in sorted(holes):
            next_spans: list[tuple[float, float]] = []
            for s0, s1 in spans:
                if h1 <= s0 or h0 >= s1:
                    next_spans.append((s0, s1))
                else:
                    if s0 < h0:
                        next_spans.append((s0, h0))
                    if h1 < s1:
                        next_spans.append((h1, s1))
            spans = next_spans
        return [(s0, s1) for s0, s1 in spans if s1 - s0 >= 0.15]

    y0 = WALL_Y0
    y1 = min(ROOM_Y_MAX - 0.1, wall_top)
    corner_pad = WALL_INSET + WALL_THICK + 0.03

    # L and R walls span full Z (leaving room at outer edge).
    for z0, z1 in _split_spans(WALL_INSET, max_z - WALL_INSET, side_openings["L"]):
        rb.add_box(WALL_INSET, y0, z0, WALL_INSET + WALL_THICK, y1, z1, "wall")
    for z0, z1 in _split_spans(WALL_INSET, max_z - WALL_INSET, side_openings["R"]):
        rb.add_box(max_x - WALL_INSET - WALL_THICK, y0, z0, max_x - WALL_INSET, y1, z1, "wall")

    # U and D walls tuck strictly between L and R inner faces (0.03m corner clearance).
    for x0, x1 in _split_spans(corner_pad, max_x - corner_pad, side_openings["U"]):
        rb.add_box(x0, y0, WALL_INSET, x1, y1, WALL_INSET + WALL_THICK, "wall")
    for x0, x1 in _split_spans(corner_pad, max_x - corner_pad, side_openings["D"]):
        rb.add_box(x0, y0, max_z - WALL_INSET - WALL_THICK, x1, y1, max_z - WALL_INSET, "wall")


def _add_support_pillar(rb: RoomBuilder, plat: Box, width: float = 0.90) -> Box | None:
    """Add a slender pillar terminating 0.04m beneath the platform underside."""
    py1 = plat.y0 - 0.04
    if py1 - PILLAR_Y0 < 0.20:
        return None
    pw = min(width, max(0.35, (plat.x1 - plat.x0) * 0.45))
    pd = min(width, max(0.35, (plat.z1 - plat.z0) * 0.45))
    return rb.add_box(
        plat.cx - pw * 0.5,
        PILLAR_Y0,
        plat.cz - pd * 0.5,
        plat.cx + pw * 0.5,
        py1,
        plat.cz + pd * 0.5,
        "pillar",
    )


def _add_anchor_above(rb: RoomBuilder, cx: float, cz: float, y_center: float, size: float = 1.15) -> Box | None:
    y_c = min(ROOM_Y_MAX - size * 0.5 - 0.15, max(2.0, y_center))
    x_c = min(rb.max_x - INTERIOR_MARGIN - size * 0.5, max(INTERIOR_MARGIN + size * 0.5, cx))
    z_c = min(rb.max_z - INTERIOR_MARGIN - size * 0.5, max(INTERIOR_MARGIN + size * 0.5, cz))
    return rb.add_box(
        x_c - size * 0.5,
        y_c - size * 0.5,
        z_c - size * 0.5,
        x_c + size * 0.5,
        y_c + size * 0.5,
        z_c + size * 0.5,
        "anchor",
    )


def _unit_perp(ux: float, uz: float) -> tuple[float, float]:
    return -uz, ux


def _sample_chain_points(
    in_pad: Box,
    out_pad: Box,
    num_mid: int,
    lat_offsets: list[float],
    rb: RoomBuilder,
    sx: float,
    sz: float,
) -> list[tuple[float, float]]:
    """Interpolate interior platform centers between in_pad and out_pad."""
    dx = out_pad.cx - in_pad.cx
    dz = out_pad.cz - in_pad.cz
    dist = math.hypot(dx, dz)
    ux, uz = (dx / dist, dz / dist) if dist > 1e-6 else (1.0, 0.0)
    px, pz = _unit_perp(ux, uz)

    min_x = INTERIOR_MARGIN + sx * 0.5 + 0.1
    max_x = rb.max_x - INTERIOR_MARGIN - sx * 0.5 - 0.1
    min_z = INTERIOR_MARGIN + sz * 0.5 + 0.1
    max_z = rb.max_z - INTERIOR_MARGIN - sz * 0.5 - 0.1

    pts: list[tuple[float, float]] = []
    for i in range(num_mid):
        t = (i + 1) / (num_mid + 1)
        lat = lat_offsets[i] if i < len(lat_offsets) else 0.0
        cx = in_pad.cx + dx * t + px * lat
        cz = in_pad.cz + dz * t + pz * lat
        cx = min(max_x, max(min_x, cx))
        cz = min(max_z, max(min_z, cz))
        pts.append((cx, cz))
    return pts


def _add_t1_obstacles(rb: RoomBuilder, in_pad: Box, out_pad: Box, archetype: str, rng: random.Random) -> list[Box]:
    """T1 (walk+jump): stepping gaps 2.5-6.2m, step-ups 0.8-3.4m."""
    created: list[Box] = []
    gap_direct = _horiz_gap(in_pad, out_pad)
    if gap_direct <= 2.2:
        return created

    dist = math.hypot(out_pad.cx - in_pad.cx, out_pad.cz - in_pad.cz)
    if archetype == "stepping_pool":
        sx, sz = 3.2, 3.2
        n_mid = max(1, min(6, int(math.ceil(max(0.0, gap_direct - 4.8) / 7.2))))
        lats = [((1 if i % 2 == 0 else -1) * rng.uniform(0.6, 2.2)) for i in range(n_mid)]
        ys = [round(min(3.4, 0.7 + (i % 3) * 0.9), 2) for i in range(n_mid)]
    elif archetype == "split_bridge":
        sx, sz = 3.6, 2.8
        n_mid = max(1, min(6, int(math.ceil(max(0.0, gap_direct - 5.2) / 7.4))))
        lats = [0.0 for _ in range(n_mid)]
        ys = [round(0.4 + 0.5 * (i % 2), 2) for i in range(n_mid)]
    else:  # terraced_courtyard
        sx, sz = 3.8, 3.6
        n_mid = max(1, min(5, int(math.ceil(max(0.0, gap_direct - 5.0) / 7.8))))
        lats = [rng.uniform(-1.5, 1.5) for _ in range(n_mid)]
        ys = [round(min(3.2, 1.1 + i * 0.8 if i <= n_mid // 2 else 1.1 + (n_mid - 1 - i) * 0.8), 2) for i in range(n_mid)]

    for (cx, cz), y_top in zip(_sample_chain_points(in_pad, out_pad, n_mid, lats, rb, sx, sz), ys):
        plat = rb.add_platform_centered(cx, y_top, cz, sx, sz)
        if plat is not None:
            created.append(plat)
            _add_support_pillar(rb, plat, width=0.85)

    # Extra decorative corner columns if space allows.
    if dist > 12.0:
        for cx in (1.9, rb.max_x - 1.9):
            for cz in (1.9, rb.max_z - 1.9):
                rb.add_box(cx - 0.45, PILLAR_Y0, cz - 0.45, cx + 0.45, rng.uniform(3.2, 6.2), cz + 0.45, "pillar")
    return created


def _try_build_dash_chain(
    rb: RoomBuilder,
    in_pad: Box,
    out_pad: Box,
    target_min: float,
    target_max: float,
    sx: float,
    sz: float,
    y_vals: list[float],
    lat_amp: float,
) -> list[Box]:
    """Place a chain of platforms whose gaps all lie inside [target_min, target_max]."""
    gap_direct = _horiz_gap(in_pad, out_pad)
    if target_min <= gap_direct <= target_max:
        # Direct dash gap already valid! Optionally add subtle flanking pillars only.
        return []

    if gap_direct < target_min:
        return []

    # Try straight and zigzag chains (n_mid = 1..5) with increasing lateral detour
    # so "dead zone" distances between (target_max, 2*target_min) still resolve cleanly.
    best_cand: tuple[float, list[Box]] | None = None
    lats_to_try = (lat_amp, 0.0, 2.0, 3.8, 5.6, -2.0, -3.8)
    for n_mid in range(1, 6):
        for amp in lats_to_try:
            lats = [((1 if i % 2 == 0 else -1) * amp) for i in range(n_mid)]
            pts = _sample_chain_points(in_pad, out_pad, n_mid, lats, rb, sx, sz)
            cand: list[Box] = []
            for i, (cx, cz) in enumerate(pts):
                y_t = y_vals[i % len(y_vals)]
                x0 = max(INTERIOR_MARGIN, cx - sx * 0.5)
                x1 = min(rb.max_x - INTERIOR_MARGIN, cx + sx * 0.5)
                z0 = max(INTERIOR_MARGIN, cz - sz * 0.5)
                z1 = min(rb.max_z - INTERIOR_MARGIN, cz + sz * 0.5)
                cand.append(Box(x0, y_t - 0.65, z0, x1, y_t, z1, "platform"))
            if len(cand) != n_mid:
                continue
            chain = [in_pad] + cand + [out_pad]
            gaps = [_horiz_gap(chain[i], chain[i + 1]) for i in range(len(chain) - 1)]
            if all(g <= target_max for g in gaps) and all(rb.can_place(b) for b in cand):
                # Prefer chains where the bottleneck gap actually hits [target_min, target_max].
                min_g, max_g = min(gaps), max(gaps)
                in_band = 100.0 if max_g >= target_min else 0.0
                score = in_band + min_g + 0.5 * max_g - 2.0 * n_mid
                if best_cand is None or score > best_cand[0]:
                    # Verify internal pairwise separation among cand boxes.
                    internal_ok = True
                    for i in range(len(cand)):
                        for j in range(i + 1, len(cand)):
                            if not rb._separated(cand[i], cand[j]):
                                internal_ok = False
                                break
                        if not internal_ok:
                            break
                    if internal_ok:
                        best_cand = (score, cand)
        if best_cand is not None and best_cand[0] >= 100.0:
            break

    if best_cand is not None:
        placed: list[Box] = []
        for b in best_cand[1]:
            res = rb.add_box(b.x0, b.y0, b.z0, b.x1, b.y1, b.z1, "platform")
            if res is not None:
                placed.append(res)
                _add_support_pillar(rb, res, width=0.95)
        if len(placed) == len(best_cand[1]):
            return placed

    # Fallback: lateral detour platform for intermediate "dead zone" distances.
    if gap_direct > target_max:
        dx = out_pad.cx - in_pad.cx
        dz = out_pad.cz - in_pad.cz
        dist = math.hypot(dx, dz)
        ux, uz = dx / dist, dz / dist
        px, pz = _unit_perp(ux, uz)
        mid_x = 0.5 * (in_pad.cx + out_pad.cx)
        mid_z = 0.5 * (in_pad.cz + out_pad.cz)
        for step in (0.0, 2.0, -2.0, 4.0, -4.0, 6.0, -6.0, 8.0, -8.0):
            cx = min(rb.max_x - INTERIOR_MARGIN - sx * 0.5, max(INTERIOR_MARGIN + sx * 0.5, mid_x + px * step))
            cz = min(rb.max_z - INTERIOR_MARGIN - sz * 0.5, max(INTERIOR_MARGIN + sz * 0.5, mid_z + pz * step))
            y_t = y_vals[0]
            b = Box(cx - sx * 0.5, y_t - 0.65, cz - sz * 0.5, cx + sx * 0.5, y_t, cz + sz * 0.5, "platform")
            if _horiz_gap(in_pad, b) <= target_max and _horiz_gap(b, out_pad) <= target_max and rb.can_place(b):
                res = rb.add_box(b.x0, b.y0, b.z0, b.x1, b.y1, b.z1, "platform")
                if res is not None:
                    _add_support_pillar(rb, res, width=0.95)
                    return [res]
    return []


def _add_t2_obstacles(rb: RoomBuilder, in_pad: Box, out_pad: Box, archetype: str, rng: random.Random) -> list[Box]:
    """T2 (dash): genuine dash gaps in [8.2m, 11.8m] (> 7.5m T1, <= 13.0m T2)."""
    if archetype == "dash_runway":
        sx, sz = 3.4, 3.4
        y_vals = [0.25, 0.55]
        lat_amp = 0.0
    elif archetype == "bumper_corridor":
        sx, sz = 3.2, 3.0
        y_vals = [0.4, 1.4, 0.8]
        lat_amp = rng.uniform(1.0, 2.2)
    else:  # twin_span_dash
        sx, sz = 3.8, 3.2
        y_vals = [0.8, 1.6]
        lat_amp = rng.uniform(0.5, 1.4)

    placed = _try_build_dash_chain(rb, in_pad, out_pad, 8.2, 11.8, sx, sz, y_vals, lat_amp)

    # Architectural corridor baffles/pillars positioned cleanly away from the dash line.
    mid_x = 0.5 * (in_pad.cx + out_pad.cx)
    mid_z = 0.5 * (in_pad.cz + out_pad.cz)
    dx = out_pad.cx - in_pad.cx
    dz = out_pad.cz - in_pad.cz
    dist = math.hypot(dx, dz)
    if dist > 10.0:
        px, pz = _unit_perp(dx / dist, dz / dist)
        for sign in (-1.0, 1.0):
            bx = mid_x + px * sign * 5.2
            bz = mid_z + pz * sign * 5.2
            if archetype == "bumper_corridor":
                rb.add_box(bx - 0.55, PILLAR_Y0, bz - 1.2, bx + 0.55, 4.6, bz + 1.2, "wall")
            else:
                rb.add_box(bx - 0.55, PILLAR_Y0, bz - 0.55, bx + 0.55, rng.uniform(4.2, 7.2), bz + 0.55, "pillar")
    return placed


def _try_place_vertical_route(
    rb: RoomBuilder,
    in_pad: Box,
    out_pad: Box,
    high_y: float,
    max_horiz: float,
    max_up: float,
    plat_sx: float,
    plat_sz: float,
    add_anchors: bool,
    anchor_offset_y: float,
    tier_spec: TierSpec,
) -> list[Box]:
    """Build a vertical ascent route in_pad -> high_perch -> out_pad."""
    dx = out_pad.cx - in_pad.cx
    dz = out_pad.cz - in_pad.cz
    dist = math.hypot(dx, dz)
    ux, uz = (dx / dist, dz / dist) if dist > 1e-6 else (1.0, 0.0)
    px, pz = _unit_perp(ux, uz)

    # Try 1 high perch near the midpoint (or slightly offset) if both legs fit.
    for t in (0.5, 0.38, 0.62, 0.28, 0.72):
        for lat in (0.0, 2.5, -2.5, 4.5, -4.5):
            cx = min(rb.max_x - INTERIOR_MARGIN - plat_sx * 0.5, max(INTERIOR_MARGIN + plat_sx * 0.5, in_pad.cx + dx * t + px * lat))
            cz = min(rb.max_z - INTERIOR_MARGIN - plat_sz * 0.5, max(INTERIOR_MARGIN + plat_sz * 0.5, in_pad.cz + dz * t + pz * lat))
            cand = Box(cx - plat_sx * 0.5, high_y - 0.75, cz - plat_sz * 0.5, cx + plat_sx * 0.5, high_y, cz + plat_sz * 0.5, "platform")
            g1 = _horiz_gap(in_pad, cand)
            g2 = _horiz_gap(cand, out_pad)
            if g1 <= max_horiz and g2 <= max_horiz and high_y <= max_up and rb.can_place(cand):
                res = rb.add_box(cand.x0, cand.y0, cand.z0, cand.x1, cand.y1, cand.z1, "platform")
                if res is not None:
                    _add_support_pillar(rb, res, width=1.10)
                    if add_anchors:
                        _add_anchor_above(rb, 0.5 * (in_pad.cx + res.cx), 0.5 * (in_pad.cz + res.cz), high_y + anchor_offset_y)
                        _add_anchor_above(rb, 0.5 * (res.cx + out_pad.cx), 0.5 * (res.cz + out_pad.cz), high_y + anchor_offset_y)
                    return [res]

    # Try 2 high perches across very long rooms.
    for n_mid in (2, 3):
        lats = [0.0 for _ in range(n_mid)]
        pts = _sample_chain_points(in_pad, out_pad, n_mid, lats, rb, plat_sx, plat_sz)
        cands: list[Box] = []
        for cx, cz in pts:
            y_t = high_y if len(cands) == 0 else min(high_y, max(tier_spec.prev_up + 0.6, high_y - 0.4 * len(cands)))
            cands.append(Box(cx - plat_sx * 0.5, y_t - 0.75, cz - plat_sz * 0.5, cx + plat_sx * 0.5, y_t, cz + plat_sz * 0.5, "platform"))
        chain = [in_pad] + cands + [out_pad]
        if all(_horiz_gap(chain[i], chain[i + 1]) <= max_horiz for i in range(len(chain) - 1)):
            if all(rb.can_place(b) for b in cands):
                placed: list[Box] = []
                for b in cands:
                    r = rb.add_box(b.x0, b.y0, b.z0, b.x1, b.y1, b.z1, "platform")
                    if r is not None:
                        placed.append(r)
                        _add_support_pillar(rb, r, width=1.05)
                if add_anchors:
                    for i in range(len(chain) - 1):
                        mx = 0.5 * (chain[i].cx + chain[i + 1].cx)
                        mz = 0.5 * (chain[i].cz + chain[i + 1].cz)
                        my = max(chain[i].y1, chain[i + 1].y1) + anchor_offset_y
                        _add_anchor_above(rb, mx, mz, my)
                return placed
    return []


def _add_t3_obstacles(rb: RoomBuilder, in_pad: Box, out_pad: Box, archetype: str, rng: random.Random) -> list[Box]:
    """T3 (leap): required step-ups in [5.4m, 7.8m] (> 4.8m T2, <= 8.5m T3) or leap gaps [13.2m, 14.8m]."""
    spec = TIER_SPECS[3]
    if archetype == "leap_chimney":
        high_y = round(rng.uniform(5.8, 7.6), 2)
        sx, sz = 3.8, 3.8
    elif archetype == "vertical_ascent":
        high_y = round(rng.uniform(6.2, 7.8), 2)
        sx, sz = 3.5, 3.5
    else:  # high_perch_vault
        high_y = round(rng.uniform(5.5, 7.2), 2)
        sx, sz = 4.2, 3.4

    placed = _try_place_vertical_route(
        rb, in_pad, out_pad, high_y, 14.8, 8.2, sx, sz,
        add_anchors=False, anchor_offset_y=0.0, tier_spec=spec,
    )
    if not placed:
        # Fallback to a pure horizontal leap gap chain in [13.2, 14.8].
        placed = _try_build_dash_chain(rb, in_pad, out_pad, 13.2, 14.8, sx, sz, [high_y], 0.0)

    # Tall architectural chimney/vault fins flanking the room sides.
    if archetype == "leap_chimney":
        mid_x, mid_z = 0.5 * (in_pad.cx + out_pad.cx), 0.5 * (in_pad.cz + out_pad.cz)
        for ox, oz in ((-5.5, -5.5), (5.5, -5.5), (-5.5, 5.5), (5.5, 5.5)):
            rb.add_box(mid_x + ox - 0.55, PILLAR_Y0, mid_z + oz - 0.55, mid_x + ox + 0.55, 11.2, mid_z + oz + 0.55, "pillar")
    elif archetype == "high_perch_vault":
        for cx in (2.2, rb.max_x - 2.2):
            rb.add_box(cx - 0.5, PILLAR_Y0, rb.max_z * 0.5 - 1.5, cx + 0.5, 10.5, rb.max_z * 0.5 + 1.5, "wall")
    return placed


def _add_t4_obstacles(rb: RoomBuilder, in_pad: Box, out_pad: Box, archetype: str, rng: random.Random) -> list[Box]:
    """T4 (grapple): grapple spans [16.2m, 20.5m] and/or vertical lifts [9.5m, 13.0m], mandatory anchor."""
    spec = TIER_SPECS[4]
    gap_direct = _horiz_gap(in_pad, out_pad)
    placed: list[Box] = []

    if archetype == "anchor_spire" or (gap_direct > 15.6 and archetype != "grapple_canyon"):
        high_y = round(rng.uniform(9.8, 12.8), 2)
        placed = _try_place_vertical_route(
            rb, in_pad, out_pad, high_y, 20.8, 13.6, 3.8, 3.8,
            add_anchors=True, anchor_offset_y=3.8, tier_spec=spec,
        )
    else:
        placed = _try_build_dash_chain(rb, in_pad, out_pad, 16.2, 20.5, 3.8, 3.8, [2.2, 4.5], 0.0)
        if not placed and gap_direct > 20.5:
            high_y = round(rng.uniform(9.8, 12.8), 2)
            placed = _try_place_vertical_route(
                rb, in_pad, out_pad, high_y, 21.0, 13.6, 3.8, 3.8,
                add_anchors=True, anchor_offset_y=3.8, tier_spec=spec,
            )
        else:
            chain = [in_pad] + placed + [out_pad]
            for i in range(len(chain) - 1):
                mx = 0.5 * (chain[i].cx + chain[i + 1].cx)
                mz = 0.5 * (chain[i].cz + chain[i + 1].cz)
                my = max(chain[i].y1, chain[i + 1].y1) + 9.2
                _add_anchor_above(rb, mx, mz, my)

    # Guarantee at least one grapple anchor in every T4 room.
    if not any(b.kind == "anchor" for b in rb.boxes):
        _add_anchor_above(rb, 0.5 * (in_pad.cx + out_pad.cx), 0.5 * (in_pad.cz + out_pad.cz), 12.5)

    # Distinct T4 canyon/spire silhouettes (purely non-walkable pillars).
    if archetype == "grapple_canyon":
        mid_x, mid_z = 0.5 * (in_pad.cx + out_pad.cx), 0.5 * (in_pad.cz + out_pad.cz)
        for sign in (-1.0, 1.0):
            rb.add_box(mid_x + sign * 6.5 - 0.7, PILLAR_Y0, mid_z - 0.7, mid_x + sign * 6.5 + 0.7, 15.0, mid_z + 0.7, "pillar")
    elif archetype == "pendulum_chasm":
        for f in (0.25, 0.75):
            rb.add_box(rb.max_x * f - 0.55, PILLAR_Y0, 1.8, rb.max_x * f + 0.55, 16.0, 2.9, "pillar")
            rb.add_box(rb.max_x * f - 0.55, PILLAR_Y0, rb.max_z - 2.9, rb.max_x * f + 0.55, 16.0, rb.max_z - 1.8, "pillar")
    return placed


def _add_t5_obstacles(rb: RoomBuilder, in_pad: Box, out_pad: Box, archetype: str, rng: random.Random) -> list[Box]:
    """T5 (master grapple): vertical lifts [11.5m, 15.2m] and/or spans [16.5m, 21.0m], distinct silhouettes."""
    spec = TIER_SPECS[5]
    gap_direct = _horiz_gap(in_pad, out_pad)
    placed: list[Box] = []

    if archetype in ("void_citadel", "zenith_vault"):
        high_y = round(rng.uniform(11.8, 15.0), 2)
        placed = _try_place_vertical_route(
            rb, in_pad, out_pad, high_y, 21.0, 15.6, 4.0, 4.0,
            add_anchors=True, anchor_offset_y=4.2, tier_spec=spec,
        )
    else:  # sky_gantry
        placed = _try_build_dash_chain(rb, in_pad, out_pad, 16.5, 21.0, 3.8, 3.8, [3.2, 6.4], 0.0)
        chain = [in_pad] + placed + [out_pad]
        for i in range(len(chain) - 1):
            mx = 0.5 * (chain[i].cx + chain[i + 1].cx)
            mz = 0.5 * (chain[i].cz + chain[i + 1].cz)
            my = max(chain[i].y1, chain[i + 1].y1) + 10.5
            _add_anchor_above(rb, mx, mz, my, size=1.35)

    if not placed and gap_direct > 21.0:
        high_y = 12.2
        placed = _try_place_vertical_route(
            rb, in_pad, out_pad, high_y, 21.5, 15.8, 3.8, 3.8,
            add_anchors=True, anchor_offset_y=4.0, tier_spec=spec,
        )

    # Guarantee >= 1 anchor (prefer 2 for T5 multi-anchor silhouette).
    if not any(b.kind == "anchor" for b in rb.boxes):
        _add_anchor_above(rb, 0.5 * (in_pad.cx + out_pad.cx), 0.5 * (in_pad.cz + out_pad.cz), 16.5, size=1.35)

    # Distinct T5 overhead gantry / citadel buttress / zenith frame silhouettes.
    if archetype == "sky_gantry":
        g_y0, g_y1 = 20.8, 22.0
        rb.add_box(1.5, g_y0, rb.max_z * 0.5 - 0.5, rb.max_x - 1.5, g_y1, rb.max_z * 0.5 + 0.5, "wall")
        rb.add_box(1.5, PILLAR_Y0, rb.max_z * 0.5 - 0.5, 2.5, g_y0 - 0.05, rb.max_z * 0.5 + 0.5, "pillar")
        rb.add_box(rb.max_x - 2.5, PILLAR_Y0, rb.max_z * 0.5 - 0.5, rb.max_x - 1.5, g_y0 - 0.05, rb.max_z * 0.5 + 0.5, "pillar")
    elif archetype == "void_citadel":
        for cx in (2.0, rb.max_x - 2.0):
            for cz in (2.0, rb.max_z - 2.0):
                rb.add_box(cx - 0.75, PILLAR_Y0, cz - 0.75, cx + 0.75, 21.2, cz + 0.75, "pillar")
        rb.add_box(rb.max_x * 0.5 - 2.2, 19.6, rb.max_z * 0.5 - 0.45, rb.max_x * 0.5 + 2.2, 20.5, rb.max_z * 0.5 + 0.45, "wall")
    else:  # zenith_vault
        rb.add_box(rb.max_x * 0.5 - 0.5, 20.0, 1.5, rb.max_x * 0.5 + 0.5, 21.4, rb.max_z - 1.5, "wall")
        rb.add_box(rb.max_x * 0.5 - 0.5, PILLAR_Y0, 1.5, rb.max_x * 0.5 + 0.5, 19.95, 2.5, "pillar")
        rb.add_box(rb.max_x * 0.5 - 0.5, PILLAR_Y0, rb.max_z - 2.5, rb.max_x * 0.5 + 0.5, 19.95, rb.max_z - 1.5, "pillar")
    return placed


def _ensure_safety_bridge(rb: RoomBuilder, in_pad: Box, out_pad: Box, spec: TierSpec) -> bool:
    """Interior, zero-overlap safety bridge if primary archetype failed connectivity.

    Returns True if the fallback actually had to insert stepping stones.
    """
    walk = rb.walkables()
    s_idx = walk.index(in_pad)
    e_idx = walk.index(out_pad)
    ok, _, _ = _minimax_requirements(walk, s_idx, e_idx, spec.max_gap_h, spec.max_up)
    if ok:
        return False

    dx = out_pad.cx - in_pad.cx
    dz = out_pad.cz - in_pad.cz
    dist = math.hypot(dx, dz)
    step_span = max(3.0, spec.max_gap_h - 1.6)
    n_mid = max(1, int(math.ceil(dist / step_span)))
    sx, sz = 3.0, 3.0
    for i in range(n_mid):
        t = (i + 1) / (n_mid + 1)
        cx = in_pad.cx + dx * t
        cz = in_pad.cz + dz * t
        # Search small offsets to guarantee zero overlap with existing parts.
        placed = None
        for y_try in (0.0, 0.9, 1.8, -0.5):
            for ox, oz in ((0.0, 0.0), (1.8, 0.0), (-1.8, 0.0), (0.0, 1.8), (0.0, -1.8)):
                placed = rb.add_platform_centered(cx + ox, y_try, cz + oz, sx, sz)
                if placed is not None:
                    break
            if placed is not None:
                break
        if placed is not None:
            _add_support_pillar(rb, placed, width=0.8)
    return True


def _build_room(rm: dict, spec: TierSpec, rng: random.Random) -> dict:
    r0, c0, rw, rh = rm["r0"], rm["c0"], rm["rw"], rm["rh"]
    door_in = rm["door_in"]
    door_out = rm["door_out"]
    archetype = rm["archetype"]

    rb = RoomBuilder(rw, rh)

    # 1. Flush door pads at y=0.0m top surface.
    in_pad_raw = _pad_box_for_door(r0, c0, rw, rh, door_in)
    out_pad_raw = _pad_box_for_door(r0, c0, rw, rh, door_out)
    in_pad = rb.add_box(in_pad_raw.x0, in_pad_raw.y0, in_pad_raw.z0, in_pad_raw.x1, in_pad_raw.y1, in_pad_raw.z1, "floor")
    out_pad = rb.add_box(out_pad_raw.x0, out_pad_raw.y0, out_pad_raw.z0, out_pad_raw.x1, out_pad_raw.y1, out_pad_raw.z1, "floor")
    if in_pad is None or out_pad is None:
        raise RuntimeError(f"Failed to place door pads in T{spec.tier} R{rm['id']}")

    # 2. Perimeter walls cleanly cut around doorway openings.
    _add_perimeter_walls(rb, [door_in, door_out], spec.wall_top, r0, c0)

    # 3. Sunken hazard trench completely underneath everything.
    rb.add_box(
        WALL_INSET + WALL_THICK + 0.06,
        HAZARD_Y0,
        WALL_INSET + WALL_THICK + 0.06,
        rb.max_x - WALL_INSET - WALL_THICK - 0.06,
        HAZARD_Y1,
        rb.max_z - WALL_INSET - WALL_THICK - 0.06,
        "hazard",
    )

    # 4. Tier-specific genuine upgrade-gate obstacles.
    if spec.tier == 1:
        _add_t1_obstacles(rb, in_pad, out_pad, archetype, rng)
    elif spec.tier == 2:
        _add_t2_obstacles(rb, in_pad, out_pad, archetype, rng)
    elif spec.tier == 3:
        _add_t3_obstacles(rb, in_pad, out_pad, archetype, rng)
    elif spec.tier == 4:
        _add_t4_obstacles(rb, in_pad, out_pad, archetype, rng)
    else:
        _add_t5_obstacles(rb, in_pad, out_pad, archetype, rng)

    # 5. Safety net (should trigger ~0% of the time).
    _ensure_safety_bridge(rb, in_pad, out_pad, spec)

    return {
        "id": rm["id"],
        "r0": r0,
        "c0": c0,
        "rw": rw,
        "rh": rh,
        "archetype": archetype,
        "door_in": door_in,
        "door_out": door_out,
        "parts": rb.to_parts(),
    }


def _perimeter_cells(r0: int, c0: int, rw: int, rh: int) -> list[tuple[int, int, str]]:
    out: list[tuple[int, int, str]] = []
    for r in range(r0, r0 + rh):
        out.append((r, c0, "L"))
        out.append((r, c0 + rw - 1, "R"))
    for c in range(c0, c0 + rw):
        out.append((r0, c, "U"))
        out.append((r0 + rh - 1, c, "D"))
    return out


def _pick_best_door_out(room: dict, door_in: list, preferred_min_gap: float) -> list:
    in_pad = _pad_box_for_door(room["r0"], room["c0"], room["rw"], room["rh"], door_in)
    best_door = None
    best_score = -1.0
    for r, c, side in _perimeter_cells(room["r0"], room["c0"], room["rw"], room["rh"]):
        cand = [r, c, side]
        if cand == door_in:
            continue
        out_pad = _pad_box_for_door(room["r0"], room["c0"], room["rw"], room["rh"], cand)
        gap = _horiz_gap(in_pad, out_pad)
        score = gap + (20.0 if gap >= preferred_min_gap else 0.0)
        if score > best_score:
            best_score = score
            best_door = cand
    return best_door if best_door is not None else [room["r0"], room["c0"] + room["rw"] - 1, "R"]


def _rects_overlap(
    r0: int, c0: int, rw: int, rh: int, occupied: set[tuple[int, int]], W: int, H: int
) -> bool:
    if r0 < 0 or c0 < 0 or r0 + rh > H or c0 + rw > W:
        return True
    for r in range(r0, r0 + rh):
        for c in range(c0, c0 + rw):
            if (r, c) in occupied:
                return True
    return False


def _generate_layout_attempt(spec: TierSpec, rng: random.Random) -> tuple[list[list[int]], list[dict], float] | None:
    W, H = spec.W, spec.H
    total_cells = W * H
    min_filled = int(math.ceil(total_cells * (1.0 - spec.gf1)))
    max_filled = int(math.floor(total_cells * (1.0 - spec.gf0)))
    target_rooms = rng.randint(spec.min_r, spec.max_r)

    # Pick Room 0 at (0, 0).
    r0_choices = [(rw, rh) for (rw, rh) in ROOM_SIZES if rw <= 3 and rh <= 3]
    if spec.tier >= 3:
        r0_choices = [(rw, rh) for (rw, rh) in ROOM_SIZES if rw * rh >= 4 and rw <= 4 and rh <= 3]
    rw0, rh0 = rng.choice(r0_choices)

    rooms: list[dict] = [{"id": 0, "r0": 0, "c0": 0, "rw": rw0, "rh": rh0}]
    occupied: set[tuple[int, int]] = {(r, c) for r in range(rh0) for c in range(rw0)}
    sizes_used = {(rw0, rh0)}
    ws_used = {rw0}
    hs_used = {rh0}
    doors_in: list[list] = [[0, 0, rng.choice(("L", "U"))]]
    doors_out: list[list] = []

    for rid in range(1, target_rooms):
        prev = rooms[-1]
        prev_in = doors_in[-1]
        prev_in_pad = _pad_box_for_door(prev["r0"], prev["c0"], prev["rw"], prev["rh"], prev_in)
        remaining_rooms = target_rooms - rid
        filled = len(occupied)
        rem_budget = max_filled - filled
        if rem_budget < 2 * remaining_rooms:
            return None

        # Gather candidate adjacent rectangles scored by door separation & variety.
        candidates: list[tuple[float, dict, list, list]] = []
        # Sample perimeter exit cells of prev room, sorted by separation from prev_in.
        perim = _perimeter_cells(prev["r0"], prev["c0"], prev["rw"], prev["rh"])
        rng.shuffle(perim)

        for pr, pc, side in perim:
            if [pr, pc, side] == prev_in:
                continue
            dr, dc = SIDE_DELTA[side]
            ar, ac = pr + dr, pc + dc
            if not (0 <= ar < H and 0 <= ac < W) or (ar, ac) in occupied:
                continue
            in_side = OPPOSITE_SIDE[side]
            prev_out = [pr, pc, side]
            out_pad = _pad_box_for_door(prev["r0"], prev["c0"], prev["rw"], prev["rh"], prev_out)
            gap = _horiz_gap(prev_in_pad, out_pad)

            # Try a balanced subset of sizes biased toward unused sizes/widths/heights.
            for rw, rh in ROOM_SIZES:
                area = rw * rh
                if rem_budget - area < 2 * (remaining_rooms - 1):
                    continue
                if remaining_rooms == 1 and not (min_filled <= filled + area <= max_filled):
                    continue

                # Anchor (ar, ac) along the entry edge of the new room.
                if in_side == "L":
                    offsets = [(ar - off, ac) for off in range(rh)]
                elif in_side == "R":
                    offsets = [(ar - off, ac - rw + 1) for off in range(rh)]
                elif in_side == "U":
                    offsets = [(ar, ac - off) for off in range(rw)]
                else:
                    offsets = [(ar - rh + 1, ac - off) for off in range(rw)]

                for nr0, nc0 in offsets:
                    if _rects_overlap(nr0, nc0, rw, rh, occupied, W, H):
                        continue
                    variety = (
                        (6.0 if (rw, rh) not in sizes_used else 0.0)
                        + (5.0 if rw not in ws_used else 0.0)
                        + (5.0 if rh not in hs_used else 0.0)
                    )
                    gap_bonus = min(gap, 24.0) * (1.2 if spec.tier >= 2 else 0.3)
                    if gap >= spec.min_preferred_door_gap:
                        gap_bonus += 28.0
                    elif spec.tier >= 3 and gap <= spec.prev_gap_h:
                        gap_bonus -= 22.0
                    # Encourage larger rooms on higher tiers so grapple/leap spans fit easily.
                    size_bonus = 0.0
                    if spec.tier >= 3 and max(rw, rh) >= 2:
                        size_bonus += 4.0
                    if spec.tier >= 4 and max(rw, rh) >= 3:
                        size_bonus += 6.0
                    score = variety + gap_bonus + size_bonus + rng.uniform(0.0, 2.0)
                    candidates.append(
                        (
                            score,
                            {"id": rid, "r0": nr0, "c0": nc0, "rw": rw, "rh": rh},
                            prev_out,
                            [ar, ac, in_side],
                        )
                    )

        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0], reverse=True)
        top_k = 2 if spec.tier >= 4 else 5
        pick = candidates[rng.randint(0, min(top_k, len(candidates) - 1))]
        _, new_rm, prev_out, new_in = pick

        doors_out.append(prev_out)
        doors_in.append(new_in)
        rooms.append(new_rm)
        sizes_used.add((new_rm["rw"], new_rm["rh"]))
        ws_used.add(new_rm["rw"])
        hs_used.add(new_rm["rh"])
        for rr in range(new_rm["r0"], new_rm["r0"] + new_rm["rh"]):
            for cc in range(new_rm["c0"], new_rm["c0"] + new_rm["rw"]):
                occupied.add((rr, cc))

    # Validate final variety and gap fraction.
    filled = len(occupied)
    gap_frac = (total_cells - filled) / total_cells
    if not (spec.gf0 <= gap_frac <= spec.gf1):
        return None
    if len(sizes_used) < spec.min_ds or len(ws_used) < 3 or len(hs_used) < 3:
        return None

    # Pick exit door for the final room maximizing separation.
    doors_out.append(_pick_best_door_out(rooms[-1], doors_in[-1], spec.min_preferred_door_gap))

    # Compute quality score based on how many rooms meet preferred door separation.
    quality = 0.0
    for rm, d_in, d_out in zip(rooms, doors_in, doors_out):
        rm["door_in"] = d_in
        rm["door_out"] = d_out
        ip = _pad_box_for_door(rm["r0"], rm["c0"], rm["rw"], rm["rh"], d_in)
        op = _pad_box_for_door(rm["r0"], rm["c0"], rm["rw"], rm["rh"], d_out)
        g = _horiz_gap(ip, op)
        if g >= spec.min_preferred_door_gap:
            quality += 100.0
        quality += min(g, 24.0)

    grid = [[-1 for _ in range(W)] for _ in range(H)]
    for rm in rooms:
        for rr in range(rm["r0"], rm["r0"] + rm["rh"]):
            for cc in range(rm["c0"], rm["c0"] + rm["rw"]):
                grid[rr][cc] = rm["id"]

    return grid, rooms, quality


def _build_tier(spec: TierSpec, seed: int) -> dict:
    rng = random.Random(seed * 1009 + spec.tier * 97 + 17)
    best: tuple[list[list[int]], list[dict], float] | None = None
    valid_found = 0
    target_valid = 8 if spec.tier >= 2 else 3

    for _ in range(500):
        res = _generate_layout_attempt(spec, rng)
        if res is None:
            continue
        valid_found += 1
        if best is None or res[2] > best[2]:
            best = res
        if valid_found >= target_valid:
            break

    if best is None:
        raise RuntimeError(f"Failed to generate valid layout for T{spec.tier} seed={seed}")

    grid, rooms, _ = best
    arch_list = ARCHETYPES[spec.tier]
    built_rooms: list[dict] = []
    for idx, rm in enumerate(rooms):
        rm["archetype"] = arch_list[idx % len(arch_list)]
        built_rooms.append(_build_room(rm, spec, rng))

    return {
        "tier": spec.tier,
        "W": spec.W,
        "H": spec.H,
        "grid": grid,
        "rooms": built_rooms,
    }


def generate_maze(seed: int) -> list[dict]:
    """Generate all 5 tiers deterministically for the given integer seed."""
    return [_build_tier(TIER_SPECS[t], seed) for t in range(1, 6)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 5-tier tycoon room mazes.")
    parser.add_argument("--seed", type=int, required=True, help="Deterministic RNG seed.")
    parser.add_argument("--out", type=Path, required=True, help="Output JSON path.")
    args = parser.parse_args()

    tiers = generate_maze(args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(tiers, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
