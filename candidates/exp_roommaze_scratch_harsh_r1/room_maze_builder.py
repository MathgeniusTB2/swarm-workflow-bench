#!/usr/bin/env python3
"""Procedural Tycoon Room Maze Generator (Tiers T1-T5, stdlib only).

Generates deterministic random-size rectangular room mazes with void gaps and
mechanic-integrated 3D room obstacle geometry in physics meters matching
MotionController.luau upgrade-gate limits.

CLI:
    python3 room_maze_builder.py --seed <int> --out <output.json>
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import deque
from pathlib import Path

CELL_M = 48.0 / 3.57  # 13.445378151260504 physics meters per grid cell

TIER_SPECS = {
    1: {
        "W": 6, "H": 6, "min_r": 5, "max_r": 7,
        "gf0": 0.16, "gf1": 0.48, "min_ds": 3,
        "max_gap_h": 7.5, "max_up": 4.2,
        "prev_gap_h": 0.0, "prev_up": 0.0,
        "need_anchor": False,
    },
    2: {
        "W": 7, "H": 7, "min_r": 6, "max_r": 8,
        "gf0": 0.20, "gf1": 0.50, "min_ds": 4,
        "max_gap_h": 13.0, "max_up": 4.8,
        "prev_gap_h": 7.5, "prev_up": 4.2,
        "need_anchor": False,
    },
    3: {
        "W": 8, "H": 8, "min_r": 7, "max_r": 9,
        "gf0": 0.22, "gf1": 0.52, "min_ds": 4,
        "max_gap_h": 15.5, "max_up": 8.5,
        "prev_gap_h": 13.0, "prev_up": 4.8,
        "need_anchor": False,
    },
    4: {
        "W": 9, "H": 9, "min_r": 8, "max_r": 10,
        "gf0": 0.22, "gf1": 0.52, "min_ds": 4,
        "max_gap_h": 22.0, "max_up": 14.0,
        "prev_gap_h": 15.5, "prev_up": 8.5,
        "need_anchor": True,
    },
    5: {
        "W": 9, "H": 9, "min_r": 8, "max_r": 11,
        "gf0": 0.22, "gf1": 0.52, "min_ds": 4,
        "max_gap_h": 22.0, "max_up": 16.0,
        "prev_gap_h": 15.5, "prev_up": 14.0,
        "need_anchor": True,
    },
}

# 15 unique (hazard, pillar, wall, anchor) profiles across Tiers 1..5.
# mode:
#   "t1"        - standard T1 stepping room (>=3 walkables, <=7.5m gap, <=4.2m up)
#   "horiz"     - horizontal gate (cut h_gap > prev_gap_h and <= max_gap_h)
#   "vert"      - pure vertical gate (h_gap <= prev_gap_h, prev_up < dy <= max_up)
#   "t5_spire"  - compact vertical climb (h_gap <= 15.5, 14.0 < dy <= 16.0, 1 anchor)
#   "t5_chasm"  - wide horizontal chasm + climb (h_gap > 15.5, 14.0 < dy <= 16.0, 2 anchors)
#   "t5_vault"  - multi-pad vault (>=4 walkables, h_gap <= 15.5, 14.0 < dy <= 16.0, 2 anchors)
ARCHETYPE_DEFS = {
    1: (
        ("stepping_pool", "t1",       (0, 1, 1, 0)),
        ("low_terrace",   "t1",       (1, 0, 1, 0)),
        ("pillar_hop",    "t1",       (1, 1, 0, 0)),
    ),
    2: (
        ("dash_channel",  "horiz",    (1, 1, 1, 0)),
        ("split_bridge",  "horiz",    (2, 0, 1, 0)),
        ("vault_sprint",  "vert",     (1, 2, 0, 0)),
    ),
    3: (
        ("leap_shaft",    "horiz",    (0, 2, 1, 0)),
        ("chimney_step",  "vert",     (2, 1, 1, 0)),
        ("ridge_ascent",  "vert",     (1, 2, 1, 0)),
    ),
    4: (
        ("grapple_span",  "horiz",    (1, 1, 1, 1)),
        ("tether_bridge", "vert",     (1, 2, 1, 2)),
        ("canyon_swing",  "horiz",    (2, 1, 1, 2)),
    ),
    5: (
        ("apex_spire",    "t5_spire", (1, 1, 2, 1)),
        ("chasm_ascent",  "t5_chasm", (2, 2, 1, 2)),
        ("zenith_vault",  "t5_vault", (1, 2, 2, 2)),
    ),
}

SIDE_DIRS = {
    "L": (0, -1),
    "R": (0, 1),
    "U": (-1, 0),
    "D": (1, 0),
}
OPPOSITE_SIDE = {"L": "R", "R": "L", "U": "D", "D": "U"}

PAD_MIN_SZ = 1.6
PAD_H_MIN = 0.65
PAD_MARGIN = 0.25
XZ_SEP = 0.28
GAP_EPS = 0.45
HI_PAD_MARGIN = 0.15
ROOM_EDGE_PAD = 0.20
ANCHOR_ABOVE_PAD = 1.65
ANCHOR_TOP_LIMIT = 23.80


def _r3(val: float) -> float:
    return round(float(val), 4)


def _door_local_xz(rm: dict, door: list) -> tuple[float, float]:
    dr, dc, side = int(door[0]), int(door[1]), str(door[2])
    lr = dr - int(rm["r0"])
    lc = dc - int(rm["c0"])
    cx = (lc + 0.5) * CELL_M
    cz = (lr + 0.5) * CELL_M
    if side == "L":
        return lc * CELL_M + 1.0, cz
    if side == "R":
        return (lc + 1) * CELL_M - 1.0, cz
    if side == "U":
        return cx, lr * CELL_M + 1.0
    return cx, (lr + 1) * CELL_M - 1.0


def _box_from_part(pt: dict) -> tuple[float, float, float, float, float, float]:
    px, py, pz = pt["p"]
    sx, sy, sz = pt["sz"]
    return (
        px - sx * 0.5, py - sy * 0.5, pz - sz * 0.5,
        px + sx * 0.5, py + sy * 0.5, pz + sz * 0.5,
    )


def _make_part(
    px: float, py: float, pz: float,
    sx: float, sy: float, sz: float,
    kind: str,
) -> dict:
    return {
        "p": [_r3(px), _r3(py), _r3(pz)],
        "sz": [_r3(sx), _r3(sy), _r3(sz)],
        "kind": kind,
    }


def _aabb_gap_h(
    a: tuple[float, float, float, float, float, float],
    b: tuple[float, float, float, float, float, float],
) -> float:
    dx = max(0.0, max(a[0] - b[3], b[0] - a[3]))
    dz = max(0.0, max(a[2] - b[5], b[2] - a[5]))
    return math.hypot(dx, dz)


def _xz_overlap_margin(
    a: tuple[float, float, float, float, float, float],
    b: tuple[float, float, float, float, float, float],
    margin: float,
) -> bool:
    return not (
        a[3] + margin <= b[0]
        or b[3] + margin <= a[0]
        or a[5] + margin <= b[2]
        or b[5] + margin <= a[2]
    )


def _door_floor_box(
    qx: float, qz: float,
    sx: float, sz: float,
    y_top: float, sy: float,
    max_x: float, max_z: float,
) -> tuple[float, float, float, float, float, float]:
    hx = sx * 0.5
    hz = sz * 0.5
    cx = min(max(qx, hx + ROOM_EDGE_PAD), max_x - hx - ROOM_EDGE_PAD)
    cz = min(max(qz, hz + ROOM_EDGE_PAD), max_z - hz - ROOM_EDGE_PAD)
    return (cx - hx, y_top - sy, cz - hz, cx + hx, y_top, cz + hz)


def _rect_fits(
    grid: list[list[int]], r0: int, c0: int, rw: int, rh: int, w: int, h: int,
) -> bool:
    if r0 < 0 or c0 < 0 or r0 + rh > h or c0 + rw > w:
        return False
    for r in range(r0, r0 + rh):
        row = grid[r]
        for c in range(c0, c0 + rw):
            if row[c] != -1:
                return False
    return True


def _room_boundary_exits(
    r0: int, c0: int, rw: int, rh: int,
    w: int, h: int,
    grid: list[list[int]],
    forbidden_cell: tuple[int, int],
) -> list[tuple[int, int, str, int, int]]:
    out: list[tuple[int, int, str, int, int]] = []
    for r in range(r0, r0 + rh):
        for c in range(c0, c0 + rw):
            if (r, c) == forbidden_cell:
                continue
            for side, (dr, dc) in SIDE_DIRS.items():
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w and grid[nr][nc] == -1:
                    out.append((r, c, side, nr, nc))
    return out


def _room_exterior_doors(
    r0: int, c0: int, rw: int, rh: int,
    w: int, h: int,
    grid: list[list[int]],
    forbidden_cell: tuple[int, int],
) -> list[list]:
    doors: list[list] = []
    for r in range(r0, r0 + rh):
        for c in range(c0, c0 + rw):
            if (r, c) == forbidden_cell:
                continue
            for side, (dr, dc) in SIDE_DIRS.items():
                nr, nc = r + dr, c + dc
                if not (0 <= nr < h and 0 <= nc < w) or grid[nr][nc] == -1:
                    doors.append([r, c, side])
    return doors


def _generate_layout(tier: int, rng: random.Random) -> tuple[list[list[int]], list[dict]]:
    spec = TIER_SPECS[tier]
    w, h = spec["W"], spec["H"]
    min_r, max_r = spec["min_r"], spec["max_r"]
    gf0, gf1 = spec["gf0"], spec["gf1"]
    min_ds = spec["min_ds"]
    total_cells = w * h

    all_sizes = [
        (rw, rh)
        for rw in range(1, 5)
        for rh in range(1, 5)
        if rw * rh >= 2 and rw <= w and rh <= h
    ]

    for _attempt in range(800):
        target_r = rng.randint(min_r, max_r)
        grid = [[-1] * w for _ in range(h)]
        rooms: list[dict] = []
        used_sizes: set[tuple[int, int]] = set()
        used_ws: set[int] = set()
        used_hs: set[int] = set()

        # Room 0 anchored at (0, 0).
        r0_candidates = [s for s in all_sizes if s[0] * s[1] <= 8]
        rng.shuffle(r0_candidates)
        rw0, rh0 = r0_candidates[0]
        for rr in range(rh0):
            for cc in range(rw0):
                grid[rr][cc] = 0
        rooms.append({
            "id": 0, "r0": 0, "c0": 0, "rw": rw0, "rh": rh0,
            "door_in": None, "door_out": None,
        })
        used_sizes.add((rw0, rh0))
        used_ws.add(rw0)
        used_hs.add(rh0)

        filled = rw0 * rh0
        failed = False
        # Track room 0's reserved exterior door cell after layout is placed.
        prev_in_cell = (-1, -1)

        for rid in range(1, target_r):
            prev = rooms[-1]
            exits = _room_boundary_exits(
                prev["r0"], prev["c0"], prev["rw"], prev["rh"],
                w, h, grid, prev_in_cell,
            )
            if not exits:
                failed = True
                break
            rng.shuffle(exits)

            rooms_left = target_r - rid
            min_fill_needed = math.ceil(total_cells * (1.0 - gf1))
            max_fill_allowed = math.floor(total_cells * (1.0 - gf0))

            placed = False
            for pr, pc, side, nr, nc in exits:
                # Enumerate valid rectangles covering (nr, nc).
                cands: list[tuple[int, int, int, int, int]] = []
                for rw, rh in all_sizes:
                    area = rw * rh
                    if filled + area + (rooms_left - 1) * 2 > max_fill_allowed:
                        continue
                    if filled + area + (rooms_left - 1) * 16 < min_fill_needed:
                        continue
                    for r0 in range(max(0, nr - rh + 1), min(nr, h - rh) + 1):
                        for c0 in range(max(0, nc - rw + 1), min(nc, w - rw) + 1):
                            if _rect_fits(grid, r0, c0, rw, rh, w, h):
                                score = 0
                                if (rw, rh) not in used_sizes:
                                    score += 4
                                if rw not in used_ws:
                                    score += 3
                                if rh not in used_hs:
                                    score += 3
                                score += rng.randint(0, 2)
                                cands.append((score, r0, c0, rw, rh))
                if not cands:
                    continue
                cands.sort(key=lambda x: x[0], reverse=True)
                top_k = min(6, len(cands))
                _, r0, c0, rw, rh = cands[rng.randrange(top_k)]

                for rr in range(r0, r0 + rh):
                    for cc in range(c0, c0 + rw):
                        grid[rr][cc] = rid
                prev["door_out"] = [pr, pc, side]
                door_in = [nr, nc, OPPOSITE_SIDE[side]]
                rooms.append({
                    "id": rid, "r0": r0, "c0": c0, "rw": rw, "rh": rh,
                    "door_in": door_in, "door_out": None,
                })
                used_sizes.add((rw, rh))
                used_ws.add(rw)
                used_hs.add(rh)
                filled += rw * rh
                prev_in_cell = (nr, nc)
                placed = True
                break

            if not placed:
                failed = True
                break

        if failed or len(rooms) != target_r:
            continue

        gap_frac = (total_cells - filled) / total_cells
        if not (gf0 - 1e-9 <= gap_frac <= gf1 + 1e-9):
            continue
        if len(used_sizes) < min_ds or len(used_ws) < 3 or len(used_hs) < 3:
            continue

        # Assign exterior doors on room 0 (door_in) and last room (door_out).
        r0_out = rooms[0]["door_out"]
        r0_ext = _room_exterior_doors(
            rooms[0]["r0"], rooms[0]["c0"], rooms[0]["rw"], rooms[0]["rh"],
            w, h, grid, (r0_out[0], r0_out[1]),
        )
        if not r0_ext:
            continue
        rooms[0]["door_in"] = rng.choice(r0_ext)

        rl = rooms[-1]
        rl_in = rl["door_in"]
        rl_ext = _room_exterior_doors(
            rl["r0"], rl["c0"], rl["rw"], rl["rh"],
            w, h, grid, (rl_in[0], rl_in[1]),
        )
        if not rl_ext:
            continue
        rl["door_out"] = rng.choice(rl_ext)

        return grid, rooms

    raise RuntimeError(f"Failed to generate valid maze layout for tier {tier}")


def _feasible_archetypes_for_room(tier: int, rm: dict) -> list[tuple[str, str, tuple[int, int, int, int]]]:
    """Return archetypes guaranteed feasible for this room's exact post-pad geometry."""
    spec = TIER_SPECS[tier]
    max_x = int(rm["rw"]) * CELL_M
    max_z = int(rm["rh"]) * CELL_M
    in_x, in_z = _door_local_xz(rm, rm["door_in"])
    out_x, out_z = _door_local_xz(rm, rm["door_out"])

    f_in_min = _door_floor_box(in_x, in_z, PAD_MIN_SZ, PAD_MIN_SZ, 0.0, PAD_H_MIN, max_x, max_z)
    f_out_min = _door_floor_box(out_x, out_z, PAD_MIN_SZ, PAD_MIN_SZ, 0.0, PAD_H_MIN, max_x, max_z)
    direct_gap = _aabb_gap_h(f_in_min, f_out_min)

    feasible: list[tuple[str, str, tuple[int, int, int, int]]] = []
    for name, mode, profile in ARCHETYPE_DEFS[tier]:
        if mode == "horiz":
            lo_g = spec["prev_gap_h"] + GAP_EPS
            if direct_gap >= lo_g:
                feasible.append((name, mode, profile))
        elif mode == "t5_chasm":
            lo_g = 15.5 + GAP_EPS
            if direct_gap >= lo_g:
                feasible.append((name, mode, profile))
        else:
            # t1, vert, t5_spire, t5_vault are always feasible in any rw*rh >= 2 room.
            feasible.append((name, mode, profile))
    return feasible


def _find_non_overlapping_pos(
    sx: float, sz: float,
    max_x: float, max_z: float,
    obstacles_xz: list[tuple[float, float, float, float, float, float]],
    margin: float,
    rng: random.Random,
    prefer_x: float | None = None,
    prefer_z: float | None = None,
    max_dist: float | None = None,
) -> tuple[float, float] | None:
    hx = sx * 0.5
    hz = sz * 0.5
    lo_x = hx + ROOM_EDGE_PAD
    hi_x = max_x - hx - ROOM_EDGE_PAD
    lo_z = hz + ROOM_EDGE_PAD
    hi_z = max_z - hz - ROOM_EDGE_PAD
    if lo_x > hi_x or lo_z > hi_z:
        return None

    def _ok(cx: float, cz: float) -> bool:
        box = (cx - hx, 0.0, cz - hz, cx + hx, 1.0, cz + hz)
        if max_dist is not None and prefer_x is not None and prefer_z is not None:
            if math.hypot(cx - prefer_x, cz - prefer_z) > max_dist:
                return False
        for ob in obstacles_xz:
            if _xz_overlap_margin(box, ob, margin):
                return False
        return True

    # Try near preferred point first when provided.
    if prefer_x is not None and prefer_z is not None:
        base_x = min(max(prefer_x, lo_x), hi_x)
        base_z = min(max(prefer_z, lo_z), hi_z)
        if _ok(base_x, base_z):
            return base_x, base_z
        for radius in (0.5, 1.0, 1.6, 2.4, 3.2, 4.2, 5.2, 6.5):
            if max_dist is not None and radius > max_dist + 0.01:
                continue
            for k in range(16):
                ang = (2.0 * math.pi * k) / 16.0
                cx = min(max(base_x + math.cos(ang) * radius, lo_x), hi_x)
                cz = min(max(base_z + math.sin(ang) * radius, lo_z), hi_z)
                if _ok(cx, cz):
                    return cx, cz

    # Random sampling fallback.
    for _ in range(120):
        cx = rng.uniform(lo_x, hi_x)
        cz = rng.uniform(lo_z, hi_z)
        if _ok(cx, cz):
            return cx, cz

    # Deterministic grid sweep fallback.
    nx = max(1, int((hi_x - lo_x) / 1.1))
    nz = max(1, int((hi_z - lo_z) / 1.1))
    for ix in range(nx + 1):
        cx = lo_x + (hi_x - lo_x) * (ix / nx) if nx > 0 else lo_x
        for iz in range(nz + 1):
            cz = lo_z + (hi_z - lo_z) * (iz / nz) if nz > 0 else lo_z
            if _ok(cx, cz):
                return cx, cz
    return None


def _closest_points_xz(
    a: tuple[float, float, float, float, float, float],
    b: tuple[float, float, float, float, float, float],
) -> tuple[float, float, float, float]:
    ax = min(max((b[0] + b[3]) * 0.5, a[0]), a[3])
    az = min(max((b[2] + b[5]) * 0.5, a[2]), a[5])
    bx = min(max(ax, b[0]), b[3])
    bz = min(max(az, b[2]), b[5])
    ax = min(max(bx, a[0]), a[3])
    az = min(max(bz, a[2]), a[5])
    return ax, az, bx, bz


def _reachable_set(
    walkables: list[tuple[float, float, float, float, float, float]],
    start_idx: int,
    max_gap_h: float,
    max_up: float,
    reverse: bool = False,
) -> set[int]:
    vis = {start_idx}
    q = deque([start_idx])
    n = len(walkables)
    while q:
        u = q.popleft()
        ub = walkables[u]
        for v in range(n):
            if v in vis:
                continue
            vb = walkables[v]
            hg = _aabb_gap_h(ub, vb)
            dy_up = (ub[4] - vb[4]) if reverse else (vb[4] - ub[4])
            if hg <= max_gap_h and dy_up <= max_up:
                vis.add(v)
                q.append(v)
    return vis


def _find_cut_edge(
    walkables: list[tuple[float, float, float, float, float, float]],
    s_set: set[int],
    e_idx: int,
) -> tuple[int, int, float, float]:
    """Return (u, v, hg, dy) strictly minimizing horizontal gap first."""
    candidates: list[tuple[float, float, int, int, int]] = []
    n = len(walkables)
    for u in s_set:
        ub = walkables[u]
        for v in range(n):
            if v in s_set:
                continue
            vb = walkables[v]
            hg = _aabb_gap_h(ub, vb)
            dy = vb[4] - ub[4]
            candidates.append((hg, abs(dy), 0 if v == e_idx else 1, u, v))
    if not candidates:
        raise ValueError("No cut edge between S and V\\S")
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    hg, _, _, u, v = candidates[0]
    dy = walkables[v][4] - walkables[u][4]
    return u, v, hg, dy


def _build_pad_chain(
    f_in: tuple[float, float, float, float, float, float],
    f_out: tuple[float, float, float, float, float, float],
    max_x: float, max_z: float,
    min_pads_total: int,
    max_step_gap: float,
    start_y: float,
    end_y: float,
    max_step_up: float,
    pad_sx: float,
    pad_sz: float,
    rng: random.Random,
    stop_gap_target: float | None = None,
) -> list[tuple[float, float, float, float, float, float]]:
    """Build intermediate walkable pads connecting f_in toward f_out."""
    in_cx = (f_in[0] + f_in[3]) * 0.5
    in_cz = (f_in[2] + f_in[5]) * 0.5
    out_cx = (f_out[0] + f_out[3]) * 0.5
    out_cz = (f_out[2] + f_out[5]) * 0.5
    dx = out_cx - in_cx
    dz = out_cz - in_cz
    dist = math.hypot(dx, dz)
    ux = dx / dist if dist > 1e-6 else 1.0
    uz = dz / dist if dist > 1e-6 else 0.0

    placed: list[tuple[float, float, float, float, float, float]] = []
    occupied: list[tuple[float, float, float, float, float, float]] = [f_in, f_out]

    # When stop_gap_target is set, bridge from f_in up to a point whose gap to
    # f_out is strictly within [stop_gap_target, max_step_gap] or as close as possible.
    if stop_gap_target is not None:
        direct_gap = _aabb_gap_h(f_in, f_out)
        if direct_gap > stop_gap_target + 2.0:
            # Place a final pre-cut pad positioned back from f_out along (out -> in).
            cur_box = f_in
            cur_y = start_y
            # Compute how far along the line to place intermediate pads before the gap.
            # Advance iteratively while gap(cur_box, f_out) > stop_gap_target + 2.2.
            for step_i in range(6):
                cur_gap = _aabb_gap_h(cur_box, f_out)
                if cur_gap <= stop_gap_target + 0.6:
                    break
                step_max = min(max_step_gap - 0.8, cur_gap - stop_gap_target - 0.35)
                if step_max <= PAD_MARGIN + 0.3:
                    break
                cur_cx = (cur_box[0] + cur_box[3]) * 0.5
                cur_cz = (cur_box[2] + cur_box[5]) * 0.5
                # Advance by a comfortable stride.
                stride = min(step_max + 0.85 * max(pad_sx, pad_sz), dist * 0.45)
                tx = cur_cx + ux * stride
                tz = cur_cz + uz * stride
                pos = _find_non_overlapping_pos(
                    pad_sx, pad_sz, max_x, max_z, occupied, PAD_MARGIN, rng,
                    prefer_x=tx, prefer_z=tz, max_dist=3.0,
                )
                if pos is None:
                    break
                px, pz = pos
                sy = PAD_H_MIN + 0.03 * (step_i + 1)
                py_top = min(end_y, cur_y + min(0.8, max_step_up * 0.3))
                box = (px - pad_sx * 0.5, py_top - sy, pz - pad_sz * 0.5,
                       px + pad_sx * 0.5, py_top, pz + pad_sz * 0.5)
                # Ensure this pad doesn't accidentally shrink the cut gap below stop_gap_target.
                if _aabb_gap_h(box, f_out) < stop_gap_target:
                    break
                # Ensure this pad is reachable from cur_box.
                if _aabb_gap_h(cur_box, box) > max_step_gap:
                    break
                placed.append(box)
                occupied.append(box)
                cur_box = box
                cur_y = py_top
        # Guarantee total walkables >= min_pads_total by adding side pads near f_in.
        side_tries = 0
        while 2 + len(placed) < min_pads_total and side_tries < 12:
            side_tries += 1
            anchor = f_in if side_tries % 2 == 1 else (placed[0] if placed else f_in)
            acx = (anchor[0] + anchor[3]) * 0.5
            acz = (anchor[2] + anchor[5]) * 0.5
            perp_x, perp_z = -uz, ux
            sgn = 1.0 if side_tries % 2 == 1 else -1.0
            tx = acx + perp_x * sgn * (pad_sx + 1.4)
            tz = acz + perp_z * sgn * (pad_sz + 1.4)
            pos = _find_non_overlapping_pos(
                pad_sx, pad_sz, max_x, max_z, occupied, PAD_MARGIN, rng,
                prefer_x=tx, prefer_z=tz, max_dist=5.5,
            )
            if pos is None:
                continue
            px, pz = pos
            sy = PAD_H_MIN + 0.04 * (len(placed) + 1)
            box = (px - pad_sx * 0.5, start_y - sy, pz - pad_sz * 0.5,
                   px + pad_sx * 0.5, start_y, pz + pad_sz * 0.5)
            if _aabb_gap_h(box, f_out) >= stop_gap_target and _aabb_gap_h(anchor, box) <= max_step_gap:
                placed.append(box)
                occupied.append(box)
        return placed

    # Standard connected bridge from f_in to f_out (all gaps <= max_step_gap).
    direct_gap = _aabb_gap_h(f_in, f_out)
    n_needed = max(0, math.ceil(direct_gap / max(1.0, max_step_gap - 0.8)) - 1)
    n_target = max(n_needed, min_pads_total - 2)
    cur_box = f_in
    cur_y = start_y

    if n_needed > 0:
        for i in range(n_needed):
            frac = (i + 1) / (n_needed + 1)
            tx = in_cx + dx * frac
            tz = in_cz + dz * frac
            pos = _find_non_overlapping_pos(
                pad_sx, pad_sz, max_x, max_z, occupied, PAD_MARGIN, rng,
                prefer_x=tx, prefer_z=tz, max_dist=3.5,
            )
            if pos is None:
                break
            px, pz = pos
            py_top = start_y + (end_y - start_y) * frac
            if py_top - cur_y > max_step_up:
                py_top = cur_y + max_step_up
            sy = PAD_H_MIN + 0.03 * (i + 1)
            box = (px - pad_sx * 0.5, py_top - sy, pz - pad_sz * 0.5,
                   px + pad_sx * 0.5, py_top, pz + pad_sz * 0.5)
            placed.append(box)
            occupied.append(box)
            cur_box = box
            cur_y = py_top

    # Add extra side pads near f_in / chain until min_pads_total is reached.
    extra_tries = 0
    while 2 + len(placed) < n_target + 2 and extra_tries < 14:
        extra_tries += 1
        ref = f_in if extra_tries % 2 == 1 else cur_box
        rcx = (ref[0] + ref[3]) * 0.5
        rcz = (ref[2] + ref[5]) * 0.5
        perp_x, perp_z = -uz, ux
        sgn = 1.0 if extra_tries % 2 == 1 else -1.0
        tx = rcx + perp_x * sgn * (pad_sx + 1.2)
        tz = rcz + perp_z * sgn * (pad_sz + 1.2)
        pos = _find_non_overlapping_pos(
            pad_sx, pad_sz, max_x, max_z, occupied, PAD_MARGIN, rng,
            prefer_x=tx, prefer_z=tz, max_dist=5.5,
        )
        if pos is None:
            continue
        px, pz = pos
        sy = PAD_H_MIN + 0.05 * (len(placed) + 1)
        py_top = start_y + (0.4 * (len(placed) % 2))
        box = (px - pad_sx * 0.5, py_top - sy, pz - pad_sz * 0.5,
               px + pad_sx * 0.5, py_top, pz + pad_sz * 0.5)
        if _aabb_gap_h(ref, box) <= max_step_gap and (py_top - start_y) <= max_step_up:
            placed.append(box)
            occupied.append(box)
    return placed


def _build_room_for_archetype(
    tier: int,
    rm: dict,
    arch_name: str,
    mode: str,
    profile: tuple[int, int, int, int],
    rng: random.Random,
    wall_orient_x: bool,
) -> list[dict]:
    spec = TIER_SPECS[tier]
    n_hazard, n_pillar, n_wall, n_anchor = profile
    max_x = int(rm["rw"]) * CELL_M
    max_z = int(rm["rh"]) * CELL_M
    in_x, in_z = _door_local_xz(rm, rm["door_in"])
    out_x, out_z = _door_local_xz(rm, rm["door_out"])

    prev_gap_h = spec["prev_gap_h"]
    prev_up = spec["prev_up"]
    max_gap_h = spec["max_gap_h"]
    max_up = spec["max_up"]

    is_horiz_gate = mode in ("horiz", "t5_chasm")
    is_vert_gate = mode in ("vert", "t5_spire", "t5_vault")
    min_pads = 4 if mode == "t5_vault" else 3

    # Determine door floor heights.
    in_y = 0.0
    if mode == "t1":
        out_y = _r3(rng.uniform(0.35, 2.2))
    elif mode == "horiz":
        out_y = _r3(rng.uniform(0.4, min(2.4, max_up - 0.5)))
    elif mode == "vert":
        lo_y = prev_up + 0.22
        hi_y = max_up - 0.18
        out_y = _r3(rng.uniform(lo_y, hi_y))
    else:
        # T5: all 3 archetypes require 14.0 < dy <= 16.0.
        lo_y = 14.0 + 0.25
        hi_y = 16.0 - 0.22
        out_y = _r3(rng.uniform(lo_y, hi_y))

    # Pick door pad sizes. For horiz_gate rooms, clamp pad size so actual gap >= lo_g.
    lo_g = (15.5 + GAP_EPS) if mode == "t5_chasm" else (prev_gap_h + GAP_EPS)
    pad_sx = PAD_MIN_SZ
    pad_sz = PAD_MIN_SZ
    if not is_horiz_gate:
        pad_sx = _r3(rng.uniform(1.85, 2.35))
        pad_sz = _r3(rng.uniform(1.85, 2.35))

    f_in = _door_floor_box(in_x, in_z, pad_sx, pad_sz, in_y, PAD_H_MIN, max_x, max_z)
    f_out = _door_floor_box(out_x, out_z, pad_sx, pad_sz, out_y, PAD_H_MIN + 0.02, max_x, max_z)
    if _xz_overlap_margin(f_in, f_out, PAD_MARGIN):
        pad_sx = PAD_MIN_SZ
        pad_sz = PAD_MIN_SZ
        f_in = _door_floor_box(in_x, in_z, pad_sx, pad_sz, in_y, PAD_H_MIN, max_x, max_z)
        f_out = _door_floor_box(out_x, out_z, pad_sx, pad_sz, out_y, PAD_H_MIN + 0.02, max_x, max_z)

    # Walkable boxes list: index 0 = f_in, index 1 = f_out, 2.. = intermediate platforms.
    walkables: list[tuple[float, float, float, float, float, float]] = [f_in, f_out]
    plat_sx = _r3(rng.uniform(1.75, 2.25))
    plat_sz = _r3(rng.uniform(1.75, 2.25))

    if is_horiz_gate:
        hi_g = max_gap_h - HI_PAD_MARGIN
        direct_gap = _aabb_gap_h(f_in, f_out)
        occupied = list(walkables)
        inter: list[tuple[float, float, float, float, float, float]] = []

        in_cx = (f_in[0] + f_in[3]) * 0.5
        in_cz = (f_in[2] + f_in[5]) * 0.5
        out_cx = (f_out[0] + f_out[3]) * 0.5
        out_cz = (f_out[2] + f_out[5]) * 0.5
        dx = out_cx - in_cx
        dz = out_cz - in_cz
        d = math.hypot(dx, dz)
        ux = dx / d if d > 1e-6 else 1.0
        uz = dz / d if d > 1e-6 else 0.0
        perp_x, perp_z = -uz, ux

        if direct_gap > hi_g:
            target_gap = (lo_g + hi_g) * 0.5
            # Binary search along (in_cx, in_cz) -> (out_cx, out_cz) for exact pre-cut pad center.
            hx_p = plat_sx * 0.5
            hz_p = plat_sz * 0.5
            t_lo, t_hi = 0.0, 1.0
            for _ in range(28):
                t_mid = (t_lo + t_hi) * 0.5
                cx = in_cx + dx * t_mid
                cz = in_cz + dz * t_mid
                test_b = (cx - hx_p, in_y - PAD_H_MIN, cz - hz_p, cx + hx_p, in_y, cz + hz_p)
                if _aabb_gap_h(test_b, f_out) > target_gap:
                    t_lo = t_mid
                else:
                    t_hi = t_mid
            t_cut = (t_lo + t_hi) * 0.5
            cut_x = in_cx + dx * t_cut
            cut_z = in_cz + dz * t_cut
            cut_pos = _find_non_overlapping_pos(
                plat_sx, plat_sz, max_x, max_z, occupied, PAD_MARGIN, rng,
                prefer_x=cut_x, prefer_z=cut_z, max_dist=1.8,
            )
            if cut_pos is not None:
                cpx, cpz = cut_pos
                sy = PAD_H_MIN + 0.05
                cut_box = (cpx - hx_p, in_y - sy, cpz - hz_p, cpx + hx_p, in_y, cpz + hz_p)
                cut_gap_out = _aabb_gap_h(cut_box, f_out)
                if lo_g <= cut_gap_out <= hi_g:
                    # Bridge evenly from f_in to cut_box with hops <= prev_gap_h - 0.6.
                    bridge_gap = _aabb_gap_h(f_in, cut_box)
                    n_mid = max(0, math.ceil(bridge_gap / max(1.0, prev_gap_h - 0.8)) - 1)
                    if n_mid > 0:
                        for mi in range(n_mid):
                            frac = (mi + 1) / (n_mid + 1)
                            mx = in_cx + (cpx - in_cx) * frac
                            mz = in_cz + (cpz - in_cz) * frac
                            mpos = _find_non_overlapping_pos(
                                plat_sx, plat_sz, max_x, max_z, occupied + [cut_box], PAD_MARGIN, rng,
                                prefer_x=mx, prefer_z=mz, max_dist=2.5,
                            )
                            if mpos is None:
                                continue
                            px, pz = mpos
                            msy = PAD_H_MIN + 0.03 * (mi + 1)
                            mbox = (px - hx_p, in_y - msy, pz - hz_p, px + hx_p, in_y, pz + hz_p)
                            if _aabb_gap_h(mbox, f_out) >= lo_g:
                                inter.append(mbox)
                                occupied.append(mbox)
                    inter.append(cut_box)
                    occupied.append(cut_box)

        # Ensure walkables >= min_pads with side pads anchored near f_in / inter[0]
        # that stay strictly >= lo_g away from f_out.
        side_tries = 0
        while 2 + len(inter) < min_pads and side_tries < 20:
            side_tries += 1
            ref = f_in if side_tries % 2 == 1 else (inter[0] if inter else f_in)
            rcx = (ref[0] + ref[3]) * 0.5
            rcz = (ref[2] + ref[5]) * 0.5
            sgn = 1.0 if (side_tries % 4 in (1, 2)) else -1.0
            dist_off = (plat_sx + 1.3) + (0.9 * (side_tries // 4))
            tx = rcx + perp_x * sgn * dist_off
            tz = rcz + perp_z * sgn * dist_off
            pos = _find_non_overlapping_pos(
                plat_sx, plat_sz, max_x, max_z, occupied, PAD_MARGIN, rng,
                prefer_x=tx, prefer_z=tz, max_dist=6.0,
            )
            if pos is None:
                continue
            px, pz = pos
            sy = PAD_H_MIN + 0.04 * (len(inter) + 1)
            box = (px - plat_sx * 0.5, in_y - sy, pz - plat_sz * 0.5,
                   px + plat_sx * 0.5, in_y, pz + plat_sz * 0.5)
            if _aabb_gap_h(box, f_out) >= lo_g and _aabb_gap_h(ref, box) <= prev_gap_h:
                inter.append(box)
                occupied.append(box)
        walkables.extend(inter)

    elif is_vert_gate:
        # Pure vertical gate: h_gap from reachable set S to f_out must be <= prev_gap_h,
        # AND every pad in S has y_top == in_y so dy to f_out is strictly in (prev_up, max_up].
        direct_gap = _aabb_gap_h(f_in, f_out)
        occupied = list(walkables)
        inter: list[tuple[float, float, float, float, float, float]] = []

        in_cx = (f_in[0] + f_in[3]) * 0.5
        in_cz = (f_in[2] + f_in[5]) * 0.5
        out_cx = (f_out[0] + f_out[3]) * 0.5
        out_cz = (f_out[2] + f_out[5]) * 0.5
        dx = out_cx - in_cx
        dz = out_cz - in_cz
        d = math.hypot(dx, dz)
        ux = dx / d if d > 1e-6 else 1.0
        uz = dz / d if d > 1e-6 else 0.0
        perp_x, perp_z = -uz, ux

        cur = f_in
        step_limit = max(2.0, prev_gap_h - 1.5)
        if direct_gap > prev_gap_h - 0.5:
            n_steps = max(1, math.ceil(direct_gap / step_limit) - 1)
            for i in range(n_steps):
                frac = (i + 1) / (n_steps + 1)
                tx = in_cx + dx * frac
                tz = in_cz + dz * frac
                pos = _find_non_overlapping_pos(
                    plat_sx, plat_sz, max_x, max_z, occupied, PAD_MARGIN, rng,
                    prefer_x=tx, prefer_z=tz, max_dist=3.0,
                )
                if pos is None:
                    continue
                px, pz = pos
                sy = PAD_H_MIN + 0.03 * (i + 1)
                box = (px - plat_sx * 0.5, in_y - sy, pz - plat_sz * 0.5,
                       px + plat_sx * 0.5, in_y, pz + plat_sz * 0.5)
                inter.append(box)
                occupied.append(box)
                cur = box

        # Add extra side pads (all on the S side at y == in_y) so walkables >= min_pads.
        extra_tries = 0
        while 2 + len(inter) < min_pads and extra_tries < 20:
            extra_tries += 1
            ref = f_in if extra_tries % 2 == 1 else cur
            rcx = (ref[0] + ref[3]) * 0.5
            rcz = (ref[2] + ref[5]) * 0.5
            sgn = 1.0 if (extra_tries % 4 in (1, 2)) else -1.0
            tx = rcx + perp_x * sgn * (plat_sx + 1.4)
            tz = rcz + perp_z * sgn * (plat_sz + 1.4)
            pos = _find_non_overlapping_pos(
                plat_sx, plat_sz, max_x, max_z, occupied, PAD_MARGIN, rng,
                prefer_x=tx, prefer_z=tz, max_dist=6.0,
            )
            if pos is None:
                continue
            px, pz = pos
            sy = PAD_H_MIN + 0.04 * (len(inter) + 1)
            box = (px - plat_sx * 0.5, in_y - sy, pz - plat_sz * 0.5,
                   px + plat_sx * 0.5, in_y, pz + plat_sz * 0.5)
            if _aabb_gap_h(ref, box) <= prev_gap_h:
                inter.append(box)
                occupied.append(box)
        walkables.extend(inter)

    else:
        # T1 standard stepping room.
        inter = _build_pad_chain(
            f_in, f_out, max_x, max_z,
            min_pads_total=min_pads,
            max_step_gap=max_gap_h,
            start_y=in_y,
            end_y=out_y,
            max_step_up=max_up,
            pad_sx=plat_sx,
            pad_sz=plat_sz,
            rng=rng,
            stop_gap_target=None,
        )
        walkables.extend(inter)

    parts: list[dict] = []
    for wi, (x0, y0, z0, x1, y1, z1) in enumerate(walkables):
        kind = "floor" if wi in (0, 1) else "platform"
        parts.append(_make_part(
            (x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5,
            x1 - x0, y1 - y0, z1 - z0, kind,
        ))

    occupied_xz: list[tuple[float, float, float, float, float, float]] = list(walkables)

    # Grapple anchors for T4 & T5.
    if n_anchor > 0:
        s_prev = _reachable_set(walkables, 0, prev_gap_h, prev_up, reverse=False)
        u_idx, v_idx, _hg, _dy = _find_cut_edge(walkables, s_prev, 1)
        ax, az, bx, bz = _closest_points_xz(walkables[u_idx], walkables[v_idx])
        mid_x = (ax + bx) * 0.5
        mid_z = (az + bz) * 0.5

        cut_dx = bx - ax
        cut_dz = bz - az
        cut_len = math.hypot(cut_dx, cut_dz)
        if cut_len < 1e-6:
            ux, uz = 1.0, 0.0
        else:
            ux, uz = cut_dx / cut_len, cut_dz / cut_len
        px_dir, pz_dir = -uz, ux

        max_pad_y = max(w[4] for w in walkables)
        a_sx = _r3(rng.uniform(0.95, 1.30))
        a_sz = _r3(rng.uniform(0.95, 1.30))
        a_sy = _r3(rng.uniform(1.10, 1.55))
        ay0 = min(ANCHOR_TOP_LIMIT - a_sy, max_pad_y + ANCHOR_ABOVE_PAD + rng.uniform(0.05, 0.35))
        ay_mid = ay0 + a_sy * 0.5

        if n_anchor == 1:
            pos = _find_non_overlapping_pos(
                a_sx, a_sz, max_x, max_z, occupied_xz, XZ_SEP, rng,
                prefer_x=mid_x, prefer_z=mid_z, max_dist=0.95,
            )
            if pos is None:
                pos = _find_non_overlapping_pos(
                    a_sx, a_sz, max_x, max_z, occupied_xz, XZ_SEP, rng,
                    prefer_x=mid_x, prefer_z=mid_z, max_dist=4.5,
                )
            if pos is None:
                raise RuntimeError(f"T{tier} {arch_name}: cannot place single anchor")
            cx, cz = pos
            box = (cx - a_sx * 0.5, ay0, cz - a_sz * 0.5,
                   cx + a_sx * 0.5, ay0 + a_sy, cz + a_sz * 0.5)
            occupied_xz.append(box)
            parts.append(_make_part(cx, ay_mid, cz, a_sx, a_sy, a_sz, "anchor"))
        else:
            # Dual anchors: center-to-center >= 3.0m, edge-to-edge >= 1.8m (target >= 2.1m),
            # both centers <= 5.5m from true min-gap cut midpoint.
            half_span = max(1.85, (max(a_sx, a_sz) + 2.15) * 0.5)
            placed_pair = False
            for axis_x, axis_z in ((px_dir, pz_dir), (ux, uz)):
                p1x = mid_x + axis_x * half_span
                p1z = mid_z + axis_z * half_span
                p2x = mid_x - axis_x * half_span
                p2z = mid_z - axis_z * half_span
                pos1 = _find_non_overlapping_pos(
                    a_sx, a_sz, max_x, max_z, occupied_xz, XZ_SEP, rng,
                    prefer_x=p1x, prefer_z=p1z, max_dist=2.2,
                )
                if pos1 is None or math.hypot(pos1[0] - mid_x, pos1[1] - mid_z) > 5.4:
                    continue
                b1 = (pos1[0] - a_sx * 0.5, ay0, pos1[1] - a_sz * 0.5,
                      pos1[0] + a_sx * 0.5, ay0 + a_sy, pos1[1] + a_sz * 0.5)
                temp_occ = occupied_xz + [b1]
                pos2 = _find_non_overlapping_pos(
                    a_sx, a_sz, max_x, max_z, temp_occ, XZ_SEP, rng,
                    prefer_x=p2x, prefer_z=p2z, max_dist=2.2,
                )
                if pos2 is None or math.hypot(pos2[0] - mid_x, pos2[1] - mid_z) > 5.4:
                    continue
                b2 = (pos2[0] - a_sx * 0.5, ay0, pos2[1] - a_sz * 0.5,
                      pos2[0] + a_sx * 0.5, ay0 + a_sy, pos2[1] + a_sz * 0.5)
                c2c = math.hypot(pos1[0] - pos2[0], pos1[1] - pos2[1])
                e2e = _aabb_gap_h(b1, b2)
                if c2c >= 3.0 and e2e >= 1.85:
                    occupied_xz.extend([b1, b2])
                    parts.append(_make_part(pos1[0], ay_mid, pos1[1], a_sx, a_sy, a_sz, "anchor"))
                    parts.append(_make_part(pos2[0], ay_mid + 0.08, pos2[1], a_sx, a_sy, a_sz, "anchor"))
                    placed_pair = True
                    break
            if not placed_pair:
                # Fallback: pick any valid pair within 5.4m of midpoint.
                pos1 = _find_non_overlapping_pos(
                    a_sx, a_sz, max_x, max_z, occupied_xz, XZ_SEP, rng,
                    prefer_x=mid_x + half_span, prefer_z=mid_z, max_dist=5.3,
                )
                if pos1 is None:
                    raise RuntimeError(f"T{tier} {arch_name}: cannot place dual anchor 1")
                b1 = (pos1[0] - a_sx * 0.5, ay0, pos1[1] - a_sz * 0.5,
                      pos1[0] + a_sx * 0.5, ay0 + a_sy, pos1[1] + a_sz * 0.5)
                occ2 = occupied_xz + [b1]
                pos2 = None
                for k in range(24):
                    ang = (2.0 * math.pi * k) / 24.0
                    tx = mid_x + math.cos(ang) * half_span
                    tz = mid_z + math.sin(ang) * half_span
                    cand = _find_non_overlapping_pos(
                        a_sx, a_sz, max_x, max_z, occ2, XZ_SEP, rng,
                        prefer_x=tx, prefer_z=tz, max_dist=5.3,
                    )
                    if cand is None:
                        continue
                    b2 = (cand[0] - a_sx * 0.5, ay0, cand[1] - a_sz * 0.5,
                          cand[0] + a_sx * 0.5, ay0 + a_sy, cand[1] + a_sz * 0.5)
                    if math.hypot(pos1[0] - cand[0], pos1[1] - cand[1]) >= 3.0 and _aabb_gap_h(b1, b2) >= 1.85:
                        pos2 = cand
                        break
                if pos2 is None:
                    raise RuntimeError(f"T{tier} {arch_name}: cannot place dual anchor 2")
                b2 = (pos2[0] - a_sx * 0.5, ay0, pos2[1] - a_sz * 0.5,
                      pos2[0] + a_sx * 0.5, ay0 + a_sy, pos2[1] + a_sz * 0.5)
                occupied_xz.extend([b1, b2])
                parts.append(_make_part(pos1[0], ay_mid, pos1[1], a_sx, a_sy, a_sz, "anchor"))
                parts.append(_make_part(pos2[0], ay_mid + 0.08, pos2[1], a_sx, a_sy, a_sz, "anchor"))

    # Place non-walkable obstacles with varied dimensions & balanced wall orientations.
    for hi in range(n_hazard):
        hsx = _r3(rng.uniform(1.15, 2.35))
        hsz = _r3(rng.uniform(1.15, 2.35))
        hsy = _r3(rng.uniform(0.45, 1.05))
        pos = _find_non_overlapping_pos(hsx, hsz, max_x, max_z, occupied_xz, XZ_SEP, rng)
        if pos is None:
            raise RuntimeError(f"T{tier} {arch_name}: cannot place hazard {hi}")
        hx, hz = pos
        hy0 = 0.05 * hi
        box = (hx - hsx * 0.5, hy0, hz - hsz * 0.5, hx + hsx * 0.5, hy0 + hsy, hz + hsz * 0.5)
        occupied_xz.append(box)
        parts.append(_make_part(hx, hy0 + hsy * 0.5, hz, hsx, hsy, hsz, "hazard"))

    for pi in range(n_pillar):
        psx = _r3(rng.uniform(0.85, 1.55))
        psz = _r3(rng.uniform(0.85, 1.55))
        psy = _r3(rng.uniform(2.20, 5.80))
        pos = _find_non_overlapping_pos(psx, psz, max_x, max_z, occupied_xz, XZ_SEP, rng)
        if pos is None:
            raise RuntimeError(f"T{tier} {arch_name}: cannot place pillar {pi}")
        px, pz = pos
        py0 = 0.04 * pi
        box = (px - psx * 0.5, py0, pz - psz * 0.5, px + psx * 0.5, py0 + psy, pz + psz * 0.5)
        occupied_xz.append(box)
        parts.append(_make_part(px, py0 + psy * 0.5, pz, psx, psy, psz, "pillar"))

    for wli in range(n_wall):
        use_x = wall_orient_x if wli == 0 else (not wall_orient_x)
        if use_x:
            wsx = _r3(rng.uniform(2.85, 4.95))
            wsz = _r3(rng.uniform(0.55, 1.00))
        else:
            wsx = _r3(rng.uniform(0.55, 1.00))
            wsz = _r3(rng.uniform(2.85, 4.95))
        wsy = _r3(rng.uniform(2.10, 4.60))
        pos = _find_non_overlapping_pos(wsx, wsz, max_x, max_z, occupied_xz, XZ_SEP, rng)
        if pos is None:
            raise RuntimeError(f"T{tier} {arch_name}: cannot place wall {wli}")
        wx, wz = pos
        wy0 = 0.06 * wli
        box = (wx - wsx * 0.5, wy0, wz - wsz * 0.5, wx + wsx * 0.5, wy0 + wsy, wz + wsz * 0.5)
        occupied_xz.append(box)
        parts.append(_make_part(wx, wy0 + wsy * 0.5, wz, wsx, wsy, wsz, "wall"))

    return parts


def _verify_room_invariants(tier: int, rm: dict, parts: list[dict]) -> None:
    spec = TIER_SPECS[tier]
    if rm["door_in"][:2] == rm["door_out"][:2]:
        raise AssertionError(f"T{tier} R{rm['id']}: same-cell doors")
    walkables = [_box_from_part(pt) for pt in parts if pt["kind"] in ("floor", "platform")]
    if len(walkables) < 3:
        raise AssertionError(f"T{tier} R{rm['id']}: <3 walkable pads")
    in_x, in_z = _door_local_xz(rm, rm["door_in"])
    out_x, out_z = _door_local_xz(rm, rm["door_out"])
    if not (walkables[0][0] <= in_x <= walkables[0][3] and walkables[0][2] <= in_z <= walkables[0][5]):
        raise AssertionError(f"T{tier} R{rm['id']}: door_in missing exact support")
    if not (walkables[1][0] <= out_x <= walkables[1][3] and walkables[1][2] <= out_z <= walkables[1][5]):
        raise AssertionError(f"T{tier} R{rm['id']}: door_out missing exact support")

    fwd = _reachable_set(walkables, 0, spec["max_gap_h"], spec["max_up"], reverse=False)
    rev = _reachable_set(walkables, 1, spec["max_gap_h"], spec["max_up"], reverse=True)
    if 1 not in fwd or len(fwd) != len(walkables) or len(rev) != len(walkables):
        raise AssertionError(
            f"T{tier} R{rm['id']}: BFS reachability fail fwd={len(fwd)}/{len(walkables)} rev={len(rev)}/{len(walkables)}"
        )
    if tier >= 2:
        prev_reach = _reachable_set(walkables, 0, spec["prev_gap_h"], spec["prev_up"], reverse=False)
        if 1 in prev_reach:
            raise AssertionError(f"T{tier} R{rm['id']}: bypassed T{tier - 1} upgrade gate")


def _build_tier(tier: int, seed: int) -> dict:
    rng = random.Random((seed * 1000003) ^ (tier * 972663749))
    grid, rooms = _generate_layout(tier, rng)
    spec = TIER_SPECS[tier]

    arch_counts: dict[str, int] = {name: 0 for name, _, _ in ARCHETYPE_DEFS[tier]}
    wall_orient_x = rng.random() < 0.5

    for rm in rooms:
        feasible = _feasible_archetypes_for_room(tier, rm)
        # Balance archetype usage across rooms in the tier while keeping determinism.
        rng.shuffle(feasible)
        feasible.sort(key=lambda item: arch_counts[item[0]])
        arch_name, mode, profile = feasible[0]
        parts = _build_room_for_archetype(tier, rm, arch_name, mode, profile, rng, wall_orient_x)
        _verify_room_invariants(tier, rm, parts)
        rm["archetype"] = arch_name
        rm["parts"] = parts
        arch_counts[arch_name] += 1
        wall_orient_x = not wall_orient_x

    return {
        "tier": tier,
        "W": spec["W"],
        "H": spec["H"],
        "grid": grid,
        "rooms": rooms,
    }


def generate_all_tiers(seed: int) -> list[dict]:
    return [_build_tier(tier, seed) for tier in range(1, 6)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate T1-T5 Tycoon room mazes.")
    parser.add_argument("--seed", type=int, required=True, help="Deterministic integer seed.")
    parser.add_argument("--out", type=Path, required=True, help="Output JSON path.")
    args = parser.parse_args()

    tiers = generate_all_tiers(args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(tiers, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
