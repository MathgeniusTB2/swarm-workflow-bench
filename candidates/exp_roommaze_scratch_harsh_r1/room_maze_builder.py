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
