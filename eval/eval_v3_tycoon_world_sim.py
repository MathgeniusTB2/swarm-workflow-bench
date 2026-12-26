#!/usr/bin/env python3
"""Locked Deterministic Eval Harness v3 for `v3_tycoon_world_sim`.

Evaluates a standalone pure-Python 3 world generator across 25 seeds x 5 Mega-Tower
Tiers (~2,200+ rooms total) with:
  - Mega-grid topology, golden path length, bonus branches, 100% BFS connectivity (1.5 pts)
  - Zero coplanar Z-fighting + zero 3D solid volume interpenetration (1.5 pts)
  - Continuous grounded support graph [zero floating solid parts] (1.0 pt)
  - 50 Hz obstacle-checked forward reachability [K_t passes] (1.5 pts)
  - Continuous inverse strict upgrade-gate rate [K_{t-1} blocked on T2..T5] (1.8 pts)
  - Archetype entropy + verticality + part detail + cross-seed novelty (1.7 pts)
  - Determinism + stdlib-only + 25-seed throughput frontier (1.0 pt)
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import subprocess
import sys
import tempfile
import time
from collections import Counter, deque
from pathlib import Path

CELL_M = 48.0 / 3.57  # 13.445378151260504

TIER_SPECS = {
    1: {"W": 10, "H": 10, "min_r": 11, "max_r": 15, "gf0": 0.18, "gf1": 0.45, "min_ds": 5, "min_path": 6,  "min_bonus": 2},
    2: {"W": 11, "H": 11, "min_r": 13, "max_r": 18, "gf0": 0.20, "gf1": 0.48, "min_ds": 5, "min_path": 7,  "min_bonus": 2},
    3: {"W": 12, "H": 12, "min_r": 15, "max_r": 22, "gf0": 0.22, "gf1": 0.50, "min_ds": 6, "min_path": 8,  "min_bonus": 2},
    4: {"W": 13, "H": 13, "min_r": 17, "max_r": 25, "gf0": 0.22, "gf1": 0.50, "min_ds": 6, "min_path": 9,  "min_bonus": 2},
    5: {"W": 14, "H": 14, "min_r": 20, "max_r": 28, "gf0": 0.22, "gf1": 0.52, "min_ds": 6, "min_path": 10, "min_bonus": 2},
}

KIT_LIMITS = {
    1: {"max_h": 7.2,  "max_up": 4.2,  "tether": 0.0},
    2: {"max_h": 13.5, "max_up": 5.0,  "tether": 0.0},
    3: {"max_h": 16.0, "max_up": 9.5,  "tether": 0.0},
    4: {"max_h": 23.0, "max_up": 15.0, "tether": 22.0},
    5: {"max_h": 32.0, "max_up": 22.0, "tether": 32.0},
}

VALID_KINDS = {"floor", "wall", "platform", "pillar", "anchor", "hazard", "ramp"}
WALKABLE_KINDS = {"floor", "platform", "ramp"}
SOLID_STRUCT_KINDS = {"floor", "wall", "platform", "pillar", "ramp"}
BLOCKER_KINDS = {"wall", "pillar", "hazard"}

SEEDS = [
    1, 7, 13, 29, 42, 73, 99, 137, 199, 256,
    314, 409, 512, 619, 777, 888, 1024, 1337, 1618, 2026,
    2718, 3141, 4096, 6553, 9999,
]


VALID_ROLES = {"main", "bonus", "gate"}
VALID_SIDES = {"L", "R", "U", "D"}


def _is_strict_int(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_finite_num(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _check_stdlib_only(candidate: Path) -> bool:
    if not candidate.exists() or not candidate.is_file():
        return False
    stdlib = getattr(sys, "stdlib_module_names", set())
    cand_dir = candidate.parent
    local_mods = {p.stem for p in cand_dir.glob("*.py")}
    for sub in cand_dir.iterdir():
        if sub.is_dir() and (sub / "__init__.py").exists():
            local_mods.add(sub.name)
    for pyf in cand_dir.rglob("*.py"):
        try:
            tree = ast.parse(pyf.read_text(encoding="utf-8", errors="replace"))
        except (SyntaxError, ValueError, OSError):
            return False
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    top = a.name.split(".")[0]
                    if stdlib and top not in stdlib and top not in local_mods:
                        return False
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    top = node.module.split(".")[0]
                    if stdlib and top not in stdlib and top not in local_mods:
                        return False
            elif isinstance(node, ast.Call):
                is_dyn_import = False
                if isinstance(node.func, ast.Name) and node.func.id == "__import__":
                    is_dyn_import = True
                elif (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr in ("import_module", "__import__")
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "importlib"
                ):
                    is_dyn_import = True
                if is_dyn_import:
                    if not node.args or not isinstance(node.args[0], ast.Constant) or not isinstance(node.args[0].value, str):
                        return False
                    top = node.args[0].value.split(".")[0]
                    if stdlib and top not in stdlib and top not in local_mods:
                        return False
    return True


def _aabb_zfight_and_overlap(boxes: list[tuple[float, float, float, float, float, float, str]]) -> tuple[int, int]:
    """Return (coplanar_zfight_pairs, solid_3d_overlap_pairs)."""
    n = len(boxes)
    zf = 0
    ov = 0
    # 1. Solid 3D interior overlap (> 0.02m on all 3 axes) via sweep on x0
    solid = [(b[0], b[1], b[2], b[3], b[4], b[5], i) for i, b in enumerate(boxes) if b[6] in SOLID_STRUCT_KINDS]
    solid.sort(key=lambda t: t[0])
    ns = len(solid)
    for i in range(ns):
        x10, y10, z10, x11, y11, z11, _ = solid[i]
        for j in range(i + 1, ns):
            x20, y20, z20, x21, y21, z21, _ = solid[j]
            if x20 >= x11 - 0.02:
                break
            if min(y11, y21) - max(y10, y20) > 0.02 and min(z11, z21) - max(z10, z20) > 0.02:
                ov += 1

    # 1b. Non-structural parts (hazard / anchor) must not interpenetrate solid parts (> 0.02m)
    non_solid = [(b[0], b[1], b[2], b[3], b[4], b[5]) for b in boxes if b[6] not in SOLID_STRUCT_KINDS]
    for nx0, ny0, nz0, nx1, ny1, nz1 in non_solid:
        for sx0, sy0, sz0, sx1, sy1, sz1, _ in solid:
            if sx0 >= nx1 - 0.02:
                break
            if sx1 <= nx0 + 0.02:
                continue
            if min(ny1, sy1) - max(ny0, sy0) > 0.02 and min(nz1, sz1) - max(nz0, sz0) > 0.02:
                ov += 1

    # 2. Coplanar same-direction Z-fighting across all parts
    faces_by_axis: list[list[tuple[float, float, float, float, float, int]]] = [[] for _ in range(6)]
    for i, (x0, y0, z0, x1, y1, z1, _) in enumerate(boxes):
        faces_by_axis[0].append((x0, y0, y1, z0, z1, i))
        faces_by_axis[1].append((x1, y0, y1, z0, z1, i))
        faces_by_axis[2].append((y0, x0, x1, z0, z1, i))
        faces_by_axis[3].append((y1, x0, x1, z0, z1, i))
        faces_by_axis[4].append((z0, x0, x1, y0, y1, i))
        faces_by_axis[5].append((z1, x0, x1, y0, y1, i))
    for af in faces_by_axis:
        af.sort(key=lambda f: f[0])
        m = len(af)
        for i in range(m):
            c1, u10, u11, v10, v11, b1 = af[i]
            for j in range(i + 1, m):
                c2, u20, u21, v20, v21, b2 = af[j]
                if c2 - c1 > 1e-3:
                    break
                if b1 == b2:
                    continue
                du = min(u11, u21) - max(u10, u20)
                if du > 1e-4:
                    dv = min(v11, v21) - max(v10, v20)
                    if dv > 1e-4 and du * dv > 1e-3:
                        zf += 1
    return zf, ov


def _grounded_check(boxes: list[tuple[float, float, float, float, float, float, str]]) -> bool:
    """Every solid structural part must connect to y <= 0.10 via AABB touch (tol 0.06m)."""
    solid = [b for b in boxes if b[6] in SOLID_STRUCT_KINDS]
    if not solid:
        return False
    n = len(solid)
    grounded = [False] * n
    q: deque[int] = deque()
    for i, b in enumerate(solid):
        if b[1] <= 0.10:
            grounded[i] = True
            q.append(i)
    tol = 0.06
    while q:
        u = q.popleft()
        ux0, uy0, uz0, ux1, uy1, uz1, _ = solid[u]
        for v in range(n):
            if grounded[v]:
                continue
            vx0, vy0, vz0, vx1, vy1, vz1, _ = solid[v]
            if (ux0 - tol <= vx1 and vx0 - tol <= ux1 and
                uy0 - tol <= vy1 and vy0 - tol <= uy1 and
                uz0 - tol <= vz1 and vz0 - tol <= uz1):
                grounded[v] = True
                q.append(v)
    return all(grounded)


def _segment_hits_aabb(p0: tuple[float, float, float], p1: tuple[float, float, float],
                       box: tuple[float, float, float, float, float, float], pad: float = 0.0) -> bool:
    """Slab ray-segment vs AABB intersection."""
    tmin, tmax = 0.0, 1.0
    for ax in range(3):
        bmin = box[ax] - pad
        bmax = box[ax + 3] + pad
        d = p1[ax] - p0[ax]
        if abs(d) < 1e-9:
            if p0[ax] < bmin or p0[ax] > bmax:
                return False
        else:
            inv = 1.0 / d
            t1 = (bmin - p0[ax]) * inv
            t2 = (bmax - p0[ax]) * inv
            if t1 > t2:
                t1, t2 = t2, t1
            if t1 > tmin:
                tmin = t1
            if t2 < tmax:
                tmax = t2
            if tmin > tmax:
                return False
    return True


def _closest_edge_points(a: tuple[float, float, float, float, float, float],
                         b: tuple[float, float, float, float, float, float]) -> tuple[tuple[float, float, float], tuple[float, float, float], float]:
    """Closest horizontal points on top faces of boxes a and b + horizontal gap."""
    ax0, _, az0, ax1, ay1, az1 = a
    bx0, _, bz0, bx1, by1, bz1 = b
    # Closest x pair
    if ax1 < bx0:
        px, qx = ax1, bx0
    elif bx1 < ax0:
        px, qx = ax0, bx1
    else:
        mx = 0.5 * (max(ax0, bx0) + min(ax1, bx1))
        px = qx = mx
    if az1 < bz0:
        pz, qz = az1, bz0
    elif bz1 < az0:
        pz, qz = az0, bz1
    else:
        mz = 0.5 * (max(az0, bz0) + min(az1, bz1))
        pz = qz = mz
    # Pull points slightly inward (0.2m) from edge when surface allows
    if ax1 - ax0 > 0.5:
        px = min(max(px, ax0 + 0.2), ax1 - 0.2)
    if az1 - az0 > 0.5:
        pz = min(max(pz, az0 + 0.2), az1 - 0.2)
    if bx1 - bx0 > 0.5:
        qx = min(max(qx, bx0 + 0.2), bx1 - 0.2)
    if bz1 - bz0 > 0.5:
        qz = min(max(qz, bz0 + 0.2), bz1 - 0.2)
    gap_x = max(0.0, max(bx0 - ax1, ax0 - bx1))
    gap_z = max(0.0, max(bz0 - az1, az0 - bz1))
    gap_h = math.hypot(gap_x, gap_z)
    return (px, ay1, pz), (qx, by1, qz), gap_h


def _arc_clear_50hz(p0: tuple[float, float, float], p1: tuple[float, float, float],
                    apex_boost: float, blockers: list[tuple[float, float, float, float, float, float]]) -> bool:
    """50 Hz (dt=0.02s) asymmetric ballistic arc (g_rise=-19.62, g_fall=-36.0) checking capsule (r=0.45m, h=1.8m)."""
    if not blockers:
        return True
    g_rise = 19.62
    g_fall = 36.0
    y_peak = max(p0[1], p1[1]) + max(0.3, apex_boost)
    h_up = max(0.05, y_peak - p0[1])
    h_down = max(0.05, y_peak - p1[1])
    t_rise = math.sqrt(2.0 * h_up / g_rise)
    t_fall = math.sqrt(2.0 * h_down / g_fall)
    vy0 = g_rise * t_rise
    total_t = t_rise + t_fall
    steps = max(8, min(60, int(math.ceil(total_t / 0.02))))
    for s in range(1, steps):
        u = s / steps
        tau = u * total_t
        x = p0[0] + (p1[0] - p0[0]) * u
        z = p0[2] + (p1[2] - p0[2]) * u
        if tau <= t_rise:
            y = p0[1] + vy0 * tau - 0.5 * g_rise * tau * tau
        else:
            tf = tau - t_rise
            y = y_peak - 0.5 * g_fall * tf * tf
        # Capsule bounds: radius r=0.45m, height h=1.8m (0.10m foot clearance -> [y+0.10, y+1.80])
        cx0, cy0, cz0 = x - 0.45, y + 0.10, z - 0.45
        cx1, cy1, cz1 = x + 0.45, y + 1.80, z + 0.45
        for bx0, by0, bz0, bx1, by1, bz1 in blockers:
            if cx0 < bx1 and cx1 > bx0 and cy0 < by1 and cy1 > by0 and cz0 < bz1 and cz1 > bz0:
                return False
    return True


def _kit_can_traverse_room(walkables: list[tuple[float, float, float, float, float, float]],
                           anchors: list[tuple[float, float, float]],
                           blockers: list[tuple[float, float, float, float, float, float]],
                           start_idxs: list[int],
                           end_idxs: set[int],
                           kit_tier: int,
                           collect_all: bool = False) -> tuple[bool, set[int]]:
    if not start_idxs or not end_idxs:
        return False, set()
    lim = KIT_LIMITS[kit_tier]
    max_h = lim["max_h"]
    max_up = lim["max_up"]
    tether = lim["tether"]
    base_h = KIT_LIMITS[3]["max_h"] if kit_tier >= 4 else max_h
    base_up = KIT_LIMITS[3]["max_up"] if kit_tier >= 4 else max_up

    n = len(walkables)
    vis = [False] * n
    reachable: set[int] = set()
    q: deque[int] = deque()
    for si in start_idxs:
        if not vis[si]:
            vis[si] = True
            reachable.add(si)
            q.append(si)
            if not collect_all and si in end_idxs:
                return True, reachable

    while q:
        u = q.popleft()
        wa = walkables[u]
        for v in range(n):
            if vis[v]:
                continue
            wb = walkables[v]
            p0, p1, gap_h = _closest_edge_points(wa, wb)
            dy = wb[4] - wa[4]
            if gap_h > max_h or dy > max_up:
                continue

            # Check if grapple tether is needed (beyond K3 jump/dash/leap envelope)
            needs_grapple = (gap_h > base_h) or (dy > base_up)
            if needs_grapple:
                if tether <= 0.0 or not anchors:
                    continue
                mid_y = 0.5 * (p0[1] + p1[1])
                ok_anchor = False
                for ax, ay, az in anchors:
                    if ay < mid_y + 1.5:
                        continue
                    # Distance from takeoff eye (y+1.2m) and landing eye (y+1.2m) to anchor
                    d_takeoff = math.sqrt((ax - p0[0]) ** 2 + (ay - (p0[1] + 1.2)) ** 2 + (az - p0[2]) ** 2)
                    d_land = math.sqrt((ax - p1[0]) ** 2 + (ay - (p1[1] + 1.2)) ** 2 + (az - p1[2]) ** 2)
                    if d_takeoff <= tether and d_land <= tether * 1.15:
                        # Line-of-sight from takeoff eye to anchor must be clear of blockers
                        eye = (p0[0], p0[1] + 1.2, p0[2])
                        if not any(_segment_hits_aabb(eye, (ax, ay, az), blk, pad=0.05) for blk in blockers):
                            ok_anchor = True
                            break
                if not ok_anchor:
                    continue
                apex = max(2.0, min(6.0, dy * 0.35 + 2.0))
            else:
                apex = 1.6 if kit_tier <= 2 else 2.5

            if not _arc_clear_50hz(p0, p1, apex, blockers):
                continue

            vis[v] = True
            reachable.add(v)
            if not collect_all and v in end_idxs:
                return True, reachable
            q.append(v)
    return any(idx in end_idxs for idx in reachable), reachable


def _valid_door(rm: dict, door: object) -> bool:
    if not (isinstance(door, list) and len(door) == 3):
        return False
    dr, dc, side = door[0], door[1], door[2]
    if not (_is_strict_int(dr) and _is_strict_int(dc) and isinstance(side, str) and side in VALID_SIDES):
        return False
    r0, c0, rw, rh = rm["r0"], rm["c0"], rm["rw"], rm["rh"]
    if not (r0 <= dr < r0 + rh and c0 <= dc < c0 + rw):
        return False
    if side == "L":
        return dc == c0
    if side == "R":
        return dc == c0 + rw - 1
    if side == "U":
        return dr == r0
    return dr == r0 + rh - 1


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


def _validate_tier(tier_obj: dict) -> dict:
    empty_res = {
        "grid_ok": False, "geom_ok": False, "grounded_ok": False, "fwd_ok": False,
        "gated_rooms": 0, "gateable_rooms": 0, "t2_t5_rooms": 0,
        "archetypes": [], "arch_sigs": [], "part_multiset": Counter(),
        "vert_spans": [], "part_counts": [], "filled_mask": set(), "errs": [],
    }
    if not isinstance(tier_obj, dict):
        empty_res["errs"] = ["tier entry is not a dict"]
        return empty_res
    errs: list[str] = []
    tier = tier_obj.get("tier")
    if not _is_strict_int(tier) or tier not in TIER_SPECS:
        empty_res["errs"] = [f"invalid tier {tier}"]
        return empty_res

    spec = TIER_SPECS[tier]
    W, H = spec["W"], spec["H"]
    if "W" in tier_obj and (not _is_strict_int(tier_obj["W"]) or tier_obj["W"] != W):
        errs.append(f"T{tier}: bad W={tier_obj.get('W')}")
    if "H" in tier_obj and (not _is_strict_int(tier_obj["H"]) or tier_obj["H"] != H):
        errs.append(f"T{tier}: bad H={tier_obj.get('H')}")

    grid = tier_obj.get("grid")
    rooms = tier_obj.get("rooms")
    grid_ok = len(errs) == 0
    if not isinstance(grid, list) or len(grid) != H or any(not isinstance(r, list) or len(r) != W for r in grid):
        empty_res["errs"] = [f"T{tier}: bad grid dims"]
        return empty_res
    if not isinstance(rooms, list) or not (spec["min_r"] <= len(rooms) <= spec["max_r"]):
        grid_ok = False
        errs.append(f"T{tier}: room count {len(rooms) if isinstance(rooms, list) else -1} not in [{spec['min_r']},{spec['max_r']}]")
        if not isinstance(rooms, list):
            rooms = []

    filled_mask: set[tuple[int, int]] = set()
    for r in range(H):
        for c in range(W):
            cell = grid[r][c]
            if not _is_strict_int(cell) or cell < -1:
                grid_ok = False
                if len(errs) < 8:
                    errs.append(f"T{tier}: invalid grid cell ({r},{c})={cell!r}")
                continue
            if cell != -1:
                filled_mask.add((r, c))
    gap_frac = 1.0 - (len(filled_mask) / (W * H))
    if not (spec["gf0"] <= gap_frac <= spec["gf1"]):
        grid_ok = False
        errs.append(f"T{tier}: gap_frac {gap_frac:.3f} out of [{spec['gf0']},{spec['gf1']}]")

    # Verify non-overlapping rooms match grid 1:1 with strict IDs and roles
    covered: dict[tuple[int, int], int] = {}
    distinct_sizes: set[tuple[int, int]] = set()
    seen_rids: set[int] = set()
    valid_rooms: list[dict] = []
    bonus_rids: list[int] = []
    for rm in rooms:
        if not isinstance(rm, dict):
            grid_ok = False
            errs.append(f"T{tier}: non-dict room")
            continue
        rid = rm.get("id")
        r0, c0, rw, rh = rm.get("r0"), rm.get("c0"), rm.get("rw"), rm.get("rh")
        role = rm.get("role")
        if not (_is_strict_int(rid) and rid >= 0):
            grid_ok = False
            errs.append(f"T{tier}: invalid room id {rid!r}")
            continue
        if rid in seen_rids:
            grid_ok = False
            errs.append(f"T{tier}: duplicate room id {rid}")
            continue
        seen_rids.add(rid)
        if not (isinstance(role, str) and role in VALID_ROLES):
            grid_ok = False
            errs.append(f"T{tier} R{rid}: invalid role {role!r}")
        if not all(_is_strict_int(v) for v in (r0, c0, rw, rh)):
            grid_ok = False
            errs.append(f"T{tier} R{rid}: non-int bounds")
            continue
        if not (1 <= rw <= 4 and 1 <= rh <= 4 and rw * rh >= 2):
            grid_ok = False
            errs.append(f"T{tier} R{rid}: bad size ({rw},{rh})")
            continue
        valid_rooms.append(rm)
        distinct_sizes.add((rw, rh))
        if role == "bonus":
            bonus_rids.append(rid)
        for dr in range(rh):
            for dc in range(rw):
                rr, cc = r0 + dr, c0 + dc
                if not (0 <= rr < H and 0 <= cc < W) or (rr, cc) in covered or grid[rr][cc] != rid:
                    grid_ok = False
                else:
                    covered[(rr, cc)] = rid

    if len(covered) != len(filled_mask):
        grid_ok = False
        errs.append(f"T{tier}: room coverage mismatch ({len(covered)} vs {len(filled_mask)})")
    if len(distinct_sizes) < spec["min_ds"]:
        grid_ok = False
        errs.append(f"T{tier}: distinct sizes {len(distinct_sizes)} < {spec['min_ds']}")

    # BFS cell connectivity from (0,0) + room graph diameter/golden path length + bonus off-path check
    golden_nodes: set[int] = set()
    r_start = -1
    if (0, 0) not in filled_mask:
        grid_ok = False
        errs.append(f"T{tier}: (0,0) is void")
    else:
        vis_c = {(0, 0)}
        dq = deque([(0, 0)])
        room_adj: dict[int, set[int]] = {}
        while dq:
            r, c = dq.popleft()
            ru = grid[r][c]
            room_adj.setdefault(ru, set())
            for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if (nr, nc) in filled_mask:
                    rv = grid[nr][nc]
                    if rv != ru:
                        room_adj[ru].add(rv)
                        room_adj.setdefault(rv, set()).add(ru)
                    if (nr, nc) not in vis_c:
                        vis_c.add((nr, nc))
                        dq.append((nr, nc))
        if len(vis_c) != len(filled_mask):
            grid_ok = False
            errs.append(f"T{tier}: BFS visited {len(vis_c)}/{len(filled_mask)} cells")
        # Room-graph BFS from start room grid[0][0]
        r_start = grid[0][0]
        r_dist = {r_start: 1}
        rq = deque([r_start])
        while rq:
            u = rq.popleft()
            for v in room_adj.get(u, ()):
                if v not in r_dist:
                    r_dist[v] = r_dist[u] + 1
                    rq.append(v)
        max_path = max(r_dist.values()) if r_dist else 0
        if max_path < spec["min_path"]:
            grid_ok = False
            errs.append(f"T{tier}: golden path rooms {max_path} < {spec['min_path']}")
        # Reverse BFS to find all rooms on any shortest path from r_start to a farthest room
        rev_q = deque([u for u, d in r_dist.items() if d == max_path])
        golden_nodes = set(rev_q)
        while rev_q:
            u = rev_q.popleft()
            du = r_dist[u]
            for v in room_adj.get(u, ()):
                if r_dist.get(v) == du - 1 and v not in golden_nodes:
                    golden_nodes.add(v)
                    rev_q.append(v)

    valid_bonus_count = sum(1 for rid in bonus_rids if rid != r_start and rid not in golden_nodes)
    if valid_bonus_count < spec["min_bonus"]:
        grid_ok = False
        errs.append(f"T{tier}: off-path bonus rooms {valid_bonus_count} < {spec['min_bonus']}")

    # Per-room 3D geometry, grounding, and 50 Hz forward+inverse physics
    geom_ok = True
    grounded_ok = True
    fwd_ok = True
    gated_rooms = 0
    gateable_rooms = 0
    t2_t5_rooms = len(rooms) if tier >= 2 else 0
    archetypes: list[str] = []
    arch_sigs: list[tuple] = []
    part_multiset: Counter = Counter()
    vert_spans: list[float] = []
    part_counts: list[int] = []

    for rm in valid_rooms:
        rid = rm["id"]
        rw, rh = rm["rw"], rm["rh"]
        room_w_m, room_h_m = rw * CELL_M, rh * CELL_M
        max_x, max_z = room_w_m + 0.5, room_h_m + 0.5
        arch = str(rm.get("archetype") or "").strip()
        if arch:
            archetypes.append(arch)
        din, dout = rm.get("door_in"), rm.get("door_out")
        if not (_valid_door(rm, din) and _valid_door(rm, dout) and din != dout):
            grid_ok = False
            geom_ok = False
            grounded_ok = False
            fwd_ok = False
            if len(errs) < 8:
                errs.append(f"T{tier} R{rid}: invalid door_in/door_out")
            continue
        parts = rm.get("parts")
        if not isinstance(parts, list) or len(parts) < 6:
            geom_ok = False
            grounded_ok = False
            fwd_ok = False
            continue

        boxes: list[tuple[float, float, float, float, float, float, str]] = []
        walkables: list[tuple[float, float, float, float, float, float]] = []
        blockers: list[tuple[float, float, float, float, float, float]] = []
        hazards: list[tuple[float, float, float, float, float, float]] = []
        anchors: list[tuple[float, float, float]] = []
        meaningful_parts = 0
        counted_anchors = 0
        sig_items: list[tuple] = []

        for pt in parts:
            if not isinstance(pt, dict):
                geom_ok = False
                continue
            kind = pt.get("kind")
            p = pt.get("p")
            sz = pt.get("sz")
            if kind not in VALID_KINDS or not (isinstance(p, list) and len(p) == 3 and isinstance(sz, list) and len(sz) == 3):
                geom_ok = False
                continue
            if not all(_is_finite_num(v) for v in (*p, *sz)):
                geom_ok = False
                continue
            px, py, pz = float(p[0]), float(p[1]), float(p[2])
            sx, sy, szz = float(sz[0]), float(sz[1]), float(sz[2])
            if sx <= 0 or sy <= 0 or szz <= 0:
                geom_ok = False
                continue
            x0, x1 = px - 0.5 * sx, px + 0.5 * sx
            y0, y1 = py - 0.5 * sy, py + 0.5 * sy
            z0, z1 = pz - 0.5 * szz, pz + 0.5 * szz
            if x0 < -0.5 or x1 > max_x or z0 < -0.5 or z1 > max_z or y0 < -4.5 or y1 > 48.5:
                geom_ok = False
                continue
            boxes.append((x0, y0, z0, x1, y1, z1, kind))
            b6 = (x0, y0, z0, x1, y1, z1)
            if kind in WALKABLE_KINDS:
                walkables.append(b6)
            elif kind in BLOCKER_KINDS:
                blockers.append(b6)
                if kind == "hazard":
                    hazards.append(b6)
            elif kind == "anchor":
                anchors.append((px, py, pz))

            # Meaningful part counting (prevents micro-cube & anchor spam inflation)
            if kind in SOLID_STRUCT_KINDS or kind == "hazard":
                if sx >= 0.2 and sy >= 0.1 and szz >= 0.2 and (sx * sy * szz) >= 0.02:
                    meaningful_parts += 1
            elif kind == "anchor":
                if counted_anchors < 3 and min(sx, sy, szz) >= 0.05 and max(sx, sy, szz) <= 3.0:
                    meaningful_parts += 1
                    counted_anchors += 1

            # Quantized normalized layout signature (defeats spoofed archetype names + 1e-4m jitter)
            sig_items.append((
                kind,
                int(round((px / room_w_m) * 10)),
                int(round(py / 1.5)),
                int(round((pz / room_h_m) * 10)),
            ))

        part_counts.append(meaningful_parts)
        if arch and sig_items:
            arch_sigs.append(tuple(sorted(sig_items)))
        if sig_items:
            part_multiset.update(sig_items)

        zf, ov = _aabb_zfight_and_overlap(boxes)
        if zf > 0 or ov > 0:
            geom_ok = False
            if len(errs) < 8:
                errs.append(f"T{tier} R{rid}: zf={zf} solid_ov={ov}")
        if not _grounded_check(boxes):
            grounded_ok = False
            if len(errs) < 8:
                errs.append(f"T{tier} R{rid}: floating solid part")

        # Locate walkable landing pads for door_in and door_out
        ix, iz = _door_local_xz(rm, din)
        ox, oz = _door_local_xz(rm, dout)
        start_idxs = [i for i, b in enumerate(walkables) if b[0] - 1.8 <= ix <= b[3] + 1.8 and b[2] - 1.8 <= iz <= b[5] + 1.8]
        end_idxs = {i for i, b in enumerate(walkables) if b[0] - 1.8 <= ox <= b[3] + 1.8 and b[2] - 1.8 <= oz <= b[5] + 1.8}

        # Check hazards do not overlap door_in or door_out spawn pad player capsule AABB
        for px, pz, idxs in ((ix, iz, start_idxs), (ox, oz, end_idxs)):
            cx0, cx1 = px - 0.45, px + 0.45
            cz0, cz1 = pz - 0.45, pz + 0.45
            for idx in idxs:
                top_y = walkables[idx][4]
                cy0, cy1 = top_y + 0.10, top_y + 1.80
                for hx0, hy0, hz0, hx1, hy1, hz1 in hazards:
                    if cx0 < hx1 and cx1 > hx0 and cy0 < hy1 and cy1 > hy0 and cz0 < hz1 and cz1 > hz0:
                        geom_ok = False
                        if len(errs) < 8:
                            errs.append(f"T{tier} R{rid}: hazard covers door pad")
                        break

        # Check forward reachability with K_tier (collect all reachable walkables for vert span)
        can_cur, reachable = _kit_can_traverse_room(walkables, anchors, blockers, start_idxs, end_idxs, tier, collect_all=(tier >= 2))
        if not can_cur:
            fwd_ok = False
            if tier >= 2:
                vert_spans.append(0.0)
            if len(errs) < 8:
                errs.append(f"T{tier} R{rid}: K{tier} cannot traverse")
        elif tier >= 2:
            gateable_rooms += 1
            if reachable:
                ys = [walkables[idx][4] for idx in reachable]
                vert_spans.append(max(ys) - min(ys))
            else:
                vert_spans.append(0.0)
            can_prev, _ = _kit_can_traverse_room(walkables, anchors, blockers, start_idxs, end_idxs, tier - 1, collect_all=False)
            if not can_prev:
                gated_rooms += 1

    return {
        "grid_ok": grid_ok, "geom_ok": geom_ok, "grounded_ok": grounded_ok, "fwd_ok": fwd_ok,
        "gated_rooms": gated_rooms, "gateable_rooms": gateable_rooms, "t2_t5_rooms": t2_t5_rooms,
        "archetypes": archetypes, "arch_sigs": arch_sigs, "part_multiset": part_multiset,
        "vert_spans": vert_spans, "part_counts": part_counts,
        "filled_mask": filled_mask, "errs": errs[:6],
    }


def _norm_entropy(items: list) -> tuple[int, float]:
    counts = Counter(items)
    n_u = len(counts)
    if n_u < 2 or not items:
        return n_u, 0.0
    tot = len(items)
    ent = -sum((c / tot) * math.log2(c / tot) for c in counts.values())
    return n_u, ent / math.log2(n_u)


def _multiset_jaccard_dist(a: Counter, b: Counter, total_a: int, total_b: int) -> float:
    """Multiset Jaccard distance: 1 - sum(min(a[k], b[k])) / sum(max(a[k], b[k]))."""
    if total_a == 0 and total_b == 0:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    inter = 0
    for k, ca in a.items():
        cb = b.get(k, 0)
        if cb:
            inter += ca if ca < cb else cb
    union = total_a + total_b - inter
    return 0.0 if union <= 0 else 1.0 - (inter / union)


def _cluster_geom_archetypes(sig_tuples: list[tuple], dist_thresh: float = 0.30, max_clusters: int = 30) -> tuple[int, float]:
    """Greedily cluster normalized room part-multisets by Jaccard distance; return (n_clusters, norm_entropy)."""
    if not sig_tuples:
        return 0, 0.0
    counts = Counter(sig_tuples)
    reps: list[tuple[Counter, int]] = []
    cl_counts: list[int] = []
    for sig, freq in sorted(counts.items(), key=lambda x: (-x[1], x[0])):
        c = Counter(sig)
        tot = len(sig)
        best_idx = -1
        best_dist = 2.0
        for idx, (rc, rtot) in enumerate(reps):
            hi = tot if tot >= rtot else rtot
            if hi > 0:
                lo = tot if tot <= rtot else rtot
                min_possible = 1.0 - (lo / hi)
                if min_possible >= best_dist:
                    continue
            d = _multiset_jaccard_dist(c, rc, tot, rtot)
            if d < best_dist:
                best_dist = d
                best_idx = idx
                if best_dist < dist_thresh and len(reps) < max_clusters:
                    break
        if best_dist >= dist_thresh and len(reps) < max_clusters:
            reps.append((c, tot))
            cl_counts.append(freq)
        else:
            cl_counts[best_idx] += freq
    n_c = len(cl_counts)
    if n_c < 2:
        return n_c, 0.0
    tot_all = sum(cl_counts)
    ent = -sum((v / tot_all) * math.log2(v / tot_all) for v in cl_counts)
    return n_c, ent / math.log2(n_c)


def run_eval(candidate: Path) -> dict:
    stdlib_ok = _check_stdlib_only(candidate)
    total_tiers = len(SEEDS) * 5
    grid_pass = geom_pass = ground_pass = fwd_pass = 0
    gated_total = gateable_total = t2_t5_total = 0
    all_archetypes: list[str] = []
    all_arch_sigs: list[tuple] = []
    all_vert_spans: list[float] = []
    all_part_counts: list[int] = []
    t3_masks: list[set[tuple[int, int]]] = []
    seed_part_multisets: list[tuple[Counter, int]] = []
    sample_errs: list[str] = []
    det_ok = False

    if not candidate.exists() or not candidate.is_file():
        return {
            "benchmark": "v3_tycoon_world_sim", "candidate": str(candidate), "score": 0.0,
            "grid_passed": f"0/{total_tiers}", "geom_passed": f"0/{total_tiers}",
            "grounded_passed": f"0/{total_tiers}", "fwd_physics_passed": f"0/{total_tiers}",
            "strict_gate_rate": 0.0, "gated_rooms": "0/0",
            "unique_archetypes": 0, "archetype_entropy": 0.0,
            "unique_geom_archetypes": 0, "geom_archetype_entropy": 0.0,
            "mean_t2_t5_vert_span_m": 0.0, "mean_parts_per_room": 0.0,
            "cross_seed_novelty": 0.0, "grid_novelty": 0.0, "geom_novelty": 0.0,
            "deterministic": False, "stdlib_only": False, "elapsed_sec": 0.0,
            "breakdown": {k: 0.0 for k in ("grid", "geom", "grounded", "fwd_phys", "strict_gate", "arch", "vert", "parts", "novelty", "det_stdlib", "speed")},
            "sample_errors": [f"candidate not found: {candidate}"],
        }

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="eval_v3_ws_") as td:
        root = Path(td)
        seed42_bytes = None
        for seed in SEEDS:
            if time.perf_counter() - t0 > 25.0:
                sample_errs.append(f"seed {seed}: HARD_TIMEOUT (>25s)")
                break
            out_p = root / f"seed_{seed}.json"
            try:
                proc = subprocess.run(
                    [sys.executable, str(candidate), "--seed", str(seed), "--out", str(out_p)],
                    capture_output=True, text=True, timeout=6.0,
                )
            except subprocess.TimeoutExpired:
                sample_errs.append(f"seed {seed}: TIMEOUT")
                continue
            if proc.returncode != 0 or not out_p.exists():
                sample_errs.append(f"seed {seed}: rc={proc.returncode} {proc.stderr[-120:]}")
                continue
            raw = out_p.read_bytes()
            if seed == 42:
                seed42_bytes = raw
            try:
                data = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                sample_errs.append(f"seed {seed}: invalid JSON {exc}")
                continue
            tiers = data["tiers"] if isinstance(data, dict) and "tiers" in data else data
            if not isinstance(tiers, list) or len(tiers) != 5:
                sample_errs.append(f"seed {seed}: expected 5 tiers")
                continue
            seen_tiers: set[int] = set()
            this_seed_parts: Counter = Counter()
            for tobj in tiers:
                tid = tobj.get("tier") if isinstance(tobj, dict) else None
                if not _is_strict_int(tid) or tid not in TIER_SPECS or tid in seen_tiers:
                    if len(sample_errs) < 12:
                        sample_errs.append(f"s{seed}: duplicate/invalid tier {tid!r}")
                    continue
                seen_tiers.add(tid)
                r = _validate_tier(tobj)
                if r["grid_ok"]:
                    grid_pass += 1
                if r["geom_ok"]:
                    geom_pass += 1
                if r["grounded_ok"]:
                    ground_pass += 1
                if r["fwd_ok"]:
                    fwd_pass += 1
                gated_total += r["gated_rooms"]
                gateable_total += r["gateable_rooms"]
                t2_t5_total += r["t2_t5_rooms"]
                all_archetypes.extend(r["archetypes"])
                all_arch_sigs.extend(r["arch_sigs"])
                all_vert_spans.extend(r["vert_spans"])
                all_part_counts.extend(r["part_counts"])
                if len(seed_part_multisets) < 10 and r["part_multiset"]:
                    this_seed_parts.update(r["part_multiset"])
                if tid == 3 and r["filled_mask"]:
                    t3_masks.append(r["filled_mask"])
                if r["errs"] and len(sample_errs) < 12:
                    sample_errs.extend(f"s{seed} {e}" for e in r["errs"][:2])
            if len(seed_part_multisets) < 10 and this_seed_parts:
                seed_part_multisets.append((this_seed_parts, sum(this_seed_parts.values())))

        elapsed = round(time.perf_counter() - t0, 3)

        # Determinism check on seed 42
        if seed42_bytes is not None:
            out_42b = root / "seed_42_b.json"
            try:
                p2 = subprocess.run(
                    [sys.executable, str(candidate), "--seed", "42", "--out", str(out_42b)],
                    capture_output=True, text=True, timeout=6.0,
                )
                det_ok = (p2.returncode == 0 and out_42b.exists() and out_42b.read_bytes() == seed42_bytes)
            except subprocess.TimeoutExpired:
                det_ok = False
                sample_errs.append("seed 42 determinism check: TIMEOUT")

    # Continuous frontier metrics
    denom_gate = max(gateable_total, t2_t5_total)
    gate_rate = (gated_total / denom_gate) if denom_gate > 0 else 0.0
    s_gate = round(1.8 * min(1.0, gate_rate / 0.90), 4)

    n_unique_arch, norm_entropy = _norm_entropy(all_archetypes)
    n_unique_geom_arch, geom_norm_entropy = _cluster_geom_archetypes(all_arch_sigs, dist_thresh=0.30, max_clusters=30)
    eff_unique_arch = min(n_unique_arch, n_unique_geom_arch)
    eff_entropy = min(norm_entropy, geom_norm_entropy)
    s_arch = round(0.5 * min(1.0, eff_unique_arch / 10.0) * min(1.0, eff_entropy / 0.85), 4)

    mean_vert = (sum(all_vert_spans) / len(all_vert_spans)) if all_vert_spans else 0.0
    s_vert = round(0.4 * min(1.0, mean_vert / 7.0), 4)

    mean_parts = (sum(all_part_counts) / len(all_part_counts)) if all_part_counts else 0.0
    s_parts = round(0.3 * min(1.0, mean_parts / 12.0), 4)

    # Cross-seed Jaccard novelty across T3 grids AND normalized room part-multisets
    grid_jacc = []
    for i in range(min(10, len(t3_masks))):
        for j in range(i + 1, min(10, len(t3_masks))):
            u = len(t3_masks[i] | t3_masks[j])
            if u > 0:
                grid_jacc.append(1.0 - len(t3_masks[i] & t3_masks[j]) / u)
    grid_novelty = (sum(grid_jacc) / len(grid_jacc)) if grid_jacc else 0.0

    geom_jacc = []
    for i in range(min(10, len(seed_part_multisets))):
        ca, ta = seed_part_multisets[i]
        for j in range(i + 1, min(10, len(seed_part_multisets))):
            cb, tb = seed_part_multisets[j]
            geom_jacc.append(_multiset_jaccard_dist(ca, cb, ta, tb))
    geom_novelty = (sum(geom_jacc) / len(geom_jacc)) if geom_jacc else 0.0

    mean_novelty = min(grid_novelty, geom_novelty)
    s_novelty = round(0.5 * min(1.0, mean_novelty / 0.45), 4)

    s_det_std = (0.2 if det_ok else 0.0) + (0.2 if stdlib_ok else 0.0)
    if elapsed <= 4.5:
        s_speed = 0.6
    elif elapsed >= 15.0:
        s_speed = 0.0
    else:
        s_speed = round(0.6 * (15.0 - elapsed) / (15.0 - 4.5), 4)

    s_grid = round(1.5 * (grid_pass / total_tiers), 4)
    gate_factor = min(1.0, gate_rate / 0.50)
    geom_nontrivial = min(1.0, 0.5 * (min(1.0, mean_vert / 2.0) + gate_factor))
    s_geom = round(1.5 * (geom_pass / total_tiers) * geom_nontrivial, 4)
    s_ground = round(1.0 * (ground_pass / total_tiers), 4)
    s_fwd = round(1.5 * (fwd_pass / total_tiers) * gate_factor, 4)

    score = round(s_grid + s_geom + s_ground + s_fwd + s_gate + s_arch + s_vert + s_parts + s_novelty + s_det_std + s_speed, 3)

    return {
        "benchmark": "v3_tycoon_world_sim",
        "candidate": str(candidate),
        "score": score,
        "grid_passed": f"{grid_pass}/{total_tiers}",
        "geom_passed": f"{geom_pass}/{total_tiers}",
        "grounded_passed": f"{ground_pass}/{total_tiers}",
        "fwd_physics_passed": f"{fwd_pass}/{total_tiers}",
        "strict_gate_rate": round(gate_rate, 4),
        "gated_rooms": f"{gated_total}/{denom_gate}",
        "unique_archetypes": n_unique_arch,
        "archetype_entropy": round(norm_entropy, 4),
        "unique_geom_archetypes": n_unique_geom_arch,
        "geom_archetype_entropy": round(geom_norm_entropy, 4),
        "mean_t2_t5_vert_span_m": round(mean_vert, 3),
        "mean_parts_per_room": round(mean_parts, 2),
        "cross_seed_novelty": round(mean_novelty, 4),
        "grid_novelty": round(grid_novelty, 4),
        "geom_novelty": round(geom_novelty, 4),
        "deterministic": det_ok,
        "stdlib_only": stdlib_ok,
        "elapsed_sec": elapsed,
        "breakdown": {
            "grid": s_grid, "geom": s_geom, "grounded": s_ground, "fwd_phys": s_fwd,
            "strict_gate": s_gate, "arch": s_arch, "vert": s_vert, "parts": s_parts,
            "novelty": s_novelty, "det_stdlib": s_det_std, "speed": s_speed,
        },
        "sample_errors": sample_errs[:12],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate", type=Path)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    res = run_eval(args.candidate)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(
            f"[v3_tycoon_world_sim] score={res['score']}/10.0  grid={res['grid_passed']}  "
            f"geom={res['geom_passed']}  ground={res['grounded_passed']}  fwd={res['fwd_physics_passed']}  "
            f"strict_gate={res['strict_gate_rate']*100:.1f}%({res['gated_rooms']})  "
            f"arch={res['unique_archetypes']}(H={res['archetype_entropy']})  "
            f"vert={res['mean_t2_t5_vert_span_m']}m  t={res['elapsed_sec']}s"
        )
        if res["sample_errors"]:
            print("  errors:", "; ".join(res["sample_errors"][:5]))
    sys.exit(0 if res["score"] >= 9.5 else 1)


if __name__ == "__main__":
    main()
