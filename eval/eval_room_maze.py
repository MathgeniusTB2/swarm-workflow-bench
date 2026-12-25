#!/usr/bin/env python3
"""Locked Deterministic Eval Harness for `tycoon_room_maze`.

Grades a standalone Python 3 CLI (`room_maze_builder.py`, stdlib only) that
generates all 5 Tycoon Tiers (T1..T5) of random-size rectangular room mazes
with void gaps AND mechanic-integrated 3D room obstacle geometry in physics
meters matching `MotionController.luau`.

CLI contract:
  python3 <candidate.py> --seed <int> --out <json_path>

Scoring (0.0 - 10.0):
  - Grid & topology invariants across 10 seeds: 3.5 pts
  - 3D obstacle geometry & zero Z-fighting across 10 seeds: 3.0 pts
  - Upgrade-gate physics reachability & door clearance: 2.0 pts
  - Determinism (seed 42 byte-identical) + speed (<= 3.0s) + stdlib-only: 1.5 pts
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
from collections import deque
from pathlib import Path

CELL_M = 48.0 / 3.57  # 13.445378... physics meters per grid cell

TIER_SPECS = {
    1: {"W": 6, "H": 6, "min_r": 5, "max_r": 7,  "gf0": 0.16, "gf1": 0.48, "min_ds": 3, "max_gap_h": 7.5,  "max_up": 4.2, "need_anchor": False},
    2: {"W": 7, "H": 7, "min_r": 6, "max_r": 8,  "gf0": 0.20, "gf1": 0.50, "min_ds": 4, "max_gap_h": 13.0, "max_up": 4.8, "need_anchor": False},
    3: {"W": 8, "H": 8, "min_r": 7, "max_r": 9,  "gf0": 0.22, "gf1": 0.52, "min_ds": 4, "max_gap_h": 15.5, "max_up": 8.5, "need_anchor": False},
    4: {"W": 9, "H": 9, "min_r": 8, "max_r": 10, "gf0": 0.22, "gf1": 0.52, "min_ds": 4, "max_gap_h": 22.0, "max_up": 14.0, "need_anchor": True},
    5: {"W": 9, "H": 9, "min_r": 8, "max_r": 11, "gf0": 0.22, "gf1": 0.52, "min_ds": 4, "max_gap_h": 22.0, "max_up": 16.0, "need_anchor": True},
}

VALID_KINDS = {"floor", "wall", "platform", "pillar", "anchor", "hazard"}
SEEDS = [1, 7, 42, 99, 137, 256, 512, 1024, 2026, 9999]


def _is_stdlib_only(script_path: Path) -> bool:
    stdlib = getattr(sys, "stdlib_module_names", set())
    tree = ast.parse(script_path.read_text(encoding="utf-8", errors="replace"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                top = a.name.split(".")[0]
                if stdlib and top not in stdlib:
                    return False
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                top = node.module.split(".")[0]
                if stdlib and top not in stdlib:
                    return False
    return True


def _aabb_coplanar_zfight(boxes: list[tuple[float, float, float, float, float, float]], eps: float = 1e-3, min_area: float = 1e-3) -> int:
    """Count coplanar overlapping face pairs between distinct axis-aligned boxes."""
    faces = []  # (axis, coord, u0, u1, v0, v1, box_idx)
    for i, (x0, y0, z0, x1, y1, z1) in enumerate(boxes):
        faces.append((0, x0, y0, y1, z0, z1, i))
        faces.append((1, x1, y0, y1, z0, z1, i))
        faces.append((2, y0, x0, x1, z0, z1, i))
        faces.append((3, y1, x0, x1, z0, z1, i))
        faces.append((4, z0, x0, x1, y0, y1, i))
        faces.append((5, z1, x0, x1, y0, y1, i))

    zf = 0
    for axis in (0, 1, 2, 3, 4, 5):
        af = [f for f in faces if f[0] == axis]
        af.sort(key=lambda f: f[1])
        n = len(af)
        for i in range(n):
            _, c1, u10, u11, v10, v11, b1 = af[i]
            for j in range(i + 1, n):
                _, c2, u20, u21, v20, v21, b2 = af[j]
                if c2 - c1 > eps:
                    break
                if b1 == b2:
                    continue
                du = min(u11, u21) - max(u10, u20)
                if du <= 1e-4:
                    continue
                dv = min(v11, v21) - max(v10, v20)
                if dv > 1e-4 and du * dv > min_area:
                    zf += 1
    return zf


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


def _validate_tier(tier_obj: dict) -> tuple[bool, bool, bool, list[str]]:
    """Returns (grid_ok, geom_ok, physics_ok, errors)."""
    errs = []
    tier = tier_obj.get("tier")
    if tier not in TIER_SPECS:
        return False, False, False, [f"invalid tier {tier}"]
    spec = TIER_SPECS[tier]
    W, H = spec["W"], spec["H"]

    grid = tier_obj.get("grid")
    rooms = tier_obj.get("rooms")
    if not isinstance(grid, list) or len(grid) != H or any(not isinstance(row, list) or len(row) != W for row in grid):
        return False, False, False, [f"T{tier}: bad grid shape"]
    if not isinstance(rooms, list) or not (spec["min_r"] <= len(rooms) <= spec["max_r"]):
        return False, False, False, [f"T{tier}: room count {len(rooms) if isinstance(rooms, list) else -1} out of [{spec['min_r']},{spec['max_r']}]"]

    grid_ok = True
    geom_ok = True
    phys_ok = True

    seen_cells = set()
    sizes = set()
    ws = set()
    hs = set()
    for idx, rm in enumerate(rooms):
        r0, c0, rw, rh = int(rm["r0"]), int(rm["c0"]), int(rm["rw"]), int(rm["rh"])
        rid = int(rm["id"])
        if not (1 <= rw <= 4 and 1 <= rh <= 4 and rw * rh >= 2):
            grid_ok = False
            errs.append(f"T{tier} R{rid}: invalid size {rw}x{rh}")
        if r0 < 0 or c0 < 0 or r0 + rh > H or c0 + rw > W:
            grid_ok = False
            errs.append(f"T{tier} R{rid}: out of grid bounds")
            continue
        sizes.add((rw, rh))
        ws.add(rw)
        hs.add(rh)
        for rr in range(r0, r0 + rh):
            for cc in range(c0, c0 + rw):
                if (rr, cc) in seen_cells or grid[rr][cc] != rid:
                    grid_ok = False
                    errs.append(f"T{tier} R{rid}: grid mismatch/overlap at ({rr},{cc})")
                seen_cells.add((rr, cc))
        if not rm.get("door_in") or not rm.get("door_out") or rm["door_in"] == rm["door_out"]:
            grid_ok = False
            errs.append(f"T{tier} R{rid}: bad doors")

    filled = sum(1 for r in range(H) for c in range(W) if grid[r][c] != -1)
    if filled != len(seen_cells):
        grid_ok = False
        errs.append(f"T{tier}: orphan grid cells")
    gap_frac = (W * H - filled) / (W * H)
    if not (spec["gf0"] - 1e-6 <= gap_frac <= spec["gf1"] + 1e-6):
        grid_ok = False
        errs.append(f"T{tier}: gap_frac={gap_frac:.3f} outside [{spec['gf0']},{spec['gf1']}]")
    if len(sizes) < spec["min_ds"] or len(ws) < 3 or len(hs) < 3:
        grid_ok = False
        errs.append(f"T{tier}: insufficient size variety sizes={len(sizes)} w={len(ws)} h={len(hs)}")

    open_edges = set()
    for i in range(len(rooms) - 1):
        a = rooms[i].get("door_out")
        b = rooms[i + 1].get("door_in")
        if a and b:
            open_edges.add(((int(a[0]), int(a[1])), (int(b[0]), int(b[1]))))
            open_edges.add(((int(b[0]), int(b[1])), (int(a[0]), int(a[1]))))
    if grid[0][0] == -1:
        grid_ok = False
        errs.append(f"T{tier}: (0,0) is empty")
    else:
        vis = {(0, 0)}
        q = deque([(0, 0)])
        while q:
            r, c = q.popleft()
            rid = grid[r][c]
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < H and 0 <= nc < W and grid[nr][nc] != -1 and (nr, nc) not in vis:
                    if grid[nr][nc] == rid or ((r, c), (nr, nc)) in open_edges:
                        vis.add((nr, nc))
                        q.append((nr, nc))
        if len(vis) != filled:
            grid_ok = False
            errs.append(f"T{tier}: BFS visited {len(vis)}/{filled}")

    for rm in rooms:
        rid = int(rm["id"])
        rw, rh = int(rm["rw"]), int(rm["rh"])
        max_x, max_z = rw * CELL_M, rh * CELL_M
        parts = rm.get("parts")
        if not isinstance(parts, list) or len(parts) < 3:
            geom_ok = False
            phys_ok = False
            errs.append(f"T{tier} R{rid}: missing/too few 3D parts")
            continue

        boxes = []
        walkables = []
        anchors = []
        for pi, pt in enumerate(parts):
            p = pt.get("p")
            sz = pt.get("sz")
            kind = pt.get("kind")
            if kind not in VALID_KINDS or not (isinstance(p, list) and len(p) == 3) or not (isinstance(sz, list) and len(sz) == 3):
                geom_ok = False
                errs.append(f"T{tier} R{rid} P{pi}: bad schema")
                continue
            vals = [float(v) for v in p + sz]
            if not all(math.isfinite(v) for v in vals) or any(v <= 0 for v in vals[3:]):
                geom_ok = False
                errs.append(f"T{tier} R{rid} P{pi}: non-finite or non-positive size")
                continue
            px, py, pz, sx, sy, sz_ = vals
            x0, x1 = px - sx * 0.5, px + sx * 0.5
            y0, y1 = py - sy * 0.5, py + sy * 0.5
            z0, z1 = pz - sz_ * 0.5, pz + sz_ * 0.5
            if x0 < -0.5 or x1 > max_x + 0.5 or z0 < -0.5 or z1 > max_z + 0.5 or y0 < -4.5 or y1 > 24.5:
                geom_ok = False
                errs.append(f"T{tier} R{rid} P{pi}: out of room bounds")
            boxes.append((x0, y0, z0, x1, y1, z1))
            if kind in ("floor", "platform"):
                walkables.append((x0, y0, z0, x1, y1, z1))
            elif kind == "anchor":
                anchors.append((px, py, pz))

        if _aabb_coplanar_zfight(boxes) > 0:
            geom_ok = False
            errs.append(f"T{tier} R{rid}: coplanar Z-fight detected")

        if spec["need_anchor"] and not anchors:
            phys_ok = False
            errs.append(f"T{tier} R{rid}: T{tier} room missing grapple anchor")

        in_x, in_z = _door_local_xz(rm, rm["door_in"])
        out_x, out_z = _door_local_xz(rm, rm["door_out"])

        def _support_idx(qx: float, qz: float) -> int | None:
            for wi, (x0, y0, z0, x1, y1, z1) in enumerate(walkables):
                if x0 - 1.5 <= qx <= x1 + 1.5 and z0 - 1.5 <= qz <= z1 + 1.5:
                    return wi
            return None

        s_idx = _support_idx(in_x, in_z)
        e_idx = _support_idx(out_x, out_z)
        if s_idx is None or e_idx is None:
            phys_ok = False
            errs.append(f"T{tier} R{rid}: missing entrance or exit walkable support")
            continue

        seen_w = {s_idx}
        wq = deque([s_idx])
        while wq:
            u = wq.popleft()
            ux0, uy0, uz0, ux1, uy1, uz1 = walkables[u]
            for v in range(len(walkables)):
                if v in seen_w:
                    continue
                vx0, vy0, vz0, vx1, vy1, vz1 = walkables[v]
                dx = max(0.0, max(ux0 - vx1, vx0 - ux1))
                dz = max(0.0, max(uz0 - vz1, vz0 - uz1))
                h_gap = math.hypot(dx, dz)
                dy_up = vy1 - uy1
                if h_gap <= spec["max_gap_h"] and dy_up <= spec["max_up"]:
                    seen_w.add(v)
                    wq.append(v)
        if e_idx not in seen_w:
            phys_ok = False
            errs.append(f"T{tier} R{rid}: exit platform unreachable under T{tier} physics")

    return grid_ok, geom_ok, phys_ok, errs


def run_eval(script_path: Path) -> dict:
    stdlib_ok = _is_stdlib_only(script_path)
    grid_pass = 0
    geom_pass = 0
    phys_pass = 0
    total_tiers = len(SEEDS) * 5
    errors: list[str] = []
    det_ok = False

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="room_maze_eval_") as td:
        tmp = Path(td)
        seed42_bytes = None
        for seed in SEEDS:
            out_p = tmp / f"seed_{seed}.json"
            proc = subprocess.run(
                [sys.executable, str(script_path), "--seed", str(seed), "--out", str(out_p)],
                capture_output=True, text=True, timeout=15.0,
            )
            if proc.returncode != 0 or not out_p.exists():
                errors.append(f"seed {seed}: rc={proc.returncode} err={proc.stderr[:120]}")
                continue
            raw = out_p.read_bytes()
            if seed == 42:
                seed42_bytes = raw
            try:
                data = json.loads(raw.decode("utf-8"))
            except Exception as e:
                errors.append(f"seed {seed}: invalid JSON ({e})")
                continue
            tiers = data if isinstance(data, list) else data.get("tiers", [])
            seen_t = set()
            for tobj in tiers:
                t = tobj.get("tier")
                if t in seen_t:
                    continue
                seen_t.add(t)
                g_ok, gm_ok, p_ok, e = _validate_tier(tobj)
                if g_ok:
                    grid_pass += 1
                if gm_ok:
                    geom_pass += 1
                if p_ok:
                    phys_pass += 1
                errors.extend(e[:3])

        out_42b = tmp / "seed_42_b.json"
        proc2 = subprocess.run(
            [sys.executable, str(script_path), "--seed", "42", "--out", str(out_42b)],
            capture_output=True, text=True, timeout=15.0,
        )
        if proc2.returncode == 0 and out_42b.exists() and seed42_bytes is not None:
            det_ok = (out_42b.read_bytes() == seed42_bytes)

    elapsed = round(time.perf_counter() - t0, 3)
    s_grid = 3.5 * (grid_pass / total_tiers)
    s_geom = 3.0 * (geom_pass / total_tiers)
    s_phys = 2.0 * (phys_pass / total_tiers)
    s_extra = (0.5 if det_ok else 0.0) + (0.5 if stdlib_ok else 0.0) + (0.5 if elapsed <= 3.0 else (0.25 if elapsed <= 8.0 else 0.0))
    score = round(s_grid + s_geom + s_phys + s_extra, 3)

    return {
        "benchmark": "tycoon_room_maze",
        "candidate": str(script_path),
        "score": score,
        "grid_passed": f"{grid_pass}/{total_tiers}",
        "geom_passed": f"{geom_pass}/{total_tiers}",
        "physics_passed": f"{phys_pass}/{total_tiers}",
        "deterministic": det_ok,
        "stdlib_only": stdlib_ok,
        "elapsed_sec": elapsed,
        "sample_errors": errors[:15],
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
        print(f"[tycoon_room_maze] score={res['score']}/10.0  grid={res['grid_passed']}  geom={res['geom_passed']}  phys={res['physics_passed']}  det={res['deterministic']}  time={res['elapsed_sec']}s")
        for e in res["sample_errors"][:8]:
            print("  -", e)
    sys.exit(0 if res["score"] >= 9.5 else 1)


if __name__ == "__main__":
    main()
