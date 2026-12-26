#!/usr/bin/env python3
"""Standalone GLB 2.0 & Luau 3D Z-Fighting and Geometry Auditor (stdlib only).

Features:
- GLB 2.0 parsing (byteStride, byteOffset, 5121/5123/5125 indices, 5126 VEC3,
  indexed & non-indexed, node matrix/TRS, multi-scene isolation, cycle guards,
  overflow-safe huge-scale geometry, strict bounds/non-finite validation).
- Hybrid 2-tier 2D/3D broadphase using Python (cu, cv) tuple keys (zero bit
  packing corruption) and coarse-to-fine block indexing for fast large-vs-small
  and 250k+ mixed triangle stress performance.
- Exact origin-invariant coplanar overlap detection via Sutherland-Hodgman
  clipping and relative plane-distance evaluation.
- Pure-Python Luau evaluator with parent-linked lexical scopes, type-annotation
  skipping, multi-return functions, bool/int/string table keys, ipairs/pairs,
  table/string/math libraries with safe domain handling, and dict/array presets.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
GLB_MAGIC = 0x46546C67
GLB_CHUNK_JSON = 0x4E4F534A
GLB_CHUNK_BIN = 0x004E4942
COMP_UBYTE = 5121
COMP_USHORT = 5123
COMP_UINT = 5125
COMP_FLOAT = 5126
INDEX_FMT = {COMP_UBYTE: ("<B", 1), COMP_USHORT: ("<H", 2), COMP_UINT: ("<I", 4)}
DEG_AREA_EPS = 1e-9
BLOCK_OVERLAP_AREA_EPS = 1e-4
NORMAL_ALIGN_MIN_DOT = 0.9986  # ~3.0 degrees
OOB_X = 40.0
OOB_Z = 40.0
OOB_Y_MIN = -18.0
OOB_Y_MAX = 56.0
MAX_NODE_VISITS = 100_000
MAX_SMALL_CELLS = 16
COARSE_FACTOR = 16
MAX_LUAU_STEPS = 250_000
MAX_LUAU_CALL_DEPTH = 128

_isfinite = math.isfinite
_sqrt = math.sqrt
_floor = math.floor


# ---------------------------------------------------------------------------
# 4x4 Row-Major Matrix & Vector Helpers
# ---------------------------------------------------------------------------
_IDENTITY = (
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
)


def _mat_mul(a: tuple[float, ...], b: tuple[float, ...]) -> tuple[float, ...]:
    a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15 = a
    b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15 = b
    return (
        a0*b0 + a1*b4 + a2*b8 + a3*b12,
        a0*b1 + a1*b5 + a2*b9 + a3*b13,
        a0*b2 + a1*b6 + a2*b10 + a3*b14,
        a0*b3 + a1*b7 + a2*b11 + a3*b15,
        a4*b0 + a5*b4 + a6*b8 + a7*b12,
        a4*b1 + a5*b5 + a6*b9 + a7*b13,
        a4*b2 + a5*b6 + a6*b10 + a7*b14,
        a4*b3 + a5*b7 + a6*b11 + a7*b15,
        a8*b0 + a9*b4 + a10*b8 + a11*b12,
        a8*b1 + a9*b5 + a10*b9 + a11*b13,
        a8*b2 + a9*b6 + a10*b10 + a11*b14,
        a8*b3 + a9*b7 + a10*b11 + a11*b15,
        a12*b0 + a13*b4 + a14*b8 + a15*b12,
        a12*b1 + a13*b5 + a14*b9 + a15*b13,
        a12*b2 + a13*b6 + a14*b10 + a15*b14,
        a12*b3 + a13*b7 + a14*b11 + a15*b15,
    )


def _mat_is_finite(m: tuple[float, ...]) -> bool:
    for v in m:
        if not _isfinite(v):
            return False
    return True


def _mat_is_identity(m: tuple[float, ...]) -> bool:
    return m == _IDENTITY


def _node_local_matrix(node: dict[str, Any]) -> tuple[tuple[float, ...], bool]:
    """Return (row_major_4x4, ok). ok=False if non-finite."""
    if "matrix" in node:
        raw = node["matrix"]
        if not isinstance(raw, list) or len(raw) != 16:
            return _IDENTITY, False
        try:
            vals = [float(x) for x in raw]
        except Exception:
            return _IDENTITY, False
        # glTF matrices are column-major; transpose to row-major.
        m = (
            vals[0], vals[4], vals[8], vals[12],
            vals[1], vals[5], vals[9], vals[13],
            vals[2], vals[6], vals[10], vals[14],
            vals[3], vals[7], vals[11], vals[15],
        )
        return m, _mat_is_finite(m)

    t = node.get("translation", (0.0, 0.0, 0.0))
    r = node.get("rotation", (0.0, 0.0, 0.0, 1.0))
    s = node.get("scale", (1.0, 1.0, 1.0))
    try:
        tx, ty, tz = float(t[0]), float(t[1]), float(t[2])
        qx, qy, qz, qw = float(r[0]), float(r[1]), float(r[2]), float(r[3])
        sx, sy, sz = float(s[0]), float(s[1]), float(s[2])
    except Exception:
        return _IDENTITY, False

    if not (
        _isfinite(tx) and _isfinite(ty) and _isfinite(tz)
        and _isfinite(qx) and _isfinite(qy) and _isfinite(qz) and _isfinite(qw)
        and _isfinite(sx) and _isfinite(sy) and _isfinite(sz)
    ):
        return _IDENTITY, False

    qlen_sq = qx*qx + qy*qy + qz*qz + qw*qw
    if not _isfinite(qlen_sq) or qlen_sq == 0.0:
        qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0
    elif abs(qlen_sq - 1.0) > 1e-12:
        inv = 1.0 / _sqrt(qlen_sq)
        qx *= inv
        qy *= inv
        qz *= inv
        qw *= inv

    xx, yy, zz = qx*qx, qy*qy, qz*qz
    xy, xz, yz = qx*qy, qx*qz, qy*qz
    wx, wy, wz = qw*qx, qw*qy, qw*qz

    m = (
        (1.0 - 2.0*(yy + zz)) * sx, (2.0*(xy - wz)) * sy,       (2.0*(xz + wy)) * sz,       tx,
        (2.0*(xy + wz)) * sx,       (1.0 - 2.0*(xx + zz)) * sy, (2.0*(yz - wx)) * sz,       ty,
        (2.0*(xz - wy)) * sx,       (2.0*(yz + wx)) * sy,       (1.0 - 2.0*(xx + yy)) * sz, tz,
        0.0,                        0.0,                        0.0,                        1.0,
    )
    return m, _mat_is_finite(m)


# ---------------------------------------------------------------------------
# 2D Polygon Clipping & Exact Coplanar Overlap Narrowphase
# ---------------------------------------------------------------------------
def _poly_area_2d(pts: list[tuple[float, float]]) -> float:
    n = len(pts)
    if n < 3:
        return 0.0
    acc = 0.0
    x0, y0 = pts[0]
    for i in range(1, n - 1):
        ax = pts[i][0] - x0
        ay = pts[i][1] - y0
        bx = pts[i + 1][0] - x0
        by = pts[i + 1][1] - y0
        acc += ax * by - ay * bx
    return 0.5 * abs(acc)


def _clip_poly_against_edge(
    subj: list[tuple[float, float]],
    ex1: float, ey1: float,
    ex2: float, ey2: float,
) -> list[tuple[float, float]]:
    if not subj:
        return []
    dx = ex2 - ex1
    dy = ey2 - ey1
    out: list[tuple[float, float]] = []
    px, py = subj[-1]
    prev_d = dx * (py - ey1) - dy * (px - ex1)
    prev_in = prev_d >= 0.0
    for cx, cy in subj:
        cur_d = dx * (cy - ey1) - dy * (cx - ex1)
        cur_in = cur_d >= 0.0
        if cur_in:
            if not prev_in:
                denom = prev_d - cur_d
                if denom != 0.0:
                    t = prev_d / denom
                    out.append((px + t * (cx - px), py + t * (cy - py)))
                else:
                    out.append((cx, cy))
            out.append((cx, cy))
        elif prev_in:
            denom = prev_d - cur_d
            if denom != 0.0:
                t = prev_d / denom
                out.append((px + t * (cx - px), py + t * (cy - py)))
        px, py = cx, cy
        prev_d = cur_d
        prev_in = cur_in
    return out


def _ensure_ccw(tri: list[tuple[float, float]]) -> list[tuple[float, float]]:
    (x0, y0), (x1, y1), (x2, y2) = tri
    if (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0) < 0.0:
        return [tri[0], tri[2], tri[1]]
    return tri


def _intersect_tri_2d(
    a: list[tuple[float, float]],
    b: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    poly = _ensure_ccw(a)
    clip = _ensure_ccw(b)
    for i in range(3):
        ex1, ey1 = clip[i]
        ex2, ey2 = clip[(i + 1) % 3]
        poly = _clip_poly_against_edge(poly, ex1, ey1, ex2, ey2)
        if not poly:
            return []
    return poly


def _canonical_normal_and_axis(nx: float, ny: float, nz: float) -> tuple[float, float, float, int]:
    """Antipodally canonicalize unit normal and pick dominant projection axis (0/1/2)."""
    tol = 1e-9
    # Canonical sign: n and -n always map to the same vector.
    if nx < -tol:
        nx, ny, nz = -nx, -ny, -nz
    elif abs(nx) <= tol:
        if ny < -tol:
            nx, ny, nz = -nx, -ny, -nz
        elif abs(ny) <= tol and nz < 0.0:
            nx, ny, nz = -nx, -ny, -nz
    ax, ay, az = abs(nx), abs(ny), abs(nz)
    if ax >= ay - tol and ax >= az - tol:
        axis = 0
    elif ay >= az - tol:
        axis = 1
    else:
        axis = 2
    return nx, ny, nz, axis


# Triangle record tuple layout (compact for fast 250k+ handling):
#   0: p0 (x, y, z)
#   1: n  (nx, ny, nz)  -- canonical unit normal
#   2: u_min, 3: u_max, 4: v_min, 5: v_max, 6: w_min, 7: w_max
#   8: (u0, v0), 9: (u1, v1), 10: (u2, v2)
#  11: scaled_flag (bool) -- True if coordinates exceeded 1e100
def _build_tri_record(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
) -> tuple[int, tuple[Any, ...]] | None:
    """Return (axis, record) or None if degenerate."""
    x0, y0, z0 = p0
    x1, y1, z1 = p1
    x2, y2, z2 = p2

    e1x, e1y, e1z = x1 - x0, y1 - y0, z1 - z0
    e2x, e2y, e2z = x2 - x0, y2 - y0, z2 - z0

    max_e = max(abs(e1x), abs(e1y), abs(e1z), abs(e2x), abs(e2y), abs(e2z))
    if not _isfinite(max_e):
        return None
    if max_e == 0.0:
        return None

    scaled = max_e > 1e100
    if scaled:
        inv_s = 1.0 / max_e
        e1x *= inv_s
        e1y *= inv_s
        e1z *= inv_s
        e2x *= inv_s
        e2y *= inv_s
        e2z *= inv_s

    nx = e1y * e2z - e1z * e2y
    ny = e1z * e2x - e1x * e2z
    nz = e1x * e2y - e1y * e2x
    nlen_sq = nx * nx + ny * ny + nz * nz
    if not _isfinite(nlen_sq) or nlen_sq == 0.0:
        return None
    nlen = _sqrt(nlen_sq)
    if not scaled and 0.5 * nlen <= DEG_AREA_EPS:
        return None

    inv_n = 1.0 / nlen
    nx, ny, nz, axis = _canonical_normal_and_axis(nx * inv_n, ny * inv_n, nz * inv_n)

    if axis == 0:
        u0, v0, w0 = y0, z0, x0
        u1, v1, w1 = y1, z1, x1
        u2, v2, w2 = y2, z2, x2
    elif axis == 1:
        u0, v0, w0 = x0, z0, y0
        u1, v1, w1 = x1, z1, y1
        u2, v2, w2 = x2, z2, y2
    else:
        u0, v0, w0 = x0, y0, z0
        u1, v1, w1 = x1, y1, z1
        u2, v2, w2 = x2, y2, z2

    u_min = u0 if u0 <= u1 else u1
    if u2 < u_min:
        u_min = u2
    u_max = u0 if u0 >= u1 else u1
    if u2 > u_max:
        u_max = u2

    v_min = v0 if v0 <= v1 else v1
    if v2 < v_min:
        v_min = v2
    v_max = v0 if v0 >= v1 else v1
    if v2 > v_max:
        v_max = v2

    w_min = w0 if w0 <= w1 else w1
    if w2 < w_min:
        w_min = w2
    w_max = w0 if w0 >= w1 else w1
    if w2 > w_max:
        w_max = w2

    rec = (
        (u0, v0, w0),
        (nx, ny, nz),
        u_min, u_max, v_min, v_max, w_min, w_max,
        (u0, v0), (u1, v1), (u2, v2),
        scaled,
    )
    return axis, rec


def _tris_zfight(
    a: tuple[Any, ...],
    b: tuple[Any, ...],
    axis: int,
    eps: float,
    min_overlap_area: float = 1e-6,
) -> bool:
    """Exact origin-invariant coplanar overlap check for two triangles in the same axis group."""
    # 3D AABB rejection
    if (
        a[3] < b[2] or b[3] < a[2]
        or a[5] < b[4] or b[5] < a[4]
        or a[7] + eps < b[6] or b[7] + eps < a[6]
    ):
        return False

    anx, any_, anz = a[1]
    bnx, bny, bnz = b[1]
    dot = abs(anx * bnx + any_ * bny + anz * bnz)
    if dot < NORMAL_ALIGN_MIN_DOT:
        return False

    # Map canonical (nx, ny, nz) to (nu, nv, nw) for the projection axis.
    if axis == 0:
        anu, anv, anw = any_, anz, anx
        bnu, bnv, bnw = bny, bnz, bnx
    elif axis == 1:
        anu, anv, anw = anx, anz, any_
        bnu, bnv, bnw = bnx, bnz, bny
    else:
        anu, anv, anw = anx, any_, anz
        bnu, bnv, bnw = bnx, bny, bnz

    au0, av0, aw0 = a[0]
    bu0, bv0, bw0 = b[0]

    # Fast exact rejection when normals are virtually identical (zero relative tilt).
    if dot > 1.0 - 1e-12:
        du = bu0 - au0
        dv = bv0 - av0
        dw = bw0 - aw0
        # For huge coords, skip overflow-prone dot product and fall through to normalized check.
        if _isfinite(du) and _isfinite(dv) and _isfinite(dw):
            max_d = max(abs(du), abs(dv), abs(dw))
            if max_d < 1e150:
                if abs(anu * du + anv * dv + anw * dw) > eps:
                    return False

    # For extremely large scale (1e200), shift and scale into local frame around a0.
    if a[11] or b[11]:
        scale = max(a[3] - a[2], a[5] - a[4], b[3] - b[2], b[5] - b[4])
        if scale <= 0.0 or not _isfinite(scale):
            return False
        inv_s = 1.0 / scale
        a_pts = [((p[0] - au0) * inv_s, (p[1] - av0) * inv_s) for p in (a[8], a[9], a[10])]
        b_pts = [((p[0] - au0) * inv_s, (p[1] - av0) * inv_s) for p in (b[8], b[9], b[10])]
        poly = _intersect_tri_2d(a_pts, b_pts)
        if _poly_area_2d(poly) <= 1e-9:
            return False
        if abs(anw) < 1e-12 or abs(bnw) < 1e-12:
            return False
        bu0_s, bv0_s, bw0_s = (bu0 - au0) * inv_s, (bv0 - av0) * inv_s, (bw0 - aw0) * inv_s
        for u, v in poly:
            wa = -(anu * u + anv * v) / anw
            wb = bw0_s - (bnu * (u - bu0_s) + bnv * (v - bv0_s)) / bnw
            if abs(wa - wb) * abs(anw) * scale > eps:
                return False
        return True

    poly = _intersect_tri_2d([a[8], a[9], a[10]], [b[8], b[9], b[10]])
    if _poly_area_2d(poly) <= min_overlap_area:
        return False

    if abs(anw) < 1e-12 or abs(bnw) < 1e-12:
        return False

    # Origin-invariant perpendicular separation at every overlap polygon vertex.
    inv_anw = 1.0 / anw
    inv_bnw = 1.0 / bnw
    abs_anw = abs(anw)
    for u, v in poly:
        wa = aw0 - (anu * (u - au0) + anv * (v - av0)) * inv_anw
        wb = bw0 - (bnu * (u - bu0) + bnv * (v - bv0)) * inv_bnw
        if abs(wa - wb) * abs_anw > eps:
            return False
    return True


def _detect_axis_zfight(
    axis: int,
    tris: list[tuple[Any, ...]],
    eps: float,
    max_pairs: int = 500,
    min_overlap_area: float = 1e-6,
) -> tuple[int, list[dict[str, Any]]]:
    """Hybrid 2-tier 2D/3D broadphase using Python (cu, cv) tuple keys (zero bit packing).

    - Small triangles (<= MAX_SMALL_CELLS fine cells) are indexed into a fine grid
      AND a coarse block grid (COARSE_FACTOR * cell_size) that tracks each block's
      exact normal-axis [w_min, w_max] range.
    - Large triangles (> MAX_SMALL_CELLS fine cells) are checked against:
      (a) only occupied coarse blocks whose 2D AND 3D AABBs intersect the large tri,
          then only fine cells inside those blocks that intersect the large tri;
      (b) other large triangles via sorted u_min sweep-and-prune.
    """
    n = len(tris)
    if n < 2:
        return 0, []

    # Choose fine cell size adaptively from median small-triangle AABB span (sampled).
    sample_step = max(1, n // 512)
    spans: list[float] = []
    for i in range(0, n, sample_step):
        t = tris[i]
        s = max(t[3] - t[2], t[5] - t[4])
        if _isfinite(s) and s > 0.0:
            spans.append(s)
    if spans:
        spans.sort()
        med = spans[len(spans) // 2]
        cell_size = max(med * 1.1, eps * 4.0, 1e-4)
    else:
        cell_size = 1.0
    inv_cell = 1.0 / cell_size
    coarse_size = cell_size * COARSE_FACTOR
    inv_coarse = 1.0 / coarse_size

    # fine_grid[(cu, cv)] -> list of (idx, u_min, u_max, v_min, v_max, w_min, w_max, cu0, cv0)
    fine_grid: dict[tuple[int, int], list[int]] = {}
    # coarse_blocks[(ccu, ccv)] -> [w_min, w_max, set_of_fine_cell_keys]
    coarse_blocks: dict[tuple[int, int], list[Any]] = {}
    small_cell_origin: dict[int, tuple[int, int]] = {}
    large_idxs: list[int] = []

    overlaps = 0
    examples: list[dict[str, Any]] = []

    # Pass 1: partition triangles into small (fine grid) and large.
    for i in range(n):
        t = tris[i]
        u0, u1, v0, v1, w0, w1 = t[2], t[3], t[4], t[5], t[6], t[7]
        if t[11]:
            large_idxs.append(i)
            continue
        cu0 = _floor((u0 - eps) * inv_cell)
        cu1 = _floor((u1 + eps) * inv_cell)
        cv0 = _floor((v0 - eps) * inv_cell)
        cv1 = _floor((v1 + eps) * inv_cell)
        nu = cu1 - cu0 + 1
        nv = cv1 - cv0 + 1
        if nu <= 0 or nv <= 0 or nu * nv > MAX_SMALL_CELLS:
            large_idxs.append(i)
            continue

        small_cell_origin[i] = (cu0, cv0)
        for cu in range(cu0, cu1 + 1):
            ccu = cu // COARSE_FACTOR
            for cv in range(cv0, cv1 + 1):
                key = (cu, cv)
                bucket = fine_grid.get(key)
                if bucket is None:
                    fine_grid[key] = [i]
                else:
                    bucket.append(i)
                ccv = cv // COARSE_FACTOR
                ckey = (ccu, ccv)
                blk = coarse_blocks.get(ckey)
                if blk is None:
                    coarse_blocks[ckey] = [w0, w1, {key}]
                else:
                    if w0 < blk[0]:
                        blk[0] = w0
                    if w1 > blk[1]:
                        blk[1] = w1
                    blk[2].add(key)

    # Pass 2: small vs small within each fine cell (exact canonical-cell deduplication).
    for (cu, cv), bucket in fine_grid.items():
        blen = len(bucket)
        if blen < 2:
            continue
        # Fast path when the entire cell shares one plane depth check via sorting on u_min.
        if blen > 12:
            bucket.sort(key=lambda idx: tris[idx][2])
            for bi in range(blen):
                ia = bucket[bi]
                ta = tris[ia]
                a_umax = ta[3]
                a_cu0, a_cv0 = small_cell_origin[ia]
                for bj in range(bi + 1, blen):
                    ib = bucket[bj]
                    tb = tris[ib]
                    if tb[2] > a_umax:
                        break
                    b_cu0, b_cv0 = small_cell_origin[ib]
                    if (a_cu0 if a_cu0 >= b_cu0 else b_cu0) != cu or (a_cv0 if a_cv0 >= b_cv0 else b_cv0) != cv:
                        continue
                    if _tris_zfight(ta, tb, axis, eps, min_overlap_area):
                        overlaps += 1
                        if len(examples) < max_pairs:
                            examples.append({"axis": axis, "a": ia, "b": ib})
        else:
            for bi in range(blen):
                ia = bucket[bi]
                ta = tris[ia]
                a_cu0, a_cv0 = small_cell_origin[ia]
                for bj in range(bi + 1, blen):
                    ib = bucket[bj]
                    b_cu0, b_cv0 = small_cell_origin[ib]
                    if (a_cu0 if a_cu0 >= b_cu0 else b_cu0) != cu or (a_cv0 if a_cv0 >= b_cv0 else b_cv0) != cv:
                        continue
                    if _tris_zfight(ta, tris[ib], axis, eps, min_overlap_area):
                        overlaps += 1
                        if len(examples) < max_pairs:
                            examples.append({"axis": axis, "a": ia, "b": ib})

    # Pass 3: large vs small (coarse block 2D + 3D w-range rejection).
    if large_idxs and coarse_blocks:
        num_blocks = len(coarse_blocks)
        for ia in large_idxs:
            ta = tris[ia]
            if ta[11]:
                # Huge-scale triangle (e.g., 1e200): avoid integer range over cells.
                for blk in coarse_blocks.values():
                    if blk[1] + eps < ta[6] or blk[0] - eps > ta[7]:
                        continue
                    seen: set[int] = set()
                    for fkey in blk[2]:
                        for ib in fine_grid[fkey]:
                            if ib in seen:
                                continue
                            seen.add(ib)
                            if _tris_zfight(ta, tris[ib], axis, eps, min_overlap_area):
                                overlaps += 1
                                if len(examples) < max_pairs:
                                    examples.append({"axis": axis, "a": ia, "b": ib})
                continue

            lu0, lu1, lv0, lv1, lw0, lw1 = ta[2], ta[3], ta[4], ta[5], ta[6], ta[7]
            ccu0 = _floor((lu0 - eps) * inv_coarse)
            ccu1 = _floor((lu1 + eps) * inv_coarse)
            ccv0 = _floor((lv0 - eps) * inv_coarse)
            ccv1 = _floor((lv1 + eps) * inv_coarse)
            lcu0 = _floor((lu0 - eps) * inv_cell)
            lcu1 = _floor((lu1 + eps) * inv_cell)
            lcv0 = _floor((lv0 - eps) * inv_cell)
            lcv1 = _floor((lv1 + eps) * inv_cell)

            seen_s: set[int] = set()
            span_blocks = (ccu1 - ccu0 + 1) * (ccv1 - ccv0 + 1)
            if span_blocks > num_blocks * 2:
                block_iter = coarse_blocks.items()
            else:
                block_iter = None

            if block_iter is not None:
                for (ccu, ccv), blk in block_iter:
                    if ccu < ccu0 or ccu > ccu1 or ccv < ccv0 or ccv > ccv1:
                        continue
                    if blk[1] + eps < lw0 or blk[0] - eps > lw1:
                        continue
                    for fkey in blk[2]:
                        fcu, fcv = fkey
                        if fcu < lcu0 or fcu > lcu1 or fcv < lcv0 or fcv > lcv1:
                            continue
                        for ib in fine_grid[fkey]:
                            if ib in seen_s:
                                continue
                            tb = tris[ib]
                            if tb[3] < lu0 or tb[2] > lu1 or tb[5] < lv0 or tb[4] > lv1:
                                continue
                            if tb[7] + eps < lw0 or tb[6] - eps > lw1:
                                continue
                            seen_s.add(ib)
                            if _tris_zfight(ta, tb, axis, eps, min_overlap_area):
                                overlaps += 1
                                if len(examples) < max_pairs:
                                    examples.append({"axis": axis, "a": ia, "b": ib})
            else:
                for ccu in range(ccu0, ccu1 + 1):
                    for ccv in range(ccv0, ccv1 + 1):
                        blk = coarse_blocks.get((ccu, ccv))
                        if blk is None:
                            continue
                        if blk[1] + eps < lw0 or blk[0] - eps > lw1:
                            continue
                        for fkey in blk[2]:
                            fcu, fcv = fkey
                            if fcu < lcu0 or fcu > lcu1 or fcv < lcv0 or fcv > lcv1:
                                continue
                            for ib in fine_grid[fkey]:
                                if ib in seen_s:
                                    continue
                                tb = tris[ib]
                                if tb[3] < lu0 or tb[2] > lu1 or tb[5] < lv0 or tb[4] > lv1:
                                    continue
                                if tb[7] + eps < lw0 or tb[6] - eps > lw1:
                                    continue
                                seen_s.add(ib)
                                if _tris_zfight(ta, tb, axis, eps, min_overlap_area):
                                    overlaps += 1
                                    if len(examples) < max_pairs:
                                        examples.append({"axis": axis, "a": ia, "b": ib})

    # Pass 4: large vs large via sorted u_min sweep-and-prune.
    if len(large_idxs) >= 2:
        large_idxs.sort(key=lambda idx: tris[idx][2])
        llen = len(large_idxs)
        for li in range(llen):
            ia = large_idxs[li]
            ta = tris[ia]
            a_umax = ta[3]
            for lj in range(li + 1, llen):
                ib = large_idxs[lj]
                tb = tris[ib]
                if tb[2] > a_umax:
                    break
                if _tris_zfight(ta, tb, axis, eps, min_overlap_area):
                    overlaps += 1
                    if len(examples) < max_pairs:
                        examples.append({"axis": axis, "a": ia, "b": ib})

    return overlaps, examples


# ---------------------------------------------------------------------------
# GLB 2.0 Parser & Auditor
# ---------------------------------------------------------------------------
def _parse_glb_chunks(data: bytes) -> tuple[dict[str, Any] | None, bytes, str | None]:
    if len(data) < 12:
        return None, b"", "GLB file shorter than 12-byte header"
    magic, version, total_len = struct.unpack_from("<III", data, 0)
    if magic != GLB_MAGIC:
        return None, b"", "Invalid GLB magic"
    if version != 2:
        return None, b"", f"Unsupported GLB version: {version}"
    if total_len > len(data):
        return None, b"", f"Truncated GLB file: header={total_len}, actual={len(data)}"

    offset = 12
    gltf: dict[str, Any] | None = None
    bin_data = b""
    while offset + 8 <= total_len:
        chunk_len, chunk_type = struct.unpack_from("<II", data, offset)
        offset += 8
        if offset + chunk_len > total_len:
            return None, b"", f"Truncated GLB chunk type=0x{chunk_type:08x}"
        payload = data[offset:offset + chunk_len]
        offset += chunk_len
        if chunk_type == GLB_CHUNK_JSON:
            try:
                gltf = json.loads(payload.decode("utf-8"))
            except Exception as exc:
                return None, b"", f"Invalid GLB JSON chunk: {exc}"
        elif chunk_type == GLB_CHUNK_BIN:
            bin_data = payload

    if gltf is None:
        return None, b"", "Missing GLB JSON chunk"
    return gltf, bin_data, None


def _read_positions(
    gltf: dict[str, Any],
    bin_data: bytes,
    acc_idx: int,
) -> tuple[list[tuple[float, float, float]] | None, str | None]:
    accs = gltf.get("accessors", [])
    bvs = gltf.get("bufferViews", [])
    if not (0 <= acc_idx < len(accs)):
        return None, f"POSITION accessor index out of range: {acc_idx}"
    acc = accs[acc_idx]
    if acc.get("componentType") != COMP_FLOAT or acc.get("type") != "VEC3":
        return None, f"Unsupported POSITION accessor format: {acc.get('componentType')} {acc.get('type')}"
    bv_idx = acc.get("bufferView")
    if bv_idx is None or not (0 <= bv_idx < len(bvs)):
        return None, f"POSITION bufferView index out of range: {bv_idx}"
    bv = bvs[bv_idx]
    count = int(acc.get("count", 0))
    if count < 0:
        return None, f"Invalid POSITION count: {count}"
    if count == 0:
        return [], None

    bv_off = int(bv.get("byteOffset", 0))
    bv_len = int(bv.get("byteLength", 0))
    acc_off = int(acc.get("byteOffset", 0))
    stride_raw = int(bv.get("byteStride", 0))
    if stride_raw < 0 or (stride_raw != 0 and stride_raw < 12):
        return None, f"Invalid POSITION byteStride {stride_raw} in bufferView {bv_idx}"
    stride = stride_raw or 12
    bv_end = bv_off + bv_len
    if bv_off < 0 or bv_len < 0 or acc_off < 0 or bv_end > len(bin_data):
        return None, f"Truncated POSITION bufferView {bv_idx}"
    start = bv_off + acc_off
    end_needed = start + (count - 1) * stride + 12
    if end_needed > bv_end or end_needed > len(bin_data):
        return None, f"Truncated POSITION buffer slice (need {end_needed}, bv_end {bv_end}, bin {len(bin_data)})"

    unpack_fff = struct.Struct("<fff").unpack_from
    if stride == 12:
        pts = list(struct.iter_unpack("<fff", bin_data[start:start + count * 12]))
    else:
        pts = [unpack_fff(bin_data, start + i * stride) for i in range(count)]
    return pts, None


def _read_indices(
    gltf: dict[str, Any],
    bin_data: bytes,
    acc_idx: int,
) -> tuple[list[int] | None, str | None]:
    accs = gltf.get("accessors", [])
    bvs = gltf.get("bufferViews", [])
    if not (0 <= acc_idx < len(accs)):
        return None, f"Indices accessor index out of range: {acc_idx}"
    acc = accs[acc_idx]
    ctype = acc.get("componentType")
    if ctype not in INDEX_FMT:
        return None, f"Unsupported index componentType: {ctype}"
    fmt, elem_size = INDEX_FMT[ctype]
    bv_idx = acc.get("bufferView")
    if bv_idx is None or not (0 <= bv_idx < len(bvs)):
        return None, f"Indices bufferView index out of range: {bv_idx}"
    bv = bvs[bv_idx]
    count = int(acc.get("count", 0))
    if count < 0:
        return None, f"Invalid indices count: {count}"
    if count == 0:
        return [], None

    bv_off = int(bv.get("byteOffset", 0))
    bv_len = int(bv.get("byteLength", 0))
    acc_off = int(acc.get("byteOffset", 0))
    stride_raw = int(bv.get("byteStride", 0))
    if stride_raw < 0 or (stride_raw != 0 and stride_raw < elem_size):
        return None, f"Invalid indices byteStride {stride_raw} in bufferView {bv_idx}"
    stride = stride_raw or elem_size
    bv_end = bv_off + bv_len
    if bv_off < 0 or bv_len < 0 or acc_off < 0 or bv_end > len(bin_data):
        return None, f"Truncated indices bufferView {bv_idx}"
    start = bv_off + acc_off
    end_needed = start + (count - 1) * stride + elem_size
    if end_needed > bv_end or end_needed > len(bin_data):
        return None, f"Truncated indices buffer slice (need {end_needed}, bv_end {bv_end}, bin {len(bin_data)})"

    if stride == elem_size:
        raw = struct.unpack_from(f"<{count}{fmt[1]}", bin_data, start)
        return list(raw), None
    unpack_one = struct.Struct(fmt).unpack_from
    return [unpack_one(bin_data, start + i * stride)[0] for i in range(count)], None
