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

def audit_glb_file(path: Path, eps: float) -> dict[str, Any]:
    report: dict[str, Any] = {
        "file": str(path),
        "triangles": 0,
        "zfight_pairs": 0,
        "degenerate_triangles": 0,
        "nonfinite_vertices": 0,
        "parse_errors": [],
        "cycle_errors": [],
        "transform_errors": [],
        "examples": [],
    }
    try:
        data = path.read_bytes()
    except Exception as exc:
        report["parse_errors"].append(f"Failed to read file: {exc}")
        return report

    gltf, bin_data, err = _parse_glb_chunks(data)
    if err or gltf is None:
        report["parse_errors"].append(err or "Unknown GLB parse error")
        return report

    meshes = gltf.get("meshes", [])
    nodes = gltf.get("nodes", [])
    scenes = gltf.get("scenes")

    # Pre-decode mesh primitives once (supports instancing cleanly).
    decoded_meshes: list[list[tuple[list[tuple[float, float, float]], list[int]]]] = []
    for m_idx, mesh in enumerate(meshes):
        prims_out: list[tuple[list[tuple[float, float, float]], list[int]]] = []
        for p_idx, prim in enumerate(mesh.get("primitives", [])):
            mode = prim.get("mode", 4)
            if mode != 4:  # TRIANGLES only
                continue
            attrs = prim.get("attributes", {})
            pos_acc = attrs.get("POSITION")
            if pos_acc is None:
                continue
            positions, perr = _read_positions(gltf, bin_data, pos_acc)
            if perr or positions is None:
                report["parse_errors"].append(f"mesh[{m_idx}].prim[{p_idx}]: {perr}")
                continue
            if "indices" in prim:
                indices, ierr = _read_indices(gltf, bin_data, prim["indices"])
                if ierr or indices is None:
                    report["parse_errors"].append(f"mesh[{m_idx}].prim[{p_idx}]: {ierr}")
                    continue
            else:
                indices = list(range(len(positions)))
            # Validate index bounds strictly.
            plen = len(positions)
            bad_idx = False
            for idx in indices:
                if idx < 0 or idx >= plen:
                    report["parse_errors"].append(
                        f"mesh[{m_idx}].prim[{p_idx}]: out-of-range vertex index {idx} (count={plen})"
                    )
                    bad_idx = True
                    break
            if bad_idx:
                continue
            prims_out.append((positions, indices))
        decoded_meshes.append(prims_out)

    # Determine mutually exclusive scene roots.
    scene_root_lists: list[list[int]] = []
    if isinstance(scenes, list) and scenes:
        for sc in scenes:
            roots = [int(r) for r in sc.get("nodes", []) if isinstance(r, int) and 0 <= r < len(nodes)]
            scene_root_lists.append(roots)
    elif nodes:
        referenced: set[int] = set()
        for nd in nodes:
            for ch in nd.get("children", []):
                if isinstance(ch, int) and 0 <= ch < len(nodes):
                    referenced.add(ch)
        roots = [i for i in range(len(nodes)) if i not in referenced]
        if not roots:
            roots = [0]
        scene_root_lists.append(roots)

    seen_nonfinite: set[tuple[int, int]] = set()
    visits = 0

    for sc_idx, roots in enumerate(scene_root_lists):
        axis_buckets: list[list[tuple[Any, ...]]] = [[], [], []]
        stack: list[tuple[int, tuple[float, ...], frozenset[int]]] = [
            (r, _IDENTITY, frozenset((r,))) for r in reversed(roots)
        ]

        while stack:
            visits += 1
            if visits > MAX_NODE_VISITS:
                report["cycle_errors"].append("Node traversal limit exceeded")
                break
            n_idx, parent_mat, ancestors = stack.pop()
            if not (0 <= n_idx < len(nodes)):
                continue
            nd = nodes[n_idx]
            local_mat, ok = _node_local_matrix(nd)
            if not ok:
                report["transform_errors"].append(f"node[{n_idx}]: non-finite local transform")
                continue
            world_mat = local_mat if _mat_is_identity(parent_mat) else (
                parent_mat if _mat_is_identity(local_mat) else _mat_mul(parent_mat, local_mat)
            )
            if not _mat_is_finite(world_mat):
                report["transform_errors"].append(f"node[{n_idx}]: non-finite world transform")
                continue

            mesh_idx = nd.get("mesh")
            if isinstance(mesh_idx, int) and 0 <= mesh_idx < len(decoded_meshes):
                is_id = _mat_is_identity(world_mat)
                m0, m1, m2, m3, m4, m5, m6, m7, m8, m9, m10, m11 = world_mat[:12]
                for p_idx, (positions, indices) in enumerate(decoded_meshes[mesh_idx]):
                    if is_id:
                        tpos = positions
                    else:
                        tpos = [
                            (
                                m0*x + m1*y + m2*z + m3,
                                m4*x + m5*y + m6*z + m7,
                                m8*x + m9*y + m10*z + m11,
                            )
                            for x, y, z in positions
                        ]
                    tri_count = len(indices) // 3
                    report["triangles"] += tri_count
                    for t_i in range(0, tri_count * 3, 3):
                        i0, i1, i2 = indices[t_i], indices[t_i + 1], indices[t_i + 2]
                        p0 = tpos[i0]
                        p1 = tpos[i1]
                        p2 = tpos[i2]
                        bad = False
                        for vi, vp in ((i0, p0), (i1, p1), (i2, p2)):
                            if not (_isfinite(vp[0]) and _isfinite(vp[1]) and _isfinite(vp[2])):
                                seen_nonfinite.add((n_idx, vi))
                                bad = True
                        if bad:
                            continue
                        built = _build_tri_record(p0, p1, p2)
                        if built is None:
                            report["degenerate_triangles"] += 1
                            continue
                        ax, rec = built
                        axis_buckets[ax].append(rec)

            for ch in reversed(nd.get("children", [])):
                if not isinstance(ch, int) or not (0 <= ch < len(nodes)):
                    continue
                if ch in ancestors:
                    report["cycle_errors"].append(f"Cycle detected: node[{n_idx}] -> node[{ch}]")
                    continue
                stack.append((ch, world_mat, ancestors | {ch}))

        # Audit each scene independently for multi-scene isolation.
        for ax in range(3):
            bkt = axis_buckets[ax]
            if len(bkt) >= 2:
                ov, ex = _detect_axis_zfight(ax, bkt, eps)
                report["zfight_pairs"] += ov
                if len(report["examples"]) < 10:
                    report["examples"].extend(ex[: 10 - len(report["examples"])])

    report["nonfinite_vertices"] = len(seen_nonfinite)
    return report


# ---------------------------------------------------------------------------
# Pure-Python Luau Lexer, Parser & Lexically-Scoped Evaluator
# ---------------------------------------------------------------------------
class _LuauError(Exception):
    pass


class _ReturnSignal(Exception):
    def __init__(self, values: list[Any]):
        self.values = values


class _BreakSignal(Exception):
    pass


class _ContinueSignal(Exception):
    pass


class _Multi:
    __slots__ = ("values",)

    def __init__(self, values: list[Any]):
        self.values = values


def _first(val: Any) -> Any:
    if isinstance(val, _Multi):
        return val.values[0] if val.values else None
    return val


def _to_values(val: Any) -> list[Any]:
    if isinstance(val, _Multi):
        return list(val.values)
    return [val]


def _key_tag(k: Any) -> Any:
    """Tag Luau table keys so bool (True/False) never collides with int (1/0)."""
    if k is None:
        return None
    if isinstance(k, bool):
        return ("b", k)
    if isinstance(k, int):
        return ("n", k)
    if isinstance(k, float):
        if _isfinite(k) and k.is_integer():
            return ("n", int(k))
        return ("n", k)
    if isinstance(k, str):
        return ("s", k)
    return ("o", id(k))


def _lua_eq(lv: Any, rv: Any) -> bool:
    """IEEE-754 / Luau equality: NaN ~= NaN, 1 == 1.0, bool ~= number."""
    if (
        isinstance(lv, (int, float)) and not isinstance(lv, bool)
        and isinstance(rv, (int, float)) and not isinstance(rv, bool)
    ):
        return lv == rv
    return _key_tag(lv) == _key_tag(rv)


class _LuaTable:
    __slots__ = ("_map", "_keys", "_order")

    def __init__(self) -> None:
        self._map: dict[Any, Any] = {}
        self._keys: dict[Any, Any] = {}
        self._order: list[Any] = []

    def get(self, k: Any) -> Any:
        if isinstance(k, float) and math.isnan(k):
            return None
        tag = _key_tag(k)
        if tag is None:
            return None
        return self._map.get(tag, None)

    def set(self, k: Any, v: Any) -> None:
        if isinstance(k, float) and math.isnan(k):
            return
        tag = _key_tag(k)
        if tag is None:
            return
        if v is None:
            if tag in self._map:
                del self._map[tag]
                del self._keys[tag]
                try:
                    self._order.remove(tag)
                except ValueError:
                    pass
            return
        if tag not in self._map:
            self._order.append(tag)
            self._keys[tag] = k
        self._map[tag] = v

    def length(self) -> int:
        n = 0
        while ("n", n + 1) in self._map:
            n += 1
        return n

    def items_in_order(self) -> list[tuple[Any, Any]]:
        return [(self._keys[tag], self._map[tag]) for tag in self._order if tag in self._map]

    def to_python(self) -> Any:
        n = self.length()
        if n > 0 and len(self._map) == n:
            return [self._map[("n", i)] for i in range(1, n + 1)]
        out: dict[Any, Any] = {}
        for k, v in self.items_in_order():
            out[k] = v
        return out


class _Scope:
    """Parent-linked lexical scope frame."""
    __slots__ = ("vars", "parent", "globals", "varargs")

    def __init__(
        self,
        parent: _Scope | None = None,
        globals_tbl: dict[str, Any] | None = None,
        varargs: tuple[Any, ...] | None = None,
    ):
        self.vars: dict[str, Any] = {}
        self.parent = parent
        self.varargs = varargs
        if globals_tbl is not None:
            self.globals = globals_tbl
        elif parent is not None:
            self.globals = parent.globals
        else:
            self.globals = {}

    def get_varargs(self) -> tuple[Any, ...]:
        cur: _Scope | None = self
        while cur is not None:
            if cur.varargs is not None:
                return cur.varargs
            cur = cur.parent
        return ()

    def define(self, name: str, value: Any) -> None:
        self.vars[name] = value

    def get(self, name: str) -> Any:
        cur: _Scope | None = self
        while cur is not None:
            if name in cur.vars:
                return cur.vars[name]
            cur = cur.parent
        return self.globals.get(name, None)

    def assign(self, name: str, value: Any) -> None:
        cur: _Scope | None = self
        while cur is not None:
            if name in cur.vars:
                cur.vars[name] = value
                return
            cur = cur.parent
        self.globals[name] = value


class _LuaFunc:
    __slots__ = ("params", "vararg", "body", "scope")

    def __init__(self, params: list[str], vararg: bool, body: list[Any], scope: _Scope):
        self.params = params
        self.vararg = vararg
        self.body = body
        self.scope = scope


_KEYWORDS = {
    "and", "break", "do", "else", "elseif", "end", "false", "for", "function",
    "if", "in", "local", "nil", "not", "or", "repeat", "return", "then",
    "true", "until", "while",
}


def _match_long_bracket(src: str, pos: int) -> int:
    """Return length of opening [=[ marker at pos, or -1 if not a long bracket."""
    if pos >= len(src) or src[pos] != "[":
        return -1
    j = pos + 1
    while j < len(src) and src[j] == "=":
        j += 1
    if j < len(src) and src[j] == "[":
        return j - pos + 1
    return -1


def _tokenize_luau(src: str) -> list[tuple[str, Any]]:
    toks: list[tuple[str, Any]] = []
    n = len(src)
    i = 0
    while i < n:
        ch = src[i]
        if ch in " \t\r\n":
            i += 1
            continue
        # Comments
        if ch == "-" and i + 1 < n and src[i + 1] == "-":
            i += 2
            lb = _match_long_bracket(src, i)
            if lb > 0:
                eqs = lb - 2
                close_pat = "]" + ("=" * eqs) + "]"
                end_pos = src.find(close_pat, i + lb)
                i = n if end_pos == -1 else end_pos + len(close_pat)
            else:
                end_pos = src.find("\n", i)
                i = n if end_pos == -1 else end_pos + 1
            continue
        # Long bracket string
        if ch == "[":
            lb = _match_long_bracket(src, i)
            if lb > 0:
                eqs = lb - 2
                close_pat = "]" + ("=" * eqs) + "]"
                start = i + lb
                if start < n and src[start] == "\n":
                    start += 1
                end_pos = src.find(close_pat, start)
                if end_pos == -1:
                    raise _LuauError("Unterminated long string")
                toks.append(("STR", src[start:end_pos]))
                i = end_pos + len(close_pat)
                continue
        # Quoted string
        if ch in ('"', "'"):
            quote = ch
            i += 1
            buf: list[str] = []
            while i < n and src[i] != quote:
                if src[i] == "\\" and i + 1 < n:
                    nxt = src[i + 1]
                    buf.append({"n": "\n", "t": "\t", "r": "\r", "\\": "\\", '"': '"', "'": "'"}.get(nxt, nxt))
                    i += 2
                else:
                    buf.append(src[i])
                    i += 1
            if i >= n:
                raise _LuauError("Unterminated string literal")
            i += 1
            toks.append(("STR", "".join(buf)))
            continue
        # Number
        if ch.isdigit() or (ch == "." and i + 1 < n and src[i + 1].isdigit()):
            start = i
            if ch == "0" and i + 1 < n and src[i + 1] in ("x", "X"):
                i += 2
                while i < n and (src[i].isdigit() or src[i] in "abcdefABCDEF_"):
                    i += 1
                toks.append(("NUM", int(src[start:i].replace("_", ""), 16)))
            else:
                has_dot = False
                while i < n and (src[i].isdigit() or src[i] == "_" or (src[i] == "." and not has_dot and (i + 1 >= n or src[i + 1] != "."))):
                    if src[i] == ".":
                        has_dot = True
                    i += 1
                if i < n and src[i] in ("e", "E"):
                    has_dot = True
                    i += 1
                    if i < n and src[i] in ("+", "-"):
                        i += 1
                    while i < n and (src[i].isdigit() or src[i] == "_"):
                        i += 1
                raw_num = src[start:i].replace("_", "")
                val: int | float = float(raw_num) if has_dot else int(raw_num)
                toks.append(("NUM", val))
            continue
        # Identifier / Keyword
        if ch.isalpha() or ch == "_":
            start = i
            i += 1
            while i < n and (src[i].isalnum() or src[i] == "_"):
                i += 1
            word = src[start:i]
            if word in _KEYWORDS:
                toks.append(("KW", word))
            else:
                toks.append(("ID", word))
            continue
        # Multi-char operators
        three = src[i:i + 3]
        if three == "...":
            toks.append(("OP", three))
            i += 3
            continue
        two = src[i:i + 2]
        if two in ("==", "~=", "<=", ">=", "..", "//", "->", "::"):
            toks.append(("OP", two))
            i += 2
            continue
        toks.append(("OP", ch))
        i += 1
    toks.append(("EOF", ""))
    return toks


class _LuauParser:
    def __init__(self, toks: list[tuple[str, Any]]):
        self.toks = toks
        self.pos = 0

    def peek(self, off: int = 0) -> tuple[str, Any]:
        idx = self.pos + off
        if idx >= len(self.toks):
            return ("EOF", "")
        return self.toks[idx]

    def advance(self) -> tuple[str, Any]:
        t = self.peek()
        if self.pos < len(self.toks):
            self.pos += 1
        return t

    def match(self, kind: str, val: Any = None) -> bool:
        k, v = self.peek()
        if k == kind and (val is None or v == val):
            self.pos += 1
            return True
        return False

    def expect(self, kind: str, val: Any = None) -> Any:
        k, v = self.peek()
        if k != kind or (val is not None and v != val):
            raise _LuauError(f"Expected {kind} {val!r}, got {k} {v!r}")
        self.pos += 1
        return v

    def skip_type(self) -> None:
        """Skip a Luau type annotation cleanly."""
        depth_p = depth_b = depth_a = 0
        while True:
            k, v = self.peek()
            if k == "EOF":
                break
            if k == "OP":
                if v == "(":
                    depth_p += 1
                elif v == ")":
                    if depth_p == 0 and depth_b == 0 and depth_a == 0:
                        break
                    depth_p -= 1
                elif v == "{":
                    depth_b += 1
                elif v == "}":
                    if depth_p == 0 and depth_b == 0 and depth_a == 0:
                        break
                    depth_b -= 1
                elif v == "<":
                    depth_a += 1
                elif v == ">":
                    if depth_p == 0 and depth_b == 0 and depth_a == 0:
                        break
                    depth_a = max(0, depth_a - 1)
                elif v in (",", "=", ";") and depth_p == 0 and depth_b == 0 and depth_a == 0:
                    break
                elif v in ("->", "|", "&", "?", ".", ":") or v == "...":
                    pass
                elif depth_p == 0 and depth_b == 0 and depth_a == 0:
                    break
            elif k == "KW":
                if depth_p == 0 and depth_b == 0 and depth_a == 0:
                    break
            elif k == "ID":
                self.advance()
                # Look ahead: stop if next token is NOT part of a type expression.
                nk, nv = self.peek()
                if depth_p == 0 and depth_b == 0 and depth_a == 0:
                    if nk == "OP" and nv in ("|", "&", "?", ".", "<", "->"):
                        continue
                    break
                continue
            elif k == "STR":
                pass
            else:
                if depth_p == 0 and depth_b == 0 and depth_a == 0:
                    break
            self.advance()

    def skip_type_params(self) -> None:
        if self.match("OP", "<"):
            depth = 1
            while depth > 0 and self.peek()[0] != "EOF":
                _, v = self.advance()
                if v == "<":
                    depth += 1
                elif v == ">":
                    depth -= 1

    def parse_block(self, stop_kws: set[str]) -> list[Any]:
        stmts: list[Any] = []
        while True:
            while self.match("OP", ";"):
                pass
            k, v = self.peek()
            if k == "EOF" or (k == "KW" and v in stop_kws):
                break
            stmts.append(self.parse_stmt())
        return stmts

    def parse_stmt(self) -> Any:
        k, v = self.peek()
        # Luau type alias: `export type T = ...` or `type T = ...`
        if k == "ID" and v == "export" and self.peek(1) == ("ID", "type") and self.peek(2)[0] == "ID":
            self.advance()
            self.advance()
            self.advance()
            self.skip_type_params()
            if self.match("OP", "="):
                self.skip_type()
            return ("NOOP",)
        if k == "ID" and v == "type" and self.peek(1)[0] == "ID" and self.peek(2)[0] == "OP" and self.peek(2)[1] in ("=", "<"):
            self.advance()
            self.advance()
            self.skip_type_params()
            if self.match("OP", "="):
                self.skip_type()
            return ("NOOP",)
        if k == "ID" and v == "continue":
            # Treat continue as keyword only when not followed by assignment/call
            nk, nv = self.peek(1)
            if nk in ("EOF", "KW") or (nk == "OP" and nv == ";"):
                self.advance()
                return ("CONTINUE",)

        if k == "KW":
            if v == "local":
                self.advance()
                if self.match("KW", "function"):
                    name = self.expect("ID")
                    self.skip_type_params()
                    params, vararg, body = self.parse_func_body()
                    return ("LOCAL_FUNC", name, params, vararg, body)
                names: list[str] = []
                while True:
                    names.append(self.expect("ID"))
                    if self.match("OP", ":"):
                        self.skip_type()
                    if not self.match("OP", ","):
                        break
                exprs = self.parse_expr_list() if self.match("OP", "=") else []
                return ("LOCAL", names, exprs)
            if v == "function":
                self.advance()
                target = [self.expect("ID")]
                while self.match("OP", "."):
                    target.append(self.expect("ID"))
                is_method = False
                if self.match("OP", ":"):
                    target.append(self.expect("ID"))
                    is_method = True
                self.skip_type_params()
                params, vararg, body = self.parse_func_body()
                if is_method:
                    params = ["self"] + params
                return ("FUNC_DEF", target, params, vararg, body)
            if v == "return":
                self.advance()
                nk, nv = self.peek()
                if nk == "EOF" or (nk == "KW" and nv in ("end", "else", "elseif", "until")) or (nk == "OP" and nv == ";"):
                    return ("RETURN", [])
                return ("RETURN", self.parse_expr_list())
            if v == "if":
                self.advance()
                branches: list[tuple[Any, list[Any]]] = []
                cond = self.parse_expr()
                self.expect("KW", "then")
                branches.append((cond, self.parse_block({"elseif", "else", "end"})))
                while self.match("KW", "elseif"):
                    c2 = self.parse_expr()
                    self.expect("KW", "then")
                    branches.append((c2, self.parse_block({"elseif", "else", "end"})))
                else_body = self.parse_block({"end"}) if self.match("KW", "else") else None
                self.expect("KW", "end")
                return ("IF", branches, else_body)
            if v == "for":
                self.advance()
                first_var = self.expect("ID")
                if self.match("OP", ":"):
                    self.skip_type()
                if self.match("OP", "="):
                    start = self.parse_expr()
                    self.expect("OP", ",")
                    stop = self.parse_expr()
                    step = self.parse_expr() if self.match("OP", ",") else ("NUM", 1)
                    self.expect("KW", "do")
                    body = self.parse_block({"end"})
                    self.expect("KW", "end")
                    return ("FOR_NUM", first_var, start, stop, step, body)
                vars_list = [first_var]
                while self.match("OP", ","):
                    vars_list.append(self.expect("ID"))
                    if self.match("OP", ":"):
                        self.skip_type()
                self.expect("KW", "in")
                iters = self.parse_expr_list()
                self.expect("KW", "do")
                body = self.parse_block({"end"})
                self.expect("KW", "end")
                return ("FOR_IN", vars_list, iters, body)
            if v == "while":
                self.advance()
                cond = self.parse_expr()
                self.expect("KW", "do")
                body = self.parse_block({"end"})
                self.expect("KW", "end")
                return ("WHILE", cond, body)
            if v == "repeat":
                self.advance()
                body = self.parse_block({"until"})
                self.expect("KW", "until")
                cond = self.parse_expr()
                return ("REPEAT", body, cond)
            if v == "do":
                self.advance()
                body = self.parse_block({"end"})
                self.expect("KW", "end")
                return ("DO", body)
            if v == "break":
                self.advance()
                return ("BREAK",)

        # Assignment or call statement
        first = self.parse_suffixed_expr()
        if self.peek()[0] == "OP" and self.peek()[1] in (",", "="):
            targets = [first]
            while self.match("OP", ","):
                targets.append(self.parse_suffixed_expr())
            self.expect("OP", "=")
            exprs = self.parse_expr_list()
            return ("ASSIGN", targets, exprs)
        return ("EXPR_STMT", first)

    def parse_func_body(self) -> tuple[list[str], bool, list[Any]]:
        self.expect("OP", "(")
        params: list[str] = []
        vararg = False
        while not self.match("OP", ")"):
            if self.match("OP", "..."):
                vararg = True
                if self.match("OP", ":"):
                    self.skip_type()
                self.expect("OP", ")")
                break
            params.append(self.expect("ID"))
            if self.match("OP", ":"):
                self.skip_type()
            if not self.match("OP", ","):
                self.expect("OP", ")")
                break
        if self.match("OP", ":"):
            self.skip_type()
        body = self.parse_block({"end"})
        self.expect("KW", "end")
        return params, vararg, body

    def parse_expr_list(self) -> list[Any]:
        out = [self.parse_expr()]
        while self.match("OP", ","):
            out.append(self.parse_expr())
        return out

    def parse_expr(self) -> Any:
        return self.parse_if_expr()

    def parse_if_expr(self) -> Any:
        if self.match("KW", "if"):
            branches: list[tuple[Any, Any]] = []
            c = self.parse_or()
            self.expect("KW", "then")
            t = self.parse_expr()
            branches.append((c, t))
            while self.match("KW", "elseif"):
                c2 = self.parse_or()
                self.expect("KW", "then")
                t2 = self.parse_expr()
                branches.append((c2, t2))
            self.expect("KW", "else")
            e = self.parse_expr()
            return ("IF_EXPR", branches, e)
        return self.parse_or()

    def parse_or(self) -> Any:
        left = self.parse_and()
        while self.match("KW", "or"):
            left = ("BIN", "or", left, self.parse_and())
        return left

    def parse_and(self) -> Any:
        left = self.parse_cmp()
        while self.match("KW", "and"):
            left = ("BIN", "and", left, self.parse_cmp())
        return left

    def parse_cmp(self) -> Any:
        left = self.parse_concat()
        while self.peek()[0] == "OP" and self.peek()[1] in ("<", ">", "<=", ">=", "==", "~="):
            op = self.advance()[1]
            left = ("BIN", op, left, self.parse_concat())
        return left

    def parse_concat(self) -> Any:
        left = self.parse_add()
        if self.match("OP", ".."):
            return ("BIN", "..", left, self.parse_concat())
        return left

    def parse_add(self) -> Any:
        left = self.parse_mul()
        while self.peek()[0] == "OP" and self.peek()[1] in ("+", "-"):
            op = self.advance()[1]
            left = ("BIN", op, left, self.parse_mul())
        return left

    def parse_mul(self) -> Any:
        left = self.parse_unary()
        while self.peek()[0] == "OP" and self.peek()[1] in ("*", "/", "//", "%"):
            op = self.advance()[1]
            left = ("BIN", op, left, self.parse_unary())
        return left

    def parse_unary(self) -> Any:
        if self.match("KW", "not"):
            return ("UN", "not", self.parse_unary())
        if self.peek()[0] == "OP" and self.peek()[1] in ("-", "#"):
            op = self.advance()[1]
            return ("UN", op, self.parse_unary())
        return self.parse_pow()

    def parse_pow(self) -> Any:
        left = self.parse_cast()
        if self.match("OP", "^"):
            return ("BIN", "^", left, self.parse_unary())
        return left

    def parse_cast(self) -> Any:
        expr = self.parse_suffixed_expr()
        while self.match("OP", "::"):
            self.skip_type()
        return expr

    def parse_suffixed_expr(self) -> Any:
        expr = self.parse_primary()
        while True:
            if self.match("OP", "."):
                expr = ("INDEX", expr, ("STR", self.expect("ID")))
            elif self.match("OP", "["):
                key = self.parse_expr()
                self.expect("OP", "]")
                expr = ("INDEX", expr, key)
            elif self.match("OP", ":"):
                mname = self.expect("ID")
                args = self.parse_call_args()
                expr = ("METHOD", expr, mname, args)
            elif self.peek() == ("OP", "(") or self.peek()[0] == "STR" or self.peek() == ("OP", "{"):
                args = self.parse_call_args()
                expr = ("CALL", expr, args)
            else:
                break
        return expr

    def parse_call_args(self) -> list[Any]:
        if self.match("OP", "("):
            if self.match("OP", ")"):
                return []
            args = self.parse_expr_list()
            self.expect("OP", ")")
            return args
        if self.peek()[0] == "STR":
            return [("STR", self.advance()[1])]
        if self.peek() == ("OP", "{"):
            return [self.parse_table()]
        raise _LuauError(f"Expected call arguments, got {self.peek()}")

    def parse_primary(self) -> Any:
        k, v = self.peek()
        if k == "NUM":
            self.advance()
            return ("NUM", v)
        if k == "STR":
            self.advance()
            return ("STR", v)
        if k == "KW":
            if v == "nil":
                self.advance()
                return ("NIL",)
            if v == "true":
                self.advance()
                return ("BOOL", True)
            if v == "false":
                self.advance()
                return ("BOOL", False)
            if v == "function":
                self.advance()
                self.skip_type_params()
                params, vararg, body = self.parse_func_body()
                return ("FUNC_EXPR", params, vararg, body)
        if k == "ID":
            self.advance()
            return ("VAR", v)
        if self.match("OP", "("):
            e = self.parse_expr()
            self.expect("OP", ")")
            return ("PAREN", e)
        if self.peek() == ("OP", "{"):
            return self.parse_table()
        if self.match("OP", "..."):
            return ("VARARG",)
        raise _LuauError(f"Unexpected token: {k} {v!r}")

    def parse_table(self) -> Any:
        self.expect("OP", "{")
        entries: list[tuple[Any, Any]] = []
        while not self.match("OP", "}"):
            if self.match("OP", "["):
                key = self.parse_expr()
                self.expect("OP", "]")
                self.expect("OP", "=")
                val = self.parse_expr()
                entries.append((key, val))
            elif self.peek()[0] == "ID" and self.peek(1) == ("OP", "="):
                key_name = self.advance()[1]
                self.advance()
                val = self.parse_expr()
                entries.append((("STR", key_name), val))
            else:
                val = self.parse_expr()
                entries.append((None, val))
            if not (self.match("OP", ",") or self.match("OP", ";")):
                self.expect("OP", "}")
                break
        return ("TABLE", entries)


def _truthy(val: Any) -> bool:
    return val is not None and val is not False


def _safe_float(x: Any) -> float:
    try:
        if isinstance(x, complex):
            return math.nan
        return float(x)
    except (OverflowError, ValueError, TypeError):
        if isinstance(x, int):
            return math.inf if x > 0 else -math.inf
        return math.nan


def _safe_div(a: Any, b: Any) -> float:
    fa = _safe_float(a)
    fb = _safe_float(b)
    if math.isnan(fa) or math.isnan(fb):
        return math.nan
    if fb == 0.0:
        if fa == 0.0:
            return math.nan
        return math.copysign(math.inf, fa) * (1.0 if math.copysign(1.0, fb) > 0.0 else -1.0)
    try:
        res = fa / fb
        return math.nan if isinstance(res, complex) else res
    except OverflowError:
        return math.copysign(math.inf, fa) * (1.0 if math.copysign(1.0, fb) > 0.0 else -1.0)
    except (ValueError, ZeroDivisionError):
        return math.nan


def _safe_floordiv(a: Any, b: Any) -> float:
    fa = _safe_float(a)
    fb = _safe_float(b)
    if fb == 0.0 or math.isnan(fa) or math.isnan(fb):
        return math.nan
    try:
        q = fa / fb
        if not _isfinite(q):
            return q
        return float(math.floor(q))
    except OverflowError:
        return math.copysign(math.inf, fa) * (1.0 if math.copysign(1.0, fb) > 0.0 else -1.0)
    except (ValueError, ZeroDivisionError):
        return math.nan


def _safe_mod(a: Any, b: Any) -> float:
    fa = _safe_float(a)
    fb = _safe_float(b)
    if fb == 0.0 or math.isnan(fa) or math.isnan(fb) or math.isinf(fa):
        return math.nan
    try:
        q = math.floor(fa / fb)
        return fa - q * fb
    except (OverflowError, ValueError, ZeroDivisionError):
        return math.nan


def _safe_pow(a: Any, b: Any) -> float:
    fa = _safe_float(a)
    fb = _safe_float(b)
    if fa == 1.0 or fb == 0.0:
        return 1.0
    if math.isnan(fa) or math.isnan(fb):
        return math.nan
    if fa == 0.0 and fb < 0.0:
        if math.isfinite(fb) and fb.is_integer() and (int(fb) % 2 != 0):
            return math.copysign(math.inf, fa)
        return math.inf
    if fa < 0.0 and math.isfinite(fb) and not fb.is_integer():
        return math.nan
    try:
        res = fa ** fb
    except ZeroDivisionError:
        if math.isfinite(fb) and fb.is_integer() and (int(fb) % 2 != 0):
            return math.copysign(math.inf, fa)
        return math.inf
    except ValueError:
        return math.nan
    except OverflowError:
        if fa < 0.0 and math.isfinite(fb) and fb.is_integer() and (int(fb) % 2 != 0):
            return -math.inf
        return math.inf
    if isinstance(res, complex):
        return math.nan
    return float(res)


def _safe_log(x: Any, b: Any = None) -> float:
    fx = _safe_float(x)
    if math.isnan(fx) or fx < 0.0:
        return math.nan
    if fx == 0.0:
        return -math.inf
    try:
        if b is None:
            return math.log(fx)
        fb = _safe_float(b)
        if math.isnan(fb) or fb <= 0.0 or fb == 1.0:
            return math.nan
        return math.log(fx, fb)
    except (ValueError, ZeroDivisionError):
        return math.nan
    except OverflowError:
        return math.inf


def _safe_fmod(x: Any, y: Any) -> float:
    fx = _safe_float(x)
    fy = _safe_float(y)
    if fy == 0.0 or math.isnan(fx) or math.isnan(fy) or math.isinf(fx):
        return math.nan
    try:
        return math.fmod(fx, fy)
    except (ValueError, OverflowError, ZeroDivisionError):
        return math.nan


def _safe_ldexp(x: Any, i: Any) -> float:
    fx = _safe_float(x)
    fi = _safe_float(i)
    if math.isnan(fx) or math.isnan(fi):
        return math.nan
    if not _isfinite(fx):
        return fx
    if math.isinf(fi):
        return 0.0 if fi < 0.0 else math.copysign(math.inf, fx)
    try:
        return math.ldexp(fx, int(fi))
    except OverflowError:
        return math.copysign(math.inf, fx)
    except ValueError:
        return math.nan


def _build_luau_globals() -> dict[str, Any]:
    g: dict[str, Any] = {}

    def _tbl_from_dict(d: dict[str, Any]) -> _LuaTable:
        t = _LuaTable()
        for k, v in d.items():
            t.set(k, v)
        return t

    def _safe_math1(fn, signed_overflow: bool = False):
        def _wrap(x):
            fx = _safe_float(_first(x))
            if math.isnan(fx):
                return math.nan
            try:
                res = fn(fx)
                if isinstance(res, complex):
                    return math.nan
                return res
            except ValueError:
                return math.nan
            except OverflowError:
                return math.copysign(math.inf, fx) if signed_overflow else math.inf
            except ZeroDivisionError:
                return math.nan
        return _wrap

    def _safe_math2(fn):
        def _wrap(a, b):
            fa = _safe_float(_first(a))
            fb = _safe_float(_first(b))
            try:
                res = fn(fa, fb)
                if isinstance(res, complex):
                    return math.nan
                return res
            except ValueError:
                return math.nan
            except OverflowError:
                return math.inf
            except ZeroDivisionError:
                return math.nan
        return _wrap

    math_lib = _tbl_from_dict({
        "pi": math.pi,
        "huge": math.inf,
        "abs": lambda x: abs(_safe_float(_first(x))),
        "fabs": lambda x: abs(_safe_float(_first(x))),
        "ceil": _safe_math1(math.ceil, signed_overflow=True),
        "floor": _safe_math1(math.floor, signed_overflow=True),
        "round": lambda x: (math.floor(_safe_float(_first(x)) + 0.5) if _isfinite(_safe_float(_first(x))) else _safe_float(_first(x))),
        "sqrt": lambda x: math.nan if (math.isnan(_safe_float(_first(x))) or _safe_float(_first(x)) < 0.0) else math.sqrt(_safe_float(_first(x))),
        "sin": _safe_math1(math.sin),
        "cos": _safe_math1(math.cos),
        "tan": _safe_math1(math.tan),
        "asin": lambda x: math.nan if (math.isnan(_safe_float(_first(x))) or abs(_safe_float(_first(x))) > 1.0) else math.asin(_safe_float(_first(x))),
        "acos": lambda x: math.nan if (math.isnan(_safe_float(_first(x))) or abs(_safe_float(_first(x))) > 1.0) else math.acos(_safe_float(_first(x))),
        "atan": _safe_math1(math.atan),
        "atan2": _safe_math2(math.atan2),
        "sinh": _safe_math1(math.sinh, signed_overflow=True),
        "cosh": _safe_math1(math.cosh),
        "tanh": _safe_math1(math.tanh),
        "deg": _safe_math1(math.degrees, signed_overflow=True),
        "degrees": _safe_math1(math.degrees, signed_overflow=True),
        "rad": _safe_math1(math.radians, signed_overflow=True),
        "radians": _safe_math1(math.radians, signed_overflow=True),
        "exp": _safe_math1(math.exp),
        "log": lambda x, b=None: _safe_log(_first(x), None if b is None else _first(b)),
        "log10": lambda x: math.nan if (math.isnan(_safe_float(_first(x))) or _safe_float(_first(x)) < 0.0) else (-math.inf if _safe_float(_first(x)) == 0.0 else math.log10(_safe_float(_first(x)))),
        "pow": lambda x, y: _safe_pow(_first(x), _first(y)),
        "fmod": lambda x, y: _safe_fmod(_first(x), _first(y)),
        "ldexp": lambda x, i: _safe_ldexp(_first(x), _first(i)),
        "min": lambda *args: min(_safe_float(_first(a)) for a in args),
        "max": lambda *args: max(_safe_float(_first(a)) for a in args),
        "clamp": lambda x, lo, hi: max(_safe_float(_first(lo)), min(_safe_float(_first(hi)), _safe_float(_first(x)))),
        "sign": lambda x: 0.0 if _safe_float(_first(x)) == 0.0 else (math.nan if math.isnan(_safe_float(_first(x))) else (1.0 if _safe_float(_first(x)) > 0.0 else -1.0)),
    })

    def _tbl_insert(t: _LuaTable, a: Any, b: Any = None) -> None:
        if not isinstance(t, _LuaTable):
            return
        n = t.length()
        if b is None:
            t.set(n + 1, _first(a))
        else:
            pos = int(_first(a))
            for i in range(n, pos - 1, -1):
                t.set(i + 1, t.get(i))
            t.set(pos, _first(b))

    def _tbl_remove(t: _LuaTable, pos: Any = None) -> Any:
        if not isinstance(t, _LuaTable):
            return None
        n = t.length()
        idx = n if pos is None else int(_first(pos))
        val = t.get(idx)
        for i in range(idx, n):
            t.set(i, t.get(i + 1))
        t.set(n, None)
        return val

    def _tbl_concat(t: _LuaTable, sep: Any = "", i: Any = 1, j: Any = None) -> str:
        if not isinstance(t, _LuaTable):
            return ""
        s_i = int(_first(i))
        s_j = t.length() if j is None else int(_first(j))
        return str(_first(sep)).join(str(t.get(k)) for k in range(s_i, s_j + 1))

    table_lib = _tbl_from_dict({
        "insert": _tbl_insert,
        "remove": _tbl_remove,
        "concat": _tbl_concat,
        "clone": lambda t: _tbl_from_dict({k: v for k, v in t.items_in_order()}) if isinstance(t, _LuaTable) else t,
        "unpack": lambda t, i=1, j=None: _Multi([
            t.get(k) for k in range(int(_first(i)), (t.length() if j is None else int(_first(j))) + 1)
        ]) if isinstance(t, _LuaTable) else _Multi([]),
    })

    def _str_find(s: Any, pat: Any, init: Any = 1, plain: Any = False) -> _Multi:
        ss = str(_first(s))
        sp = str(_first(pat))
        start = int(_first(init)) - 1
        if start < 0:
            start = max(0, len(ss) + start + 1)
        idx = ss.find(sp, start)
        if idx == -1:
            return _Multi([None])
        return _Multi([idx + 1, idx + len(sp)])

    def _str_sub(s: Any, i: Any, j: Any = -1) -> str:
        ss = str(_first(s))
        n = len(ss)
        ii = int(_first(i))
        jj = int(_first(j))
        if ii < 0:
            ii = n + ii + 1
        if jj < 0:
            jj = n + jj + 1
        ii = max(1, ii)
        jj = min(n, jj)
        if ii > jj:
            return ""
        return ss[ii - 1:jj]

    string_lib = _tbl_from_dict({
        "find": _str_find,
        "sub": _str_sub,
        "len": lambda s: len(str(_first(s))),
        "lower": lambda s: str(_first(s)).lower(),
        "upper": lambda s: str(_first(s)).upper(),
        "rep": lambda s, n: str(_first(s)) * max(0, int(_first(n))),
        "format": lambda fmt, *args: str(_first(fmt)) % tuple(_first(a) for a in args),
    })

    def _ipairs_iter(t: _LuaTable, idx: int) -> _Multi:
        nxt = idx + 1
        v = t.get(nxt) if isinstance(t, _LuaTable) else None
        if v is None:
            return _Multi([None])
        return _Multi([nxt, v])

    def _pairs_iter(t: _LuaTable, prev_key: Any) -> _Multi:
        if not isinstance(t, _LuaTable):
            return _Multi([None])
        items = t.items_in_order()
        if prev_key is None:
            if not items:
                return _Multi([None])
            return _Multi([items[0][0], items[0][1]])
        for i, (k, _) in enumerate(items):
            if _lua_eq(k, prev_key):
                if i + 1 < len(items):
                    return _Multi([items[i + 1][0], items[i + 1][1]])
                return _Multi([None])
        return _Multi([None])

    def _typeof(x: Any) -> str:
        x = _first(x)
        if x is None:
            return "nil"
        if isinstance(x, bool):
            return "boolean"
        if isinstance(x, (int, float)):
            return "number"
        if isinstance(x, str):
            return "string"
        if isinstance(x, _LuaTable):
            return "table"
        return "function"

    g.update({
        "math": math_lib,
        "table": table_lib,
        "string": string_lib,
        "ipairs": lambda t: _Multi([_ipairs_iter, _first(t), 0]),
        "pairs": lambda t: _Multi([_pairs_iter, _first(t), None]),
        "next": _pairs_iter,
        "type": _typeof,
        "typeof": _typeof,
        "tostring": lambda x: "nil" if _first(x) is None else str(_first(x)),
        "tonumber": lambda x: float(_first(x)) if isinstance(_first(x), str) and "." in _first(x) else (int(_first(x)) if isinstance(_first(x), str) and _first(x).lstrip("+-").isdigit() else (_first(x) if isinstance(_first(x), (int, float)) else None)),
        "assert": lambda cond, msg="assertion failed": _first(cond) if _truthy(_first(cond)) else (_ for _ in ()).throw(_LuauError(str(msg))),
        "print": lambda *args: None,
        "unpack": table_lib.get("unpack"),
    })
    return g


class _LuauVM:
    def __init__(self) -> None:
        self.steps = 0
        self.depth = 0
        self.globals = _build_luau_globals()
        self.root_scope = _Scope(parent=None, globals_tbl=self.globals)

    def _tick(self) -> None:
        self.steps += 1
        if self.steps > MAX_LUAU_STEPS:
            raise _LuauError("Luau execution step limit exceeded")

    def run(self, src: str) -> Any:
        toks = _tokenize_luau(src)
        parser = _LuauParser(toks)
        block = parser.parse_block(set())
        try:
            self.exec_block(block, self.root_scope)
            return None
        except _ReturnSignal as sig:
            return sig.values[0] if sig.values else None

    def _expand(self, exprs: list[Any], scope: _Scope) -> list[Any]:
        if not exprs:
            return []
        vals: list[Any] = []
        last_idx = len(exprs) - 1
        for i, e in enumerate(exprs):
            v = self.eval_expr(e, scope)
            if i == last_idx:
                vals.extend(_to_values(v))
            else:
                vals.append(_first(v))
        return vals

    def _call(self, fn: Any, args: list[Any]) -> Any:
        fn = _first(fn)
        if isinstance(fn, _LuaFunc):
            self.depth += 1
            if self.depth > MAX_LUAU_CALL_DEPTH:
                self.depth -= 1
                raise _LuauError("Luau call depth exceeded")
            try:
                varargs = tuple(args[len(fn.params):]) if fn.vararg else ()
                cscope = _Scope(parent=fn.scope, varargs=varargs)
                for idx, pname in enumerate(fn.params):
                    cscope.define(pname, args[idx] if idx < len(args) else None)
                try:
                    self.exec_block(fn.body, cscope)
                    return _Multi([])
                except _ReturnSignal as sig:
                    return _Multi(sig.values) if len(sig.values) != 1 else sig.values[0]
            finally:
                self.depth -= 1
        if callable(fn):
            return fn(*args)
        raise _LuauError(f"Attempt to call non-function: {type(fn).__name__}")

    def exec_block(self, stmts: list[Any], scope: _Scope) -> None:
        for st in stmts:
            self.exec_stmt(st, scope)

    def exec_stmt(self, st: Any, scope: _Scope) -> None:
        self._tick()
        tag = st[0]
        if tag == "NOOP":
            return
        if tag == "BREAK":
            raise _BreakSignal()
        if tag == "CONTINUE":
            raise _ContinueSignal()
        if tag == "RETURN":
            raise _ReturnSignal(self._expand(st[1], scope))
        if tag == "LOCAL":
            _, names, exprs = st
            vals = self._expand(exprs, scope)
            for idx, nm in enumerate(names):
                scope.define(nm, vals[idx] if idx < len(vals) else None)
            return
        if tag == "LOCAL_FUNC":
            _, name, params, vararg, body = st
            fn = _LuaFunc(params, vararg, body, scope)
            scope.define(name, fn)
            return
        if tag == "FUNC_DEF":
            _, target, params, vararg, body = st
            fn = _LuaFunc(params, vararg, body, scope)
            if len(target) == 1:
                scope.assign(target[0], fn)
            else:
                obj = scope.get(target[0])
                for seg in target[1:-1]:
                    if not isinstance(obj, _LuaTable):
                        raise _LuauError(f"Cannot index non-table {seg!r}")
                    obj = obj.get(seg)
                if isinstance(obj, _LuaTable):
                    obj.set(target[-1], fn)
            return
        if tag == "ASSIGN":
            _, targets, exprs = st
            vals = self._expand(exprs, scope)
            for idx, tgt in enumerate(targets):
                val = vals[idx] if idx < len(vals) else None
                if tgt[0] == "VAR":
                    scope.assign(tgt[1], val)
                elif tgt[0] == "INDEX":
                    obj = _first(self.eval_expr(tgt[1], scope))
                    key = _first(self.eval_expr(tgt[2], scope))
                    if isinstance(obj, _LuaTable):
                        obj.set(key, val)
            return
        if tag == "EXPR_STMT":
            self.eval_expr(st[1], scope)
            return
        if tag == "DO":
            self.exec_block(st[1], _Scope(parent=scope))
            return
        if tag == "IF":
            _, branches, else_body = st
            for cond, body in branches:
                if _truthy(_first(self.eval_expr(cond, scope))):
                    self.exec_block(body, _Scope(parent=scope))
                    return
            if else_body is not None:
                self.exec_block(else_body, _Scope(parent=scope))
            return
        if tag == "FOR_NUM":
            _, var, start_e, stop_e, step_e, body = st
            cur = float(_first(self.eval_expr(start_e, scope)))
            lim = float(_first(self.eval_expr(stop_e, scope)))
            stp = float(_first(self.eval_expr(step_e, scope)))
            if stp == 0.0:
                raise _LuauError("for step cannot be 0")
            while (stp > 0 and cur <= lim) or (stp < 0 and cur >= lim):
                self._tick()
                sub = _Scope(parent=scope)
                sub.define(var, int(cur) if cur.is_integer() else cur)
                try:
                    self.exec_block(body, sub)
                except _BreakSignal:
                    break
                except _ContinueSignal:
                    pass
                cur += stp
            return
        if tag == "FOR_IN":
            _, vars_list, iters, body = st
            it_vals = self._expand(iters, scope)
            iter_fn = it_vals[0] if len(it_vals) > 0 else None
            state = it_vals[1] if len(it_vals) > 1 else None
            ctrl = it_vals[2] if len(it_vals) > 2 else None
            while True:
                self._tick()
                res = _to_values(self._call(iter_fn, [state, ctrl]))
                if not res or res[0] is None:
                    break
                ctrl = res[0]
                sub = _Scope(parent=scope)
                for idx, vn in enumerate(vars_list):
                    sub.define(vn, res[idx] if idx < len(res) else None)
                try:
                    self.exec_block(body, sub)
                except _BreakSignal:
                    break
                except _ContinueSignal:
                    pass
            return
        if tag == "WHILE":
            _, cond, body = st
            while _truthy(_first(self.eval_expr(cond, scope))):
                self._tick()
                try:
                    self.exec_block(body, _Scope(parent=scope))
                except _BreakSignal:
                    break
                except _ContinueSignal:
                    pass
            return
        if tag == "REPEAT":
            _, body, cond = st
            while True:
                self._tick()
                sub = _Scope(parent=scope)
                try:
                    self.exec_block(body, sub)
                except _BreakSignal:
                    break
                except _ContinueSignal:
                    pass
                if _truthy(_first(self.eval_expr(cond, sub))):
                    break
            return

    def eval_expr(self, e: Any, scope: _Scope) -> Any:
        tag = e[0]
        if tag == "NUM":
            return e[1]
        if tag == "STR":
            return e[1]
        if tag == "BOOL":
            return e[1]
        if tag == "NIL":
            return None
        if tag == "VAR":
            return scope.get(e[1])
        if tag == "VARARG":
            return _Multi(list(scope.get_varargs()))
        if tag == "PAREN":
            return _first(self.eval_expr(e[1], scope))
        if tag == "FUNC_EXPR":
            return _LuaFunc(e[1], e[2], e[3], scope)
        if tag == "TABLE":
            tbl = _LuaTable()
            arr_i = 1
            entries = e[1]
            last_i = len(entries) - 1
            for idx, (ke, ve) in enumerate(entries):
                if ke is None:
                    if idx == last_i:
                        for v in _to_values(self.eval_expr(ve, scope)):
                            tbl.set(arr_i, v)
                            arr_i += 1
                    else:
                        tbl.set(arr_i, _first(self.eval_expr(ve, scope)))
                        arr_i += 1
                else:
                    tbl.set(_first(self.eval_expr(ke, scope)), _first(self.eval_expr(ve, scope)))
            return tbl
        if tag == "INDEX":
            obj = _first(self.eval_expr(e[1], scope))
            key = _first(self.eval_expr(e[2], scope))
            if isinstance(obj, _LuaTable):
                return obj.get(key)
            if obj is None:
                return None
            raise _LuauError(f"Attempt to index {type(obj).__name__} with {key!r}")
        if tag == "CALL":
            fn = _first(self.eval_expr(e[1], scope))
            args = self._expand(e[2], scope)
            return self._call(fn, args)
        if tag == "METHOD":
            obj = _first(self.eval_expr(e[1], scope))
            mname = e[2]
            if isinstance(obj, _LuaTable):
                fn = obj.get(mname)
            elif isinstance(obj, str):
                fn = self.globals["string"].get(mname)
            else:
                fn = None
            args = [obj] + self._expand(e[3], scope)
            return self._call(fn, args)
        if tag == "UN":
            op = e[1]
            val = _first(self.eval_expr(e[2], scope))
            if op == "not":
                return not _truthy(val)
            if op == "-":
                return -val
            if op == "#":
                if isinstance(val, _LuaTable):
                    return val.length()
                if isinstance(val, str):
                    return len(val)
                return 0
        if tag == "BIN":
            op = e[1]
            if op == "and":
                lv = _first(self.eval_expr(e[2], scope))
                return self.eval_expr(e[3], scope) if _truthy(lv) else lv
            if op == "or":
                lv = _first(self.eval_expr(e[2], scope))
                return lv if _truthy(lv) else self.eval_expr(e[3], scope)
            lv = _first(self.eval_expr(e[2], scope))
            rv = _first(self.eval_expr(e[3], scope))
            if op == "+":
                return lv + rv
            if op == "-":
                return lv - rv
            if op == "*":
                return lv * rv
            if op == "/":
                return _safe_div(lv, rv)
            if op == "//":
                return _safe_floordiv(lv, rv)
            if op == "%":
                return _safe_mod(lv, rv)
            if op == "^":
                return _safe_pow(lv, rv)
            if op == "..":
                return str(lv) + str(rv)
            if op == "==":
                return _lua_eq(lv, rv)
            if op == "~=":
                return not _lua_eq(lv, rv)
            if op == "<":
                return lv < rv
            if op == ">":
                return lv > rv
            if op == "<=":
                return lv <= rv
            if op == ">=":
                return lv >= rv
        if tag == "IF_EXPR":
            _, branches, else_e = e
            for cond, then_e in branches:
                if _truthy(_first(self.eval_expr(cond, scope))):
                    return self.eval_expr(then_e, scope)
            return self.eval_expr(else_e, scope)
        raise _LuauError(f"Unknown expr node: {tag}")


# ---------------------------------------------------------------------------
# Luau Block Pack Auditor
# ---------------------------------------------------------------------------
def _euler_deg_to_mat3(rx: float, ry: float, rz: float) -> tuple[float, ...]:
    cx, sx = math.cos(math.radians(rx)), math.sin(math.radians(rx))
    cy, sy = math.cos(math.radians(ry)), math.sin(math.radians(ry))
    cz, sz = math.cos(math.radians(rz)), math.sin(math.radians(rz))
    # R = Ry * Rx * Rz (matches Roblox YXZ order)
    return (
        cy*cz + sy*sx*sz,  -cy*sz + sy*sx*cz,  sy*cx,
        cx*sz,              cx*cz,             -sx,
        -sy*cz + cy*sx*sz,  sy*sz + cy*sx*cz,  cy*cx,
    )


def _block_faces(
    p: tuple[float, float, float],
    sz: tuple[float, float, float],
    rot: tuple[float, float, float],
) -> list[tuple[tuple[float, float, float], list[tuple[float, float, float]]]]:
    """Return 6 oriented faces as (unit_normal, [4 world-space corner vertices])."""
    px, py, pz = p
    hx, hy, hz = sz[0] * 0.5, sz[1] * 0.5, sz[2] * 0.5
    m = _euler_deg_to_mat3(rot[0], rot[1], rot[2])
    m0, m1, m2, m3, m4, m5, m6, m7, m8 = m

    def xform(x: float, y: float, z: float) -> tuple[float, float, float]:
        return (m0*x + m1*y + m2*z + px, m3*x + m4*y + m5*z + py, m6*x + m7*y + m8*z + pz)

    def xform_n(x: float, y: float, z: float) -> tuple[float, float, float]:
        return (m0*x + m1*y + m2*z, m3*x + m4*y + m5*z, m6*x + m7*y + m8*z)

    return [
        (xform_n(1, 0, 0),  [xform(hx, -hy, -hz), xform(hx, hy, -hz), xform(hx, hy, hz), xform(hx, -hy, hz)]),
        (xform_n(-1, 0, 0), [xform(-hx, -hy, hz), xform(-hx, hy, hz), xform(-hx, hy, -hz), xform(-hx, -hy, -hz)]),
        (xform_n(0, 1, 0),  [xform(-hx, hy, -hz), xform(-hx, hy, hz), xform(hx, hy, hz), xform(hx, hy, -hz)]),
        (xform_n(0, -1, 0), [xform(-hx, -hy, hz), xform(-hx, -hy, -hz), xform(hx, -hy, -hz), xform(hx, -hy, hz)]),
        (xform_n(0, 0, 1),  [xform(-hx, -hy, hz), xform(hx, -hy, hz), xform(hx, hy, hz), xform(-hx, hy, hz)]),
        (xform_n(0, 0, -1), [xform(hx, -hy, -hz), xform(-hx, -hy, -hz), xform(-hx, hy, -hz), xform(hx, hy, -hz)]),
    ]


def _extract_vec3(val: Any) -> tuple[float, float, float] | None:
    if isinstance(val, _LuaTable):
        v = [val.get(1), val.get(2), val.get(3)]
    elif isinstance(val, (list, tuple)) and len(val) >= 3:
        v = [val[0], val[1], val[2]]
    else:
        return None
    try:
        return (float(v[0]), float(v[1]), float(v[2]))
    except Exception:
        return None


def _extract_presets(val: Any) -> list[tuple[str, Any]]:
    """Support array-keyed lists, dict-keyed preset maps, and single preset tables."""
    if not isinstance(val, _LuaTable):
        return []
    # Single preset directly
    if val.get("parts") is not None:
        return [(str(val.get("id") or "preset"), val)]
    out: list[tuple[str, Any]] = []
    for k, v in val.items_in_order():
        if isinstance(v, _LuaTable) and v.get("parts") is not None:
            pid = str(v.get("id") or k)
            out.append((pid, v))
    return out


def audit_luau_file(path: Path, eps: float) -> dict[str, Any]:
    report: dict[str, Any] = {
        "file": str(path),
        "presets": 0,
        "parts": 0,
        "zfight_faces": 0,
        "oob_parts": [],
        "nonpositive_size_parts": [],
        "nonfinite_parts": [],
        "parse_errors": [],
    }
    try:
        src = path.read_text(encoding="utf-8")
    except Exception as exc:
        report["parse_errors"].append(f"Failed to read file: {exc}")
        return report

    vm = _LuauVM()
    try:
        result = vm.run(src)
    except Exception as exc:
        report["parse_errors"].append(str(exc))
        return report

    presets = _extract_presets(result)
    report["presets"] = len(presets)

    for pid, preset in presets:
        parts_tbl = preset.get("parts")
        if not isinstance(parts_tbl, _LuaTable):
            continue
        block_tris: list[tuple[int, int, tuple[Any, ...]]] = []  # (part_idx, axis, tri_rec)

        for p_idx, (_, part) in enumerate(parts_tbl.items_in_order()):
            if not isinstance(part, _LuaTable):
                continue
            report["parts"] += 1
            pos = _extract_vec3(part.get("p") if part.get("p") is not None else part.get("pos"))
            sz = _extract_vec3(part.get("sz") if part.get("sz") is not None else part.get("size"))
            rot_raw = part.get("r") if part.get("r") is not None else part.get("rot")
            rot = _extract_vec3(rot_raw) if rot_raw is not None else (0.0, 0.0, 0.0)
            shape = part.get("s") if part.get("s") is not None else part.get("shape")
            shape_str = "Block" if shape is None else str(shape)

            if pos is None or sz is None or rot is None:
                report["parse_errors"].append(f"{pid}.part[{p_idx}]: missing or invalid p/sz/r vector")
                continue

            has_nonfinite = not (
                all(_isfinite(x) for x in pos)
                and all(_isfinite(x) for x in sz)
                and all(_isfinite(x) for x in rot)
            )
            if has_nonfinite:
                report["nonfinite_parts"].append({"preset": pid, "part": p_idx, "p": pos, "sz": sz, "r": rot})

            px, py, pz = pos
            sx, sy, szz = sz
            # Independent OOB check (never skipped when size is non-positive).
            if _isfinite(px) and _isfinite(py) and _isfinite(pz):
                if abs(px) > OOB_X or abs(pz) > OOB_Z or py < OOB_Y_MIN or py > OOB_Y_MAX:
                    report["oob_parts"].append({"preset": pid, "part": p_idx, "p": pos})

            # Independent non-positive size check.
            if _isfinite(sx) and _isfinite(sy) and _isfinite(szz):
                if sx <= 0.0 or sy <= 0.0 or szz <= 0.0:
                    report["nonpositive_size_parts"].append({"preset": pid, "part": p_idx, "sz": sz})

            if has_nonfinite or sx <= 0.0 or sy <= 0.0 or szz <= 0.0:
                continue
            if shape_str != "Block":
                continue

            for _, quad in _block_faces(pos, sz, rot):
                for tri in ((quad[0], quad[1], quad[2]), (quad[0], quad[2], quad[3])):
                    built = _build_tri_record(tri[0], tri[1], tri[2])
                    if built is not None:
                        block_tris.append((p_idx, built[0], built[1]))

        # Check coplanar overlapping faces between DIFFERENT parts.
        tlen = len(block_tris)
        for i in range(tlen):
            pi, axi, ri = block_tris[i]
            for j in range(i + 1, tlen):
                pj, axj, rj = block_tris[j]
                if pi == pj or axi != axj:
                    continue
                if _tris_zfight(ri, rj, axi, eps, min_overlap_area=BLOCK_OVERLAP_AREA_EPS):
                    report["zfight_faces"] += 1

    return report


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Standalone GLB 2.0 & Luau 3D Z-fighting auditor")
    ap.add_argument("--glb-dir", type=Path, default=None, help="Directory containing .glb files")
    ap.add_argument("--blocks-dir", type=Path, default=None, help="Directory containing .luau block packs")
    ap.add_argument("--eps", type=float, default=1e-3, help="Coplanarity epsilon (default 1e-3)")
    ap.add_argument("--json", action="store_true", help="Emit JSON output on stdout")
    ap.add_argument("--strict", action="store_true", help="Exit 1 on any defect or error")
    ap.add_argument("--skip-glb", action="store_true", help="Skip GLB audit")
    ap.add_argument("--skip-blocks", action="store_true", help="Skip Luau block audit")
    args = ap.parse_args(argv)

    summary: dict[str, Any] = {
        "eps": args.eps,
        "glb": {"files": [], "zfight_pairs": 0, "degenerate_triangles": 0, "nonfinite_vertices": 0, "errors": 0},
        "blocks": {
            "files": [],
            "zfight_faces": 0,
            "oob_parts": 0,
            "nonpositive_size_parts": 0,
            "nonfinite_parts": 0,
            "errors": 0,
        },
        "missing_dirs": [],
        "has_defects": False,
    }

    if not args.skip_glb and args.glb_dir is not None:
        if not args.glb_dir.is_dir():
            summary["missing_dirs"].append(str(args.glb_dir))
            summary["glb"]["errors"] += 1
        else:
            for p in sorted(args.glb_dir.rglob("*.glb")):
                rep = audit_glb_file(p, args.eps)
                summary["glb"]["files"].append(rep)
                summary["glb"]["zfight_pairs"] += rep["zfight_pairs"]
                summary["glb"]["degenerate_triangles"] += rep["degenerate_triangles"]
                summary["glb"]["nonfinite_vertices"] += rep["nonfinite_vertices"]
                summary["glb"]["errors"] += len(rep["parse_errors"]) + len(rep["cycle_errors"]) + len(rep["transform_errors"])

    if not args.skip_blocks and args.blocks_dir is not None:
        if not args.blocks_dir.is_dir():
            summary["missing_dirs"].append(str(args.blocks_dir))
            summary["blocks"]["errors"] += 1
        else:
            for p in sorted(args.blocks_dir.rglob("*.luau")):
                rep = audit_luau_file(p, args.eps)
                summary["blocks"]["files"].append(rep)
                summary["blocks"]["zfight_faces"] += rep["zfight_faces"]
                summary["blocks"]["oob_parts"] += len(rep["oob_parts"])
                summary["blocks"]["nonpositive_size_parts"] += len(rep["nonpositive_size_parts"])
                summary["blocks"]["nonfinite_parts"] += len(rep["nonfinite_parts"])
                summary["blocks"]["errors"] += len(rep["parse_errors"])

    has_defects = bool(
        summary["missing_dirs"]
        or summary["glb"]["zfight_pairs"]
        or summary["glb"]["degenerate_triangles"]
        or summary["glb"]["nonfinite_vertices"]
        or summary["glb"]["errors"]
        or summary["blocks"]["zfight_faces"]
        or summary["blocks"]["oob_parts"]
        or summary["blocks"]["nonpositive_size_parts"]
        or summary["blocks"]["nonfinite_parts"]
        or summary["blocks"]["errors"]
    )
    summary["has_defects"] = has_defects

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"[zfight_audit] defects={has_defects} "
            f"glb(zfight={summary['glb']['zfight_pairs']}, deg={summary['glb']['degenerate_triangles']}, "
            f"nonfinite={summary['glb']['nonfinite_vertices']}, err={summary['glb']['errors']}) "
            f"blocks(zfight={summary['blocks']['zfight_faces']}, oob={summary['blocks']['oob_parts']}, "
            f"nonpos_size={summary['blocks']['nonpositive_size_parts']}, nonfinite={summary['blocks']['nonfinite_parts']}, "
            f"err={summary['blocks']['errors']})"
        )

    if args.strict and has_defects:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
