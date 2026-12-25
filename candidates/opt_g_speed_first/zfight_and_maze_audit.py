#!/usr/bin/env python3
"""Standalone GLB + Pure-Python Luau 3D Z-Fighting & Geometry Auditor.

Standard library only. Zero external commands or third-party packages.
"""

from __future__ import annotations

import argparse
import array
import bisect
import json
import math
import os
import struct
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEGEN_AREA_EPS = 1e-9
DEGEN_LEN2_EPS = 4.0 * DEGEN_AREA_EPS * DEGEN_AREA_EPS  # (2 * area)^2 = |e1 x e2|^2
OVERLAP_AREA_EPS = 1e-6
BLOCK_OVERLAP_AREA_EPS = 1e-4
NORMAL_QUANT = 24  # 24 * 2 * sin(1.0 deg) ~= 0.838 < 1.0 -> +-1 covers full 2.0 deg cone
COS_COPLANAR = math.cos(math.radians(2.0))
WIDE_D_BIN_LIMIT = 16
GRID_QUERY_CELL_LIMIT = 16
GRID_TIER_RATIO = 4.0
GRID_BASE_CELL = 1.0
LU_MAX_STEPS = 500_000


# ---------------------------------------------------------------------------
# Vector / Matrix helpers (4x4 row-major stored as 16-tuples)
# ---------------------------------------------------------------------------

_IDENTITY_MAT = (
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
)


def _mat4_mul(a: tuple[float, ...], b: tuple[float, ...]) -> tuple[float, ...]:
    return (
        a[0]*b[0] + a[1]*b[4] + a[2]*b[8]  + a[3]*b[12],
        a[0]*b[1] + a[1]*b[5] + a[2]*b[9]  + a[3]*b[13],
        a[0]*b[2] + a[1]*b[6] + a[2]*b[10] + a[3]*b[14],
        a[0]*b[3] + a[1]*b[7] + a[2]*b[11] + a[3]*b[15],

        a[4]*b[0] + a[5]*b[4] + a[6]*b[8]  + a[7]*b[12],
        a[4]*b[1] + a[5]*b[5] + a[6]*b[9]  + a[7]*b[13],
        a[4]*b[2] + a[5]*b[6] + a[6]*b[10] + a[7]*b[14],
        a[4]*b[3] + a[5]*b[7] + a[6]*b[11] + a[7]*b[15],

        a[8]*b[0] + a[9]*b[4] + a[10]*b[8]  + a[11]*b[12],
        a[8]*b[1] + a[9]*b[5] + a[10]*b[9]  + a[11]*b[13],
        a[8]*b[2] + a[9]*b[6] + a[10]*b[10] + a[11]*b[14],
        a[8]*b[3] + a[9]*b[7] + a[10]*b[11] + a[11]*b[15],

        a[12]*b[0] + a[13]*b[4] + a[14]*b[8]  + a[15]*b[12],
        a[12]*b[1] + a[13]*b[5] + a[14]*b[9]  + a[15]*b[13],
        a[12]*b[2] + a[13]*b[6] + a[14]*b[10] + a[15]*b[14],
        a[12]*b[3] + a[13]*b[7] + a[14]*b[11] + a[15]*b[15],
    )


def _node_local_matrix(node: dict[str, Any]) -> tuple[float, ...]:
    mat = node.get("matrix")
    if isinstance(mat, list) and len(mat) == 16:
        # glTF matrix is column-major; convert to row-major
        return (
            float(mat[0]), float(mat[4]), float(mat[8]),  float(mat[12]),
            float(mat[1]), float(mat[5]), float(mat[9]),  float(mat[13]),
            float(mat[2]), float(mat[6]), float(mat[10]), float(mat[14]),
            float(mat[3]), float(mat[7]), float(mat[11]), float(mat[15]),
        )
    tx, ty, tz = 0.0, 0.0, 0.0
    t = node.get("translation")
    if isinstance(t, list) and len(t) == 3:
        tx, ty, tz = float(t[0]), float(t[1]), float(t[2])

    sx, sy, sz = 1.0, 1.0, 1.0
    s = node.get("scale")
    if isinstance(s, list) and len(s) == 3:
        sx, sy, sz = float(s[0]), float(s[1]), float(s[2])

    qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0
    r = node.get("rotation")
    if isinstance(r, list) and len(r) == 4:
        qx, qy, qz, qw = float(r[0]), float(r[1]), float(r[2]), float(r[3])
        if not (math.isfinite(qx) and math.isfinite(qy) and math.isfinite(qz) and math.isfinite(qw)):
            nan = float("nan")
            return (
                nan, nan, nan, tx,
                nan, nan, nan, ty,
                nan, nan, nan, tz,
                0.0, 0.0, 0.0, 1.0,
            )
        qlen = math.sqrt(qx*qx + qy*qy + qz*qz + qw*qw)
        if not math.isfinite(qlen):
            nan = float("nan")
            return (
                nan, nan, nan, tx,
                nan, nan, nan, ty,
                nan, nan, nan, tz,
                0.0, 0.0, 0.0, 1.0,
            )
        if qlen > 1e-12:
            inv = 1.0 / qlen
            qx *= inv
            qy *= inv
            qz *= inv
            qw *= inv
        else:
            qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0

    xx = qx * qx
    yy = qy * qy
    zz = qz * qz
    xy = qx * qy
    xz = qx * qz
    yz = qy * qz
    wx = qw * qx
    wy = qw * qy
    wz = qw * qz

    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + yy)

    return (
        r00 * sx, r01 * sy, r02 * sz, tx,
        r10 * sx, r11 * sy, r12 * sz, ty,
        r20 * sx, r21 * sy, r22 * sz, tz,
        0.0,      0.0,      0.0,      1.0,
    )


def _is_identity(m: tuple[float, ...]) -> bool:
    return (
        m[0] == 1.0 and m[1] == 0.0 and m[2] == 0.0 and m[3] == 0.0 and
        m[4] == 0.0 and m[5] == 1.0 and m[6] == 0.0 and m[7] == 0.0 and
        m[8] == 0.0 and m[9] == 0.0 and m[10] == 1.0 and m[11] == 0.0
    )


def _euler_deg_to_mat3(rx_deg: float, ry_deg: float, rz_deg: float) -> tuple[float, ...]:
    rx = math.radians(rx_deg)
    ry = math.radians(ry_deg)
    rz = math.radians(rz_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    # R = Ry * Rx * Rz (standard yaw-pitch-roll)
    return (
        cy * cz + sy * sx * sz, -cy * sz + sy * sx * cz, sy * cx,
        cx * sz,                 cx * cz,                -sx,
        -sy * cz + cy * sx * sz, sy * sz + cy * sx * cz, cy * cx,
    )


# ---------------------------------------------------------------------------
# Normal canonicalization (exact hemisphere symmetry)
# ---------------------------------------------------------------------------

def _canon_q(qx: int, qy: int, qz: int) -> tuple[int, int, int]:
    """Negate tuple iff first non-zero component is negative.

    Guarantees canon(-q) == canon(q) for every integer triple q.
    """
    if qx < 0:
        return (-qx, -qy, -qz)
    if qx == 0:
        if qy < 0:
            return (0, -qy, -qz)
        if qy == 0 and qz < 0:
            return (0, 0, -qz)
    return (qx, qy, qz)


def _neighbor_canonical_buckets(q: tuple[int, int, int]) -> list[tuple[int, int, int]]:
    """All unique canonical buckets within +-1 integer step of q (all 27 offsets)."""
    qx, qy, qz = q
    seen: set[tuple[int, int, int]] = set()
    for dx in (-1, 0, 1):
        nx = qx + dx
        for dy in (-1, 0, 1):
            ny = qy + dy
            for dz in (-1, 0, 1):
                seen.add(_canon_q(nx, ny, qz + dz))
    return list(seen)


# ---------------------------------------------------------------------------
# Exact 2D Sutherland-Hodgman polygon clipping & origin-invariant plane sep
# ---------------------------------------------------------------------------

def _clip_polygon_halfplane(
    poly: list[tuple[float, float]],
    ex: float,
    ey: float,
    px: float,
    py: float,
) -> list[tuple[float, float]]:
    """Clip polygon to the left side of directed edge (p -> p + e)."""
    n = len(poly)
    if n == 0:
        return poly
    out: list[tuple[float, float]] = []
    ax, ay = poly[n - 1]
    da = ex * (ay - py) - ey * (ax - px)
    a_in = da >= -1e-12
    for bx, by in poly:
        db = ex * (by - py) - ey * (bx - px)
        b_in = db >= -1e-12
        if b_in:
            if not a_in:
                denom = da - db
                if denom != 0.0:
                    t = da / denom
                    out.append((ax + t * (bx - ax), ay + t * (by - ay)))
            out.append((bx, by))
        elif a_in:
            denom = da - db
            if denom != 0.0:
                t = da / denom
                out.append((ax + t * (bx - ax), ay + t * (by - ay)))
        ax, ay, da, a_in = bx, by, db, b_in
    return out


def _poly_signed_area_2d(poly: list[tuple[float, float]]) -> float:
    n = len(poly)
    if n < 3:
        return 0.0
    s = 0.0
    x0, y0 = poly[n - 1]
    for x1, y1 in poly:
        s += x0 * y1 - x1 * y0
        x0, y0 = x1, y1
    return 0.5 * s


def _ensure_ccw(poly: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if _poly_signed_area_2d(poly) < 0.0:
        return list(reversed(poly))
    return poly


def _clip_convex_2d(
    subj: list[tuple[float, float]],
    clip: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    poly = _ensure_ccw(subj)
    c = _ensure_ccw(clip)
    m = len(c)
    for i in range(m):
        p0 = c[i]
        p1 = c[(i + 1) % m]
        poly = _clip_polygon_halfplane(poly, p1[0] - p0[0], p1[1] - p0[1], p0[0], p0[1])
        if len(poly) < 3:
            return []
    return poly


def _triangles_zfight_exact(
    a0: tuple[float, float, float],
    a1: tuple[float, float, float],
    a2: tuple[float, float, float],
    ua: tuple[float, float, float],
    b0: tuple[float, float, float],
    b1: tuple[float, float, float],
    b2: tuple[float, float, float],
    ub: tuple[float, float, float],
    eps: float,
) -> bool:
    """Origin-invariant coplanarity & overlap test for two triangles."""
    # Normal alignment check (matching or opposite)
    dot_n = ua[0] * ub[0] + ua[1] * ub[1] + ua[2] * ub[2]
    if abs(dot_n) < COS_COPLANAR:
        return False

    # Choose best projection axis (largest |ua[k]|)
    ux, uy, uz = ua
    ax_u, ay_u, az_u = abs(ux), abs(uy), abs(uz)
    if ax_u >= ay_u and ax_u >= az_u:
        k, i, j = 0, 1, 2
    elif ay_u >= az_u:
        k, i, j = 1, 2, 0
    else:
        k, i, j = 2, 0, 1

    uk = ua[k]
    if abs(uk) < 1e-12:
        return False

    # Shift everything into local frame rooted at a0 (origin-invariant!)
    ox, oy, oz = a0
    la1 = (a1[0] - ox, a1[1] - oy, a1[2] - oz)
    la2 = (a2[0] - ox, a2[1] - oy, a2[2] - oz)
    lb0 = (b0[0] - ox, b0[1] - oy, b0[2] - oz)
    lb1 = (b1[0] - ox, b1[1] - oy, b1[2] - oz)
    lb2 = (b2[0] - ox, b2[1] - oy, b2[2] - oz)

    # 2D projection in local coordinates
    pa = [(0.0, 0.0), (la1[i], la1[j]), (la2[i], la2[j])]
    pb = [(lb0[i], lb0[j]), (lb1[i], lb1[j]), (lb2[i], lb2[j])]

    # Fast 2D AABB reject
    if (
        max(pa[0][0], pa[1][0], pa[2][0]) < min(pb[0][0], pb[1][0], pb[2][0]) or
        max(pb[0][0], pb[1][0], pb[2][0]) < min(pa[0][0], pa[1][0], pa[2][0]) or
        max(pa[0][1], pa[1][1], pa[2][1]) < min(pb[0][1], pb[1][1], pb[2][1]) or
        max(pb[0][1], pb[1][1], pb[2][1]) < min(pa[0][1], pa[1][1], pa[2][1])
    ):
        return False

    poly = _clip_convex_2d(pb, pa)
    if len(poly) < 3:
        return False

    area2d = abs(_poly_signed_area_2d(poly))
    area3d = area2d / abs(uk)
    if area3d <= OVERLAP_AREA_EPS:
        return False

    # Origin-invariant plane separation across all vertices of the overlap polygon
    ui, uj = ua[i], ua[j]
    bi_u, bj_u, bk_u = ub[i], ub[j], ub[k]
    lb0_i, lb0_j, lb0_k = lb0[i], lb0[j], lb0[k]
    inv_uk = -1.0 / uk
    for pu, pv in poly:
        pw = (ui * pu + uj * pv) * inv_uk
        sep = abs(bi_u * (pu - lb0_i) + bj_u * (pv - lb0_j) + bk_u * (pw - lb0_k))
        if sep > eps:
            return False
    return True


# ---------------------------------------------------------------------------
# Multi-resolution 2D spatial index with sorted X-interval fallback
# (Zero O(na * nb) fallback for mixed large and small triangles!)
# ---------------------------------------------------------------------------

class _GridTier2D:
    __slots__ = ("cell_size", "inv_cell", "cells", "_sorted_u0", "_sorted_ids", "_prefix_max_u1", "_dirty")

    def __init__(self, cell_size: float) -> None:
        self.cell_size = cell_size
        self.inv_cell = 1.0 / cell_size
        self.cells: dict[int, list[int]] = {}
        self._sorted_u0: list[float] = []
        self._sorted_ids: list[tuple[int, float, float, float]] = []  # (tid, u1, v0, v1)
        self._prefix_max_u1: list[float] = []
        self._dirty = False

    def insert(self, tid: int, u0: float, v0: float, u1: float, v1: float) -> None:
        self._dirty = True
        inv = self.inv_cell
        cx0 = math.floor(u0 * inv)
        cx1 = math.floor(u1 * inv)
        cy0 = math.floor(v0 * inv)
        cy1 = math.floor(v1 * inv)
        cells = self.cells
        if cx0 == cx1 and cy0 == cy1:
            key = (cx0 << 20) | (cy0 & 0xFFFFF)
            lst = cells.get(key)
            if lst is None:
                cells[key] = [tid]
            else:
                lst.append(tid)
            return
        for cx in range(cx0, cx1 + 1):
            bx = cx << 20
            for cy in range(cy0, cy1 + 1):
                key = bx | (cy & 0xFFFFF)
                lst = cells.get(key)
                if lst is None:
                    cells[key] = [tid]
                else:
                    lst.append(tid)

    def _ensure_sweep_index(
        self,
        u_mins: list[float],
        u_maxs: list[float],
        v_mins: list[float],
        v_maxs: list[float],
    ) -> None:
        if not self._dirty:
            return
        self._dirty = False
        seen_tids: set[int] = set()
        for lst in self.cells.values():
            seen_tids.update(lst)
        ordered = sorted(seen_tids, key=u_mins.__getitem__)
        self._sorted_u0 = [u_mins[t] for t in ordered]
        self._sorted_ids = [(t, u_maxs[t], v_mins[t], v_maxs[t]) for t in ordered]
        pmax: list[float] = []
        cur = -math.inf
        for t in ordered:
            u1 = u_maxs[t]
            if u1 > cur:
                cur = u1
            pmax.append(cur)
        self._prefix_max_u1 = pmax

    def query(
        self,
        u0: float,
        v0: float,
        u1: float,
        v1: float,
        out: list[int],
        u_mins: list[float],
        u_maxs: list[float],
        v_mins: list[float],
        v_maxs: list[float],
    ) -> None:
        inv = self.inv_cell
        cx0 = math.floor(u0 * inv)
        cx1 = math.floor(u1 * inv)
        cy0 = math.floor(v0 * inv)
        cy1 = math.floor(v1 * inv)
        if cx0 == cx1 and cy0 == cy1:
            lst = self.cells.get((cx0 << 20) | (cy0 & 0xFFFFF))
            if lst is not None:
                out.extend(lst)
            return
        if (cx1 - cx0 + 1) * (cy1 - cy0 + 1) <= GRID_QUERY_CELL_LIMIT:
            cells = self.cells
            for cx in range(cx0, cx1 + 1):
                bx = cx << 20
                for cy in range(cy0, cy1 + 1):
                    lst = cells.get(bx | (cy & 0xFFFFF))
                    if lst is not None:
                        out.extend(lst)
        else:
            # Large query relative to this tier: use sorted X-interval sweep with prefix max_u1
            self._ensure_sweep_index(u_mins, u_maxs, v_mins, v_maxs)
            s_u0 = self._sorted_u0
            if not s_u0:
                return
            hi = bisect.bisect_right(s_u0, u1)
            s_ids = self._sorted_ids
            pmax = self._prefix_max_u1
            idx = hi - 1
            while idx >= 0 and pmax[idx] >= u0:
                tid, tu1, tv0, tv1 = s_ids[idx]
                if tu1 >= u0 and tv1 >= v0 and tv0 <= v1:
                    out.append(tid)
                idx -= 1


class _MultiScaleGrid2D:
    __slots__ = ("tiers", "base_cell", "_single_tier")

    def __init__(self, base_cell: float = GRID_BASE_CELL) -> None:
        self.base_cell = base_cell
        self.tiers: dict[int, _GridTier2D] = {}
        self._single_tier: _GridTier2D | None = None

    def _tier_for_span(self, span: float) -> int:
        if span <= self.base_cell:
            return 0
        ratio = span / self.base_cell
        return max(0, int(math.ceil(math.log(ratio, GRID_TIER_RATIO))))

    def insert(self, tid: int, u0: float, v0: float, u1: float, v1: float) -> None:
        span_u = u1 - u0
        span_v = v1 - v0
        span = span_u if span_u >= span_v else span_v
        k = 0 if span <= self.base_cell else self._tier_for_span(span)
        tier = self.tiers.get(k)
        if tier is None:
            tier = _GridTier2D(self.base_cell * (GRID_TIER_RATIO ** k))
            self.tiers[k] = tier
            self._single_tier = tier if len(self.tiers) == 1 else None
        tier.insert(tid, u0, v0, u1, v1)

    def query_all(
        self,
        u0: float,
        v0: float,
        u1: float,
        v1: float,
        out: list[int],
        u_mins: list[float],
        u_maxs: list[float],
        v_mins: list[float],
        v_maxs: list[float],
    ) -> None:
        st = self._single_tier
        if st is not None:
            st.query(u0, v0, u1, v1, out, u_mins, u_maxs, v_mins, v_maxs)
            return
        for tier in self.tiers.values():
            tier.query(u0, v0, u1, v1, out, u_mins, u_maxs, v_mins, v_maxs)


# ---------------------------------------------------------------------------
# Fast GLB parser & hardened scene builder
# ---------------------------------------------------------------------------

def _parse_glb(path: Path) -> tuple[dict[str, Any] | None, bytes | None, str | None]:
    try:
        data = path.read_bytes()
    except OSError as exc:
        return None, None, f"IO error: {exc}"
    if len(data) < 12:
        return None, None, "GLB header truncated"
    magic, version, total_len = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF" or version != 2:
        return None, None, "Invalid GLB magic or version"
    offset = 12
    end = min(len(data), total_len)
    gltf: dict[str, Any] | None = None
    bin_chunk: bytes | None = None
    while offset + 8 <= end:
        chunk_len, chunk_type = struct.unpack_from("<I4s", data, offset)
        offset += 8
        if offset + chunk_len > end:
            return None, None, "Truncated GLB chunk"
        if chunk_type == b"JSON" and gltf is None:
            try:
                gltf = json.loads(data[offset:offset + chunk_len].decode("utf-8"))
            except Exception as exc:
                return None, None, f"JSON parse error: {exc}"
        elif chunk_type == b"BIN\x00" and bin_chunk is None:
            bin_chunk = data[offset:offset + chunk_len]
        offset += chunk_len
    if gltf is None:
        return None, None, "Missing JSON chunk"
    return gltf, bin_chunk or b"", None


def _read_positions_accessor(
    gltf: dict[str, Any],
    bin_chunk: bytes,
    acc_idx: int,
) -> tuple[array.array | None, int, str | None]:
    accessors = gltf.get("accessors", [])
    buffer_views = gltf.get("bufferViews", [])
    if not (0 <= acc_idx < len(accessors)):
        return None, 0, f"Invalid POSITION accessor index {acc_idx}"
    acc = accessors[acc_idx]
    if acc.get("componentType") != 5126 or acc.get("type") != "VEC3":
        return None, 0, "Unsupported POSITION accessor format"
    bv_idx = acc.get("bufferView")
    if bv_idx is None or not (0 <= bv_idx < len(buffer_views)):
        return None, 0, f"Invalid bufferView index {bv_idx}"
    bv = buffer_views[bv_idx]
    count = int(acc.get("count", 0))
    bv_off = int(bv.get("byteOffset", 0))
    acc_off = int(acc.get("byteOffset", 0))
    stride = int(bv.get("byteStride", 0))
    if bv_off < 0 or acc_off < 0 or stride < 0:
        return None, 0, "Negative POSITION buffer offset or stride"
    raw_bv_len = bv.get("byteLength")
    bv_len: int | None = None
    if raw_bv_len is not None:
        bv_len = int(raw_bv_len)
        if bv_len < 0:
            return None, 0, "Negative POSITION bufferView byteLength"
        if bv_off + bv_len > len(bin_chunk):
            return None, 0, "POSITION bufferView exceeds binary chunk length"
    eff_stride = 12 if stride == 0 else stride
    needed_bytes = (count - 1) * eff_stride + 12 if count > 0 else 0
    if bv_len is not None and acc_off + needed_bytes > bv_len:
        return None, 0, "POSITION accessor exceeds bufferView byteLength"
    if count <= 0:
        return array.array("f"), 0, None
    base = bv_off + acc_off
    if stride == 0 or stride == 12:
        nbytes = count * 12
        if base + nbytes > len(bin_chunk):
            return None, 0, "Truncated POSITION buffer slice"
        arr = array.array("f")
        arr.frombytes(bin_chunk[base:base + nbytes])
        if sys.byteorder != "little":
            arr.byteswap()
        return arr, count, None
    else:
        if stride < 12 or base + (count - 1) * stride + 12 > len(bin_chunk):
            return None, 0, "Truncated strided POSITION buffer slice"
        out = array.array("f")
        unpack_3f = struct.Struct("<3f").unpack_from
        for i in range(count):
            out.extend(unpack_3f(bin_chunk, base + i * stride))
        return out, count, None


def _read_indices_accessor(
    gltf: dict[str, Any],
    bin_chunk: bytes,
    acc_idx: int,
) -> tuple[array.array | None, int, str | None]:
    accessors = gltf.get("accessors", [])
    buffer_views = gltf.get("bufferViews", [])
    if not (0 <= acc_idx < len(accessors)):
        return None, 0, f"Invalid indices accessor index {acc_idx}"
    acc = accessors[acc_idx]
    ctype = acc.get("componentType")
    if ctype == 5121:
        typecode, elem_size = "B", 1
    elif ctype == 5123:
        typecode, elem_size = "H", 2
    elif ctype == 5125:
        typecode, elem_size = "I", 4
    else:
        return None, 0, f"Unsupported index componentType {ctype}"
    bv_idx = acc.get("bufferView")
    if bv_idx is None or not (0 <= bv_idx < len(buffer_views)):
        return None, 0, f"Invalid index bufferView index {bv_idx}"
    bv = buffer_views[bv_idx]
    count = int(acc.get("count", 0))
    bv_off = int(bv.get("byteOffset", 0))
    acc_off = int(acc.get("byteOffset", 0))
    stride = int(bv.get("byteStride", 0))
    if bv_off < 0 or acc_off < 0 or stride < 0:
        return None, 0, "Negative indices buffer offset or stride"
    raw_bv_len = bv.get("byteLength")
    bv_len: int | None = None
    if raw_bv_len is not None:
        bv_len = int(raw_bv_len)
        if bv_len < 0:
            return None, 0, "Negative indices bufferView byteLength"
        if bv_off + bv_len > len(bin_chunk):
            return None, 0, "Indices bufferView exceeds binary chunk length"
    eff_stride = elem_size if stride == 0 else stride
    needed_bytes = (count - 1) * eff_stride + elem_size if count > 0 else 0
    if bv_len is not None and acc_off + needed_bytes > bv_len:
        return None, 0, "Indices accessor exceeds bufferView byteLength"
    if count <= 0:
        return array.array(typecode), 0, None
    base = bv_off + acc_off
    if stride == 0 or stride == elem_size:
        nbytes = count * elem_size
        if base + nbytes > len(bin_chunk):
            return None, 0, "Truncated indices buffer slice"
        arr = array.array(typecode)
        arr.frombytes(bin_chunk[base:base + nbytes])
        if sys.byteorder != "little" and elem_size > 1:
            arr.byteswap()
        return arr, count, None
    else:
        fmt = {1: "<B", 2: "<H", 4: "<I"}[elem_size]
        unpack_1 = struct.Struct(fmt).unpack_from
        if stride < elem_size or base + (count - 1) * stride + elem_size > len(bin_chunk):
            return None, 0, "Truncated strided indices buffer slice"
        out = array.array(typecode)
        for i in range(count):
            out.append(unpack_1(bin_chunk, base + i * stride)[0])
        return out, count, None


# ---------------------------------------------------------------------------
# Scene Z-fighting auditor
# ---------------------------------------------------------------------------

def _audit_scene_triangles(
    positions_list: list[tuple[array.array, int, tuple[float, ...], array.array | None, int]],
    eps: float,
    max_samples: int = 20,
) -> dict[str, Any]:
    """Audit all triangles in one isolated scene.

    Returns counts: triangles, degenerate, nan_inf_verts, zfights, samples.
    """
    isfinite = math.isfinite
    floor = math.floor
    sqrt = math.sqrt

    nan_inf_verts = 0
    degenerate = 0
    total_tris = 0

    # Per-triangle packed arrays for memory/speed efficiency
    # Store vertices as flat lists of 3-tuples or parallel float arrays
    t_ax: list[float] = []
    t_ay: list[float] = []
    t_az: list[float] = []
    t_bx: list[float] = []
    t_by: list[float] = []
    t_bz: list[float] = []
    t_cx: list[float] = []
    t_cy: list[float] = []
    t_cz: list[float] = []
    t_ux: list[float] = []
    t_uy: list[float] = []
    t_uz: list[float] = []
    t_x0: list[float] = []
    t_x1: list[float] = []
    t_y0: list[float] = []
    t_y1: list[float] = []
    t_z0: list[float] = []
    t_z1: list[float] = []

    # Canonical normal bucket -> list of triangle ids
    normal_buckets: dict[tuple[int, int, int], list[int]] = defaultdict(list)

    # Deduplicate non-finite vertex warnings by (prim_id, v_idx)
    seen_bad_verts: set[tuple[int, int]] = set()

    for prim_id, (pos_arr, v_count, mat, idx_arr, tri_count) in enumerate(positions_list):
        is_id = _is_identity(mat)
        m0, m1, m2, m3, m4, m5, m6, m7, m8, m9, m10, m11 = mat[:12]

        # Transform vertices once per instance
        wx = [0.0] * v_count
        wy = [0.0] * v_count
        wz = [0.0] * v_count
        v_ok = [True] * v_count
        if is_id:
            for v in range(v_count):
                b = v * 3
                x = pos_arr[b]
                y = pos_arr[b + 1]
                z = pos_arr[b + 2]
                wx[v] = x
                wy[v] = y
                wz[v] = z
                if not (isfinite(x) and isfinite(y) and isfinite(z)):
                    v_ok[v] = False
                    seen_bad_verts.add((prim_id, v))
        else:
            for v in range(v_count):
                b = v * 3
                px = pos_arr[b]
                py = pos_arr[b + 1]
                pz = pos_arr[b + 2]
                x = m0 * px + m1 * py + m2 * pz + m3
                y = m4 * px + m5 * py + m6 * pz + m7
                z = m8 * px + m9 * py + m10 * pz + m11
                wx[v] = x
                wy[v] = y
                wz[v] = z
                if not (isfinite(x) and isfinite(y) and isfinite(z)):
                    v_ok[v] = False
                    seen_bad_verts.add((prim_id, v))

        for t in range(tri_count):
            b = t * 3
            if idx_arr is not None:
                ia = idx_arr[b]
                ib = idx_arr[b + 1]
                ic = idx_arr[b + 2]
            else:
                ia = b
                ib = b + 1
                ic = b + 2
            if ia >= v_count or ib >= v_count or ic >= v_count:
                continue
            total_tris += 1
            if not (v_ok[ia] and v_ok[ib] and v_ok[ic]):
                continue

            ax, ay, az = wx[ia], wy[ia], wz[ia]
            bx, by, bz = wx[ib], wy[ib], wz[ib]
            cx, cy, cz = wx[ic], wy[ic], wz[ic]

            e1x, e1y, e1z = bx - ax, by - ay, bz - az
            e2x, e2y, e2z = cx - ax, cy - ay, cz - az
            nx = e1y * e2z - e1z * e2y
            ny = e1z * e2x - e1x * e2z
            nz = e1x * e2y - e1y * e2x
            len2 = nx * nx + ny * ny + nz * nz
            if not isfinite(len2):
                max_e = max(abs(e1x), abs(e1y), abs(e1z), abs(e2x), abs(e2y), abs(e2z))
                if not isfinite(max_e) or max_e == 0.0:
                    continue
                inv_e = 1.0 / max_e
                se1x, se1y, se1z = e1x * inv_e, e1y * inv_e, e1z * inv_e
                se2x, se2y, se2z = e2x * inv_e, e2y * inv_e, e2z * inv_e
                nx = se1y * se2z - se1z * se2y
                ny = se1z * se2x - se1x * se2z
                nz = se1x * se2y - se1y * se2x
                len2 = nx * nx + ny * ny + nz * nz
                if not isfinite(len2):
                    continue
            if len2 <= DEGEN_LEN2_EPS:
                degenerate += 1
                continue

            inv_len = 1.0 / sqrt(len2)
            ux = nx * inv_len
            uy = ny * inv_len
            uz = nz * inv_len
            if not (isfinite(ux) and isfinite(uy) and isfinite(uz)):
                continue

            tid = len(t_ax)
            t_ax.append(ax); t_ay.append(ay); t_az.append(az)
            t_bx.append(bx); t_by.append(by); t_bz.append(bz)
            t_cx.append(cx); t_cy.append(cy); t_cz.append(cz)
            t_ux.append(ux); t_uy.append(uy); t_uz.append(uz)

            x0 = ax if ax < bx else bx
            if cx < x0: x0 = cx
            x1 = ax if ax > bx else bx
            if cx > x1: x1 = cx
            y0 = ay if ay < by else by
            if cy < y0: y0 = cy
            y1 = ay if ay > by else by
            if cy > y1: y1 = cy
            z0 = az if az < bz else bz
            if cz < z0: z0 = cz
            z1 = az if az > bz else bz
            if cz > z1: z1 = cz
            t_x0.append(x0); t_x1.append(x1)
            t_y0.append(y0); t_y1.append(y1)
            t_z0.append(z0); t_z1.append(z1)

            q = _canon_q(round(ux * NORMAL_QUANT), round(uy * NORMAL_QUANT), round(uz * NORMAL_QUANT))
            normal_buckets[q].append(tid)

    nan_inf_verts = len(seen_bad_verts)
    n_valid = len(t_ax)
    if n_valid < 2:
        return {
            "triangles": total_tris,
            "degenerate": degenerate,
            "nan_inf_verts": nan_inf_verts,
            "zfights": 0,
            "samples": [],
        }

    d_step = max(eps * 2.0, 1e-6)
    inv_d_step = 1.0 / d_step

    # Global per-scene pair deduplication (Defect 3)
    pair_shift = max(24, n_valid.bit_length())
    seen_pairs: set[int] = set()
    zfights = 0
    samples: list[dict[str, Any]] = []

    def _test_pair(i: int, j: int) -> None:
        nonlocal zfights
        if i == j:
            return
        if i > j:
            i, j = j, i
        # Quick 3D AABB check before hashing into seen_pairs
        if (
            t_x1[i] + eps < t_x0[j] or t_x1[j] + eps < t_x0[i] or
            t_y1[i] + eps < t_y0[j] or t_y1[j] + eps < t_y0[i] or
            t_z1[i] + eps < t_z0[j] or t_z1[j] + eps < t_z0[i]
        ):
            return
        # Quick normal dot check before hashing
        dot_n = t_ux[i] * t_ux[j] + t_uy[i] * t_uy[j] + t_uz[i] * t_uz[j]
        if abs(dot_n) < COS_COPLANAR:
            return
        key = (i << pair_shift) | j
        if key in seen_pairs:
            return
        seen_pairs.add(key)
        if _triangles_zfight_exact(
            (t_ax[i], t_ay[i], t_az[i]),
            (t_bx[i], t_by[i], t_bz[i]),
            (t_cx[i], t_cy[i], t_cz[i]),
            (t_ux[i], t_uy[i], t_uz[i]),
            (t_ax[j], t_ay[j], t_az[j]),
            (t_bx[j], t_by[j], t_bz[j]),
            (t_cx[j], t_cy[j], t_cz[j]),
            (t_ux[j], t_uy[j], t_uz[j]),
            eps,
        ):
            zfights += 1
            if len(samples) < max_samples:
                samples.append({"tri_a": i, "tri_b": j})

    # Precompute per-bucket spatial structures:
    # bucket_data[q] = (rn, drop_axis, axis_u, axis_v, d_grids, wide_d_grid, wide_d_intervals)
    # where d_grids: dict[d_bin, _MultiScaleGrid2D]
    # wide_d_intervals: list[(tid, d_min, d_max, u0, v0, u1, v1)]
    bucket_data: dict[
        tuple[int, int, int],
        tuple[
            tuple[float, float, float],
            int,
            dict[int, _MultiScaleGrid2D],
            list[tuple[int, float, float, float, float, float, float]],
            _MultiScaleGrid2D,
            dict[int, tuple[float, float]],
        ],
    ] = {}

    for q, tids in normal_buckets.items():
        qx, qy, qz = q
        qlen = sqrt(qx * qx + qy * qy + qz * qz)
        if qlen < 1e-12:
            rnx, rny, rnz = 0.0, 1.0, 0.0
        else:
            inv_q = 1.0 / qlen
            rnx, rny, rnz = qx * inv_q, qy * inv_q, qz * inv_q

        # Projection axes for this bucket's 2D spatial grids
        arx, ary, arz = abs(rnx), abs(rny), abs(rnz)
        if arx >= ary and arx >= arz:
            drop_axis = 0
            u_mins, u_maxs, v_mins, v_maxs = t_y0, t_y1, t_z0, t_z1
        elif ary >= arz:
            drop_axis = 1
            u_mins, u_maxs, v_mins, v_maxs = t_z0, t_z1, t_x0, t_x1
        else:
            drop_axis = 2
            u_mins, u_maxs, v_mins, v_maxs = t_x0, t_x1, t_y0, t_y1

        d_grids: dict[int, _MultiScaleGrid2D] = {}
        bin_tids_map: dict[int, list[int]] = {}
        wide_items: list[tuple[int, float, float, float, float, float, float]] = []
        wide_grid = _MultiScaleGrid2D(GRID_BASE_CELL)
        wide_d_map: dict[int, tuple[float, float]] = {}

        cand_buf: list[int] = []

        # Pass 1: classify and insert all triangles into their d_bins / wide_grid
        for tid in tids:
            da = rnx * t_ax[tid] + rny * t_ay[tid] + rnz * t_az[tid]
            db = rnx * t_bx[tid] + rny * t_by[tid] + rnz * t_bz[tid]
            dc = rnx * t_cx[tid] + rny * t_cy[tid] + rnz * t_cz[tid]
            d_min = da if da < db else db
            if dc < d_min: d_min = dc
            d_max = da if da > db else db
            if dc > d_max: d_max = dc
            if not (isfinite(d_min) and isfinite(d_max)):
                continue

            s0 = (d_min - eps) * inv_d_step
            s1 = (d_max + eps) * inv_d_step
            if not (isfinite(s0) and isfinite(s1)):
                continue
            b0 = floor(s0)
            b1 = floor(s1)
            u0 = u_mins[tid]
            u1 = u_maxs[tid]
            v0 = v_mins[tid]
            v1 = v_maxs[tid]

            if b1 - b0 > WIDE_D_BIN_LIMIT:
                # Defect 1: never truncate d_bins; place in wide_d collection
                wide_items.append((tid, d_min, d_max, u0, v0, u1, v1))
                wide_d_map[tid] = (d_min, d_max)
                wide_grid.insert(tid, u0, v0, u1, v1)
            else:
                for b in range(b0, b1 + 1):
                    g = d_grids.get(b)
                    if g is None:
                        g = _MultiScaleGrid2D(GRID_BASE_CELL)
                        d_grids[b] = g
                        bin_tids_map[b] = [tid]
                    else:
                        bin_tids_map[b].append(tid)
                    g.insert(tid, u0, v0, u1, v1)

        # Pass 2: query each finalized d_bin (guarantees _ensure_sweep_index builds at most once per tier)
        for b, b_tids in bin_tids_map.items():
            if len(b_tids) < 2:
                continue
            g = d_grids[b]
            for tid in b_tids:
                u0 = u_mins[tid]
                u1 = u_maxs[tid]
                v0 = v_mins[tid]
                v1 = v_maxs[tid]
                cand_buf.clear()
                g.query_all(u0, v0, u1, v1, cand_buf, u_mins, u_maxs, v_mins, v_maxs)
                for other in cand_buf:
                    if other <= tid:
                        continue
                    if u_maxs[other] <= u0 or u1 <= u_mins[other] or v_maxs[other] <= v0 or v1 <= v_mins[other]:
                        continue
                    _test_pair(tid, other)

        # Intra-bucket: check wide_d triangles against all overlapping d_bins and other wide_d triangles
        if wide_items:
            # First wide_d vs wide_d using wide_grid (no O(W^2)!)
            for tid, d_min, d_max, u0, v0, u1, v1 in wide_items:
                cand_buf.clear()
                wide_grid.query_all(u0, v0, u1, v1, cand_buf, u_mins, u_maxs, v_mins, v_maxs)
                d_lo = d_min - eps
                d_hi = d_max + eps
                for other in cand_buf:
                    if other <= tid:
                        continue
                    od0, od1 = wide_d_map[other]
                    if od1 >= d_lo and od0 <= d_hi:
                        _test_pair(tid, other)

            # Second wide_d vs narrow d_bins (sorted bin keys + bisect!)
            if d_grids:
                sorted_bins = sorted(d_grids.keys())
                for tid, d_min, d_max, u0, v0, u1, v1 in wide_items:
                    s0 = (d_min - eps) * inv_d_step
                    s1 = (d_max + eps) * inv_d_step
                    if not (isfinite(s0) and isfinite(s1)):
                        continue
                    b0 = floor(s0)
                    b1 = floor(s1)
                    lo_idx = bisect.bisect_left(sorted_bins, b0)
                    hi_idx = bisect.bisect_right(sorted_bins, b1)
                    for bi in range(lo_idx, hi_idx):
                        g = d_grids[sorted_bins[bi]]
                        cand_buf.clear()
                        g.query_all(u0, v0, u1, v1, cand_buf, u_mins, u_maxs, v_mins, v_maxs)
                        for other in cand_buf:
                            if u_maxs[other] <= u0 or u1 <= u_mins[other] or v_maxs[other] <= v0 or v1 <= v_mins[other]:
                                continue
                            _test_pair(tid, other)

        bucket_data[q] = ((rnx, rny, rnz), drop_axis, d_grids, wide_items, wide_grid, wide_d_map)

    # Cross-bucket queries: check every canonical neighbor pair (q, nb_q) with nb_q > q once
    sorted_q = sorted(normal_buckets.keys())
    bucket_sorted_bins: dict[tuple[int, int, int], list[int]] = {}
    cand_buf = []

    for q in sorted_q:
        tids = normal_buckets[q]
        for nb_q in _neighbor_canonical_buckets(q):
            if nb_q <= q or nb_q not in bucket_data:
                continue
            (rnx, rny, rnz), drop_axis, nb_d_grids, nb_wide_items, nb_wide_grid, nb_wide_map = bucket_data[nb_q]
            if drop_axis == 0:
                u_mins, u_maxs, v_mins, v_maxs = t_y0, t_y1, t_z0, t_z1
            elif drop_axis == 1:
                u_mins, u_maxs, v_mins, v_maxs = t_z0, t_z1, t_x0, t_x1
            else:
                u_mins, u_maxs, v_mins, v_maxs = t_x0, t_x1, t_y0, t_y1

            nb_sorted_bins = bucket_sorted_bins.get(nb_q)
            if nb_sorted_bins is None:
                nb_sorted_bins = sorted(nb_d_grids.keys())
                bucket_sorted_bins[nb_q] = nb_sorted_bins

            for tid in tids:
                da = rnx * t_ax[tid] + rny * t_ay[tid] + rnz * t_az[tid]
                db = rnx * t_bx[tid] + rny * t_by[tid] + rnz * t_bz[tid]
                dc = rnx * t_cx[tid] + rny * t_cy[tid] + rnz * t_cz[tid]
                d_min = da if da < db else db
                if dc < d_min: d_min = dc
                d_max = da if da > db else db
                if dc > d_max: d_max = dc
                if not (isfinite(d_min) and isfinite(d_max)):
                    continue

                u0 = u_mins[tid]
                u1 = u_maxs[tid]
                v0 = v_mins[tid]
                v1 = v_maxs[tid]

                # Query target narrow d_bins overlapping [d_min - eps, d_max + eps]
                if nb_sorted_bins:
                    s0 = (d_min - eps) * inv_d_step
                    s1 = (d_max + eps) * inv_d_step
                    if not (isfinite(s0) and isfinite(s1)):
                        continue
                    b0 = floor(s0)
                    b1 = floor(s1)
                    lo_idx = bisect.bisect_left(nb_sorted_bins, b0)
                    hi_idx = bisect.bisect_right(nb_sorted_bins, b1)
                    for bi in range(lo_idx, hi_idx):
                        g = nb_d_grids[nb_sorted_bins[bi]]
                        cand_buf.clear()
                        g.query_all(u0, v0, u1, v1, cand_buf, u_mins, u_maxs, v_mins, v_maxs)
                        for other in cand_buf:
                            if u_maxs[other] <= u0 or u1 <= u_mins[other] or v_maxs[other] <= v0 or v1 <= v_mins[other]:
                                continue
                            _test_pair(tid, other)

                # Query target wide_d collection
                if nb_wide_items:
                    cand_buf.clear()
                    nb_wide_grid.query_all(u0, v0, u1, v1, cand_buf, u_mins, u_maxs, v_mins, v_maxs)
                    d_lo = d_min - eps
                    d_hi = d_max + eps
                    for other in cand_buf:
                        od0, od1 = nb_wide_map[other]
                        if od1 >= d_lo and od0 <= d_hi:
                            _test_pair(tid, other)

    return {
        "triangles": total_tris,
        "degenerate": degenerate,
        "nan_inf_verts": nan_inf_verts,
        "zfights": zfights,
        "samples": samples,
    }


def _audit_glb_file(path: Path, eps: float) -> dict[str, Any]:
    gltf, bin_chunk, err = _parse_glb(path)
    if err is not None or gltf is None or bin_chunk is None:
        return {"file": str(path), "parse_error": err or "Unknown parse error", "scenes": [], "defects": 1}

    meshes = gltf.get("meshes", [])
    nodes = gltf.get("nodes", [])
    scenes = gltf.get("scenes", [])

    # Cache decoded primitives per mesh index
    mesh_cache: dict[int, list[tuple[array.array, int, array.array | None, int]]] = {}
    parse_errors: list[str] = []

    def _get_mesh_prims(mesh_idx: int) -> list[tuple[array.array, int, array.array | None, int]]:
        if mesh_idx in mesh_cache:
            return mesh_cache[mesh_idx]
        if not isinstance(mesh_idx, int) or isinstance(mesh_idx, bool) or mesh_idx < 0 or mesh_idx >= len(meshes):
            parse_errors.append(f"Invalid mesh index {mesh_idx}")
            mesh_cache[mesh_idx] = []
            return []
        prims_out: list[tuple[array.array, int, array.array | None, int]] = []
        for prim in meshes[mesh_idx].get("primitives", []):
            mode = prim.get("mode", 4)
            if mode != 4:
                continue
            pos_acc = prim.get("attributes", {}).get("POSITION")
            if pos_acc is None:
                continue
            pos_arr, v_count, perr = _read_positions_accessor(gltf, bin_chunk, int(pos_acc))
            if perr or pos_arr is None:
                if perr:
                    parse_errors.append(perr)
                continue
            idx_acc = prim.get("indices")
            if idx_acc is not None:
                idx_arr, i_count, ierr = _read_indices_accessor(gltf, bin_chunk, int(idx_acc))
                if ierr or idx_arr is None:
                    if ierr:
                        parse_errors.append(ierr)
                    continue
                tri_count = i_count // 3
                prims_out.append((pos_arr, v_count, idx_arr, tri_count))
            else:
                tri_count = v_count // 3
                prims_out.append((pos_arr, v_count, None, tri_count))
        mesh_cache[mesh_idx] = prims_out
        return prims_out

    # Determine scene node roots (multi-scene isolation)
    scene_defs: list[list[int]] = []
    if isinstance(scenes, list) and scenes:
        for sc in scenes:
            roots = [int(n) for n in sc.get("nodes", []) if isinstance(n, int) and not isinstance(n, bool)]
            scene_defs.append(roots)
    elif nodes:
        child_set: set[int] = set()
        for nd in nodes:
            for ch in nd.get("children", []):
                if isinstance(ch, int) and not isinstance(ch, bool):
                    child_set.add(ch)
        roots = [i for i in range(len(nodes)) if i not in child_set]
        scene_defs.append(roots)

    scene_results: list[dict[str, Any]] = []
    total_zf = 0
    total_degen = 0
    total_nan = 0
    total_tris = 0

    for sc_idx, roots in enumerate(scene_defs):
        prim_instances: list[tuple[array.array, int, tuple[float, ...], array.array | None, int]] = []
        # Cycle-safe DFS over node hierarchy
        in_stack: set[int] = set()

        def _visit(node_idx: int, parent_mat: tuple[float, ...]) -> None:
            if not (0 <= node_idx < len(nodes)):
                return
            if node_idx in in_stack:
                return
            in_stack.add(node_idx)
            node = nodes[node_idx]
            local_mat = _node_local_matrix(node)
            world_mat = local_mat if _is_identity(parent_mat) else _mat4_mul(parent_mat, local_mat)
            mesh_idx = node.get("mesh")
            if isinstance(mesh_idx, int) and not isinstance(mesh_idx, bool):
                for pos_arr, v_count, idx_arr, tri_count in _get_mesh_prims(mesh_idx):
                    if tri_count > 0:
                        prim_instances.append((pos_arr, v_count, world_mat, idx_arr, tri_count))
            for ch in node.get("children", []):
                if isinstance(ch, int) and not isinstance(ch, bool):
                    _visit(ch, world_mat)
            in_stack.remove(node_idx)

        for r in roots:
            _visit(r, _IDENTITY_MAT)

        sc_res = _audit_scene_triangles(prim_instances, eps)
        sc_res["scene_index"] = sc_idx
        scene_results.append(sc_res)
        total_tris += sc_res["triangles"]
        total_degen += sc_res["degenerate"]
        total_nan += sc_res["nan_inf_verts"]
        total_zf += sc_res["zfights"]

    return {
        "file": str(path),
        "triangles": total_tris,
        "degenerate": total_degen,
        "nan_inf_verts": total_nan,
        "zfights": total_zf,
        "parse_errors": parse_errors,
        "scenes": scene_results,
    }


def audit_glb_dir(glb_dir: Path, eps: float) -> dict[str, Any]:
    if not glb_dir.exists() or not glb_dir.is_dir():
        return {"error": f"Missing GLB directory: {glb_dir}", "files": [], "zfights": 0, "degenerate": 0, "nan_inf_verts": 0, "parse_errors": 1}
    files = sorted(glb_dir.rglob("*.glb"))
    results = []
    total_zf = 0
    total_degen = 0
    total_nan = 0
    total_tris = 0
    parse_errs = 0
    for f in files:
        res = _audit_glb_file(f, eps)
        results.append(res)
        if res.get("parse_error"):
            parse_errs += 1
        parse_errs += len(res.get("parse_errors", []))
        total_zf += res.get("zfights", 0)
        total_degen += res.get("degenerate", 0)
        total_nan += res.get("nan_inf_verts", 0)
        total_tris += res.get("triangles", 0)
    return {
        "dir": str(glb_dir),
        "file_count": len(files),
        "triangles": total_tris,
        "zfights": total_zf,
        "degenerate": total_degen,
        "nan_inf_verts": total_nan,
        "parse_errors": parse_errs,
        "files": results,
    }


# ---------------------------------------------------------------------------
# Pure-Python Luau Lexer, Parser & Interpreter
# ---------------------------------------------------------------------------

_BOOL_KEY = object()


def _norm_key(k: Any) -> Any:
    if isinstance(k, bool):
        return (_BOOL_KEY, k)
    if isinstance(k, float) and math.isfinite(k) and k.is_integer():
        return int(k)
    return k


def _unwrap_key(k: Any) -> Any:
    if isinstance(k, tuple) and len(k) == 2 and k[0] is _BOOL_KEY:
        return k[1]
    return k


def _lua_eq(a: Any, b: Any) -> bool:
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    return bool(a == b)


def _norm_num(v: Any) -> Any:
    if isinstance(v, float) and math.isfinite(v) and v.is_integer():
        return int(v)
    return v


def _lua_truthy(v: Any) -> bool:
    return v is not None and v is not False


def _lua_to_num(v: Any) -> float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        try:
            return float(v.strip())
        except ValueError:
            return None
    return None


def _lua_to_str(v: Any) -> str:
    if v is None:
        return "nil"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float) and math.isfinite(v) and v.is_integer():
        return str(int(v))
    return str(v)


def _safe_div(a: float, b: float) -> float:
    if b == 0.0:
        if a > 0.0:
            return math.inf
        if a < 0.0:
            return -math.inf
        return math.nan
    return a / b


def _safe_idiv(a: float, b: float) -> float:
    if b == 0.0:
        return _safe_div(a, b)
    return float(math.floor(a / b))


def _safe_mod(a: float, b: float) -> float:
    if b == 0.0:
        return math.nan
    return a - math.floor(a / b) * b


def _safe_pow(a: float, b: float) -> float:
    try:
        res = a ** b
        if isinstance(res, complex):
            return math.nan
        return float(res)
    except (OverflowError, ZeroDivisionError, ValueError):
        return math.inf if a > 0 else math.nan


class _LuaBreak(Exception):
    pass


class _LuaContinue(Exception):
    pass


class _LuaReturn(Exception):
    def __init__(self, values: list[Any]) -> None:
        self.values = values


class _LuaError(Exception):
    pass


class _LuaTable:
    __slots__ = ("data",)

    def __init__(self, data: dict[Any, Any] | None = None) -> None:
        self.data: dict[Any, Any] = {}
        if data:
            for k, v in data.items():
                if v is not None:
                    self.data[_norm_key(k)] = v

    def get(self, key: Any, default: Any = None) -> Any:
        return self.data.get(_norm_key(key), default)

    def set(self, key: Any, val: Any) -> None:
        nk = _norm_key(key)
        if nk is None:
            return
        if val is None:
            self.data.pop(nk, None)
        else:
            self.data[nk] = val

    def length(self) -> int:
        n = 0
        while (n + 1) in self.data:
            n += 1
        return n

    def append(self, val: Any) -> None:
        pos = self.length() + 1
        if val is not None:
            self.data[pos] = val

    def insert_at(self, pos: int, val: Any) -> None:
        n = self.length()
        if pos < 1:
            pos = 1
        if pos <= n:
            for i in range(n, pos - 1, -1):
                self.data[i + 1] = self.data[i]
        if val is not None:
            self.data[pos] = val
        else:
            self.data.pop(pos, None)

    def remove_at(self, pos: int | None = None) -> Any:
        n = self.length()
        if n == 0:
            return None
        if pos is None:
            return self.data.pop(n, None)
        if pos < 1 or pos > n:
            return None
        val = self.data.get(pos)
        for i in range(pos, n):
            self.data[i] = self.data[i + 1]
        self.data.pop(n, None)
        return val


_KEYWORDS = frozenset({
    "and", "break", "continue", "do", "else", "elseif", "end", "false",
    "for", "function", "if", "in", "local", "nil", "not", "or",
    "repeat", "return", "then", "true", "until", "while",
})


def _tokenize_luau(src: str) -> list[tuple[str, Any]]:
    tokens: list[tuple[str, Any]] = []
    i = 0
    n = len(src)

    def _match_long_bracket(pos: int) -> int | None:
        if pos >= n or src[pos] != "[":
            return None
        j = pos + 1
        while j < n and src[j] == "=":
            j += 1
        if j < n and src[j] == "[":
            return j - pos - 1
        return None

    def _read_long_bracket(pos: int, eq_count: int) -> tuple[str, int]:
        start = pos + eq_count + 2
        if start < n and src[start] == "\r":
            start += 1
        if start < n and src[start] == "\n":
            start += 1
        closer = "]" + ("=" * eq_count) + "]"
        end = src.find(closer, start)
        if end == -1:
            return src[start:], n
        return src[start:end], end + len(closer)

    while i < n:
        c = src[i]
        if c in " \t\r\n\f\v":
            i += 1
            continue
        # Comments
        if c == "-" and i + 1 < n and src[i + 1] == "-":
            eq = _match_long_bracket(i + 2)
            if eq is not None:
                _, i = _read_long_bracket(i + 2, eq)
            else:
                nl = src.find("\n", i + 2)
                i = n if nl == -1 else nl + 1
            continue
        # Long bracket string
        if c == "[":
            eq = _match_long_bracket(i)
            if eq is not None:
                s, i = _read_long_bracket(i, eq)
                tokens.append(("STR", s))
                continue
        # Quoted string
        if c in ('"', "'"):
            q = c
            i += 1
            buf: list[str] = []
            while i < n and src[i] != q:
                if src[i] == "\\" and i + 1 < n:
                    nxt = src[i + 1]
                    if nxt == "n": buf.append("\n")
                    elif nxt == "r": buf.append("\r")
                    elif nxt == "t": buf.append("\t")
                    elif nxt == "\\": buf.append("\\")
                    elif nxt == '"': buf.append('"')
                    elif nxt == "'": buf.append("'")
                    else: buf.append(nxt)
                    i += 2
                else:
                    buf.append(src[i])
                    i += 1
            i += 1  # skip closing quote
            tokens.append(("STR", "".join(buf)))
            continue
        # Numbers
        if c.isdigit() or (c == "." and i + 1 < n and src[i + 1].isdigit()):
            j = i
            if src[j] == "0" and j + 1 < n and src[j + 1] in ("x", "X"):
                j += 2
                while j < n and (src[j].isdigit() or src[j] in "abcdefABCDEF"):
                    j += 1
                tokens.append(("NUM", int(src[i:j], 16)))
                i = j
                continue
            has_dot = False
            has_exp = False
            while j < n:
                ch = src[j]
                if ch.isdigit() or ch == "_":
                    j += 1
                elif ch == "." and not has_dot and not has_exp and not (j + 1 < n and src[j + 1] == "."):
                    has_dot = True
                    j += 1
                elif ch in ("e", "E") and not has_exp:
                    has_exp = True
                    j += 1
                    if j < n and src[j] in ("+", "-"):
                        j += 1
                else:
                    break
            raw = src[i:j].replace("_", "")
            val: int | float
            if has_dot or has_exp:
                fval = float(raw)
                val = int(fval) if (math.isfinite(fval) and fval.is_integer()) else fval
            else:
                val = int(raw)
            tokens.append(("NUM", val))
            i = j
            continue
        # Identifiers & keywords
        if c.isalpha() or c == "_":
            j = i + 1
            while j < n and (src[j].isalnum() or src[j] == "_"):
                j += 1
            word = src[i:j]
            if word in _KEYWORDS:
                tokens.append(("KW", word))
            else:
                tokens.append(("ID", word))
            i = j
            continue
        # 3-char & 2-char operators
        if i + 3 <= n:
            three = src[i:i + 3]
            if three in ("...", "..="):
                tokens.append(("SYM", three))
                i += 3
                continue
        if i + 2 <= n:
            two = src[i:i + 2]
            if two in ("==", "~=", "<=", ">=", "..", "//", "+=", "-=", "*=", "/=", "%=", "^="):
                tokens.append(("SYM", two))
                i += 2
                continue
        tokens.append(("SYM", c))
        i += 1
    tokens.append(("EOF", None))
    return tokens


class _LuauParser:
    def __init__(self, tokens: list[tuple[str, Any]]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self, off: int = 0) -> tuple[str, Any]:
        idx = self.pos + off
        if idx >= len(self.tokens):
            return ("EOF", None)
        return self.tokens[idx]

    def match(self, kind: str, val: Any = None) -> bool:
        k, v = self.peek()
        if k == kind and (val is None or v == val):
            self.pos += 1
            return True
        return False

    def expect(self, kind: str, val: Any = None) -> Any:
        k, v = self.peek()
        if k == kind and (val is None or v == val):
            self.pos += 1
            return v
        raise _LuaError(f"Expected {kind} {val!r}, got {k} {v!r} at token {self.pos}")

    def parse_chunk(self) -> list[Any]:
        stmts = self.parse_block(set())
        return stmts

    def parse_block(self, terminators: set[str]) -> list[Any]:
        stmts: list[Any] = []
        while True:
            while self.match("SYM", ";"):
                pass
            k, v = self.peek()
            if k == "EOF":
                break
            if k == "KW" and v in terminators:
                break
            stmts.append(self.parse_stmt())
            while self.match("SYM", ";"):
                pass
        return stmts

    def parse_stmt(self) -> Any:
        k, v = self.peek()
        if k == "KW":
            if v == "local":
                self.pos += 1
                if self.match("KW", "function"):
                    name = self.expect("ID")
                    params, is_vararg, body = self.parse_func_body()
                    return ("local_func", name, params, is_vararg, body)
                names = [self.expect("ID")]
                while self.match("SYM", ","):
                    names.append(self.expect("ID"))
                exprs: list[Any] = []
                if self.match("SYM", "="):
                    exprs = self.parse_expr_list()
                return ("local", names, exprs)
            if v == "function":
                self.pos += 1
                name_parts = [self.expect("ID")]
                is_method = False
                while self.match("SYM", "."):
                    name_parts.append(self.expect("ID"))
                if self.match("SYM", ":"):
                    name_parts.append(self.expect("ID"))
                    is_method = True
                params, is_vararg, body = self.parse_func_body()
                if is_method:
                    params = ["self"] + params
                return ("func_def", name_parts, params, is_vararg, body)
            if v == "if":
                return self.parse_if()
            if v == "while":
                self.pos += 1
                cond = self.parse_expr()
                self.expect("KW", "do")
                body = self.parse_block({"end"})
                self.expect("KW", "end")
                return ("while", cond, body)
            if v == "repeat":
                self.pos += 1
                body = self.parse_block({"until"})
                self.expect("KW", "until")
                cond = self.parse_expr()
                return ("repeat", body, cond)
            if v == "do":
                self.pos += 1
                body = self.parse_block({"end"})
                self.expect("KW", "end")
                return ("do", body)
            if v == "for":
                return self.parse_for()
            if v == "return":
                self.pos += 1
                tk, tv = self.peek()
                if tk == "EOF" or (tk == "KW" and tv in {"end", "else", "elseif", "until"}) or (tk == "SYM" and tv == ";"):
                    return ("return", [])
                return ("return", self.parse_expr_list())
            if v == "break":
                self.pos += 1
                return ("break",)
            if v == "continue":
                self.pos += 1
                return ("continue",)

        # Assignment or expression statement
        lhs = self.parse_suffixed_expr()
        tk, tv = self.peek()
        if tk == "SYM" and tv in ("+=", "-=", "*=", "/=", "%=", "^=", "..="):
            op = tv[:-1]
            self.pos += 1
            rhs = self.parse_expr()
            return ("assign_op", lhs, op, rhs)
        if tk == "SYM" and tv in ("=", ","):
            targets = [lhs]
            while self.match("SYM", ","):
                targets.append(self.parse_suffixed_expr())
            self.expect("SYM", "=")
            exprs = self.parse_expr_list()
            return ("assign", targets, exprs)
        return ("expr_stmt", lhs)

    def parse_if(self) -> Any:
        self.expect("KW", "if")
        branches: list[tuple[Any, list[Any]]] = []
        cond = self.parse_expr()
        self.expect("KW", "then")
        body = self.parse_block({"elseif", "else", "end"})
        branches.append((cond, body))
        while self.match("KW", "elseif"):
            econd = self.parse_expr()
            self.expect("KW", "then")
            ebody = self.parse_block({"elseif", "else", "end"})
            branches.append((econd, ebody))
        else_body: list[Any] = []
        if self.match("KW", "else"):
            else_body = self.parse_block({"end"})
        self.expect("KW", "end")
        return ("if", branches, else_body)

    def parse_for(self) -> Any:
        self.expect("KW", "for")
        first = self.expect("ID")
        if self.match("SYM", "="):
            start = self.parse_expr()
            self.expect("SYM", ",")
            stop = self.parse_expr()
            step = self.parse_expr() if self.match("SYM", ",") else ("lit", 1)
            self.expect("KW", "do")
            body = self.parse_block({"end"})
            self.expect("KW", "end")
            return ("for_num", first, start, stop, step, body)
        names = [first]
        while self.match("SYM", ","):
            names.append(self.expect("ID"))
        self.expect("KW", "in")
        iters = self.parse_expr_list()
        self.expect("KW", "do")
        body = self.parse_block({"end"})
        self.expect("KW", "end")
        return ("for_in", names, iters, body)

    def parse_func_body(self) -> tuple[list[str], bool, list[Any]]:
        self.expect("SYM", "(")
        params: list[str] = []
        is_vararg = False
        if not self.match("SYM", ")"):
            while True:
                if self.match("SYM", "..."):
                    is_vararg = True
                    break
                params.append(self.expect("ID"))
                if not self.match("SYM", ","):
                    break
            self.expect("SYM", ")")
        body = self.parse_block({"end"})
        self.expect("KW", "end")
        return params, is_vararg, body

    def parse_expr_list(self) -> list[Any]:
        exprs = [self.parse_expr()]
        while self.match("SYM", ","):
            exprs.append(self.parse_expr())
        return exprs

    def parse_expr(self) -> Any:
        return self.parse_or()

    def parse_or(self) -> Any:
        left = self.parse_and()
        while self.match("KW", "or"):
            left = ("bin", "or", left, self.parse_and())
        return left

    def parse_and(self) -> Any:
        left = self.parse_cmp()
        while self.match("KW", "and"):
            left = ("bin", "and", left, self.parse_cmp())
        return left

    def parse_cmp(self) -> Any:
        left = self.parse_concat()
        while True:
            tk, tv = self.peek()
            if tk == "SYM" and tv in ("==", "~=", "<", "<=", ">", ">="):
                self.pos += 1
                left = ("bin", tv, left, self.parse_concat())
            else:
                break
        return left

    def parse_concat(self) -> Any:
        left = self.parse_add()
        if self.match("SYM", ".."):
            return ("bin", "..", left, self.parse_concat())
        return left

    def parse_add(self) -> Any:
        left = self.parse_mul()
        while True:
            tk, tv = self.peek()
            if tk == "SYM" and tv in ("+", "-"):
                self.pos += 1
                left = ("bin", tv, left, self.parse_mul())
            else:
                break
        return left

    def parse_mul(self) -> Any:
        left = self.parse_unary()
        while True:
            tk, tv = self.peek()
            if tk == "SYM" and tv in ("*", "/", "//", "%"):
                self.pos += 1
                left = ("bin", tv, left, self.parse_unary())
            else:
                break
        return left

    def parse_unary(self) -> Any:
        tk, tv = self.peek()
        if (tk == "KW" and tv == "not") or (tk == "SYM" and tv in ("-", "#")):
            self.pos += 1
            return ("un", tv, self.parse_unary())
        return self.parse_pow()

    def parse_pow(self) -> Any:
        left = self.parse_suffixed_expr()
        if self.match("SYM", "^"):
            return ("bin", "^", left, self.parse_unary())
        return left

    def parse_suffixed_expr(self) -> Any:
        node = self.parse_primary()
        while True:
            tk, tv = self.peek()
            if tk == "SYM" and tv == ".":
                self.pos += 1
                field = self.expect("ID")
                node = ("index", node, ("lit", field))
            elif tk == "SYM" and tv == "[":
                self.pos += 1
                key = self.parse_expr()
                self.expect("SYM", "]")
                node = ("index", node, key)
            elif tk == "SYM" and tv == ":":
                self.pos += 1
                method = self.expect("ID")
                args = self.parse_call_args()
                node = ("method_call", node, method, args)
            elif tk == "SYM" and tv in ("(", "{") or tk == "STR":
                args = self.parse_call_args()
                node = ("call", node, args)
            else:
                break
        return node

    def parse_call_args(self) -> list[Any]:
        tk, tv = self.peek()
        if tk == "SYM" and tv == "(":
            self.pos += 1
            if self.match("SYM", ")"):
                return []
            args = self.parse_expr_list()
            self.expect("SYM", ")")
            return args
        if tk == "SYM" and tv == "{":
            return [self.parse_table()]
        if tk == "STR":
            self.pos += 1
            return [("lit", tv)]
        raise _LuaError(f"Expected call args at token {self.pos}")

    def parse_primary(self) -> Any:
        tk, tv = self.peek()
        if tk == "SYM" and tv == "(":
            self.pos += 1
            e = self.parse_expr()
            self.expect("SYM", ")")
            return e
        if tk == "ID":
            self.pos += 1
            return ("var", tv)
        if tk == "NUM":
            self.pos += 1
            return ("lit", tv)
        if tk == "STR":
            self.pos += 1
            return ("lit", tv)
        if tk == "KW":
            if tv == "nil":
                self.pos += 1
                return ("lit", None)
            if tv == "true":
                self.pos += 1
                return ("lit", True)
            if tv == "false":
                self.pos += 1
                return ("lit", False)
            if tv == "function":
                self.pos += 1
                params, is_vararg, body = self.parse_func_body()
                return ("func_expr", params, is_vararg, body)
        if tk == "SYM" and tv == "...":
            self.pos += 1
            return ("vararg",)
        if tk == "SYM" and tv == "{":
            return self.parse_table()
        raise _LuaError(f"Unexpected token {tk} {tv!r} at {self.pos}")

    def parse_table(self) -> Any:
        self.expect("SYM", "{")
        entries: list[tuple[Any | None, Any]] = []
        while not self.match("SYM", "}"):
            tk, tv = self.peek()
            if tk == "SYM" and tv == "[":
                self.pos += 1
                k = self.parse_expr()
                self.expect("SYM", "]")
                self.expect("SYM", "=")
                v = self.parse_expr()
                entries.append((k, v))
            elif tk == "ID" and self.peek(1) == ("SYM", "="):
                k_name = tv
                self.pos += 2
                v = self.parse_expr()
                entries.append((("lit", k_name), v))
            else:
                v = self.parse_expr()
                entries.append((None, v))
            if not (self.match("SYM", ",") or self.match("SYM", ";")):
                self.expect("SYM", "}")
                break
        return ("table", entries)


class _LuauEnv:
    __slots__ = ("vars", "parent")

    def __init__(self, parent: _LuauEnv | None = None) -> None:
        self.vars: dict[str, Any] = {}
        self.parent = parent

    def get(self, name: str) -> Any:
        env: _LuauEnv | None = self
        while env is not None:
            if name in env.vars:
                return env.vars[name]
            env = env.parent
        return None

    def set_existing(self, name: str, val: Any) -> None:
        env: _LuauEnv | None = self
        while env is not None:
            if name in env.vars:
                env.vars[name] = val
                return
            env = env.parent
        # Global fallback
        root = self
        while root.parent is not None:
            root = root.parent
        root.vars[name] = val

    def define(self, name: str, val: Any) -> None:
        self.vars[name] = val


class _LuauFunction:
    __slots__ = ("params", "is_vararg", "body", "closure")

    def __init__(self, params: list[str], is_vararg: bool, body: list[Any], closure: _LuauEnv) -> None:
        self.params = params
        self.is_vararg = is_vararg
        self.body = body
        self.closure = closure


class _LuauInterpreter:
    def __init__(self) -> None:
        self.steps = 0
        self.globals = _LuauEnv()
        self._init_stdlib()

    def _tick(self) -> None:
        self.steps += 1
        if self.steps > LU_MAX_STEPS:
            raise _LuaError("Luau execution step limit exceeded")

    def _init_stdlib(self) -> None:
        g = self.globals

        def _safe_log(args: list[Any]) -> list[Any]:
            x = float(args[0])
            if math.isnan(x) or x < 0.0:
                return [float("nan")]
            lx = float("-inf") if x == 0.0 else math.log(x)
            if len(args) >= 2:
                base = float(args[1])
                if math.isnan(base) or base <= 0.0 or base == 1.0:
                    return [float("nan")]
                return [lx / math.log(base)]
            return [lx]

        # math library
        math_tbl = _LuaTable({
            "pi": math.pi,
            "huge": math.inf,
            "abs": lambda args: [_norm_num(abs(args[0]))] if args else [0],
            "acos": lambda args: [math.acos(max(-1.0, min(1.0, float(args[0]))))],
            "asin": lambda args: [math.asin(max(-1.0, min(1.0, float(args[0]))))],
            "atan": lambda args: [math.atan2(float(args[0]), float(args[1])) if len(args) >= 2 else math.atan(float(args[0]))],
            "atan2": lambda args: [math.atan2(float(args[0]), float(args[1]))],
            "ceil": lambda args: [math.ceil(float(args[0]))],
            "cos": lambda args: [math.cos(float(args[0]))],
            "deg": lambda args: [math.degrees(float(args[0]))],
            "exp": lambda args: [math.exp(float(args[0]))],
            "floor": lambda args: [math.floor(float(args[0]))],
            "fmod": lambda args: [_safe_mod(float(args[0]), float(args[1]))],
            "log": _safe_log,
            "max": lambda args: [_norm_num(max(args))] if args else [0],
            "min": lambda args: [_norm_num(min(args))] if args else [0],
            "rad": lambda args: [math.radians(float(args[0]))],
            "sin": lambda args: [math.sin(float(args[0]))],
            "sqrt": lambda args: [math.sqrt(max(0.0, float(args[0])))],
            "tan": lambda args: [math.tan(float(args[0]))],
            "clamp": lambda args: [_norm_num(max(args[1], min(args[2], args[0])))],
        })
        g.define("math", math_tbl)

        def _tbl_insert(args: list[Any]) -> list[Any]:
            if len(args) < 2 or not isinstance(args[0], _LuaTable):
                return []
            tbl = args[0]
            if len(args) == 2:
                tbl.append(args[1])
            else:
                pos_f = _lua_to_num(args[1])
                pos = int(pos_f) if pos_f is not None else tbl.length() + 1
                tbl.insert_at(pos, args[2])
            return []

        def _tbl_remove(args: list[Any]) -> list[Any]:
            if not args or not isinstance(args[0], _LuaTable):
                return [None]
            pos = int(args[1]) if len(args) >= 2 and args[1] is not None else None
            return [args[0].remove_at(pos)]

        def _tbl_concat(args: list[Any]) -> list[Any]:
            if not args or not isinstance(args[0], _LuaTable):
                return [""]
            tbl = args[0]
            sep = _lua_to_str(args[1]) if len(args) >= 2 and args[1] is not None else ""
            parts = [_lua_to_str(tbl.get(i)) for i in range(1, tbl.length() + 1)]
            return [sep.join(parts)]

        def _tbl_unpack(args: list[Any]) -> list[Any]:
            if not args or not isinstance(args[0], _LuaTable):
                return []
            tbl = args[0]
            i0 = int(args[1]) if len(args) >= 2 and args[1] is not None else 1
            i1 = int(args[2]) if len(args) >= 3 and args[2] is not None else tbl.length()
            return [tbl.get(i) for i in range(i0, i1 + 1)]

        def _tbl_create(args: list[Any]) -> list[Any]:
            n = int(args[0]) if args else 0
            val = args[1] if len(args) >= 2 else None
            t = _LuaTable()
            if val is not None:
                for i in range(1, n + 1):
                    t.set(i, val)
            return [t]

        def _tbl_clone(args: list[Any]) -> list[Any]:
            if not args or not isinstance(args[0], _LuaTable):
                return [None]
            nt = _LuaTable()
            nt.data = dict(args[0].data)
            return [nt]

        def _tbl_find(args: list[Any]) -> list[Any]:
            if len(args) < 2 or not isinstance(args[0], _LuaTable):
                return [None]
            tbl, needle = args[0], args[1]
            start = int(args[2]) if len(args) >= 3 and args[2] is not None else 1
            for i in range(start, tbl.length() + 1):
                if _lua_eq(tbl.get(i), needle):
                    return [i]
            return [None]

        table_tbl = _LuaTable({
            "insert": _tbl_insert,
            "remove": _tbl_remove,
            "concat": _tbl_concat,
            "unpack": _tbl_unpack,
            "create": _tbl_create,
            "clone": _tbl_clone,
            "find": _tbl_find,
        })
        g.define("table", table_tbl)

        string_tbl = _LuaTable({
            "lower": lambda args: [_lua_to_str(args[0]).lower()] if args else [""],
            "upper": lambda args: [_lua_to_str(args[0]).upper()] if args else [""],
            "len": lambda args: [len(_lua_to_str(args[0]))] if args else [0],
            "sub": lambda args: [_lua_to_str(args[0])[max(0, int(args[1]) - 1): int(args[2]) if len(args) >= 3 and args[2] is not None else None]],
            "rep": lambda args: [_lua_to_str(args[0]) * max(0, int(args[1]))],
            "format": lambda args: [_lua_to_str(args[0]) % tuple(args[1:])] if args else [""],
        })
        g.define("string", string_tbl)

        def _ipairs(args: list[Any]) -> list[Any]:
            tbl = args[0] if args else None
            def _iter(iargs: list[Any]) -> list[Any]:
                if not isinstance(tbl, _LuaTable):
                    return [None]
                nxt = int(iargs[1]) + 1
                if nxt in tbl.data:
                    return [nxt, tbl.data[nxt]]
                return [None]
            return [_iter, tbl, 0]

        def _pairs(args: list[Any]) -> list[Any]:
            tbl = args[0] if args else None
            keys = list(tbl.data.keys()) if isinstance(tbl, _LuaTable) else []
            idx_box = [0]
            def _iter(_iargs: list[Any]) -> list[Any]:
                if idx_box[0] >= len(keys):
                    return [None]
                k = keys[idx_box[0]]
                idx_box[0] += 1
                return [_unwrap_key(k), tbl.data.get(k)] if isinstance(tbl, _LuaTable) else [None]
            return [_iter, tbl, None]

        def _lua_type(args: list[Any]) -> list[Any]:
            v = args[0] if args else None
            if v is None: return ["nil"]
            if isinstance(v, bool): return ["boolean"]
            if isinstance(v, (int, float)): return ["number"]
            if isinstance(v, str): return ["string"]
            if isinstance(v, _LuaTable): return ["table"]
            if callable(v) or isinstance(v, _LuauFunction): return ["function"]
            return ["userdata"]

        g.define("ipairs", _ipairs)
        g.define("pairs", _pairs)
        g.define("unpack", _tbl_unpack)
        g.define("type", _lua_type)
        g.define("tostring", lambda args: [_lua_to_str(args[0])] if args else ["nil"])
        g.define("tonumber", lambda args: [_norm_num(_lua_to_num(args[0]))] if args and _lua_to_num(args[0]) is not None else [None])
        g.define("select", lambda args: [len(args) - 1] if args and args[0] == "#" else list(args[int(args[0]):]) if args else [])
        g.define("print", lambda _args: [])
        g.define("assert", lambda args: args if args and _lua_truthy(args[0]) else (_ for _ in ()).throw(_LuaError("assertion failed")))
        g.define("error", lambda args: (_ for _ in ()).throw(_LuaError(_lua_to_str(args[0]) if args else "error")))
        g.define("rawget", lambda args: [args[0].get(args[1])] if len(args) >= 2 and isinstance(args[0], _LuaTable) else [None])
        g.define("rawset", lambda args: (args[0].set(args[1], args[2]), [args[0]])[1] if len(args) >= 3 and isinstance(args[0], _LuaTable) else [None])
        g.define("setmetatable", lambda args: [args[0]] if args else [None])
        g.define("getmetatable", lambda _args: [None])

    def run(self, stmts: list[Any]) -> list[Any]:
        try:
            self.exec_block(stmts, self.globals)
        except _LuaReturn as r:
            return r.values
        return []

    def exec_block(self, stmts: list[Any], env: _LuauEnv) -> None:
        for s in stmts:
            self._tick()
            self.exec_stmt(s, env)

    def exec_stmt(self, s: Any, env: _LuauEnv) -> None:
        tag = s[0]
        if tag == "local":
            _, names, exprs = s
            vals = self.eval_expr_list(exprs, env)
            for i, name in enumerate(names):
                env.define(name, vals[i] if i < len(vals) else None)
        elif tag == "local_func":
            _, name, params, is_vararg, body = s
            env.define(name, None)
            env.define(name, _LuauFunction(params, is_vararg, body, env))
        elif tag == "func_def":
            _, parts, params, is_vararg, body = s
            fn = _LuauFunction(params, is_vararg, body, env)
            if len(parts) == 1:
                env.set_existing(parts[0], fn)
            else:
                obj = env.get(parts[0])
                for p in parts[1:-1]:
                    if isinstance(obj, _LuaTable):
                        obj = obj.get(p)
                    else:
                        return
                if isinstance(obj, _LuaTable):
                    obj.set(parts[-1], fn)
        elif tag == "assign":
            _, targets, exprs = s
            vals = self.eval_expr_list(exprs, env)
            for i, tgt in enumerate(targets):
                val = vals[i] if i < len(vals) else None
                self.assign_target(tgt, val, env)
        elif tag == "assign_op":
            _, tgt, op, rhs_expr = s
            cur = self.eval_one(tgt, env)
            rhs = self.eval_one(rhs_expr, env)
            val = self._apply_binop(op, cur, rhs)
            self.assign_target(tgt, val, env)
        elif tag == "expr_stmt":
            self.eval_multi(s[1], env)
        elif tag == "if":
            _, branches, else_body = s
            for cond, body in branches:
                if _lua_truthy(self.eval_one(cond, env)):
                    self.exec_block(body, _LuauEnv(env))
                    return
            if else_body:
                self.exec_block(else_body, _LuauEnv(env))
        elif tag == "do":
            self.exec_block(s[1], _LuauEnv(env))
        elif tag == "while":
            _, cond, body = s
            while _lua_truthy(self.eval_one(cond, env)):
                self._tick()
                try:
                    self.exec_block(body, _LuauEnv(env))
                except _LuaBreak:
                    break
                except _LuaContinue:
                    continue
        elif tag == "repeat":
            _, body, cond = s
            while True:
                self._tick()
                loop_env = _LuauEnv(env)
                try:
                    self.exec_block(body, loop_env)
                except _LuaBreak:
                    break
                except _LuaContinue:
                    pass
                if _lua_truthy(self.eval_one(cond, loop_env)):
                    break
        elif tag == "for_num":
            _, var_name, start_e, stop_e, step_e, body = s
            start_v = _lua_to_num(self.eval_one(start_e, env))
            stop_v = _lua_to_num(self.eval_one(stop_e, env))
            step_v = _lua_to_num(self.eval_one(step_e, env))
            if start_v is None or stop_v is None or step_v is None or step_v == 0.0:
                return
            cur = start_v
            while (step_v > 0.0 and cur <= stop_v) or (step_v < 0.0 and cur >= stop_v):
                self._tick()
                loop_env = _LuauEnv(env)
                loop_env.define(var_name, _norm_num(cur))
                try:
                    self.exec_block(body, loop_env)
                except _LuaBreak:
                    break
                except _LuaContinue:
                    pass
                cur += step_v
        elif tag == "for_in":
            _, names, iter_exprs, body = s
            ivals = self.eval_expr_list(iter_exprs, env)
            if not ivals:
                return
            iter_fn = ivals[0]
            state = ivals[1] if len(ivals) >= 2 else None
            ctrl = ivals[2] if len(ivals) >= 3 else None
            while True:
                self._tick()
                res = self.call_func(iter_fn, [state, ctrl])
                ctrl = res[0] if res else None
                if ctrl is None:
                    break
                loop_env = _LuauEnv(env)
                for i, name in enumerate(names):
                    loop_env.define(name, res[i] if i < len(res) else None)
                try:
                    self.exec_block(body, loop_env)
                except _LuaBreak:
                    break
                except _LuaContinue:
                    pass
        elif tag == "return":
            vals = self.eval_expr_list(s[1], env)
            raise _LuaReturn(vals)
        elif tag == "break":
            raise _LuaBreak()
        elif tag == "continue":
            raise _LuaContinue()

    def assign_target(self, tgt: Any, val: Any, env: _LuauEnv) -> None:
        if tgt[0] == "var":
            env.set_existing(tgt[1], val)
        elif tgt[0] == "index":
            tbl = self.eval_one(tgt[1], env)
            key = self.eval_one(tgt[2], env)
            if isinstance(tbl, _LuaTable):
                tbl.set(key, val)

    def eval_expr_list(self, exprs: list[Any], env: _LuauEnv) -> list[Any]:
        if not exprs:
            return []
        out: list[Any] = []
        for e in exprs[:-1]:
            out.append(self.eval_one(e, env))
        out.extend(self.eval_multi(exprs[-1], env))
        return out

    def eval_one(self, e: Any, env: _LuauEnv) -> Any:
        res = self.eval_multi(e, env)
        return res[0] if res else None

    def eval_multi(self, e: Any, env: _LuauEnv) -> list[Any]:
        tag = e[0]
        if tag == "lit":
            return [e[1]]
        if tag == "var":
            return [env.get(e[1])]
        if tag == "vararg":
            va = env.get("...")
            return list(va) if isinstance(va, list) else []
        if tag == "func_expr":
            _, params, is_vararg, body = e
            return [_LuauFunction(params, is_vararg, body, env)]
        if tag == "table":
            tbl = _LuaTable()
            entries = e[1]
            arr_idx = 1
            for i, (k_expr, v_expr) in enumerate(entries):
                if k_expr is None:
                    if i == len(entries) - 1:
                        vals = self.eval_multi(v_expr, env)
                        for v in vals:
                            if v is not None:
                                tbl.set(arr_idx, v)
                            arr_idx += 1
                    else:
                        v = self.eval_one(v_expr, env)
                        if v is not None:
                            tbl.set(arr_idx, v)
                        arr_idx += 1
                else:
                    k = self.eval_one(k_expr, env)
                    v = self.eval_one(v_expr, env)
                    if k is not None and v is not None:
                        tbl.set(k, v)
            return [tbl]
        if tag == "index":
            obj = self.eval_one(e[1], env)
            key = self.eval_one(e[2], env)
            if isinstance(obj, _LuaTable):
                return [obj.get(key)]
            return [None]
        if tag == "un":
            op = e[1]
            v = self.eval_one(e[2], env)
            if op == "not":
                return [not _lua_truthy(v)]
            if op == "#":
                if isinstance(v, _LuaTable):
                    return [v.length()]
                if isinstance(v, str):
                    return [len(v)]
                return [0]
            if op == "-":
                nv = _lua_to_num(v)
                return [_norm_num(-nv) if nv is not None else math.nan]
        if tag == "bin":
            op = e[1]
            if op == "and":
                lv = self.eval_one(e[2], env)
                if not _lua_truthy(lv):
                    return [lv]
                return [self.eval_one(e[3], env)]
            if op == "or":
                lv = self.eval_one(e[2], env)
                if _lua_truthy(lv):
                    return [lv]
                return [self.eval_one(e[3], env)]
            lv = self.eval_one(e[2], env)
            rv = self.eval_one(e[3], env)
            return [self._apply_binop(op, lv, rv)]
        if tag == "call":
            fn = self.eval_one(e[1], env)
            args = self.eval_expr_list(e[2], env)
            return self.call_func(fn, args)
        if tag == "method_call":
            obj = self.eval_one(e[1], env)
            method = e[2]
            args = [obj] + self.eval_expr_list(e[3], env)
            fn = obj.get(method) if isinstance(obj, _LuaTable) else None
            return self.call_func(fn, args)
        return [None]

    def _apply_binop(self, op: str, lv: Any, rv: Any) -> Any:
        if op == "..":
            return _lua_to_str(lv) + _lua_to_str(rv)
        if op == "==":
            return _lua_eq(lv, rv)
        if op == "~=":
            return not _lua_eq(lv, rv)
        if op in ("<", "<=", ">", ">="):
            ln, rn = _lua_to_num(lv), _lua_to_num(rv)
            if ln is not None and rn is not None:
                if op == "<": return ln < rn
                if op == "<=": return ln <= rn
                if op == ">": return ln > rn
                return ln >= rn
            ls, rs = _lua_to_str(lv), _lua_to_str(rv)
            if op == "<": return ls < rs
            if op == "<=": return ls <= rs
            if op == ">": return ls > rs
            return ls >= rs
        ln, rn = _lua_to_num(lv), _lua_to_num(rv)
        if ln is None or rn is None:
            return math.nan
        if op == "+": return _norm_num(ln + rn)
        if op == "-": return _norm_num(ln - rn)
        if op == "*": return _norm_num(ln * rn)
        if op == "/": return _norm_num(_safe_div(ln, rn))
        if op == "//": return _norm_num(_safe_idiv(ln, rn))
        if op == "%": return _norm_num(_safe_mod(ln, rn))
        if op == "^": return _norm_num(_safe_pow(ln, rn))
        return None

    def call_func(self, fn: Any, args: list[Any]) -> list[Any]:
        if isinstance(fn, _LuauFunction):
            self._tick()
            fenv = _LuauEnv(fn.closure)
            for i, p in enumerate(fn.params):
                fenv.define(p, args[i] if i < len(args) else None)
            if fn.is_vararg:
                fenv.define("...", args[len(fn.params):])
            try:
                self.exec_block(fn.body, fenv)
            except _LuaReturn as r:
                return r.values
            return []
        if callable(fn):
            self._tick()
            return list(fn(args))
        return []


# ---------------------------------------------------------------------------
# Block Pack Auditor (pure Python, handles single-preset & list-of-presets)
# ---------------------------------------------------------------------------

def _lua_vec3(val: Any, default: tuple[float, float, float]) -> tuple[float, float, float]:
    if not isinstance(val, _LuaTable):
        return default
    x = _lua_to_num(val.get(1))
    y = _lua_to_num(val.get(2))
    z = _lua_to_num(val.get(3))
    if x is None: x = _lua_to_num(val.get("x"))
    if y is None: y = _lua_to_num(val.get("y"))
    if z is None: z = _lua_to_num(val.get("z"))
    return (
        default[0] if x is None else x,
        default[1] if y is None else y,
        default[2] if z is None else z,
    )


def _block_faces(
    pos: tuple[float, float, float],
    size: tuple[float, float, float],
    rot_deg: tuple[float, float, float],
) -> list[tuple[tuple[float, float, float], tuple[float, float, float], list[tuple[float, float, float]]]]:
    """Return 6 faces as (center, unit_normal, [4 world corners in CCW order])."""
    hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    r = _euler_deg_to_mat3(rot_deg[0], rot_deg[1], rot_deg[2])
    px, py, pz = pos

    def _xform(lx: float, ly: float, lz: float) -> tuple[float, float, float]:
        return (
            px + r[0] * lx + r[1] * ly + r[2] * lz,
            py + r[3] * lx + r[4] * ly + r[5] * lz,
            pz + r[6] * lx + r[7] * ly + r[8] * lz,
        )

    def _xform_n(nx: float, ny: float, nz: float) -> tuple[float, float, float]:
        return (
            r[0] * nx + r[1] * ny + r[2] * nz,
            r[3] * nx + r[4] * ny + r[5] * nz,
            r[6] * nx + r[7] * ny + r[8] * nz,
        )

    local_defs = [
        ((hx, 0.0, 0.0), (1.0, 0.0, 0.0), [(hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (hx, -hy, hz)]),
        ((-hx, 0.0, 0.0), (-1.0, 0.0, 0.0), [(-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz), (-hx, -hy, -hz)]),
        ((0.0, hy, 0.0), (0.0, 1.0, 0.0), [(-hx, hy, -hz), (-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz)]),
        ((0.0, -hy, 0.0), (0.0, -1.0, 0.0), [(-hx, -hy, hz), (-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz)]),
        ((0.0, 0.0, hz), (0.0, 0.0, 1.0), [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]),
        ((0.0, 0.0, -hz), (0.0, 0.0, -1.0), [(hx, -hy, -hz), (-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz)]),
    ]
    out = []
    for c, n, corners in local_defs:
        wc = _xform(*c)
        wn = _xform_n(*n)
        wcorners = [_xform(*pt) for pt in corners]
        out.append((wc, wn, wcorners))
    return out


def _faces_overlap(
    f1: tuple[tuple[float, float, float], tuple[float, float, float], list[tuple[float, float, float]]],
    f2: tuple[tuple[float, float, float], tuple[float, float, float], list[tuple[float, float, float]]],
    eps: float,
) -> bool:
    c1, n1, p1 = f1
    c2, n2, p2 = f2
    dot_n = n1[0] * n2[0] + n1[1] * n2[1] + n1[2] * n2[2]
    if abs(dot_n) < 0.999:
        return False

    # Safe 3D AABB pre-filter (with eps margin) instead of center-only distance check
    xs1 = (p1[0][0], p1[1][0], p1[2][0], p1[3][0])
    xs2 = (p2[0][0], p2[1][0], p2[2][0], p2[3][0])
    if max(xs1) + eps < min(xs2) or max(xs2) + eps < min(xs1):
        return False
    ys1 = (p1[0][1], p1[1][1], p1[2][1], p1[3][1])
    ys2 = (p2[0][1], p2[1][1], p2[2][1], p2[3][1])
    if max(ys1) + eps < min(ys2) or max(ys2) + eps < min(ys1):
        return False
    zs1 = (p1[0][2], p1[1][2], p1[2][2], p1[3][2])
    zs2 = (p2[0][2], p2[1][2], p2[2][2], p2[3][2])
    if max(zs1) + eps < min(zs2) or max(zs2) + eps < min(zs1):
        return False

    # Project onto dominant axis of n1
    ax, ay, az = abs(n1[0]), abs(n1[1]), abs(n1[2])
    if ax >= ay and ax >= az:
        k, i, j = 0, 1, 2
    elif ay >= az:
        k, i, j = 1, 2, 0
    else:
        k, i, j = 2, 0, 1

    nk = n1[k]
    uk = abs(nk)
    if uk < 1e-12:
        return False

    ox, oy, oz = c1
    oi = ox if i == 0 else oy if i == 1 else oz
    oj = ox if j == 0 else oy if j == 1 else oz
    poly1 = [(pt[i] - oi, pt[j] - oj) for pt in p1]
    poly2 = [(pt[i] - oi, pt[j] - oj) for pt in p2]

    inter = _clip_convex_2d(poly2, poly1)
    if len(inter) < 3:
        return False
    area3d = abs(_poly_signed_area_2d(inter)) / uk
    if area3d <= BLOCK_OVERLAP_AREA_EPS:
        return False

    # Origin-invariant plane separation across all clipped overlap polygon vertices
    # (matching _triangles_zfight_exact)
    ui, uj = n1[i], n1[j]
    n2_i, n2_j, n2_k = n2[i], n2[j], n2[k]
    dc_i = c2[i] - c1[i]
    dc_j = c2[j] - c1[j]
    dc_k = c2[k] - c1[k]
    inv_nk = -1.0 / nk
    for pu, pv in inter:
        pw = (ui * pu + uj * pv) * inv_nk
        sep = abs(n2_i * (pu - dc_i) + n2_j * (pv - dc_j) + n2_k * (pw - dc_k))
        if sep > eps:
            return False
    return True


def _extract_presets(ret_val: Any) -> list[_LuaTable]:
    if not isinstance(ret_val, _LuaTable):
        return []
    # Single-preset return: { id = "...", parts = { ... } } or { parts = { ... } }
    if isinstance(ret_val.get("parts"), _LuaTable):
        return [ret_val]
    # List-of-presets return: { preset1, preset2, ... }
    num_keys = sorted(k for k in ret_val.data.keys() if isinstance(k, int))
    presets: list[_LuaTable] = []
    for k in num_keys:
        v = ret_val.data[k]
        if isinstance(v, _LuaTable) and isinstance(v.get("parts"), _LuaTable):
            presets.append(v)
    return presets


def _iter_parts_table(parts_tbl: _LuaTable) -> list[_LuaTable]:
    num_keys = sorted(k for k in parts_tbl.data.keys() if isinstance(k, int))
    out: list[_LuaTable] = []
    for k in num_keys:
        v = parts_tbl.data[k]
        if isinstance(v, _LuaTable):
            out.append(v)
    return out


def _audit_luau_file(path: Path, eps: float) -> dict[str, Any]:
    try:
        src = path.read_text(encoding="utf-8")
    except OSError as exc:
        return {"file": str(path), "parse_error": f"IO error: {exc}", "presets": 0, "zfights": 0, "oob": 0, "non_positive": 0}
    try:
        tokens = _tokenize_luau(src)
        ast = _LuauParser(tokens).parse_chunk()
        interp = _LuauInterpreter()
        rets = interp.run(ast)
    except Exception as exc:
        return {"file": str(path), "parse_error": str(exc), "presets": 0, "zfights": 0, "oob": 0, "non_positive": 0}

    presets = _extract_presets(rets[0] if rets else None)
    zfights = 0
    oob = 0
    non_pos = 0
    preset_details: list[dict[str, Any]] = []

    for preset in presets:
        pid = _lua_to_str(preset.get("id"))
        parts_tbl = preset.get("parts")
        parts = _iter_parts_table(parts_tbl) if isinstance(parts_tbl, _LuaTable) else []
        p_zf = 0
        p_oob = 0
        p_np = 0
        block_face_sets: list[tuple[int, list[Any]]] = []

        for idx, part in enumerate(parts):
            pos = _lua_vec3(part.get("p"), (0.0, 0.0, 0.0))
            sz = _lua_vec3(part.get("sz"), (0.0, 0.0, 0.0))
            rot = _lua_vec3(part.get("r"), (0.0, 0.0, 0.0))
            shape_raw = part.get("s")
            shape = _lua_to_str(shape_raw) if shape_raw is not None else "Block"

            px, py, pz = pos
            sx, sy, sz_z = sz
            finite_p = math.isfinite(px) and math.isfinite(py) and math.isfinite(pz)
            finite_s = math.isfinite(sx) and math.isfinite(sy) and math.isfinite(sz_z)

            # Check non-positive size and OOB INDEPENDENTLY (never skip OOB!)
            is_np = (not finite_s) or (sx <= 0.0 or sy <= 0.0 or sz_z <= 0.0)
            if is_np:
                p_np += 1
            if (not finite_p) or (abs(px) > 40.0 or abs(pz) > 40.0 or py < -18.0 or py > 56.0):
                p_oob += 1

            if shape == "Block" and not is_np and finite_p and all(math.isfinite(a) for a in rot):
                block_face_sets.append((idx, _block_faces(pos, sz, rot)))

        # Pairwise face overlap between DIFFERENT parts in the same preset
        n_blocks = len(block_face_sets)
        for i in range(n_blocks):
            _, faces_a = block_face_sets[i]
            for j in range(i + 1, n_blocks):
                _, faces_b = block_face_sets[j]
                for fa in faces_a:
                    for fb in faces_b:
                        if _faces_overlap(fa, fb, eps):
                            p_zf += 1

        zfights += p_zf
        oob += p_oob
        non_pos += p_np
        preset_details.append({"id": pid, "parts": len(parts), "zfights": p_zf, "oob": p_oob, "non_positive": p_np})

    return {
        "file": str(path),
        "presets": len(presets),
        "zfights": zfights,
        "oob": oob,
        "non_positive": non_pos,
        "parse_error": None,
        "preset_details": preset_details,
    }


def audit_blocks_dir(blocks_dir: Path, eps: float) -> dict[str, Any]:
    if not blocks_dir.exists() or not blocks_dir.is_dir():
        return {"error": f"Missing blocks directory: {blocks_dir}", "files": [], "zfights": 0, "oob": 0, "non_positive": 0, "parse_errors": 1}
    files = sorted(blocks_dir.rglob("*.luau"))
    results = []
    total_zf = 0
    total_oob = 0
    total_np = 0
    parse_errs = 0
    for f in files:
        res = _audit_luau_file(f, eps)
        results.append(res)
        if res.get("parse_error"):
            parse_errs += 1
        total_zf += res.get("zfights", 0)
        total_oob += res.get("oob", 0)
        total_np += res.get("non_positive", 0)
    return {
        "dir": str(blocks_dir),
        "file_count": len(files),
        "zfights": total_zf,
        "oob": total_oob,
        "non_positive": total_np,
        "parse_errors": parse_errs,
        "files": results,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="GLB + Pure-Python Luau 3D Z-Fighting & Geometry Auditor")
    ap.add_argument("--glb-dir", type=str, default=None, help="Directory containing .glb files")
    ap.add_argument("--blocks-dir", type=str, default=None, help="Directory containing .luau block preset files")
    ap.add_argument("--eps", type=float, default=1e-3, help="Coplanarity epsilon (default 1e-3)")
    ap.add_argument("--json", action="store_true", help="Emit JSON output on stdout")
    ap.add_argument("--strict", action="store_true", help="Exit 1 if any defect or error is found")
    ap.add_argument("--skip-glb", action="store_true", help="Skip GLB audit")
    ap.add_argument("--skip-blocks", action="store_true", help="Skip Luau block pack audit")
    args = ap.parse_args(argv)

    report: dict[str, Any] = {"eps": args.eps}
    has_defect = False

    if not args.skip_glb and args.glb_dir is not None:
        glb_res = audit_glb_dir(Path(args.glb_dir), args.eps)
        report["glb"] = glb_res
        if (
            glb_res.get("error")
            or glb_res.get("zfights", 0) > 0
            or glb_res.get("degenerate", 0) > 0
            or glb_res.get("nan_inf_verts", 0) > 0
            or glb_res.get("parse_errors", 0) > 0
        ):
            has_defect = True

    if not args.skip_blocks and args.blocks_dir is not None:
        blk_res = audit_blocks_dir(Path(args.blocks_dir), args.eps)
        report["blocks"] = blk_res
        if (
            blk_res.get("error")
            or blk_res.get("zfights", 0) > 0
            or blk_res.get("oob", 0) > 0
            or blk_res.get("non_positive", 0) > 0
            or blk_res.get("parse_errors", 0) > 0
        ):
            has_defect = True

    report["has_defect"] = has_defect

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        if "glb" in report:
            g = report["glb"]
            if g.get("error"):
                print(f"GLB ERROR: {g['error']}")
            else:
                print(f"GLB: files={g['file_count']} tris={g['triangles']} zfights={g['zfights']} degen={g['degenerate']} nan_inf={g['nan_inf_verts']} parse_errs={g['parse_errors']}")
        if "blocks" in report:
            b = report["blocks"]
            if b.get("error"):
                print(f"BLOCKS ERROR: {b['error']}")
            else:
                print(f"BLOCKS: files={b['file_count']} zfights={b['zfights']} oob={b['oob']} non_pos={b['non_positive']} parse_errs={b['parse_errors']}")

    if args.strict and has_defect:
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
