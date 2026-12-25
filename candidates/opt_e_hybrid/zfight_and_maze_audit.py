#!/usr/bin/env python3
"""Standalone pure-Python GLB + Luau 3D Z-Fighting & Geometry Auditor (Round 2).

Stdlib only. Zero third-party packages. Zero external shell calls.
Uses an iterative, balanced 2D AABB BVH per coplanar normal/offset cluster
so small-vs-small, large-vs-small, and large-vs-large queries all stay strictly
sub-quadratic without fixed-cell overflow buckets or stripe scans.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EPS_DEGEN_AREA = 1e-9
EPS_OVERLAP_AREA = 1e-7
EPS_BLOCK_OVERLAP_AREA = 1e-4
NORMAL_DOT_MIN = 0.999       # ~2.56 deg: accepts 0.01 deg tilt, rejects 5 deg
BLOCK_NORMAL_DOT_MIN = 0.9999
NORMAL_BIN_Q = 0.05
BVH_LEAF_SIZE = 16
MAX_INSTANCES_PER_SCENE = 100_000

GLTF_MAGIC = b"glTF"
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942

COMP_UBYTE = 5121
COMP_USHORT = 5123
COMP_UINT = 5125
COMP_FLOAT = 5126

IDX_FMT = {
    COMP_UBYTE: ("<B", 1),
    COMP_USHORT: ("<H", 2),
    COMP_UINT: ("<I", 4),
}

OOB_X = 40.0
OOB_Z = 40.0
OOB_Y_MIN = -18.0
OOB_Y_MAX = 56.0


# ---------------------------------------------------------------------------
# 3D Vector & 4x4 Matrix Math (row-major 16-element lists)
# ---------------------------------------------------------------------------

_IDENTITY_MAT = [
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
]


def _mat_mul(a: list[float], b: list[float]) -> list[float]:
    return [
        a[0]*b[0] + a[1]*b[4] + a[2]*b[8] + a[3]*b[12],
        a[0]*b[1] + a[1]*b[5] + a[2]*b[9] + a[3]*b[13],
        a[0]*b[2] + a[1]*b[6] + a[2]*b[10] + a[3]*b[14],
        a[0]*b[3] + a[1]*b[7] + a[2]*b[11] + a[3]*b[15],

        a[4]*b[0] + a[5]*b[4] + a[6]*b[8] + a[7]*b[12],
        a[4]*b[1] + a[5]*b[5] + a[6]*b[9] + a[7]*b[13],
        a[4]*b[2] + a[5]*b[6] + a[6]*b[10] + a[7]*b[14],
        a[4]*b[3] + a[5]*b[7] + a[6]*b[11] + a[7]*b[15],

        a[8]*b[0] + a[9]*b[4] + a[10]*b[8] + a[11]*b[12],
        a[8]*b[1] + a[9]*b[5] + a[10]*b[9] + a[11]*b[13],
        a[8]*b[2] + a[9]*b[6] + a[10]*b[10] + a[11]*b[14],
        a[8]*b[3] + a[9]*b[7] + a[10]*b[11] + a[11]*b[15],

        a[12]*b[0] + a[13]*b[4] + a[14]*b[8] + a[15]*b[12],
        a[12]*b[1] + a[13]*b[5] + a[14]*b[9] + a[15]*b[13],
        a[12]*b[2] + a[13]*b[6] + a[14]*b[10] + a[15]*b[14],
        a[12]*b[3] + a[13]*b[7] + a[14]*b[11] + a[15]*b[15],
    ]


def _node_local_matrix(node: dict[str, Any]) -> list[float]:
    m = node.get("matrix")
    if isinstance(m, list) and len(m) == 16:
        # glTF stores column-major; convert to row-major
        return [
            float(m[0]), float(m[4]), float(m[8]), float(m[12]),
            float(m[1]), float(m[5]), float(m[9]), float(m[13]),
            float(m[2]), float(m[6]), float(m[10]), float(m[14]),
            float(m[3]), float(m[7]), float(m[11]), float(m[15]),
        ]

    t = node.get("translation") or (0.0, 0.0, 0.0)
    tx, ty, tz = float(t[0]), float(t[1]), float(t[2])

    s = node.get("scale") or (1.0, 1.0, 1.0)
    sx, sy, sz = float(s[0]), float(s[1]), float(s[2])

    q = node.get("rotation") or (0.0, 0.0, 0.0, 1.0)
    qx, qy, qz, qw = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    qlen = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if qlen > 1e-12 and math.isfinite(qlen):
        inv = 1.0 / qlen
        qx *= inv
        qy *= inv
        qz *= inv
        qw *= inv
    else:
        qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0

    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz

    return [
        (1.0 - 2.0 * (yy + zz)) * sx, (2.0 * (xy - wz)) * sy,       (2.0 * (xz + wy)) * sz,       tx,
        (2.0 * (xy + wz)) * sx,       (1.0 - 2.0 * (xx + zz)) * sy, (2.0 * (yz - wx)) * sz,       ty,
        (2.0 * (xz - wy)) * sx,       (2.0 * (yz + wx)) * sy,       (1.0 - 2.0 * (xx + yy)) * sz, tz,
        0.0,                          0.0,                          0.0,                          1.0,
    ]


def _canonical_normal(nx: float, ny: float, nz: float) -> tuple[float, float, float]:
    ax, ay, az = abs(nx), abs(ny), abs(nz)
    if ax >= ay and ax >= az:
        if nx < 0.0:
            return (-nx, -ny, -nz)
        return (nx, ny, nz)
    if ay >= az:
        if ny < 0.0:
            return (-nx, -ny, -nz)
        return (nx, ny, nz)
    if nz < 0.0:
        return (-nx, -ny, -nz)
    return (nx, ny, nz)


def _basis_from_normal(nx: float, ny: float, nz: float) -> tuple[
    tuple[float, float, float], tuple[float, float, float]
]:
    if abs(nx) < 0.9:
        ax, ay, az = 1.0, 0.0, 0.0
    else:
        ax, ay, az = 0.0, 1.0, 0.0
    # u = normalize(n x a)
    ux = ny * az - nz * ay
    uy = nz * ax - nx * az
    uz = nx * ay - ny * ax
    ulen = math.sqrt(ux * ux + uy * uy + uz * uz)
    inv_u = 1.0 / ulen
    ux *= inv_u
    uy *= inv_u
    uz *= inv_u
    # v = n x u
    vx = ny * uz - nz * uy
    vy = nz * ux - nx * uz
    vz = nx * uy - ny * ux
    return (ux, uy, uz), (vx, vy, vz)


# ---------------------------------------------------------------------------
# 2D Polygon Clipping & Narrow-Phase Coplanar Overlap
# ---------------------------------------------------------------------------

def _clip_edge(
    poly: list[tuple[float, float]],
    ax: float,
    ay: float,
    bx: float,
    by: float,
) -> list[tuple[float, float]]:
    if not poly:
        return []
    ex = bx - ax
    ey = by - ay
    out: list[tuple[float, float]] = []
    px, py = poly[-1]
    pd = ex * (py - ay) - ey * (px - ax)
    p_in = pd >= 0.0
    for cx, cy in poly:
        cd = ex * (cy - ay) - ey * (cx - ax)
        c_in = cd >= 0.0
        if c_in:
            if not p_in:
                denom = pd - cd
                if abs(denom) > 1e-18:
                    t = pd / denom
                    out.append((px + t * (cx - px), py + t * (cy - py)))
            out.append((cx, cy))
        elif p_in:
            denom = pd - cd
            if abs(denom) > 1e-18:
                t = pd / denom
                out.append((px + t * (cx - px), py + t * (cy - py)))
        px, py, pd, p_in = cx, cy, cd, c_in
    return out


def _ensure_ccw(tri: list[tuple[float, float]]) -> list[tuple[float, float]]:
    x0, y0 = tri[0]
    x1, y1 = tri[1]
    x2, y2 = tri[2]
    cross = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
    if cross < 0.0:
        return [tri[0], tri[2], tri[1]]
    return tri


def _poly_area(poly: list[tuple[float, float]]) -> float:
    n = len(poly)
    if n < 3:
        return 0.0
    s = 0.0
    px, py = poly[-1]
    for cx, cy in poly:
        s += px * cy - cx * py
        px, py = cx, cy
    return abs(s) * 0.5


def _sat_separated_2d(
    a: list[tuple[float, float]],
    b: list[tuple[float, float]],
    margin: float = 1e-7,
) -> bool:
    """Return True if CCW triangles a and b are separated (or only touch edge/corner)."""
    for t1, t2 in ((a, b), (b, a)):
        for k in range(3):
            ax, ay = t1[k]
            bx, by = t1[(k + 1) % 3]
            # Outward normal for CCW edge (ax,ay)->(bx,by) is (by-ay, -(bx-ax))
            nx = by - ay
            ny = ax - bx
            nlen = math.sqrt(nx * nx + ny * ny)
            if nlen <= 1e-15:
                continue
            d0 = (t2[0][0] - ax) * nx + (t2[0][1] - ay) * ny
            d1 = (t2[1][0] - ax) * nx + (t2[1][1] - ay) * ny
            d2 = (t2[2][0] - ax) * nx + (t2[2][1] - ay) * ny
            tol = -margin * nlen
            if d0 >= tol and d1 >= tol and d2 >= tol:
                return True
    return False


def _coplanar_clip_poly_2d(
    a: list[tuple[float, float]],
    b: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    if _sat_separated_2d(a, b):
        return []
    poly = a
    p0, p1, p2 = b
    poly = _clip_edge(poly, p0[0], p0[1], p1[0], p1[1])
    if not poly:
        return []
    poly = _clip_edge(poly, p1[0], p1[1], p2[0], p2[1])
    if not poly:
        return []
    poly = _clip_edge(poly, p2[0], p2[1], p0[0], p0[1])
    return poly


def _triangles_zfight(
    p0a: tuple[float, float, float],
    p1a: tuple[float, float, float],
    p2a: tuple[float, float, float],
    na: tuple[float, float, float],
    p0b: tuple[float, float, float],
    p1b: tuple[float, float, float],
    p2b: tuple[float, float, float],
    nb: tuple[float, float, float],
    eps: float,
) -> float:
    """Return overlap area > 0 if triangles A and B Z-fight within eps, else 0.0."""
    nax, nay, naz = na
    nbx, nby, nbz = nb
    if abs(nax * nbx + nay * nby + naz * nbz) < NORMAL_DOT_MIN:
        return 0.0

    # Origin-invariant local 2D frame anchored at p0a
    ox, oy, oz = p0a
    (ux, uy, uz), (vx, vy, vz) = _basis_from_normal(nax, nay, naz)

    a2 = _ensure_ccw([
        (0.0, 0.0),
        ((p1a[0] - ox) * ux + (p1a[1] - oy) * uy + (p1a[2] - oz) * uz,
         (p1a[0] - ox) * vx + (p1a[1] - oy) * vy + (p1a[2] - oz) * vz),
        ((p2a[0] - ox) * ux + (p2a[1] - oy) * uy + (p2a[2] - oz) * uz,
         (p2a[0] - ox) * vx + (p2a[1] - oy) * vy + (p2a[2] - oz) * vz),
    ])
    b2 = _ensure_ccw([
        ((p0b[0] - ox) * ux + (p0b[1] - oy) * uy + (p0b[2] - oz) * uz,
         (p0b[0] - ox) * vx + (p0b[1] - oy) * vy + (p0b[2] - oz) * vz),
        ((p1b[0] - ox) * ux + (p1b[1] - oy) * uy + (p1b[2] - oz) * uz,
         (p1b[0] - ox) * vx + (p1b[1] - oy) * vy + (p1b[2] - oz) * vz),
        ((p2b[0] - ox) * ux + (p2b[1] - oy) * uy + (p2b[2] - oz) * uz,
         (p2b[0] - ox) * vx + (p2b[1] - oy) * vy + (p2b[2] - oz) * vz),
    ])

    poly = _coplanar_clip_poly_2d(a2, b2)
    if len(poly) < 3:
        return 0.0
    area = _poly_area(poly)
    if area <= EPS_OVERLAP_AREA:
        return 0.0

    # Check maximum plane separation over the overlap polygon vertices
    # (origin-invariant: subtract p0b from reconstructed point on plane A)
    bx0, by0, bz0 = p0b
    rx0, ry0, rz0 = ox - bx0, oy - by0, oz - bz0
    base_d = nbx * rx0 + nby * ry0 + nbz * rz0
    du_n = nbx * ux + nby * uy + nbz * uz
    dv_n = nbx * vx + nby * vy + nbz * vz
    for pu, pv in poly:
        dist = abs(base_d + pu * du_n + pv * dv_n)
        if dist > eps:
            return 0.0
    return area


# ---------------------------------------------------------------------------
# Iterative Balanced 2D AABB BVH (flat parallel lists for speed)
# ---------------------------------------------------------------------------

class _BVH2D:
    __slots__ = (
        "order", "umin", "vmin", "umax", "vmax",
        "n_umin", "n_vmin", "n_umax", "n_vmax",
        "n_left", "n_right", "n_start", "n_end",
    )

    def __init__(
        self,
        ids: list[int],
        umin: list[float],
        vmin: list[float],
        umax: list[float],
        vmax: list[float],
    ) -> None:
        self.order = ids
        self.umin = umin
        self.vmin = vmin
        self.umax = umax
        self.vmax = vmax

        n_umin: list[float] = []
        n_vmin: list[float] = []
        n_umax: list[float] = []
        n_vmax: list[float] = []
        n_left: list[int] = []
        n_right: list[int] = []
        n_start: list[int] = []
        n_end: list[int] = []

        total = len(ids)
        if total == 0:
            self.n_umin = n_umin
            self.n_vmin = n_vmin
            self.n_umax = n_umax
            self.n_vmax = n_vmax
            self.n_left = n_left
            self.n_right = n_right
            self.n_start = n_start
            self.n_end = n_end
            return

        # Reserve root node at index 0
        n_umin.append(0.0)
        n_vmin.append(0.0)
        n_umax.append(0.0)
        n_vmax.append(0.0)
        n_left.append(-1)
        n_right.append(-1)
        n_start.append(0)
        n_end.append(total)

        stack: list[tuple[int, int, int]] = [(0, 0, total)]
        leaf_size = BVH_LEAF_SIZE
        ord_ref = self.order

        while stack:
            node_idx, start, end = stack.pop()
            un = umin[ord_ref[start]]
            vn = vmin[ord_ref[start]]
            um = umax[ord_ref[start]]
            vm = vmax[ord_ref[start]]
            for k in range(start + 1, end):
                ti = ord_ref[k]
                a = umin[ti]
                if a < un:
                    un = a
                a = vmin[ti]
                if a < vn:
                    vn = a
                a = umax[ti]
                if a > um:
                    um = a
                a = vmax[ti]
                if a > vm:
                    vm = a
            n_umin[node_idx] = un
            n_vmin[node_idx] = vn
            n_umax[node_idx] = um
            n_vmax[node_idx] = vm

            count = end - start
            if count <= leaf_size:
                n_start[node_idx] = start
                n_end[node_idx] = end
                continue

            # Split along longest axis of centroid spread (fallback to node AABB)
            c_umin = c_umax = (umin[ord_ref[start]] + umax[ord_ref[start]])
            c_vmin = c_vmax = (vmin[ord_ref[start]] + vmax[ord_ref[start]])
            for k in range(start + 1, end):
                ti = ord_ref[k]
                cu = umin[ti] + umax[ti]
                if cu < c_umin:
                    c_umin = cu
                elif cu > c_umax:
                    c_umax = cu
                cv = vmin[ti] + vmax[ti]
                if cv < c_vmin:
                    c_vmin = cv
                elif cv > c_vmax:
                    c_vmax = cv

            spread_u = c_umax - c_umin
            spread_v = c_vmax - c_vmin
            sub = ord_ref[start:end]
            if spread_u >= spread_v:
                if spread_u > 0.0:
                    sub.sort(key=lambda t: umin[t] + umax[t])
                else:
                    sub.sort(key=lambda t: umin[t])
            else:
                sub.sort(key=lambda t: vmin[t] + vmax[t])
            ord_ref[start:end] = sub

            mid = (start + end) >> 1
            left_idx = len(n_umin)
            n_umin.append(0.0)
            n_vmin.append(0.0)
            n_umax.append(0.0)
            n_vmax.append(0.0)
            n_left.append(-1)
            n_right.append(-1)
            n_start.append(start)
            n_end.append(mid)

            right_idx = left_idx + 1
            n_umin.append(0.0)
            n_vmin.append(0.0)
            n_umax.append(0.0)
            n_vmax.append(0.0)
            n_left.append(-1)
            n_right.append(-1)
            n_start.append(mid)
            n_end.append(end)

            n_left[node_idx] = left_idx
            n_right[node_idx] = right_idx
            stack.append((right_idx, mid, end))
            stack.append((left_idx, start, mid))

        self.n_umin = n_umin
        self.n_vmin = n_vmin
        self.n_umax = n_umax
        self.n_vmax = n_vmax
        self.n_left = n_left
        self.n_right = n_right
        self.n_start = n_start
        self.n_end = n_end


def _detect_scene_zfight(
    tris: list[tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ]],
    eps: float,
    max_reported: int = 200,
) -> tuple[int, list[dict[str, Any]]]:
    """Find coplanar overlapping triangle pairs using a 2D AABB BVH per cluster.

    Each entry in tris is (p0, p1, p2, canonical_unit_normal).
    """
    n_tris = len(tris)
    if n_tris < 2:
        return 0, []

    q = NORMAL_BIN_Q
    d_step = max(eps * 2.5, 1e-4)

    # Group triangle indices by coarse quantized canonical normal bin
    norm_bins: dict[tuple[int, int, int], list[int]] = {}
    for i, (_p0, _p1, _p2, (nx, ny, nz)) in enumerate(tris):
        key = (round(nx / q), round(ny / q), round(nz / q))
        lst = norm_bins.get(key)
        if lst is None:
            norm_bins[key] = [i]
        else:
            lst.append(i)

    # Build a canonical 2D plane basis and offset buckets per normal bin
    # To avoid boundary splits across neighboring normal bins, pair each
    # bin with any existing neighbor bin within Chebyshev distance 1
    # (accounting for sign-flip canonicalization).
    bin_keys = list(norm_bins.keys())
    bin_key_set = set(bin_keys)
    max_span_buckets = 32

    # Precompute for each normal bin: deterministic representative normal
    # (normalized bin center, independent of triangle order), (u,v) basis,
    # per-plane-bin _BVH2D, bucket lists, and wide-span triangles.
    norm_data: dict[tuple[int, int, int], tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
        dict[int, _BVH2D],
        dict[int, list[int]],
        list[tuple[int, float, float, float, float, float, float]],
    ]] = {}

    # Shared arrays indexed by global triangle id (allocated lazily per normal bin)
    for bkey in bin_keys:
        idxs = norm_bins[bkey]
        bnx, bny, bnz = bkey[0] * q, bkey[1] * q, bkey[2] * q
        blen = math.sqrt(bnx * bnx + bny * bny + bnz * bnz)
        if blen > 1e-12:
            rep_n = _canonical_normal(bnx / blen, bny / blen, bnz / blen)
        else:
            rep_n = (0.0, 1.0, 0.0)
        rnx, rny, rnz = rep_n
        u_ax, v_ax = _basis_from_normal(rnx, rny, rnz)
        ux, uy, uz = u_ax
        vx, vy, vz = v_ax

        d_buckets: dict[int, list[int]] = {}
        wide_tris: list[tuple[int, float, float, float, float, float, float]] = []
        local_umin: dict[int, float] = {}
        local_vmin: dict[int, float] = {}
        local_umax: dict[int, float] = {}
        local_vmax: dict[int, float] = {}
        for ti in idxs:
            p0, p1, p2, _n = tris[ti]
            d0 = rnx * p0[0] + rny * p0[1] + rnz * p0[2]
            d1 = rnx * p1[0] + rny * p1[1] + rnz * p1[2]
            d2 = rnx * p2[0] + rny * p2[1] + rnz * p2[2]
            d_min = d0 if d0 < d1 else d1
            if d2 < d_min:
                d_min = d2
            d_max = d0 if d0 > d1 else d1
            if d2 > d_max:
                d_max = d2

            u0 = p0[0] * ux + p0[1] * uy + p0[2] * uz
            u1 = p1[0] * ux + p1[1] * uy + p1[2] * uz
            u2 = p2[0] * ux + p2[1] * uy + p2[2] * uz
            v0 = p0[0] * vx + p0[1] * vy + p0[2] * vz
            v1 = p1[0] * vx + p1[1] * vy + p1[2] * vz
            v2 = p2[0] * vx + p2[1] * vy + p2[2] * vz

            un = u0 if u0 < u1 else u1
            if u2 < un:
                un = u2
            um = u0 if u0 > u1 else u1
            if u2 > um:
                um = u2
            vn = v0 if v0 < v1 else v1
            if v2 < vn:
                vn = v2
            vm = v0 if v0 > v1 else v1
            if v2 > vm:
                vm = v2

            b0 = math.floor(d_min / d_step)
            b1 = math.floor(d_max / d_step)
            if b1 - b0 <= max_span_buckets:
                local_umin[ti] = un
                local_vmin[ti] = vn
                local_umax[ti] = um
                local_vmax[ti] = vm
                for db in range(b0, b1 + 1):
                    blst = d_buckets.get(db)
                    if blst is None:
                        d_buckets[db] = [ti]
                    else:
                        blst.append(ti)
            else:
                wide_tris.append((ti, d_min, d_max, un, vn, um, vm))

        # Build compact flat arrays ONLY for this normal bin's d-buckets
        bvhs: dict[int, _BVH2D] = {}
        need_single_bvh = len(d_buckets) > 1 or len(bin_keys) > 1 or bool(wide_tris)
        for db, blst in d_buckets.items():
            m = len(blst)
            if m >= 2 or need_single_bvh:
                c_umin = [local_umin[ti] for ti in blst]
                c_vmin = [local_vmin[ti] for ti in blst]
                c_umax = [local_umax[ti] for ti in blst]
                c_vmax = [local_vmax[ti] for ti in blst]
                bvhs[db] = _BVH2D(list(range(m)), c_umin, c_vmin, c_umax, c_vmax)

        norm_data[bkey] = (rep_n, u_ax, v_ax, bvhs, d_buckets, wide_tris)

    zfight_count = 0
    samples: list[dict[str, Any]] = []
    seen_pairs: set[tuple[int, int]] = set()
    tol_aabb = 1e-7

    def _record_pair(ti: int, tj: int, area: float) -> None:
        nonlocal zfight_count
        if ti == tj:
            return
        if ti > tj:
            ti, tj = tj, ti
        pair = (ti, tj)
        if pair in seen_pairs:
            return
        seen_pairs.add(pair)
        zfight_count += 1
        if len(samples) < max_reported:
            samples.append({"tri_a": ti, "tri_b": tj, "area": round(area, 6)})

    # 1. Same normal bin: self-query within each d-bucket, cross-query (db, db+1),
    #    and query wide-span triangles against overlapping occupied buckets.
    for bkey in bin_keys:
        _rep_n, _u_ax, _v_ax, bvhs, d_buckets, wide_tris = norm_data[bkey]
        db_list = sorted(d_buckets.keys())
        db_set = set(db_list)

        for db in db_list:
            blst = d_buckets[db]
            bvh = bvhs.get(db)
            m = len(blst)
            if m >= 2 and bvh is not None:
                order = bvh.order
                umin = bvh.umin
                vmin = bvh.vmin
                umax = bvh.umax
                vmax = bvh.vmax
                n_umin = bvh.n_umin
                n_vmin = bvh.n_vmin
                n_umax = bvh.n_umax
                n_vmax = bvh.n_vmax
                n_left = bvh.n_left
                n_right = bvh.n_right
                n_start = bvh.n_start
                n_end = bvh.n_end
                qstack: list[int] = []
                for li in range(m):
                    qun = umin[li] + tol_aabb
                    qum = umax[li] - tol_aabb
                    qvn = vmin[li] + tol_aabb
                    qvm = vmax[li] - tol_aabb
                    if qun > qum or qvn > qvm:
                        continue
                    ti = blst[li]
                    p0a, p1a, p2a, na = tris[ti]
                    qstack.append(0)
                    while qstack:
                        ni = qstack.pop()
                        if qum < n_umin[ni] or qun > n_umax[ni] or qvm < n_vmin[ni] or qvn > n_vmax[ni]:
                            continue
                        lf = n_left[ni]
                        if lf == -1:
                            for k in range(n_start[ni], n_end[ni]):
                                lj = order[k]
                                if lj <= li:
                                    continue
                                if qum < umin[lj] or qun > umax[lj] or qvm < vmin[lj] or qvn > vmax[lj]:
                                    continue
                                tj = blst[lj]
                                p0b, p1b, p2b, nb = tris[tj]
                                area = _triangles_zfight(p0a, p1a, p2a, na, p0b, p1b, p2b, nb, eps)
                                if area > 0.0:
                                    _record_pair(ti, tj, area)
                        else:
                            qstack.append(lf)
                            qstack.append(n_right[ni])

            # Cross-query with adjacent plane bucket db + 1
            if (db + 1) in db_set and bvh is not None:
                bvh2 = bvhs.get(db + 1)
                blst2 = d_buckets[db + 1]
                if bvh2 is not None:
                    _cross_query_bvh(
                        blst, bvh.umin, bvh.vmin, bvh.umax, bvh.vmax,
                        blst2, bvh2, tris, eps, tol_aabb, _record_pair,
                    )

        # Wide-span triangles: query only occupied buckets overlapping [d_min - eps, d_max + eps]
        if wide_tris:
            if db_list:
                qstack_w: list[int] = []
                for ti, d_min, d_max, un, vn, um, vm in wide_tris:
                    qun = un + tol_aabb
                    qum = um - tol_aabb
                    qvn = vn + tol_aabb
                    qvm = vm - tol_aabb
                    if qun > qum or qvn > qvm:
                        continue
                    lo_b = bisect.bisect_left(db_list, math.floor((d_min - eps) / d_step))
                    hi_b = bisect.bisect_right(db_list, math.floor((d_max + eps) / d_step))
                    if lo_b >= hi_b:
                        continue
                    p0a, p1a, p2a, na = tris[ti]
                    for bi in range(lo_b, hi_b):
                        odb = db_list[bi]
                        bvh = bvhs.get(odb)
                        if bvh is None:
                            continue
                        blst2 = d_buckets[odb]
                        qstack_w.append(0)
                        while qstack_w:
                            ni = qstack_w.pop()
                            if qum < bvh.n_umin[ni] or qun > bvh.n_umax[ni] or qvm < bvh.n_vmin[ni] or qvn > bvh.n_vmax[ni]:
                                continue
                            lf = bvh.n_left[ni]
                            if lf == -1:
                                for k in range(bvh.n_start[ni], bvh.n_end[ni]):
                                    lj = bvh.order[k]
                                    if qum < bvh.umin[lj] or qun > bvh.umax[lj] or qvm < bvh.vmin[lj] or qvn > bvh.vmax[lj]:
                                        continue
                                    tj = blst2[lj]
                                    if tj == ti:
                                        continue
                                    p0b, p1b, p2b, nb = tris[tj]
                                    area = _triangles_zfight(p0a, p1a, p2a, na, p0b, p1b, p2b, nb, eps)
                                    if area > 0.0:
                                        _record_pair(ti, tj, area)
                            else:
                                qstack_w.append(lf)
                                qstack_w.append(bvh.n_right[ni])

            # Wide-vs-wide 1D interval sweep on d_min
            n_wide = len(wide_tris)
            if n_wide >= 2:
                wide_sorted = sorted(wide_tris, key=lambda item: item[1])
                for wi in range(n_wide):
                    ti, _di_min, di_max, un1, vn1, um1, vm1 = wide_sorted[wi]
                    qun = un1 + tol_aabb
                    qum = um1 - tol_aabb
                    qvn = vn1 + tol_aabb
                    qvm = vm1 - tol_aabb
                    if qun > qum or qvn > qvm:
                        continue
                    d_limit = di_max + eps
                    p0a, p1a, p2a, na = tris[ti]
                    for wj in range(wi + 1, n_wide):
                        tj, dj_min, _dj_max, un2, vn2, um2, vm2 = wide_sorted[wj]
                        if dj_min > d_limit:
                            break
                        if qum < un2 or qun > um2 or qvm < vn2 or qvn > vm2:
                            continue
                        p0b, p1b, p2b, nb = tris[tj]
                        area = _triangles_zfight(p0a, p1a, p2a, na, p0b, p1b, p2b, nb, eps)
                        if area > 0.0:
                            _record_pair(ti, tj, area)

    # 2. Adjacent normal bins (handles exact 45-deg / quantization boundary splits)
    if len(bin_keys) > 1:
        checked_bin_pairs: set[tuple[tuple[int, int, int], tuple[int, int, int]]] = set()
        for bkey in bin_keys:
            bx, by, bz = bkey
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        cand = (bx + dx, by + dy, bz + dz)
                        neg_cand = (-cand[0], -cand[1], -cand[2])
                        for nkey in (cand, neg_cand):
                            if nkey in bin_key_set and nkey != bkey:
                                pair_k = (bkey, nkey) if bkey < nkey else (nkey, bkey)
                                if pair_k in checked_bin_pairs:
                                    continue
                                checked_bin_pairs.add(pair_k)
                                _cross_query_normal_bins(
                                    norm_bins[bkey],
                                    norm_bins[nkey],
                                    norm_data[bkey][0], norm_data[bkey][1], norm_data[bkey][2],
                                    tris, eps, d_step, tol_aabb, _record_pair,
                                )

    return zfight_count, samples


def _cross_query_bvh(
    blst1: list[int],
    umin1: list[float],
    vmin1: list[float],
    umax1: list[float],
    vmax1: list[float],
    blst2: list[int],
    bvh2: _BVH2D,
    tris: list[Any],
    eps: float,
    tol_aabb: float,
    record_fn: Any,
) -> None:
    order2 = bvh2.order
    umin2 = bvh2.umin
    vmin2 = bvh2.vmin
    umax2 = bvh2.umax
    vmax2 = bvh2.vmax
    n_umin = bvh2.n_umin
    n_vmin = bvh2.n_vmin
    n_umax = bvh2.n_umax
    n_vmax = bvh2.n_vmax
    n_left = bvh2.n_left
    n_right = bvh2.n_right
    n_start = bvh2.n_start
    n_end = bvh2.n_end
    qstack: list[int] = []
    for li, ti in enumerate(blst1):
        qun = umin1[li] + tol_aabb
        qum = umax1[li] - tol_aabb
        qvn = vmin1[li] + tol_aabb
        qvm = vmax1[li] - tol_aabb
        if qun > qum or qvn > qvm:
            continue
        p0a, p1a, p2a, na = tris[ti]
        qstack.append(0)
        while qstack:
            ni = qstack.pop()
            if qum < n_umin[ni] or qun > n_umax[ni] or qvm < n_vmin[ni] or qvn > n_vmax[ni]:
                continue
            lf = n_left[ni]
            if lf == -1:
                for k in range(n_start[ni], n_end[ni]):
                    lj = order2[k]
                    if qum < umin2[lj] or qun > umax2[lj] or qvm < vmin2[lj] or qvn > vmax2[lj]:
                        continue
                    tj = blst2[lj]
                    if tj == ti:
                        continue
                    p0b, p1b, p2b, nb = tris[tj]
                    area = _triangles_zfight(p0a, p1a, p2a, na, p0b, p1b, p2b, nb, eps)
                    if area > 0.0:
                        record_fn(ti, tj, area)
            else:
                qstack.append(lf)
                qstack.append(n_right[ni])


def _cross_query_normal_bins(
    all_a: list[int],
    all_b: list[int],
    rep_n: tuple[float, float, float],
    u_ax: tuple[float, float, float],
    v_ax: tuple[float, float, float],
    tris: list[Any],
    eps: float,
    d_step: float,
    tol_aabb: float,
    record_fn: Any,
) -> None:
    if not all_a or not all_b:
        return
    rnx, rny, rnz = rep_n
    ux, uy, uz = u_ax
    vx, vy, vz = v_ax
    max_span_buckets = 32

    b_dmap: dict[int, list[tuple[int, float, float, float, float]]] = {}
    b_wide: list[tuple[int, float, float, float, float, float, float]] = []
    for tj in all_b:
        p0, p1, p2, nb = tris[tj]
        if abs(rnx * nb[0] + rny * nb[1] + rnz * nb[2]) < NORMAL_DOT_MIN:
            continue
        d0 = rnx * p0[0] + rny * p0[1] + rnz * p0[2]
        d1 = rnx * p1[0] + rny * p1[1] + rnz * p1[2]
        d2 = rnx * p2[0] + rny * p2[1] + rnz * p2[2]
        d_min = min(d0, d1, d2)
        d_max = max(d0, d1, d2)
        u0 = p0[0] * ux + p0[1] * uy + p0[2] * uz
        u1 = p1[0] * ux + p1[1] * uy + p1[2] * uz
        u2 = p2[0] * ux + p2[1] * uy + p2[2] * uz
        v0 = p0[0] * vx + p0[1] * vy + p0[2] * vz
        v1 = p1[0] * vx + p1[1] * vy + p1[2] * vz
        v2 = p2[0] * vx + p2[1] * vy + p2[2] * vz
        un = min(u0, u1, u2)
        vn = min(v0, v1, v2)
        um = max(u0, u1, u2)
        vm = max(v0, v1, v2)
        b0 = math.floor(d_min / d_step)
        b1 = math.floor(d_max / d_step)
        if b1 - b0 <= max_span_buckets:
            entry = (tj, un, vn, um, vm)
            for db in range(b0, b1 + 1):
                lst = b_dmap.get(db)
                if lst is None:
                    b_dmap[db] = [entry]
                else:
                    lst.append(entry)
        else:
            b_wide.append((tj, d_min, d_max, un, vn, um, vm))

    if not b_dmap and not b_wide:
        return

    b_dbs = sorted(b_dmap.keys())
    b_bvhs: dict[int, tuple[list[int], _BVH2D]] = {}
    for db, entries in b_dmap.items():
        ids = [e[0] for e in entries]
        b_bvhs[db] = (
            ids,
            _BVH2D(
                list(range(len(entries))),
                [e[1] for e in entries],
                [e[2] for e in entries],
                [e[3] for e in entries],
                [e[4] for e in entries],
            ),
        )

    b_wide_sorted = sorted(b_wide, key=lambda item: item[1]) if b_wide else []

    for ti in all_a:
        p0a, p1a, p2a, na = tris[ti]
        d0 = rnx * p0a[0] + rny * p0a[1] + rnz * p0a[2]
        d1 = rnx * p1a[0] + rny * p1a[1] + rnz * p1a[2]
        d2 = rnx * p2a[0] + rny * p2a[1] + rnz * p2a[2]
        d_min = min(d0, d1, d2)
        d_max = max(d0, d1, d2)
        u0 = p0a[0] * ux + p0a[1] * uy + p0a[2] * uz
        u1 = p1a[0] * ux + p1a[1] * uy + p1a[2] * uz
        u2 = p2a[0] * ux + p2a[1] * uy + p2a[2] * uz
        v0 = p0a[0] * vx + p0a[1] * vy + p0a[2] * vz
        v1 = p1a[0] * vx + p1a[1] * vy + p1a[2] * vz
        v2 = p2a[0] * vx + p2a[1] * vy + p2a[2] * vz
        qun = min(u0, u1, u2) + tol_aabb
        qum = max(u0, u1, u2) - tol_aabb
        qvn = min(v0, v1, v2) + tol_aabb
        qvm = max(v0, v1, v2) - tol_aabb
        if qun > qum or qvn > qvm:
            continue
        if b_dbs:
            lo_b = bisect.bisect_left(b_dbs, math.floor((d_min - eps) / d_step))
            hi_b = bisect.bisect_right(b_dbs, math.floor((d_max + eps) / d_step))
            for bi in range(lo_b, hi_b):
                odb = b_dbs[bi]
                b_ids, bvh = b_bvhs[odb]
                qstack = [0]
                while qstack:
                    ni = qstack.pop()
                    if qum < bvh.n_umin[ni] or qun > bvh.n_umax[ni] or qvm < bvh.n_vmin[ni] or qvn > bvh.n_vmax[ni]:
                        continue
                    lf = bvh.n_left[ni]
                    if lf == -1:
                        for k in range(bvh.n_start[ni], bvh.n_end[ni]):
                            lj = bvh.order[k]
                            if qum < bvh.umin[lj] or qun > bvh.umax[lj] or qvm < bvh.vmin[lj] or qvn > bvh.vmax[lj]:
                                continue
                            tj = b_ids[lj]
                            if tj == ti:
                                continue
                            p0b, p1b, p2b, nb = tris[tj]
                            area = _triangles_zfight(p0a, p1a, p2a, na, p0b, p1b, p2b, nb, eps)
                            if area > 0.0:
                                record_fn(ti, tj, area)
                    else:
                        qstack.append(lf)
                        qstack.append(bvh.n_right[ni])
        if b_wide_sorted:
            d_limit = d_max + eps
            for tj, dj_min, dj_max, un2, vn2, um2, vm2 in b_wide_sorted:
                if dj_min > d_limit:
                    break
                if dj_max + eps < d_min or tj == ti:
                    continue
                if qum < un2 or qun > um2 or qvm < vn2 or qvn > vm2:
                    continue
                p0b, p1b, p2b, nb = tris[tj]
                area = _triangles_zfight(p0a, p1a, p2a, na, p0b, p1b, p2b, nb, eps)
                if area > 0.0:
                    record_fn(ti, tj, area)


# ---------------------------------------------------------------------------
# GLB 2.0 Parser & Auditor
# ---------------------------------------------------------------------------

def _read_glb_chunks(path: Path) -> tuple[dict[str, Any] | None, bytes | None, str | None]:
    try:
        data = path.read_bytes()
    except OSError as exc:
        return None, None, f"read error: {exc}"

    if len(data) < 12:
        return None, None, "file shorter than 12-byte GLB header"
    magic, version, total_len = struct.unpack_from("<4sII", data, 0)
    if magic != GLTF_MAGIC:
        return None, None, f"invalid GLB magic: {magic!r}"
    if version != 2:
        return None, None, f"unsupported GLB version: {version}"
    if total_len < 12 or total_len > len(data):
        return None, None, f"truncated GLB file (header={total_len}, actual={len(data)})"

    pos = 12
    json_chunk: bytes | None = None
    bin_chunk: bytes = b""
    while pos + 8 <= total_len:
        clen, ctype = struct.unpack_from("<II", data, pos)
        pos += 8
        if pos + clen > total_len:
            return None, None, "truncated GLB chunk payload"
        payload = data[pos : pos + clen]
        pos += clen
        if ctype == CHUNK_JSON and json_chunk is None:
            json_chunk = payload
        elif ctype == CHUNK_BIN and not bin_chunk:
            bin_chunk = payload

    if json_chunk is None:
        return None, None, "missing JSON chunk"
    try:
        gltf = json.loads(json_chunk.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, None, f"invalid JSON chunk: {exc}"
    if not isinstance(gltf, dict):
        return None, None, "glTF root JSON is not an object"
    return gltf, bin_chunk, None


def _read_positions(
    gltf: dict[str, Any],
    bin_data: bytes,
    acc_idx: int,
) -> tuple[list[tuple[float, float, float]] | None, str | None]:
    accessors = gltf.get("accessors") or []
    buffer_views = gltf.get("bufferViews") or []
    if not isinstance(acc_idx, int) or acc_idx < 0 or acc_idx >= len(accessors):
        return None, f"invalid position accessor index {acc_idx}"
    acc = accessors[acc_idx]
    if acc.get("componentType") != COMP_FLOAT or acc.get("type") != "VEC3":
        return None, f"unsupported position accessor format ({acc.get('componentType')}, {acc.get('type')})"
    count = int(acc.get("count", 0))
    if count <= 0:
        return [], None
    bv_idx = acc.get("bufferView")
    if not isinstance(bv_idx, int) or bv_idx < 0 or bv_idx >= len(buffer_views):
        return None, f"invalid position bufferView index {bv_idx}"
    bv = buffer_views[bv_idx]
    if int(bv.get("buffer", 0)) != 0:
        return None, f"unsupported external buffer index {bv.get('buffer')}"

    bv_off = int(bv.get("byteOffset", 0))
    bv_len = int(bv.get("byteLength", 0))
    acc_off = int(acc.get("byteOffset", 0))
    stride = int(bv.get("byteStride") or 12)
    if stride < 12:
        return None, f"invalid byteStride {stride} for VEC3 float"
    if bv_off < 0 or acc_off < 0 or bv_len < 0 or bv_off + bv_len > len(bin_data):
        return None, "position bufferView slice out of bounds"
    base = bv_off + acc_off
    end = bv_off + bv_len
    last_needed = base + (count - 1) * stride + 12
    if last_needed > end:
        return None, "position accessor truncated inside bufferView"

    unpack = struct.Struct("<3f").unpack_from
    if stride == 12:
        verts = [unpack(bin_data, base + i * 12) for i in range(count)]
    else:
        verts = [unpack(bin_data, base + i * stride) for i in range(count)]
    return verts, None


def _read_indices(
    gltf: dict[str, Any],
    bin_data: bytes,
    acc_idx: int,
) -> tuple[list[int] | None, str | None]:
    accessors = gltf.get("accessors") or []
    buffer_views = gltf.get("bufferViews") or []
    if not isinstance(acc_idx, int) or acc_idx < 0 or acc_idx >= len(accessors):
        return None, f"invalid indices accessor index {acc_idx}"
    acc = accessors[acc_idx]
    ctype = acc.get("componentType")
    if ctype not in IDX_FMT or acc.get("type") != "SCALAR":
        return None, f"unsupported indices accessor format ({ctype}, {acc.get('type')})"
    count = int(acc.get("count", 0))
    if count <= 0:
        return [], None
    bv_idx = acc.get("bufferView")
    if not isinstance(bv_idx, int) or bv_idx < 0 or bv_idx >= len(buffer_views):
        return None, f"invalid indices bufferView index {bv_idx}"
    bv = buffer_views[bv_idx]
    if int(bv.get("buffer", 0)) != 0:
        return None, f"unsupported external buffer index {bv.get('buffer')}"

    fmt, sz = IDX_FMT[ctype]
    bv_off = int(bv.get("byteOffset", 0))
    bv_len = int(bv.get("byteLength", 0))
    acc_off = int(acc.get("byteOffset", 0))
    stride = int(bv.get("byteStride") or sz)
    if stride < sz:
        return None, f"invalid byteStride {stride} for index type {ctype}"
    if bv_off < 0 or acc_off < 0 or bv_len < 0 or bv_off + bv_len > len(bin_data):
        return None, "indices bufferView slice out of bounds"
    base = bv_off + acc_off
    end = bv_off + bv_len
    if base + (count - 1) * stride + sz > end:
        return None, "indices accessor truncated inside bufferView"

    unpack = struct.Struct(fmt).unpack_from
    if stride == sz:
        out = [unpack(bin_data, base + i * sz)[0] for i in range(count)]
    else:
        out = [unpack(bin_data, base + i * stride)[0] for i in range(count)]
    return out, None


def audit_glb_file(path: Path, eps: float) -> dict[str, Any]:
    result: dict[str, Any] = {
        "file": str(path),
        "nan_inf_vertices": 0,
        "degenerate_triangles": 0,
        "zfight_pairs": 0,
        "zfight_samples": [],
        "out_of_range_indices": 0,
        "parse_errors": [],
        "triangles_audited": 0,
        "scenes_audited": 0,
    }

    gltf, bin_data, err = _read_glb_chunks(path)
    if err is not None or gltf is None or bin_data is None:
        result["parse_errors"].append(err or "unknown GLB parse error")
        return result

    meshes = gltf.get("meshes") or []
    nodes = gltf.get("nodes") or []
    scenes = gltf.get("scenes") or []

    # Cache decoded mesh primitives: (verts, indices_or_none)
    mesh_prims: dict[int, list[tuple[list[tuple[float, float, float]], list[int] | None]]] = {}
    for mi, mesh in enumerate(meshes):
        prims_out: list[tuple[list[tuple[float, float, float]], list[int] | None]] = []
        for prim in mesh.get("primitives") or []:
            mode = prim.get("mode", 4)
            if mode != 4:
                continue
            attrs = prim.get("attributes") or {}
            pos_idx = attrs.get("POSITION")
            if pos_idx is None:
                continue
            verts, perr = _read_positions(gltf, bin_data, pos_idx)
            if perr is not None or verts is None:
                result["parse_errors"].append(f"mesh {mi}: {perr}")
                continue
            idxs: list[int] | None = None
            if "indices" in prim and prim["indices"] is not None:
                idxs, ierr = _read_indices(gltf, bin_data, prim["indices"])
                if ierr is not None or idxs is None:
                    result["parse_errors"].append(f"mesh {mi}: {ierr}")
                    continue
            prims_out.append((verts, idxs))
        if prims_out:
            mesh_prims[mi] = prims_out

    # Build scene worklist: list of (scene_idx, root_nodes_or_none_for_direct_meshes)
    scene_worklist: list[tuple[int, list[int] | None]] = []
    if scenes:
        for si, sc in enumerate(scenes):
            sc_nodes = [int(n) for n in (sc.get("nodes") or []) if isinstance(n, int) and 0 <= n < len(nodes)]
            scene_worklist.append((si, sc_nodes))
    elif nodes:
        child_set: set[int] = set()
        for nd in nodes:
            for c in nd.get("children") or []:
                if isinstance(c, int):
                    child_set.add(c)
        roots = [i for i in range(len(nodes)) if i not in child_set]
        if not roots:
            roots = [0]
        scene_worklist.append((0, roots))
    elif mesh_prims:
        # Fallback: GLB has meshes with primitives but empty scenes and empty nodes
        scene_worklist.append((0, None))

    nan_seen: set[tuple[Any, ...]] = set()
    isfinite = math.isfinite
    sqrt = math.sqrt

    for si, roots in scene_worklist:
        result["scenes_audited"] += 1
        scene_tris: list[tuple[
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
        ]] = []

        instances: list[tuple[int, int | None, list[float]]] = []
        if roots is None:
            for mi in sorted(mesh_prims.keys()):
                instances.append((mi, None, _IDENTITY_MAT))
        else:
            stack: list[tuple[int, list[float], frozenset[int]]] = [
                (r, _IDENTITY_MAT, frozenset()) for r in reversed(roots)
            ]
            visited_count = 0
            while stack and visited_count < MAX_INSTANCES_PER_SCENE:
                nid, parent_mat, ancestors = stack.pop()
                if nid in ancestors or nid < 0 or nid >= len(nodes):
                    continue
                visited_count += 1
                nd = nodes[nid]
                local_mat = _node_local_matrix(nd)
                world_mat = _mat_mul(parent_mat, local_mat)
                mi = nd.get("mesh")
                if isinstance(mi, int) and mi in mesh_prims:
                    instances.append((mi, nid, world_mat))
                children = nd.get("children") or []
                if children:
                    next_anc = ancestors | {nid}
                    for c in reversed(children):
                        if isinstance(c, int) and c not in next_anc and 0 <= c < len(nodes):
                            stack.append((c, world_mat, next_anc))

        for mi, nid, mat in instances:
            m0, m1, m2, m3, m4, m5, m6, m7, m8, m9, m10, m11 = (
                mat[0], mat[1], mat[2], mat[3],
                mat[4], mat[5], mat[6], mat[7],
                mat[8], mat[9], mat[10], mat[11],
            )
            for pi, (raw_verts, idxs) in enumerate(mesh_prims[mi]):
                vlen = len(raw_verts)
                tverts: list[tuple[float, float, float]] = []
                bad_vert = [False] * vlen
                for vi, (x, y, z) in enumerate(raw_verts):
                    if not (isfinite(x) and isfinite(y) and isfinite(z)):
                        bad_vert[vi] = True
                        nan_seen.add((si, mi, pi, vi))
                        tverts.append((0.0, 0.0, 0.0))
                        continue
                    wx = m0 * x + m1 * y + m2 * z + m3
                    wy = m4 * x + m5 * y + m6 * z + m7
                    wz = m8 * x + m9 * y + m10 * z + m11
                    if not (isfinite(wx) and isfinite(wy) and isfinite(wz)):
                        bad_vert[vi] = True
                        nan_seen.add((si, nid, mi, pi, vi))
                        tverts.append((0.0, 0.0, 0.0))
                    else:
                        tverts.append((wx, wy, wz))

                if idxs is not None:
                    n_idx = (len(idxs) // 3) * 3
                    for k in range(0, n_idx, 3):
                        i0, i1, i2 = idxs[k], idxs[k + 1], idxs[k + 2]
                        if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= vlen or i1 >= vlen or i2 >= vlen:
                            result["out_of_range_indices"] += 1
                            continue
                        if bad_vert[i0] or bad_vert[i1] or bad_vert[i2]:
                            continue
                        p0 = tverts[i0]
                        p1 = tverts[i1]
                        p2 = tverts[i2]
                        e1x, e1y, e1z = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
                        e2x, e2y, e2z = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
                        cx = e1y * e2z - e1z * e2y
                        cy = e1z * e2x - e1x * e2z
                        cz = e1x * e2y - e1y * e2x
                        clen = sqrt(cx * cx + cy * cy + cz * cz)
                        if not isfinite(clen) or clen * 0.5 <= EPS_DEGEN_AREA:
                            result["degenerate_triangles"] += 1
                            continue
                        inv = 1.0 / clen
                        n = _canonical_normal(cx * inv, cy * inv, cz * inv)
                        scene_tris.append((p0, p1, p2, n))
                else:
                    n_v = (vlen // 3) * 3
                    for k in range(0, n_v, 3):
                        if bad_vert[k] or bad_vert[k + 1] or bad_vert[k + 2]:
                            continue
                        p0 = tverts[k]
                        p1 = tverts[k + 1]
                        p2 = tverts[k + 2]
                        e1x, e1y, e1z = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
                        e2x, e2y, e2z = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
                        cx = e1y * e2z - e1z * e2y
                        cy = e1z * e2x - e1x * e2z
                        cz = e1x * e2y - e1y * e2x
                        clen = sqrt(cx * cx + cy * cy + cz * cz)
                        if not isfinite(clen) or clen * 0.5 <= EPS_DEGEN_AREA:
                            result["degenerate_triangles"] += 1
                            continue
                        inv = 1.0 / clen
                        n = _canonical_normal(cx * inv, cy * inv, cz * inv)
                        scene_tris.append((p0, p1, p2, n))

        result["triangles_audited"] += len(scene_tris)
        if len(scene_tris) >= 2:
            zc, zsamples = _detect_scene_zfight(scene_tris, eps)
            result["zfight_pairs"] += zc
            remaining = 200 - len(result["zfight_samples"])
            if remaining > 0 and zsamples:
                result["zfight_samples"].extend(zsamples[:remaining])

    result["nan_inf_vertices"] = len(nan_seen)
    return result


# ---------------------------------------------------------------------------
# Pure-Python Luau Lexer, Parser & VM (zero external calls)
# ---------------------------------------------------------------------------

_LUAU_KEYWORDS = frozenset({
    "and", "break", "continue", "do", "else", "elseif", "end",
    "false", "for", "function", "if", "in", "local", "nil", "not",
    "or", "repeat", "return", "then", "true", "until", "while",
})


class _LuauSyntaxError(Exception):
    pass


class _ReturnSignal(Exception):
    def __init__(self, vals: list[Any]) -> None:
        self.vals = vals


class _BreakSignal(Exception):
    pass


class _ContinueSignal(Exception):
    pass


class _LuaTable:
    """Unified Luau table supporting 1-based array items and arbitrary map keys."""
    __slots__ = ("data",)

    def __init__(self) -> None:
        self.data: dict[Any, Any] = {}

    def get(self, key: Any, default: Any = None) -> Any:
        return self.data.get(key, default)

    def set(self, key: Any, val: Any) -> None:
        if val is None:
            self.data.pop(key, None)
        else:
            self.data[key] = val

    def length(self) -> int:
        n = 0
        while (n + 1) in self.data:
            n += 1
        return n

    def to_list(self) -> list[Any]:
        out: list[Any] = []
        i = 1
        while i in self.data:
            out.append(self.data[i])
            i += 1
        return out


class _LuaFunction:
    __slots__ = ("params", "vararg", "body", "env")

    def __init__(self, params: list[str], vararg: bool, body: list[Any], env: dict[str, Any]) -> None:
        self.params = params
        self.vararg = vararg
        self.body = body
        self.env = env


def _match_long_bracket(src: str, pos: int) -> int | None:
    """If src[pos:] starts with [===[, return the number of '=' signs, else None."""
    n = len(src)
    if pos >= n or src[pos] != "[":
        return None
    i = pos + 1
    while i < n and src[i] == "=":
        i += 1
    if i < n and src[i] == "[":
        return i - pos - 1
    return None


def _read_long_bracket(src: str, pos: int, level: int) -> tuple[str, int]:
    start = pos + 2 + level
    if start < len(src) and src[start] == "\n":
        start += 1
    close = "]" + ("=" * level) + "]"
    end = src.find(close, start)
    if end == -1:
        raise _LuauSyntaxError("unterminated long bracket")
    return src[start:end], end + len(close)


def _tokenize_luau(src: str) -> list[tuple[str, Any]]:
    tokens: list[tuple[str, Any]] = []
    n = len(src)
    i = 0
    while i < n:
        ch = src[i]
        if ch in " \t\r\n":
            i += 1
            continue
        # Comments
        if ch == "-" and i + 1 < n and src[i + 1] == "-":
            lb = _match_long_bracket(src, i + 2)
            if lb is not None:
                _, i = _read_long_bracket(src, i + 2, lb)
                continue
            nl = src.find("\n", i + 2)
            i = n if nl == -1 else nl + 1
            continue
        # Long bracket string
        if ch == "[":
            lb = _match_long_bracket(src, i)
            if lb is not None:
                sval, i = _read_long_bracket(src, i, lb)
                tokens.append(("STR", sval))
                continue
        # Short strings
        if ch in ("'", '"'):
            quote = ch
            i += 1
            buf: list[str] = []
            while i < n and src[i] != quote:
                if src[i] == "\\" and i + 1 < n:
                    nxt = src[i + 1]
                    esc = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", "'": "'", '"': '"'}.get(nxt, nxt)
                    buf.append(esc)
                    i += 2
                else:
                    buf.append(src[i])
                    i += 1
            if i < n:
                i += 1
            tokens.append(("STR", "".join(buf)))
            continue
        # Numbers
        if ch.isdigit() or (ch == "." and i + 1 < n and src[i + 1].isdigit()):
            start = i
            if ch == "0" and i + 1 < n and src[i + 1] in ("x", "X"):
                i += 2
                while i < n and (src[i].isdigit() or src[i] in "abcdefABCDEF_"):
                    i += 1
                tokens.append(("NUM", float(int(src[start:i].replace("_", ""), 16))))
                continue
            while i < n and (src[i].isdigit() or src[i] == "_"):
                i += 1
            if i < n and src[i] == "." and (i + 1 >= n or src[i + 1] != "."):
                i += 1
                while i < n and (src[i].isdigit() or src[i] == "_"):
                    i += 1
            if i < n and src[i] in ("e", "E"):
                i += 1
                if i < n and src[i] in ("+", "-"):
                    i += 1
                while i < n and src[i].isdigit():
                    i += 1
            tokens.append(("NUM", float(src[start:i].replace("_", ""))))
            continue
        # Identifiers & keywords
        if ch.isalpha() or ch == "_":
            start = i
            i += 1
            while i < n and (src[i].isalnum() or src[i] == "_"):
                i += 1
            word = src[start:i]
            if word in _LUAU_KEYWORDS:
                tokens.append(("KW", word))
            else:
                tokens.append(("ID", word))
            continue
        # Multi-char operators
        three = src[i : i + 3]
        if three in ("...", "..="):
            tokens.append(("OP", three))
            i += 3
            continue
        two = src[i : i + 2]
        if two in ("..", "==", "~=", "<=", ">=", "//", "+=", "-=", "*=", "/=", "%=", "^=", "->", "::"):
            tokens.append(("OP", two))
            i += 2
            continue
        # Single-char operators & punctuation
        tokens.append(("OP", ch))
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

    def eat(self) -> tuple[str, Any]:
        tok = self.peek()
        self.pos += 1
        return tok

    def match_kw(self, kw: str) -> bool:
        t, v = self.peek()
        if t == "KW" and v == kw:
            self.pos += 1
            return True
        return False

    def match_op(self, op: str) -> bool:
        t, v = self.peek()
        if t == "OP" and v == op:
            self.pos += 1
            return True
        return False

    def expect_kw(self, kw: str) -> None:
        if not self.match_kw(kw):
            raise _LuauSyntaxError(f"expected keyword {kw!r}, got {self.peek()}")

    def expect_op(self, op: str) -> None:
        if not self.match_op(op):
            raise _LuauSyntaxError(f"expected {op!r}, got {self.peek()}")

    def _skip_type_annotation(self) -> None:
        # Lightweight skipper for optional Luau `: Type` annotations
        if not self.match_op(":"):
            return
        depth = 0
        while True:
            t, v = self.peek()
            if t == "EOF":
                return
            if t == "OP":
                if v in ("(", "{", "<"):
                    depth += 1
                    self.eat()
                    continue
                if v in (")", "}", ">"):
                    if depth == 0:
                        return
                    depth -= 1
                    self.eat()
                    continue
                if depth == 0 and v in (",", "=", ";", ")"):
                    return
                self.eat()
                continue
            if depth == 0 and t == "KW" and v in ("do", "then", "end", "local", "return", "if", "for", "while", "repeat", "until", "function"):
                return
            self.eat()

    def parse_block(self, stop_kws: set[str]) -> list[Any]:
        stmts: list[Any] = []
        while True:
            while self.match_op(";"):
                pass
            t, v = self.peek()
            if t == "EOF" or (t == "KW" and v in stop_kws):
                break
            stmts.append(self.parse_stmt())
        return stmts

    def parse_stmt(self) -> Any:
        t, v = self.peek()
        if t == "KW":
            if v == "local":
                self.eat()
                if self.match_kw("function"):
                    name = self._expect_id()
                    params, vararg, body = self._parse_func_body()
                    return ("local_func", name, params, vararg, body)
                names = [self._expect_id()]
                self._skip_type_annotation()
                while self.match_op(","):
                    names.append(self._expect_id())
                    self._skip_type_annotation()
                exprs = self._parse_expr_list() if self.match_op("=") else []
                return ("local", names, exprs)
            if v == "function":
                self.eat()
                parts = [self._expect_id()]
                while self.match_op("."):
                    parts.append(self._expect_id())
                if self.match_op(":"):
                    parts.append(self._expect_id())
                    params, vararg, body = self._parse_func_body()
                    params = ["self"] + params
                else:
                    params, vararg, body = self._parse_func_body()
                return ("func_def", parts, params, vararg, body)
            if v == "return":
                self.eat()
                nt, nv = self.peek()
                if nt == "EOF" or (nt == "OP" and nv == ";") or (nt == "KW" and nv in ("end", "else", "elseif", "until")):
                    self.match_op(";")
                    return ("return", [])
                return ("return", self._parse_expr_list())
            if v == "break":
                self.eat()
                return ("break",)
            if v == "continue":
                self.eat()
                return ("continue",)
            if v == "do":
                self.eat()
                body = self.parse_block({"end"})
                self.expect_kw("end")
                return ("do", body)
            if v == "while":
                self.eat()
                cond = self.parse_expr()
                self.expect_kw("do")
                body = self.parse_block({"end"})
                self.expect_kw("end")
                return ("while", cond, body)
            if v == "repeat":
                self.eat()
                body = self.parse_block({"until"})
                self.expect_kw("until")
                cond = self.parse_expr()
                return ("repeat", body, cond)
            if v == "if":
                self.eat()
                branches: list[tuple[Any, list[Any]]] = []
                cond = self.parse_expr()
                self.expect_kw("then")
                body = self.parse_block({"elseif", "else", "end"})
                branches.append((cond, body))
                while self.match_kw("elseif"):
                    ec = self.parse_expr()
                    self.expect_kw("then")
                    eb = self.parse_block({"elseif", "else", "end"})
                    branches.append((ec, eb))
                else_body = None
                if self.match_kw("else"):
                    else_body = self.parse_block({"end"})
                self.expect_kw("end")
                return ("if", branches, else_body)
            if v == "for":
                self.eat()
                first_name = self._expect_id()
                if self.match_op("="):
                    start_e = self.parse_expr()
                    self.expect_op(",")
                    stop_e = self.parse_expr()
                    step_e = self.parse_expr() if self.match_op(",") else ("lit", 1.0)
                    self.expect_kw("do")
                    body = self.parse_block({"end"})
                    self.expect_kw("end")
                    return ("for_num", first_name, start_e, stop_e, step_e, body)
                names = [first_name]
                while self.match_op(","):
                    names.append(self._expect_id())
                self.expect_kw("in")
                iters = self._parse_expr_list()
                self.expect_kw("do")
                body = self.parse_block({"end"})
                self.expect_kw("end")
                return ("for_in", names, iters, body)

        # Contextual continue if ever emitted as ID
        if t == "ID" and v == "continue":
            nt, nv = self.peek(1)
            if nt == "EOF" or (nt == "OP" and nv == ";") or (nt == "KW" and nv in ("end", "else", "elseif", "until")):
                self.eat()
                return ("continue",)

        # Assignment, compound assignment, or function call
        expr = self._parse_suffixed_expr()
        nt, nv = self.peek()
        if nt == "OP" and nv in ("+=", "-=", "*=", "/=", "%=", "^=", "..="):
            op = self.eat()[1]
            rhs = self.parse_expr()
            return ("compound_assign", expr, op, rhs)
        if nt == "OP" and nv in (",", "="):
            targets = [expr]
            while self.match_op(","):
                targets.append(self._parse_suffixed_expr())
            self.expect_op("=")
            vals = self._parse_expr_list()
            return ("assign", targets, vals)
        return ("expr_stmt", expr)

    def _expect_id(self) -> str:
        t, v = self.eat()
        if t != "ID":
            raise _LuauSyntaxError(f"expected identifier, got {(t, v)}")
        return str(v)

    def _parse_func_body(self) -> tuple[list[str], bool, list[Any]]:
        self.expect_op("(")
        params: list[str] = []
        vararg = False
        if not self.match_op(")"):
            while True:
                if self.match_op("..."):
                    vararg = True
                    self.match_op(",")
                    break
                params.append(self._expect_id())
                self._skip_type_annotation()
                if not self.match_op(","):
                    break
            self.expect_op(")")
        self._skip_type_annotation()
        body = self.parse_block({"end"})
        self.expect_kw("end")
        return params, vararg, body

    def _parse_expr_list(self) -> list[Any]:
        out = [self.parse_expr()]
        while self.match_op(","):
            out.append(self.parse_expr())
        return out

    def parse_expr(self) -> Any:
        return self._parse_or()

    def _parse_or(self) -> Any:
        left = self._parse_and()
        while self.match_kw("or"):
            left = ("bin", "or", left, self._parse_and())
        return left

    def _parse_and(self) -> Any:
        left = self._parse_cmp()
        while self.match_kw("and"):
            left = ("bin", "and", left, self._parse_cmp())
        return left

    def _parse_cmp(self) -> Any:
        left = self._parse_concat()
        while self.peek()[0] == "OP" and self.peek()[1] in ("==", "~=", "<", "<=", ">", ">="):
            op = self.eat()[1]
            left = ("bin", op, left, self._parse_concat())
        return left

    def _parse_concat(self) -> Any:
        left = self._parse_add()
        if self.match_op(".."):
            return ("bin", "..", left, self._parse_concat())
        return left

    def _parse_add(self) -> Any:
        left = self._parse_mul()
        while self.peek()[0] == "OP" and self.peek()[1] in ("+", "-"):
            op = self.eat()[1]
            left = ("bin", op, left, self._parse_mul())
        return left

    def _parse_mul(self) -> Any:
        left = self._parse_unary()
        while self.peek()[0] == "OP" and self.peek()[1] in ("*", "/", "//", "%"):
            op = self.eat()[1]
            left = ("bin", op, left, self._parse_unary())
        return left

    def _parse_unary(self) -> Any:
        t, v = self.peek()
        if (t == "KW" and v == "not") or (t == "OP" and v in ("-", "#")):
            self.eat()
            return ("un", v, self._parse_unary())
        return self._parse_pow()

    def _parse_pow(self) -> Any:
        left = self._parse_primary_or_suffix()
        if self.match_op("^"):
            return ("bin", "^", left, self._parse_unary())
        return left

    def _parse_primary_or_suffix(self) -> Any:
        t, v = self.peek()
        if t == "NUM":
            self.eat()
            return ("lit", v)
        if t == "STR":
            self.eat()
            return ("lit", v)
        if t == "KW":
            if v == "nil":
                self.eat()
                return ("lit", None)
            if v == "true":
                self.eat()
                return ("lit", True)
            if v == "false":
                self.eat()
                return ("lit", False)
            if v == "function":
                self.eat()
                params, vararg, body = self._parse_func_body()
                return ("func", params, vararg, body)
            if v == "if":
                # Luau if-then-else expression
                self.eat()
                cond = self.parse_expr()
                self.expect_kw("then")
                tval = self.parse_expr()
                branches = [(cond, tval)]
                while self.match_kw("elseif"):
                    ec = self.parse_expr()
                    self.expect_kw("then")
                    ev = self.parse_expr()
                    branches.append((ec, ev))
                self.expect_kw("else")
                fval = self.parse_expr()
                return ("if_expr", branches, fval)
        if t == "OP" and v == "...":
            self.eat()
            return ("vararg",)
        if t == "OP" and v == "{":
            return self._parse_table()
        return self._parse_suffixed_expr()

    def _parse_suffixed_expr(self) -> Any:
        t, v = self.peek()
        if t == "OP" and v == "(":
            self.eat()
            node: Any = self.parse_expr()
            self.expect_op(")")
        elif t == "ID":
            self.eat()
            node = ("var", v)
        else:
            raise _LuauSyntaxError(f"unexpected token in expression: {(t, v)}")

        while True:
            nt, nv = self.peek()
            if nt == "OP" and nv == ".":
                self.eat()
                field = self._expect_id()
                node = ("index", node, ("lit", field))
            elif nt == "OP" and nv == "[":
                self.eat()
                key = self.parse_expr()
                self.expect_op("]")
                node = ("index", node, key)
            elif nt == "OP" and nv == ":":
                self.eat()
                mname = self._expect_id()
                args = self._parse_call_args()
                node = ("method_call", node, mname, args)
            elif nt == "OP" and nv == "(":
                args = self._parse_call_args()
                node = ("call", node, args)
            elif nt == "OP" and nv == "{":
                node = ("call", node, [self._parse_table()])
            elif nt == "STR":
                self.eat()
                node = ("call", node, [("lit", nv)])
            else:
                break
        return node

    def _parse_call_args(self) -> list[Any]:
        self.expect_op("(")
        args: list[Any] = []
        if not self.match_op(")"):
            args = self._parse_expr_list()
            self.expect_op(")")
        return args

    def _parse_table(self) -> Any:
        self.expect_op("{")
        fields: list[tuple[Any, Any]] = []
        while not self.match_op("}"):
            if self.match_op("["):
                k = self.parse_expr()
                self.expect_op("]")
                self.expect_op("=")
                v = self.parse_expr()
                fields.append((k, v))
            elif self.peek()[0] == "ID" and self.peek(1) == ("OP", "="):
                k = self.eat()[1]
                self.eat()
                v = self.parse_expr()
                fields.append((("lit", k), v))
            else:
                v = self.parse_expr()
                fields.append((None, v))
            if not (self.match_op(",") or self.match_op(";")):
                self.expect_op("}")
                break
        return ("table", fields)


# ---------------------------------------------------------------------------
# Luau Interpreter with Parent-Linked Lexical Scoping
# ---------------------------------------------------------------------------

def _is_truthy(val: Any) -> bool:
    return val is not None and val is not False


def _scope_get(env: dict[str, Any], name: str) -> Any:
    cur: dict[str, Any] | None = env
    while cur is not None:
        if name in cur and name != "__parent__":
            return cur[name]
        cur = cur.get("__parent__")
    return None


def _scope_set(env: dict[str, Any], name: str, val: Any) -> None:
    cur: dict[str, Any] | None = env
    root = env
    while cur is not None:
        if name in cur and name != "__parent__":
            cur[name] = val
            return
        root = cur
        cur = cur.get("__parent__")
    root[name] = val


def _safe_num(val: Any) -> float:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    if isinstance(val, str):
        try:
            return float(val)
        except ValueError:
            return math.nan
    return math.nan


def _lua_str(val: Any) -> str:
    if val is None:
        return "nil"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, float):
        if math.isfinite(val) and val.is_integer():
            return str(int(val))
        return str(val)
    return str(val)


def _safe_div(a: float, b: float) -> float:
    if b == 0.0:
        if a == 0.0:
            return math.nan
        return math.inf if a > 0.0 else -math.inf
    return a / b


def _safe_idiv(a: float, b: float) -> float:
    if b == 0.0:
        return math.nan
    return math.floor(a / b)


def _safe_mod(a: float, b: float) -> float:
    if b == 0.0:
        return math.nan
    return a - math.floor(a / b) * b


def _safe_pow(a: float, b: float) -> float:
    try:
        r = a ** b
        if isinstance(r, complex):
            return math.nan
        return float(r)
    except (OverflowError, ZeroDivisionError, ValueError):
        return math.nan


def _safe_sqrt(x: float) -> float:
    if math.isnan(x) or x < 0.0:
        return math.nan
    return math.sqrt(x)


def _safe_log(x: float, base: float | None = None) -> float:
    if math.isnan(x) or x < 0.0:
        return math.nan
    if x == 0.0:
        if base is None:
            return -math.inf
        if math.isnan(base) or base <= 0.0 or base == 1.0:
            return math.nan
        return -math.inf if base > 1.0 else math.inf
    if base is None:
        return math.log(x)
    if math.isnan(base) or base <= 0.0 or base == 1.0:
        return math.nan
    try:
        return math.log(x, base)
    except (ValueError, ZeroDivisionError, OverflowError):
        return math.nan


def _safe_exp(x: float) -> float:
    try:
        return math.exp(x)
    except OverflowError:
        return math.inf if x > 0.0 else 0.0


def _safe_asin(x: float) -> float:
    if math.isnan(x) or x < -1.0 or x > 1.0:
        return math.nan
    return math.asin(x)


def _safe_acos(x: float) -> float:
    if math.isnan(x) or x < -1.0 or x > 1.0:
        return math.nan
    return math.acos(x)


def _make_global_env() -> dict[str, Any]:
    math_tbl = _LuaTable()
    math_tbl.data = {
        "pi": math.pi,
        "huge": math.inf,
        "abs": lambda x: abs(_safe_num(x)),
        "sin": lambda x: math.sin(_safe_num(x)),
        "cos": lambda x: math.cos(_safe_num(x)),
        "tan": lambda x: math.tan(_safe_num(x)),
        "asin": lambda x: _safe_asin(_safe_num(x)),
        "acos": lambda x: _safe_acos(_safe_num(x)),
        "rad": lambda x: math.radians(_safe_num(x)),
        "deg": lambda x: math.degrees(_safe_num(x)),
        "floor": lambda x: math.floor(_safe_num(x)),
        "ceil": lambda x: math.ceil(_safe_num(x)),
        "sqrt": lambda x: _safe_sqrt(_safe_num(x)),
        "min": lambda *args: min(_safe_num(a) for a in args) if args else math.inf,
        "max": lambda *args: max(_safe_num(a) for a in args) if args else -math.inf,
        "atan2": lambda y, x: math.atan2(_safe_num(y), _safe_num(x)),
        "round": lambda x: round(_safe_num(x)),
        "clamp": lambda x, lo, hi: max(_safe_num(lo), min(_safe_num(hi), _safe_num(x))),
        "fmod": lambda x, y: math.fmod(_safe_num(x), _safe_num(y)) if _safe_num(y) != 0 else math.nan,
        "exp": lambda x: _safe_exp(_safe_num(x)),
        "log": lambda x, b=None: _safe_log(_safe_num(x), None if b is None else _safe_num(b)),
        "pow": lambda x, y: _safe_pow(_safe_num(x), _safe_num(y)),
    }

    def _tbl_insert(*args: Any) -> None:
        if len(args) < 2 or not isinstance(args[0], _LuaTable):
            return
        t = args[0]
        n = t.length()
        if len(args) == 2:
            t.set(n + 1, args[1])
        else:
            pos = int(_safe_num(args[1]))
            val = args[2]
            for idx in range(n, pos - 1, -1):
                t.set(idx + 1, t.get(idx))
            t.set(pos, val)

    def _tbl_remove(*args: Any) -> Any:
        if not args or not isinstance(args[0], _LuaTable):
            return None
        t = args[0]
        n = t.length()
        if n == 0:
            return None
        pos = int(_safe_num(args[1])) if len(args) >= 2 else n
        val = t.get(pos)
        for idx in range(pos, n):
            t.set(idx, t.get(idx + 1))
        t.set(n, None)
        return val

    def _tbl_concat(*args: Any) -> str:
        if not args or not isinstance(args[0], _LuaTable):
            return ""
        sep = _lua_str(args[1]) if len(args) >= 2 and args[1] is not None else ""
        return sep.join(_lua_str(x) for x in args[0].to_list())

    def _tbl_clone(t: Any) -> Any:
        if not isinstance(t, _LuaTable):
            return None
        nt = _LuaTable()
        nt.data = dict(t.data)
        return nt

    def _tbl_clear(t: Any) -> None:
        if isinstance(t, _LuaTable):
            t.data.clear()

    def _tbl_create(n: Any, v: Any = None) -> _LuaTable:
        nt = _LuaTable()
        cnt = int(_safe_num(n))
        if v is not None:
            for idx in range(1, max(0, cnt) + 1):
                nt.data[idx] = v
        return nt

    table_tbl = _LuaTable()
    table_tbl.data = {
        "insert": _tbl_insert,
        "remove": _tbl_remove,
        "concat": _tbl_concat,
        "clone": _tbl_clone,
        "clear": _tbl_clear,
        "create": _tbl_create,
    }

    string_tbl = _LuaTable()
    string_tbl.data = {
        "len": lambda s: float(len(_lua_str(s))),
        "lower": lambda s: _lua_str(s).lower(),
        "upper": lambda s: _lua_str(s).upper(),
        "sub": lambda s, i, j=None: _lua_str(s)[int(_safe_num(i)) - 1 : (int(_safe_num(j)) if j is not None else None)],
        "rep": lambda s, n: _lua_str(s) * max(0, int(_safe_num(n))),
        "format": lambda fmt, *a: _lua_str(fmt) % tuple(a) if a else _lua_str(fmt),
    }

    def _ipairs(t: Any) -> tuple[str, list[tuple[int, Any]]]:
        if not isinstance(t, _LuaTable):
            return ("__iter__", [])
        res: list[tuple[int, Any]] = []
        i = 1
        while i in t.data:
            res.append((i, t.data[i]))
            i += 1
        return ("__iter__", res)

    def _pairs(t: Any) -> tuple[str, list[tuple[Any, Any]]]:
        if not isinstance(t, _LuaTable):
            return ("__iter__", [])
        return ("__iter__", list(t.data.items()))

    def _lua_type(v: Any) -> str:
        if v is None:
            return "nil"
        if isinstance(v, bool):
            return "boolean"
        if isinstance(v, (int, float)):
            return "number"
        if isinstance(v, str):
            return "string"
        if isinstance(v, _LuaTable):
            return "table"
        if isinstance(v, _LuaFunction) or callable(v):
            return "function"
        return "userdata"

    return {
        "math": math_tbl,
        "table": table_tbl,
        "string": string_tbl,
        "ipairs": _ipairs,
        "pairs": _pairs,
        "type": _lua_type,
        "tostring": _lua_str,
        "tonumber": lambda x: _safe_num(x) if math.isfinite(_safe_num(x)) else None,
        "unpack": lambda t: t.to_list() if isinstance(t, _LuaTable) else [],
        "select": lambda idx, *a: len(a) if idx == "#" else a[int(_safe_num(idx)) - 1],
    }


def _call_lua(fn: Any, args: list[Any], steps: list[int]) -> list[Any]:
    if isinstance(fn, _LuaFunction):
        child: dict[str, Any] = {"__parent__": fn.env}
        for i, p in enumerate(fn.params):
            child[p] = args[i] if i < len(args) else None
        if fn.vararg:
            child["..."] = args[len(fn.params):]
        try:
            _exec_block(fn.body, child, steps)
            return []
        except _ReturnSignal as sig:
            return sig.vals
    if callable(fn):
        res = fn(*args)
        if res is None:
            return []
        if isinstance(res, list):
            return res
        return [res]
    return []


def _eval_expr(node: Any, env: dict[str, Any], steps: list[int]) -> Any:
    vals = _eval_multi(node, env, steps)
    return vals[0] if vals else None


def _eval_multi(node: Any, env: dict[str, Any], steps: list[int]) -> list[Any]:
    kind = node[0]
    if kind == "lit":
        return [node[1]]
    if kind == "var":
        return [_scope_get(env, node[1])]
    if kind == "vararg":
        va = _scope_get(env, "...")
        return list(va) if isinstance(va, list) else []
    if kind == "func":
        return [_LuaFunction(node[1], node[2], node[3], env)]
    if kind == "table":
        tbl = _LuaTable()
        arr_idx = 1
        fields = node[1]
        for fk, fv in fields:
            if fk is None:
                # Last field multi-return expansion
                if fv is fields[-1][1]:
                    for mv in _eval_multi(fv, env, steps):
                        tbl.set(arr_idx, mv)
                        arr_idx += 1
                else:
                    tbl.set(arr_idx, _eval_expr(fv, env, steps))
                    arr_idx += 1
            else:
                key = _eval_expr(fk, env, steps)
                val = _eval_expr(fv, env, steps)
                tbl.set(key, val)
        return [tbl]
    if kind == "index":
        obj = _eval_expr(node[1], env, steps)
        key = _eval_expr(node[2], env, steps)
        if isinstance(obj, _LuaTable):
            if isinstance(key, float) and math.isfinite(key) and key.is_integer():
                key = int(key)
            return [obj.get(key)]
        return [None]
    if kind == "call":
        fn = _eval_expr(node[1], env, steps)
        raw_args = node[2]
        args: list[Any] = []
        for idx, a in enumerate(raw_args):
            if idx == len(raw_args) - 1:
                args.extend(_eval_multi(a, env, steps))
            else:
                args.append(_eval_expr(a, env, steps))
        return _call_lua(fn, args, steps)
    if kind == "method_call":
        obj = _eval_expr(node[1], env, steps)
        mname = node[2]
        raw_args = node[3]
        args = [obj]
        for idx, a in enumerate(raw_args):
            if idx == len(raw_args) - 1:
                args.extend(_eval_multi(a, env, steps))
            else:
                args.append(_eval_expr(a, env, steps))
        if isinstance(obj, _LuaTable):
            fn = obj.get(mname)
            return _call_lua(fn, args, steps)
        return []
    if kind == "un":
        op = node[1]
        val = _eval_expr(node[2], env, steps)
        if op == "not":
            return [not _is_truthy(val)]
        if op == "-":
            return [-_safe_num(val)]
        if op == "#":
            if isinstance(val, _LuaTable):
                return [float(val.length())]
            if isinstance(val, str):
                return [float(len(val))]
            return [0.0]
    if kind == "bin":
        op = node[1]
        if op == "and":
            lv = _eval_expr(node[2], env, steps)
            return [_eval_expr(node[3], env, steps) if _is_truthy(lv) else lv]
        if op == "or":
            lv = _eval_expr(node[2], env, steps)
            return [lv if _is_truthy(lv) else _eval_expr(node[3], env, steps)]
        lv = _eval_expr(node[2], env, steps)
        rv = _eval_expr(node[3], env, steps)
        if op == "..":
            return [_lua_str(lv) + _lua_str(rv)]
        if op == "==":
            return [lv == rv]
        if op == "~=":
            return [lv != rv]
        a = _safe_num(lv)
        b = _safe_num(rv)
        if op == "<":
            return [a < b if (isinstance(lv, (int, float)) and isinstance(rv, (int, float))) else _lua_str(lv) < _lua_str(rv)]
        if op == "<=":
            return [a <= b if (isinstance(lv, (int, float)) and isinstance(rv, (int, float))) else _lua_str(lv) <= _lua_str(rv)]
        if op == ">":
            return [a > b if (isinstance(lv, (int, float)) and isinstance(rv, (int, float))) else _lua_str(lv) > _lua_str(rv)]
        if op == ">=":
            return [a >= b if (isinstance(lv, (int, float)) and isinstance(rv, (int, float))) else _lua_str(lv) >= _lua_str(rv)]
        if op == "+":
            return [a + b]
        if op == "-":
            return [a - b]
        if op == "*":
            return [a * b]
        if op == "/":
            return [_safe_div(a, b)]
        if op == "//":
            return [_safe_idiv(a, b)]
        if op == "%":
            return [_safe_mod(a, b)]
        if op == "^":
            return [_safe_pow(a, b)]
    if kind == "if_expr":
        for cond, tval in node[1]:
            if _is_truthy(_eval_expr(cond, env, steps)):
                return [_eval_expr(tval, env, steps)]
        return [_eval_expr(node[2], env, steps)]
    return [None]


def _assign_target(target: Any, val: Any, env: dict[str, Any], steps: list[int]) -> None:
    if target[0] == "var":
        _scope_set(env, target[1], val)
    elif target[0] == "index":
        obj = _eval_expr(target[1], env, steps)
        key = _eval_expr(target[2], env, steps)
        if isinstance(obj, _LuaTable):
            if isinstance(key, float) and math.isfinite(key) and key.is_integer():
                key = int(key)
            obj.set(key, val)


def _exec_block(stmts: list[Any], env: dict[str, Any], steps: list[int]) -> None:
    for stmt in stmts:
        steps[0] += 1
        if steps[0] > 2_000_000:
            raise _LuauSyntaxError("execution step limit exceeded")
        kind = stmt[0]
        if kind == "local":
            names, exprs = stmt[1], stmt[2]
            vals: list[Any] = []
            for idx, e in enumerate(exprs):
                if idx == len(exprs) - 1:
                    vals.extend(_eval_multi(e, env, steps))
                else:
                    vals.append(_eval_expr(e, env, steps))
            for i, name in enumerate(names):
                env[name] = vals[i] if i < len(vals) else None
        elif kind == "local_func":
            name, params, vararg, body = stmt[1], stmt[2], stmt[3], stmt[4]
            env[name] = _LuaFunction(params, vararg, body, env)
        elif kind == "func_def":
            parts, params, vararg, body = stmt[1], stmt[2], stmt[3], stmt[4]
            fn = _LuaFunction(params, vararg, body, env)
            if len(parts) == 1:
                _scope_set(env, parts[0], fn)
            else:
                obj = _scope_get(env, parts[0])
                for p in parts[1:-1]:
                    if isinstance(obj, _LuaTable):
                        obj = obj.get(p)
                    else:
                        obj = None
                        break
                if isinstance(obj, _LuaTable):
                    obj.set(parts[-1], fn)
        elif kind == "assign":
            targets, exprs = stmt[1], stmt[2]
            vals = []
            for idx, e in enumerate(exprs):
                if idx == len(exprs) - 1:
                    vals.extend(_eval_multi(e, env, steps))
                else:
                    vals.append(_eval_expr(e, env, steps))
            for i, tgt in enumerate(targets):
                _assign_target(tgt, vals[i] if i < len(vals) else None, env, steps)
        elif kind == "compound_assign":
            tgt, op, rhs = stmt[1], stmt[2], stmt[3]
            cur = _eval_expr(tgt, env, steps)
            rv = _eval_expr(rhs, env, steps)
            if op == "..=":
                new_v: Any = _lua_str(cur) + _lua_str(rv)
            else:
                a, b = _safe_num(cur), _safe_num(rv)
                if op == "+=":
                    new_v = a + b
                elif op == "-=":
                    new_v = a - b
                elif op == "*=":
                    new_v = a * b
                elif op == "/=":
                    new_v = _safe_div(a, b)
                elif op == "%=":
                    new_v = _safe_mod(a, b)
                elif op == "^=":
                    new_v = _safe_pow(a, b)
                else:
                    new_v = a
            _assign_target(tgt, new_v, env, steps)
        elif kind == "expr_stmt":
            _eval_multi(stmt[1], env, steps)
        elif kind == "return":
            vals = []
            exprs = stmt[1]
            for idx, e in enumerate(exprs):
                if idx == len(exprs) - 1:
                    vals.extend(_eval_multi(e, env, steps))
                else:
                    vals.append(_eval_expr(e, env, steps))
            raise _ReturnSignal(vals)
        elif kind == "break":
            raise _BreakSignal()
        elif kind == "continue":
            raise _ContinueSignal()
        elif kind == "do":
            child = {"__parent__": env}
            _exec_block(stmt[1], child, steps)
        elif kind == "if":
            matched = False
            for cond, body in stmt[1]:
                if _is_truthy(_eval_expr(cond, env, steps)):
                    _exec_block(body, {"__parent__": env}, steps)
                    matched = True
                    break
            if not matched and stmt[2] is not None:
                _exec_block(stmt[2], {"__parent__": env}, steps)
        elif kind == "while":
            cond, body = stmt[1], stmt[2]
            while _is_truthy(_eval_expr(cond, env, steps)):
                try:
                    _exec_block(body, {"__parent__": env}, steps)
                except _ContinueSignal:
                    continue
                except _BreakSignal:
                    break
        elif kind == "repeat":
            body, cond = stmt[1], stmt[2]
            while True:
                loop_env = {"__parent__": env}
                broke = False
                try:
                    _exec_block(body, loop_env, steps)
                except _ContinueSignal:
                    pass
                except _BreakSignal:
                    broke = True
                if broke or _is_truthy(_eval_expr(cond, loop_env, steps)):
                    break
        elif kind == "for_num":
            vname, start_e, stop_e, step_e, body = stmt[1], stmt[2], stmt[3], stmt[4], stmt[5]
            start_v = _safe_num(_eval_expr(start_e, env, steps))
            stop_v = _safe_num(_eval_expr(stop_e, env, steps))
            step_v = _safe_num(_eval_expr(step_e, env, steps))
            if step_v == 0.0 or not (math.isfinite(start_v) and math.isfinite(stop_v) and math.isfinite(step_v)):
                continue
            cur_v = start_v
            while (cur_v <= stop_v) if step_v > 0.0 else (cur_v >= stop_v):
                loop_env = {"__parent__": env, vname: cur_v}
                try:
                    _exec_block(body, loop_env, steps)
                except _ContinueSignal:
                    pass
                except _BreakSignal:
                    break
                cur_v += step_v
        elif kind == "for_in":
            names, iters, body = stmt[1], stmt[2], stmt[3]
            if not iters:
                continue
            it_res = _eval_expr(iters[0], env, steps)
            if isinstance(it_res, tuple) and len(it_res) == 2 and it_res[0] == "__iter__":
                it_res = it_res[1]
            if isinstance(it_res, list):
                for item in it_res:
                    loop_env = {"__parent__": env}
                    if isinstance(item, tuple):
                        for idx, nm in enumerate(names):
                            loop_env[nm] = item[idx] if idx < len(item) else None
                    else:
                        loop_env[names[0]] = item
                    try:
                        _exec_block(body, loop_env, steps)
                    except _ContinueSignal:
                        pass
                    except _BreakSignal:
                        break


def eval_luau_source(src: str) -> Any:
    tokens = _tokenize_luau(src)
    parser = _LuauParser(tokens)
    stmts = parser.parse_block(set())
    env = _make_global_env()
    steps = [0]
    try:
        _exec_block(stmts, env, steps)
        return None
    except _ReturnSignal as sig:
        return sig.vals[0] if sig.vals else None


# ---------------------------------------------------------------------------
# Oriented Block Faces & Luau Pack Auditing
# ---------------------------------------------------------------------------

def _euler_deg_matrix(rx_deg: float, ry_deg: float, rz_deg: float) -> tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]:
    rx, ry, rz = math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    # R = Ry * Rx * Rz (axes as columns -> basis vectors ux, uy, uz)
    r00 = cy * cz + sy * sx * sz
    r01 = -cy * sz + sy * sx * cz
    r02 = sy * cx
    r10 = cx * sz
    r11 = cx * cz
    r12 = -sx
    r20 = -sy * cz + cy * sx * sz
    r21 = sy * sz + cy * sx * cz
    r22 = cy * cx
    return (r00, r10, r20), (r01, r11, r21), (r02, r12, r22)


def _block_faces(
    pos: tuple[float, float, float],
    size: tuple[float, float, float],
    rot: tuple[float, float, float],
) -> list[tuple[
    tuple[float, float, float],  # center
    tuple[float, float, float],  # normal (canonicalized)
    tuple[float, float, float],  # u axis (unit)
    tuple[float, float, float],  # v axis (unit)
    float,                       # half u
    float,                       # half v
]]:
    px, py, pz = pos
    hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    ax, ay, az = _euler_deg_matrix(rot[0], rot[1], rot[2])
    axes = (
        (ax, hx, ay, hy, az, hz),
        (ay, hy, ax, hx, az, hz),
        (az, hz, ax, hx, ay, hy),
    )
    faces: list[Any] = []
    for n_ax, hn, u_ax, hu, v_ax, hv in axes:
        cn = _canonical_normal(n_ax[0], n_ax[1], n_ax[2])
        for sign in (-1.0, 1.0):
            fc = (
                px + sign * hn * n_ax[0],
                py + sign * hn * n_ax[1],
                pz + sign * hn * n_ax[2],
            )
            faces.append((fc, cn, u_ax, v_ax, hu, hv))
    return faces


def _face_quad_2d(
    fc: tuple[float, float, float],
    u_ax: tuple[float, float, float],
    v_ax: tuple[float, float, float],
    hu: float,
    hv: float,
    origin: tuple[float, float, float],
    pu_ax: tuple[float, float, float],
    pv_ax: tuple[float, float, float],
) -> list[tuple[float, float]]:
    ox, oy, oz = origin
    pux, puy, puz = pu_ax
    pvx, pvy, pvz = pv_ax
    pts: list[tuple[float, float]] = []
    for su, sv in ((-hu, -hv), (hu, -hv), (hu, hv), (-hu, hv)):
        wx = fc[0] + su * u_ax[0] + sv * v_ax[0] - ox
        wy = fc[1] + su * u_ax[1] + sv * v_ax[1] - oy
        wz = fc[2] + su * u_ax[2] + sv * v_ax[2] - oz
        pts.append((wx * pux + wy * puy + wz * puz, wx * pvx + wy * pvy + wz * pvz))
    # Ensure CCW
    if len(pts) >= 3:
        cross = (pts[1][0] - pts[0][0]) * (pts[2][1] - pts[0][1]) - (pts[1][1] - pts[0][1]) * (pts[2][0] - pts[0][0])
        if cross < 0.0:
            pts.reverse()
    return pts


def _clip_convex_poly_2d(
    subject: list[tuple[float, float]],
    clip: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    poly = subject
    m = len(clip)
    for k in range(m):
        p0 = clip[k]
        p1 = clip[(k + 1) % m]
        poly = _clip_edge(poly, p0[0], p0[1], p1[0], p1[1])
        if not poly:
            return []
    return poly


def _extract_vec3(tbl: Any, default: tuple[float, float, float]) -> tuple[float, float, float]:
    if not isinstance(tbl, _LuaTable):
        return default
    return (
        _safe_num(tbl.get(1, default[0])),
        _safe_num(tbl.get(2, default[1])),
        _safe_num(tbl.get(3, default[2])),
    )


def audit_luau_file(path: Path, eps: float) -> dict[str, Any]:
    result: dict[str, Any] = {
        "file": str(path),
        "presets_audited": 0,
        "parts_audited": 0,
        "oob_parts": 0,
        "non_positive_size_parts": 0,
        "zfight_pairs": 0,
        "zfight_samples": [],
        "parse_errors": [],
    }
    try:
        src = path.read_text(encoding="utf-8")
    except OSError as exc:
        result["parse_errors"].append(f"read error: {exc}")
        return result

    try:
        val = eval_luau_source(src)
    except Exception as exc:
        result["parse_errors"].append(f"luau parse/eval error: {exc}")
        return result

    if not isinstance(val, _LuaTable):
        result["parse_errors"].append("luau file did not return a table")
        return result

    presets: list[_LuaTable]
    if isinstance(val.get("parts"), _LuaTable):
        presets = [val]
    else:
        presets = [x for x in val.to_list() if isinstance(x, _LuaTable)]

    for preset in presets:
        result["presets_audited"] += 1
        pid = preset.get("id", "unknown")
        parts_tbl = preset.get("parts")
        if not isinstance(parts_tbl, _LuaTable):
            continue
        parts = [p for p in parts_tbl.to_list() if isinstance(p, _LuaTable)]
        block_faces_by_part: list[tuple[int, list[Any]]] = []

        for pi, part in enumerate(parts):
            result["parts_audited"] += 1
            px, py, pz = _extract_vec3(part.get("p"), (0.0, 0.0, 0.0))
            sx, sy, sz = _extract_vec3(part.get("sz"), (0.0, 0.0, 0.0))
            rx, ry, rz = _extract_vec3(part.get("r"), (0.0, 0.0, 0.0))
            shape = part.get("s")
            if shape is None:
                shape = "Block"

            # Check OOB and non-positive size INDEPENDENTLY
            pos_finite = math.isfinite(px) and math.isfinite(py) and math.isfinite(pz)
            if (not pos_finite) or abs(px) > OOB_X or abs(pz) > OOB_Z or py < OOB_Y_MIN or py > OOB_Y_MAX:
                result["oob_parts"] += 1

            sz_finite = math.isfinite(sx) and math.isfinite(sy) and math.isfinite(sz)
            if (not sz_finite) or sx <= 0.0 or sy <= 0.0 or sz <= 0.0:
                result["non_positive_size_parts"] += 1
                continue

            if shape == "Block" and pos_finite and math.isfinite(rx) and math.isfinite(ry) and math.isfinite(rz):
                block_faces_by_part.append((pi, _block_faces((px, py, pz), (sx, sy, sz), (rx, ry, rz))))

        # Compare faces between different Block parts in the same preset
        n_bp = len(block_faces_by_part)
        for i in range(n_bp):
            part_i, faces_i = block_faces_by_part[i]
            for j in range(i + 1, n_bp):
                part_j, faces_j = block_faces_by_part[j]
                if part_i == part_j:
                    continue
                for fc_a, n_a, ua, va, hua, hva in faces_i:
                    for fc_b, n_b, ub, vb, hub, hvb in faces_j:
                        if abs(n_a[0] * n_b[0] + n_a[1] * n_b[1] + n_a[2] * n_b[2]) < BLOCK_NORMAL_DOT_MIN:
                            continue
                        dist = abs(
                            (fc_b[0] - fc_a[0]) * n_a[0]
                            + (fc_b[1] - fc_a[1]) * n_a[1]
                            + (fc_b[2] - fc_a[2]) * n_a[2]
                        )
                        if dist > eps:
                            continue
                        qa = _face_quad_2d(fc_a, ua, va, hua, hva, fc_a, ua, va)
                        qb = _face_quad_2d(fc_b, ub, vb, hub, hvb, fc_a, ua, va)
                        poly = _clip_convex_poly_2d(qa, qb)
                        area = _poly_area(poly)
                        if area > EPS_BLOCK_OVERLAP_AREA:
                            result["zfight_pairs"] += 1
                            if len(result["zfight_samples"]) < 50:
                                result["zfight_samples"].append({
                                    "preset": str(pid),
                                    "part_a": part_i,
                                    "part_b": part_j,
                                    "area": round(area, 6),
                                })

    return result


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="GLB + Luau 3D Z-Fighting & Geometry Auditor")
    ap.add_argument("--glb-dir", type=str, default=None, help="Directory containing .glb files")
    ap.add_argument("--blocks-dir", type=str, default=None, help="Directory containing .luau block preset files")
    ap.add_argument("--eps", type=float, default=1e-3, help="Coplanarity epsilon (default: 1e-3)")
    ap.add_argument("--json", action="store_true", help="Output structured JSON to stdout")
    ap.add_argument("--strict", action="store_true", help="Exit 1 if any defect or missing directory is found")
    ap.add_argument("--skip-glb", action="store_true", help="Skip GLB audit")
    ap.add_argument("--skip-blocks", action="store_true", help="Skip Luau block audit")
    args = ap.parse_args(argv)

    eps = max(0.0, float(args.eps))
    glb_results: list[dict[str, Any]] = []
    block_results: list[dict[str, Any]] = []
    errors: list[str] = []

    if not args.skip_glb and args.glb_dir is not None:
        gdir = Path(args.glb_dir)
        if not gdir.is_dir():
            errors.append(f"missing glb-dir: {gdir}")
        else:
            for p in sorted(gdir.rglob("*.glb")):
                glb_results.append(audit_glb_file(p, eps))

    if not args.skip_blocks and args.blocks_dir is not None:
        bdir = Path(args.blocks_dir)
        if not bdir.is_dir():
            errors.append(f"missing blocks-dir: {bdir}")
        else:
            for p in sorted(bdir.rglob("*.luau")):
                block_results.append(audit_luau_file(p, eps))

    summary = {
        "glb_files": len(glb_results),
        "glb_nan_inf": sum(r["nan_inf_vertices"] for r in glb_results),
        "glb_degenerate": sum(r["degenerate_triangles"] for r in glb_results),
        "glb_zfight_pairs": sum(r["zfight_pairs"] for r in glb_results),
        "glb_out_of_range_indices": sum(r["out_of_range_indices"] for r in glb_results),
        "glb_parse_errors": sum(len(r["parse_errors"]) for r in glb_results),
        "luau_files": len(block_results),
        "luau_oob_parts": sum(r["oob_parts"] for r in block_results),
        "luau_non_positive_size_parts": sum(r["non_positive_size_parts"] for r in block_results),
        "luau_zfight_pairs": sum(r["zfight_pairs"] for r in block_results),
        "luau_parse_errors": sum(len(r["parse_errors"]) for r in block_results),
        "missing_dirs": len(errors),
    }

    has_defect = any(
        summary[k] > 0
        for k in (
            "glb_nan_inf",
            "glb_degenerate",
            "glb_zfight_pairs",
            "glb_out_of_range_indices",
            "glb_parse_errors",
            "luau_oob_parts",
            "luau_non_positive_size_parts",
            "luau_zfight_pairs",
            "luau_parse_errors",
            "missing_dirs",
        )
    )

    payload = {
        "summary": summary,
        "errors": errors,
        "glb": glb_results,
        "blocks": block_results,
    }

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"GLB: {summary['glb_files']} files | "
            f"zfight={summary['glb_zfight_pairs']} degen={summary['glb_degenerate']} "
            f"nan/inf={summary['glb_nan_inf']} parse_err={summary['glb_parse_errors']}"
        )
        print(
            f"Blocks: {summary['luau_files']} files | "
            f"zfight={summary['luau_zfight_pairs']} oob={summary['luau_oob_parts']} "
            f"non_pos={summary['luau_non_positive_size_parts']} parse_err={summary['luau_parse_errors']}"
        )
        if errors:
            for e in errors:
                print(f"ERROR: {e}", file=sys.stderr)

    return 1 if (args.strict and has_defect) else 0


if __name__ == "__main__":
    sys.exit(main())
