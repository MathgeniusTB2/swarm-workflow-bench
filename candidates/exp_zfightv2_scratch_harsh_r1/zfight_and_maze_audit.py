#!/usr/bin/env python3
"""Standalone pure-Python 3 GLB + Luau 3D Z-Fighting & Geometry Auditor.

Stdlib only. Zero subprocess/os.system calls. Zero third-party dependencies.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

GLB_MAGIC = b"glTF"
GLB_VERSION = 2
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942

COMP_BYTE = 5120
COMP_UBYTE = 5121
COMP_SHORT = 5122
COMP_USHORT = 5123
COMP_UINT = 5125
COMP_FLOAT = 5126

INDEX_FORMATS: Dict[int, Tuple[int, str]] = {
    COMP_UBYTE: (1, "B"),
    COMP_USHORT: (2, "H"),
    COMP_UINT: (4, "I"),
}

MAX_HIERARCHY_VISITS = 50000
MAX_LUAU_STEPS = 2_000_000
DEGEN_AREA_EPS = 1e-9
BLOCK_FACE_AREA_EPS = 1e-4
COS_COPLANAR_MAX_ANGLE = math.cos(math.radians(2.0))  # ~0.99939
MIN_VALID_EPS = 1e-300

SHAPE_ALIAS_KEYS = (
    "shape", "Shape", "sh", "Sh", "kind", "Kind",
    "type", "Type", "class", "Class", "t", "T",
    "k", "K", "partType", "PartType", "part_type",
    "shp", "Shp", "form", "Form", "geom", "Geom",
    "shapeType", "ShapeType",
)
POS_ALIAS_KEYS = ("p", "pos", "position", "Position", "c", "center", "Center")
SIZE_ALIAS_KEYS = ("sz", "size", "Size", "s", "S")
ROT_ALIAS_KEYS = ("r", "rot", "rotation", "Rotation")


# ---------------------------------------------------------------------------
# Numeric & Validation Helpers
# ---------------------------------------------------------------------------

def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_strict_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _safe_hypot3(x: float, y: float, z: float) -> float:
    ax = abs(x)
    ay = abs(y)
    az = abs(z)
    m = ax if ax >= ay else ay
    if az > m:
        m = az
    if m == 0.0:
        return 0.0
    if not math.isfinite(m):
        return float("inf")
    sx = x / m
    sy = y / m
    sz = z / m
    return m * math.sqrt(sx * sx + sy * sy + sz * sz)


def _safe_normalize3(x: float, y: float, z: float) -> Optional[Tuple[float, float, float]]:
    ax = abs(x)
    ay = abs(y)
    az = abs(z)
    m = ax if ax >= ay else ay
    if az > m:
        m = az
    if m == 0.0 or not math.isfinite(m):
        return None
    sx = x / m
    sy = y / m
    sz = z / m
    ln = math.sqrt(sx * sx + sy * sy + sz * sz)
    if ln == 0.0 or not math.isfinite(ln):
        return None
    return (sx / ln, sy / ln, sz / ln)


def _safe_cross_scaled(
    e1x: float, e1y: float, e1z: float,
    e2x: float, e2y: float, e2z: float,
) -> Tuple[float, float, float, float]:
    """Compute cross(e1, e2) safely without OverflowError.

    Returns (nx, ny, nz, area) where (nx, ny, nz) is unit normal (or 0,0,0 if invalid),
    and area is the triangle area (0.5 * |e1 x e2|).
    """
    m1 = max(abs(e1x), abs(e1y), abs(e1z))
    m2 = max(abs(e2x), abs(e2y), abs(e2z))
    if m1 == 0.0 or m2 == 0.0 or not (math.isfinite(m1) and math.isfinite(m2)):
        return (0.0, 0.0, 0.0, 0.0)
    s1x = e1x / m1
    s1y = e1y / m1
    s1z = e1z / m1
    s2x = e2x / m2
    s2y = e2y / m2
    s2z = e2z / m2
    cx = s1y * s2z - s1z * s2y
    cy = s1z * s2x - s1x * s2z
    cz = s1x * s2y - s1y * s2x
    clen = math.sqrt(cx * cx + cy * cy + cz * cz)
    if clen == 0.0 or not math.isfinite(clen):
        return (0.0, 0.0, 0.0, 0.0)
    nx = cx / clen
    ny = cy / clen
    nz = cz / clen
    try:
        area = 0.5 * clen * m1 * m2
    except OverflowError:
        area = float("inf")
    return (nx, ny, nz, area)


def _safe_edge_diff(a: float, b: float) -> Tuple[float, float]:
    """Compute b - a without OverflowError for extreme opposite-sign finite floats.

    Returns (diff, scale) such that true value is diff * scale; scale is 1.0 unless overflow.
    """
    if (b > 0.0 and a < 0.0) or (b < 0.0 and a > 0.0):
        # Halve first to avoid OverflowError on ±1e308
        half = 0.5 * b - 0.5 * a
        if abs(half) <= 8.9e307:
            return (half * 2.0, 1.0)
        return (half, 2.0)
    return (b - a, 1.0)


def _safe_edge_vec(
    p0: Tuple[float, float, float],
    p1: Tuple[float, float, float],
) -> Tuple[float, float, float, float]:
    """Return (dx, dy, dz, scale) so true (p1 - p0) == (dx*scale, dy*scale, dz*scale)."""
    d0, s0 = _safe_edge_diff(p0[0], p1[0])
    d1, s1 = _safe_edge_diff(p0[1], p1[1])
    d2, s2 = _safe_edge_diff(p0[2], p1[2])
    if s0 == 1.0 and s1 == 1.0 and s2 == 1.0:
        return (d0, d1, d2, 1.0)
    return (0.5 * p1[0] - 0.5 * p0[0], 0.5 * p1[1] - 0.5 * p0[1], 0.5 * p1[2] - 0.5 * p0[2], 2.0)


def _safe_triangle_normal_and_area(
    v0: Tuple[float, float, float],
    v1: Tuple[float, float, float],
    v2: Tuple[float, float, float],
) -> Tuple[float, float, float, float]:
    """Compute unit normal and area safely even for extreme coords (±1e308, 1e200, 1e4/1e-13)."""
    e1x, e1y, e1z, s1 = _safe_edge_vec(v0, v1)
    e2x, e2y, e2z, s2 = _safe_edge_vec(v0, v2)
    nx, ny, nz, area = _safe_cross_scaled(e1x, e1y, e1z, e2x, e2y, e2z)
    if s1 != 1.0 or s2 != 1.0:
        if area > 0.0:
            try:
                area = area * s1 * s2
            except OverflowError:
                area = float("inf")
    return (nx, ny, nz, area)


def _safe_plane_dist(
    n: Tuple[float, float, float],
    a0: Tuple[float, float, float],
    p: Tuple[float, float, float],
) -> float:
    """Compute n . (p - a0) with fsum and overflow protection."""
    dx, sx = _safe_edge_diff(a0[0], p[0])
    dy, sy = _safe_edge_diff(a0[1], p[1])
    dz, sz = _safe_edge_diff(a0[2], p[2])
    if sx == 1.0 and sy == 1.0 and sz == 1.0:
        try:
            return math.fsum((n[0] * dx, n[1] * dy, n[2] * dz))
        except OverflowError:
            pass
    # Scaled by 0.5 to avoid OverflowError
    hx = 0.5 * p[0] - 0.5 * a0[0]
    hy = 0.5 * p[1] - 0.5 * a0[1]
    hz = 0.5 * p[2] - 0.5 * a0[2]
    val = math.fsum((n[0] * hx, n[1] * hy, n[2] * hz))
    try:
        return val * 2.0
    except OverflowError:
        return math.copysign(float("inf"), val)


# ---------------------------------------------------------------------------
# 2D Polygon Clipping (Sutherland-Hodgman)
# ---------------------------------------------------------------------------

def _poly_area_2d(poly: Sequence[Tuple[float, float]]) -> float:
    n = len(poly)
    if n < 3:
        return 0.0
    s = 0.0
    px, py = poly[0]
    for i in range(1, n - 1):
        ax = poly[i][0] - px
        ay = poly[i][1] - py
        bx = poly[i + 1][0] - px
        by = poly[i + 1][1] - py
        s += ax * by - ay * bx
    return 0.5 * abs(s)


def _clip_poly_halfplane_2d(
    poly: List[Tuple[float, float]],
    ox: float, oy: float,
    nx: float, ny: float,
) -> List[Tuple[float, float]]:
    """Clip polygon to half-plane (p - o) . n >= 0."""
    if not poly:
        return []
    out: List[Tuple[float, float]] = []
    m = len(poly)
    px, py = poly[m - 1]
    pd = math.fsum(((px - ox) * nx, (py - oy) * ny))
    p_in = pd >= 0.0
    for i in range(m):
        cx, cy = poly[i]
        cd = math.fsum(((cx - ox) * nx, (cy - oy) * ny))
        c_in = cd >= 0.0
        if c_in:
            if not p_in:
                denom = pd - cd
                if denom != 0.0:
                    t = pd / denom
                    out.append((px + t * (cx - px), py + t * (cy - py)))
            out.append((cx, cy))
        elif p_in:
            denom = pd - cd
            if denom != 0.0:
                t = pd / denom
                out.append((px + t * (cx - px), py + t * (cy - py)))
        px, py, pd, p_in = cx, cy, cd, c_in
    return out


def _triangle_edges_2d_local(
    tri: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
) -> Optional[List[Tuple[float, float, float, float]]]:
    """Return inward unit edge normals (ox, oy, nx, ny) for a 2D triangle."""
    p0, p1, p2 = tri
    signed = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
    if signed == 0.0:
        return None
    sgn = 1.0 if signed > 0.0 else -1.0
    edges: List[Tuple[float, float, float, float]] = []
    pts = (p0, p1, p2)
    for i in range(3):
        ax, ay = pts[i]
        bx, by = pts[(i + 1) % 3]
        ex = bx - ax
        ey = by - ay
        elen = math.hypot(ex, ey)
        if elen == 0.0 or not math.isfinite(elen):
            return None
        # CCW inward normal is (-ey, ex)
        nx = (-ey / elen) * sgn
        ny = (ex / elen) * sgn
        edges.append((ax, ay, nx, ny))
    return edges


def _clip_tri_2d_and_area(
    t1: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
    t2: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
) -> List[Tuple[float, float]]:
    """Clip 2D triangle t2 against t1 in a shifted local frame near t2.

    Returns clipped polygon vertices in the shifted frame (offset by t2[0]).
    """
    ox, oy = t2[0]
    lt1 = (
        (t1[0][0] - ox, t1[0][1] - oy),
        (t1[1][0] - ox, t1[1][1] - oy),
        (t1[2][0] - ox, t1[2][1] - oy),
    )
    lt2 = [
        (0.0, 0.0),
        (t2[1][0] - ox, t2[1][1] - oy),
        (t2[2][0] - ox, t2[2][1] - oy),
    ]
    # Check if lt1 is degenerate/huge precision issue — use safe inward edge normals
    e1x, s1x = _safe_edge_diff(t1[0][0], t1[1][0])
    e1y, s1y = _safe_edge_diff(t1[0][1], t1[1][1])
    e2x, s2x = _safe_edge_diff(t1[0][0], t1[2][0])
    e2y, s2y = _safe_edge_diff(t1[0][1], t1[2][1])
    # Compute orientation of t1 robustly
    m1 = max(abs(e1x), abs(e1y))
    m2 = max(abs(e2x), abs(e2y))
    if m1 == 0.0 or m2 == 0.0 or not (math.isfinite(m1) and math.isfinite(m2)):
        return []
    signed = (e1x / m1) * (e2y / m2) - (e1y / m1) * (e2x / m2)
    if signed == 0.0:
        return []
    sgn = 1.0 if signed > 0.0 else -1.0

    poly = lt2
    for i in range(3):
        a = t1[i]
        b = t1[(i + 1) % 3]
        ex, sx = _safe_edge_diff(a[0], b[0])
        ey, sy = _safe_edge_diff(a[1], b[1])
        if sx != 1.0 or sy != 1.0:
            ex = 0.5 * b[0] - 0.5 * a[0]
            ey = 0.5 * b[1] - 0.5 * a[1]
        elen = math.hypot(ex, ey)
        if elen == 0.0 or not math.isfinite(elen):
            return []
        nx = (-ey / elen) * sgn
        ny = (ex / elen) * sgn
        # Shift edge origin relative to t2[0]
        ea_ox, _ = _safe_edge_diff(ox, a[0])
        ea_oy, _ = _safe_edge_diff(oy, a[1])
        poly = _clip_poly_halfplane_2d(poly, ea_ox, ea_oy, nx, ny)
        if len(poly) < 3:
            return []
    return poly


def _clip_convex_poly_2d(
    subject: List[Tuple[float, float]],
    clip: List[Tuple[float, float]],
) -> List[Tuple[float, float]]:
    if len(subject) < 3 or len(clip) < 3:
        return []
    m = len(clip)
    signed = 0.0
    cx0, cy0 = clip[0]
    for i in range(1, m - 1):
        signed += (clip[i][0] - cx0) * (clip[i + 1][1] - cy0) - (clip[i][1] - cy0) * (clip[i + 1][0] - cx0)
    if abs(signed) <= 1e-18:
        return []
    sgn = 1.0 if signed > 0.0 else -1.0
    poly = list(subject)
    for i in range(m):
        ax, ay = clip[i]
        bx, by = clip[(i + 1) % m]
        ex = bx - ax
        ey = by - ay
        elen = math.hypot(ex, ey)
        if elen == 0.0:
            return []
        nx = (-ey / elen) * sgn
        ny = (ex / elen) * sgn
        poly = _clip_poly_halfplane_2d(poly, ax, ay, nx, ny)
        if len(poly) < 3:
            return []
    return poly


# ---------------------------------------------------------------------------
# Matrix / Transform Math
# ---------------------------------------------------------------------------

IDENTITY_MAT: Tuple[float, ...] = (
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
)


def _mat4_mul(a: Sequence[float], b: Sequence[float]) -> Tuple[float, ...]:
    """Multiply two column-major 4x4 matrices."""
    out = [0.0] * 16
    for col in range(4):
        c4 = col * 4
        b0 = b[c4]
        b1 = b[c4 + 1]
        b2 = b[c4 + 2]
        b3 = b[c4 + 3]
        out[c4] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3
        out[c4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3
        out[c4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3
        out[c4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3
    return tuple(out)


def _is_identity_mat(m: Sequence[float]) -> bool:
    return (
        m[0] == 1.0 and m[1] == 0.0 and m[2] == 0.0 and m[3] == 0.0
        and m[4] == 0.0 and m[5] == 1.0 and m[6] == 0.0 and m[7] == 0.0
        and m[8] == 0.0 and m[9] == 0.0 and m[10] == 1.0 and m[11] == 0.0
        and m[12] == 0.0 and m[13] == 0.0 and m[14] == 0.0 and m[15] == 1.0
    )


def _mat_is_finite(m: Sequence[float]) -> bool:
    for v in m:
        if not math.isfinite(v):
            return False
    return True


def _node_local_matrix(node: Dict[str, Any]) -> Tuple[Tuple[float, ...], bool]:
    """Return (col_major_mat4, is_valid_schema)."""
    if "matrix" in node:
        mat = node["matrix"]
        if not isinstance(mat, list) or len(mat) != 16:
            return (IDENTITY_MAT, False)
        if not all(_is_strict_num(v) for v in mat):
            return (IDENTITY_MAT, False)
        return (tuple(float(v) for v in mat), True)

    tx = ty = tz = 0.0
    if "translation" in node:
        tr = node["translation"]
        if not isinstance(tr, list) or len(tr) != 3 or not all(_is_strict_num(v) for v in tr):
            return (IDENTITY_MAT, False)
        tx, ty, tz = float(tr[0]), float(tr[1]), float(tr[2])

    qx = qy = qz = 0.0
    qw = 1.0
    if "rotation" in node:
        rot = node["rotation"]
        if not isinstance(rot, list) or len(rot) != 4 or not all(_is_strict_num(v) for v in rot):
            return (IDENTITY_MAT, False)
        qx, qy, qz, qw = float(rot[0]), float(rot[1]), float(rot[2]), float(rot[3])
        if math.isfinite(qx) and math.isfinite(qy) and math.isfinite(qz) and math.isfinite(qw):
            ql = _safe_hypot3(qx, qy, qz)
            # 4-vector norm
            m = max(abs(qx), abs(qy), abs(qz), abs(qw))
            if m > 0.0:
                sx, sy, sz, sw = qx / m, qy / m, qz / m, qw / m
                qn = math.sqrt(sx * sx + sy * sy + sz * sz + sw * sw)
                if qn > 0.0 and math.isfinite(qn):
                    qx, qy, qz, qw = sx / qn, sy / qn, sz / qn, sw / qn
                else:
                    qx = qy = qz = 0.0
                    qw = 1.0
            else:
                qx = qy = qz = 0.0
                qw = 1.0

    sx = sy = sz = 1.0
    if "scale" in node:
        sc = node["scale"]
        if not isinstance(sc, list) or len(sc) != 3 or not all(_is_strict_num(v) for v in sc):
            return (IDENTITY_MAT, False)
        sx, sy, sz = float(sc[0]), float(sc[1]), float(sc[2])

    xx = qx * qx
    yy = qy * qy
    zz = qz * qz
    xy = qx * qy
    xz = qx * qz
    yz = qy * qz
    wx = qw * qx
    wy = qw * qy
    wz = qw * qz

    m00 = (1.0 - 2.0 * (yy + zz)) * sx
    m01 = (2.0 * (xy + wz)) * sx
    m02 = (2.0 * (xz - wy)) * sx

    m10 = (2.0 * (xy - wz)) * sy
    m11 = (1.0 - 2.0 * (xx + zz)) * sy
    m12 = (2.0 * (yz + wx)) * sy

    m20 = (2.0 * (xz + wy)) * sz
    m21 = (2.0 * (yz - wx)) * sz
    m22 = (1.0 - 2.0 * (xx + yy)) * sz

    return (
        (
            m00, m01, m02, 0.0,
            m10, m11, m12, 0.0,
            m20, m21, m22, 0.0,
            tx, ty, tz, 1.0,
        ),
        True,
    )


def _transform_point(m: Sequence[float], x: float, y: float, z: float) -> Tuple[float, float, float]:
    try:
        rx = m[0] * x + m[4] * y + m[8] * z + m[12]
        ry = m[1] * x + m[5] * y + m[9] * z + m[13]
        rz = m[2] * x + m[6] * y + m[10] * z + m[14]
        return (rx, ry, rz)
    except OverflowError:
        return (float("inf"), float("inf"), float("inf"))


# ---------------------------------------------------------------------------
# GLB Z-Fighting Check (Fast O(N) Broadphase + Exact Precision)
# ---------------------------------------------------------------------------

def _check_pair_zfight(
    t1: Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float], float, float, float, float, float, float],
    t2: Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float], float, float, float, float, float, float],
    eps: float,
) -> bool:
    """Exact origin-invariant coplanar overlap check for two triangles.

    Each tuple: (v0, v1, v2, unit_normal, xmin, xmax, ymin, ymax, zmin, zmax).
    """
    # 3D AABB check with eps padding
    if t2[4] > t1[5] + eps or t1[4] > t2[5] + eps:
        return False
    if t2[6] > t1[7] + eps or t1[6] > t2[7] + eps:
        return False
    if t2[8] > t1[9] + eps or t1[8] > t2[9] + eps:
        return False

    n1 = t1[3]
    n2 = t2[3]
    dot = math.fsum((n1[0] * n2[0], n1[1] * n2[1], n1[2] * n2[2]))
    if abs(dot) < COS_COPLANAR_MAX_ANGLE:
        return False

    a0, a1, a2 = t1[0], t1[1], t1[2]
    b0, b1, b2 = t2[0], t2[1], t2[2]

    # Pick dominant projection axis of n1
    ax = abs(n1[0])
    ay = abs(n1[1])
    az = abs(n1[2])
    if ax >= ay and ax >= az:
        # Project to YZ
        p1 = ((a0[1], a0[2]), (a1[1], a1[2]), (a2[1], a2[2]))
        p2 = ((b0[1], b0[2]), (b1[1], b1[2]), (b2[1], b2[2]))
        axis = 0
    elif ay >= az:
        # Project to XZ
        p1 = ((a0[0], a0[2]), (a1[0], a1[2]), (a2[0], a2[2]))
        p2 = ((b0[0], b0[2]), (b1[0], b1[2]), (b2[0], b2[2]))
        axis = 1
    else:
        # Project to XY
        p1 = ((a0[0], a0[1]), (a1[0], a1[1]), (a2[0], a2[1]))
        p2 = ((b0[0], b0[1]), (b1[0], b1[1]), (b2[0], b2[1]))
        axis = 2

    # Choose the smaller triangle as subject (t2) for best precision when huge vs tiny
    sp1 = max(t1[5] - t1[4], t1[7] - t1[6], t1[9] - t1[8])
    sp2 = max(t2[5] - t2[4], t2[7] - t2[6], t2[9] - t2[8])
    if sp1 < sp2:
        t1, t2 = t2, t1
        n1, n2 = n2, n1
        a0, a1, a2 = t1[0], t1[1], t1[2]
        b0, b1, b2 = t2[0], t2[1], t2[2]
        p1, p2 = p2, p1

    # Clip smaller triangle p2 against larger triangle p1 (in p2[0]-shifted frame)
    poly = _clip_tri_2d_and_area(p1, p2)
    if len(poly) < 3:
        return False

    area = _poly_area_2d(poly)
    # Require positive overlap area (not just edge/corner touch)
    # Use small relative/absolute threshold
    if area <= 1e-12:
        return False

    # Check if all vertices of b are within eps of plane a (fast path for parallel)
    d0 = abs(_safe_plane_dist(n1, a0, b0))
    d1 = abs(_safe_plane_dist(n1, a0, b1))
    d2 = abs(_safe_plane_dist(n1, a0, b2))
    if d0 <= eps and d1 <= eps and d2 <= eps:
        return True

    # Also check reverse (a vertices to b plane) in case b is tiny and tilted slightly
    # Compute signed separation between plane A and plane B at each vertex of the overlap polygon!
    # Reconstruct 3D point on plane B from shifted 2D vertex (u, v) relative to b0
    nb = n2
    nb_dom = nb[axis]
    if abs(nb_dom) < 1e-12:
        return False

    # At overlap point p = b0 + (du, dv, dw) on plane B: nb . (du, dv, dw) = 0
    na_dom = n1[axis]
    if abs(na_dom) < 1e-12:
        return False
