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

    base_gap = _safe_plane_dist(n1, a0, b0)
    # Linear gradient of plane-A height minus plane-B height with respect to (u, v)
    if axis == 0:
        # u = y, v = z, dom = x
        # dx_B = -(nb1*du + nb2*dv) / nb0
        # gap(du, dv) = base_gap + n1[1]*du + n1[2]*dv + n1[0]*dx_B
        gu = n1[1] - n1[0] * (nb[1] / nb_dom)
        gv = n1[2] - n1[0] * (nb[2] / nb_dom)
    elif axis == 1:
        # u = x, v = z, dom = y
        gu = n1[0] - n1[1] * (nb[0] / nb_dom)
        gv = n1[2] - n1[1] * (nb[2] / nb_dom)
    else:
        # u = x, v = y, dom = z
        gu = n1[0] - n1[2] * (nb[0] / nb_dom)
        gv = n1[1] - n1[2] * (nb[1] / nb_dom)

    # Check if gap passes within [-eps, eps] inside the overlap polygon
    min_g = float("inf")
    max_g = float("-inf")
    for du, dv in poly:
        g = base_gap + gu * du + gv * dv
        if g < min_g:
            min_g = g
        if g > max_g:
            max_g = g
    if min_g > eps or max_g < -eps:
        return False
    # If the overlap region intersects |gap| <= eps, check if the strip has positive area
    return True


def _detect_zfight_in_scene(
    tris: List[Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float], float, float, float, float, float, float]],
    eps: float,
) -> int:
    """Fast broadphase Z-fighting detection for a single glTF scene."""
    n = len(tris)
    if n < 2:
        return 0

    band = 2.0 * eps
    if not math.isfinite(band) or band <= 0.0:
        band = max(eps, MIN_VALID_EPS)

    # Split into:
    # 1. Axis-aligned horizontal fast-path buckets (XZ, XY, YZ) for normal scale coords
    # 2. Huge triangles (span >= 1e6 or |coord| >= 1e9)
    # 3. Tilted / non-axis-aligned triangles
    xz_bands: Dict[int, List[int]] = {}
    xy_bands: Dict[int, List[int]] = {}
    yz_bands: Dict[int, List[int]] = {}
    huge_ids: List[int] = []
    tilted_ids: List[int] = []
    normal_small_ids: List[int] = []

    HUGE_SPAN = 1e6
    HUGE_COORD = 1e9

    def _safe_band(val: float) -> Optional[int]:
        try:
            q = val / band
            if not math.isfinite(q) or abs(q) > 1e15:
                return None
            return math.floor(q)
        except (OverflowError, ZeroDivisionError):
            return None

    for idx in range(n):
        t = tris[idx]
        nx, ny, nz = t[3]
        xmin, xmax, ymin, ymax, zmin, zmax = t[4], t[5], t[6], t[7], t[8], t[9]
        max_c = max(abs(xmin), abs(xmax), abs(ymin), abs(ymax), abs(zmin), abs(zmax))
        max_s = max(xmax - xmin, ymax - ymin, zmax - zmin)

        if max_c >= HUGE_COORD or max_s >= HUGE_SPAN or not math.isfinite(max_s):
            huge_ids.append(idx)
            continue

        normal_small_ids.append(idx)

        # Axis-aligned fast path (flat triangles within ~0.08 deg of axis plane)
        if abs(ny) >= 0.999999 and (ymax - ymin) <= band:
            b = _safe_band(0.5 * (ymin + ymax))
            if b is not None:
                lst = xz_bands.get(b)
                if lst is None:
                    xz_bands[b] = [idx]
                else:
                    lst.append(idx)
                continue
        if abs(nz) >= 0.999999 and (zmax - zmin) <= band:
            b = _safe_band(0.5 * (zmin + zmax))
            if b is not None:
                lst = xy_bands.get(b)
                if lst is None:
                    xy_bands[b] = [idx]
                else:
                    lst.append(idx)
                continue
        if abs(nx) >= 0.999999 and (xmax - xmin) <= band:
            b = _safe_band(0.5 * (xmin + xmax))
            if b is not None:
                lst = yz_bands.get(b)
                if lst is None:
                    yz_bands[b] = [idx]
                else:
                    lst.append(idx)
                continue

        tilted_ids.append(idx)

    seen_pairs: set = set()
    zfight_count = 0

    def _record_pair(i: int, j: int) -> None:
        nonlocal zfight_count
        if i == j:
            return
        key = (i, j) if i < j else (j, i)
        if key in seen_pairs:
            return
        if _check_pair_zfight(tris[i], tris[j], eps):
            seen_pairs.add(key)
            zfight_count += 1

    def _check_axis_bands(
        bands: Dict[int, List[int]],
        u_min_idx: int, u_max_idx: int,
        v_min_idx: int, v_max_idx: int,
    ) -> None:
        nonlocal zfight_count
        if not bands:
            return
        # Process each band with its adjacent band b+1 (prevents boundary misses)
        keys_sorted = sorted(bands.keys())
        for b in keys_sorted:
            ids = bands[b]
            m = len(ids)
            if m == 0:
                continue
            # Estimate good 2D grid cell size from median/sample span
            if m > 12:
                step = max(1, m // 64)
                spans = []
                for k in range(0, m, step):
                    tt = tris[ids[k]]
                    su = tt[u_max_idx] - tt[u_min_idx]
                    sv = tt[v_max_idx] - tt[v_min_idx]
                    spans.append(su if su > sv else sv)
                spans.sort()
                med = spans[len(spans) // 2]
                cell = max(med * 2.0, band, 1.0)
            else:
                cell = max(band, 1.0)

            inv_cell = 1.0 / cell
            grid: Dict[int, List[int]] = {}
            small: List[int] = []
            large: List[int] = []

            if m <= 32:
                # Direct 2D sweep-and-prune on small bucket
                ids_s = sorted(ids, key=lambda ii: tris[ii][u_min_idx])
                for a_pos in range(m):
                    ia = ids_s[a_pos]
                    ta = tris[ia]
                    a_umax = ta[u_max_idx] + eps
                    a_vmin = ta[v_min_idx] - eps
                    a_vmax = ta[v_max_idx] + eps
                    for b_pos in range(a_pos + 1, m):
                        ib = ids_s[b_pos]
                        tb = tris[ib]
                        if tb[u_min_idx] > a_umax:
                            break
                        if tb[v_min_idx] > a_vmax or tb[v_max_idx] < a_vmin:
                            continue
                        _record_pair(ia, ib)
            else:
                for ii in ids:
                    tt = tris[ii]
                    iu0 = math.floor(tt[u_min_idx] * inv_cell)
                    iu1 = math.floor(tt[u_max_idx] * inv_cell)
                    iv0 = math.floor(tt[v_min_idx] * inv_cell)
                    iv1 = math.floor(tt[v_max_idx] * inv_cell)
                    ncells = (iu1 - iu0 + 1) * (iv1 - iv0 + 1)
                    if ncells > 16:
                        large.append(ii)
                    else:
                        small.append(ii)
                        for iu in range(iu0, iu1 + 1):
                            hi = (iu & 0xFFFFFFFF) << 32
                            for iv in range(iv0, iv1 + 1):
                                ck = hi | (iv & 0xFFFFFFFF)
                                cl = grid.get(ck)
                                if cl is None:
                                    grid[ck] = [ii]
                                else:
                                    cl.append(ii)

                # Small vs small inside grid cells
                for cl in grid.values():
                    lc = len(cl)
                    if lc < 2:
                        continue
                    for p in range(lc):
                        ia = cl[p]
                        ta = tris[ia]
                        a_umin = ta[u_min_idx] - eps
                        a_umax = ta[u_max_idx] + eps
                        a_vmin = ta[v_min_idx] - eps
                        a_vmax = ta[v_max_idx] + eps
                        for q in range(p + 1, lc):
                            ib = cl[q]
                            if ia == ib:
                                continue
                            tb = tris[ib]
                            if tb[u_min_idx] > a_umax or tb[u_max_idx] < a_umin:
                                continue
                            if tb[v_min_idx] > a_vmax or tb[v_max_idx] < a_vmin:
                                continue
                            _record_pair(ia, ib)

                # Large vs large (sweep-and-prune)
                if len(large) >= 2:
                    large_s = sorted(large, key=lambda ii: tris[ii][u_min_idx])
                    ll = len(large_s)
                    for p in range(ll):
                        ia = large_s[p]
                        ta = tris[ia]
                        a_umax = ta[u_max_idx] + eps
                        a_vmin = ta[v_min_idx] - eps
                        a_vmax = ta[v_max_idx] + eps
                        for q in range(p + 1, ll):
                            ib = large_s[q]
                            tb = tris[ib]
                            if tb[u_min_idx] > a_umax:
                                break
                            if tb[v_min_idx] > a_vmax or tb[v_max_idx] < a_vmin:
                                continue
                            _record_pair(ia, ib)

                # Large vs small (sweep-and-prune, guarded by ia == ib)
                if large and small:
                    large_s = sorted(large, key=lambda ii: tris[ii][u_min_idx])
                    small_s = sorted(small, key=lambda ii: tris[ii][u_min_idx])
                    s_start = 0
                    ns = len(small_s)
                    for ia in large_s:
                        ta = tris[ia]
                        a_umin = ta[u_min_idx] - eps
                        a_umax = ta[u_max_idx] + eps
                        a_vmin = ta[v_min_idx] - eps
                        a_vmax = ta[v_max_idx] + eps
                        while s_start < ns and tris[small_s[s_start]][u_max_idx] < a_umin:
                            s_start += 1
                        q = s_start
                        while q < ns:
                            ib = small_s[q]
                            tb = tris[ib]
                            if tb[u_min_idx] > a_umax:
                                break
                            if ia != ib and tb[v_min_idx] <= a_vmax and tb[v_max_idx] >= a_vmin:
                                _record_pair(ia, ib)
                            q += 1

            # Cross-band check with b + 1 using sweep-and-prune
            adj = bands.get(b + 1)
            if adj:
                s1 = sorted(ids, key=lambda ii: tris[ii][u_min_idx])
                s2 = sorted(adj, key=lambda ii: tris[ii][u_min_idx])
                j_start = 0
                n2 = len(s2)
                for ia in s1:
                    ta = tris[ia]
                    a_umin = ta[u_min_idx] - eps
                    a_umax = ta[u_max_idx] + eps
                    a_vmin = ta[v_min_idx] - eps
                    a_vmax = ta[v_max_idx] + eps
                    while j_start < n2 and tris[s2[j_start]][u_max_idx] < a_umin:
                        j_start += 1
                    q = j_start
                    while q < n2:
                        ib = s2[q]
                        tb = tris[ib]
                        if tb[u_min_idx] > a_umax:
                            break
                        if ia != ib and tb[v_min_idx] <= a_vmax and tb[v_max_idx] >= a_vmin:
                            _record_pair(ia, ib)
                        q += 1

    # Indices into tuple: xmin=4, xmax=5, ymin=6, ymax=7, zmin=8, zmax=9
    _check_axis_bands(xz_bands, 4, 5, 8, 9)
    _check_axis_bands(xy_bands, 4, 5, 6, 7)
    _check_axis_bands(yz_bands, 6, 7, 8, 9)

    # Tilted triangles: 3D AABB sweep-and-prune across ALL tilted triangles (no >2000 skip!)
    if tilted_ids:
        # Also cross-check tilted triangles against near-axis-aligned flat triangles if they overlap
        # First tilted vs tilted
        tilted_s = sorted(tilted_ids, key=lambda ii: tris[ii][4])
        nt = len(tilted_s)
        for p in range(nt):
            ia = tilted_s[p]
            ta = tris[ia]
            a_xmax = ta[5] + eps
            a_ymin = ta[6] - eps
            a_ymax = ta[7] + eps
            a_zmin = ta[8] - eps
            a_zmax = ta[9] + eps
            for q in range(p + 1, nt):
                ib = tilted_s[q]
                tb = tris[ib]
                if tb[4] > a_xmax:
                    break
                if tb[6] > a_ymax or tb[7] < a_ymin:
                    continue
                if tb[8] > a_zmax or tb[9] < a_zmin:
                    continue
                _record_pair(ia, ib)

        # Cross-check tilted triangles that are within 2.5 deg of an axis plane against that axis pool
        near_xz = []
        near_xy = []
        near_yz = []
        for ii in tilted_ids:
            nx, ny, nz = tris[ii][3]
            if abs(ny) >= COS_COPLANAR_MAX_ANGLE:
                near_xz.append(ii)
            elif abs(nz) >= COS_COPLANAR_MAX_ANGLE:
                near_xy.append(ii)
            elif abs(nx) >= COS_COPLANAR_MAX_ANGLE:
                near_yz.append(ii)

        def _cross_tilted_axis(
            t_list: List[int],
            bands: Dict[int, List[int]],
            d_min_idx: int, d_max_idx: int,
        ) -> None:
            if not t_list or not bands:
                return
            for ia in t_list:
                ta = tris[ia]
                b0 = _safe_band(ta[d_min_idx] - eps)
                b1 = _safe_band(ta[d_max_idx] + eps)
                if b0 is None or b1 is None:
                    continue
                # Bound band scan only for safety if triangle is huge (already excluded)
                if b1 - b0 > 512:
                    # Fallback sweep-and-prune over all keys in bands
                    for ids_b in bands.values():
                        for ib in ids_b:
                            if ia != ib:
                                _record_pair(ia, ib)
                    continue
                for b in range(b0 - 1, b1 + 2):
                    ids_b = bands.get(b)
                    if not ids_b:
                        continue
                    for ib in ids_b:
                        if ia != ib:
                            _record_pair(ia, ib)

        _cross_tilted_axis(near_xz, xz_bands, 6, 7)
        _cross_tilted_axis(near_xy, xy_bands, 8, 9)
        _cross_tilted_axis(near_yz, yz_bands, 4, 5)

    # Huge triangles: 3D AABB sweep-and-prune against huge AND ALL normal/small (zero overhead if empty!)
    if huge_ids:
        # huge vs huge
        huge_s = sorted(huge_ids, key=lambda ii: tris[ii][4])
        nh = len(huge_s)
        for p in range(nh):
            ia = huge_s[p]
            ta = tris[ia]
            a_xmax = ta[5] + eps
            a_ymin = ta[6] - eps
            a_ymax = ta[7] + eps
            a_zmin = ta[8] - eps
            a_zmax = ta[9] + eps
            for q in range(p + 1, nh):
                ib = huge_s[q]
                tb = tris[ib]
                if tb[4] > a_xmax:
                    break
                if tb[6] > a_ymax or tb[7] < a_ymin:
                    continue
                if tb[8] > a_zmax or tb[9] < a_zmin:
                    continue
                _record_pair(ia, ib)

        # huge vs ALL normal/small with 3D AABB sweep-and-prune
        if normal_small_ids:
            ns_s = sorted(normal_small_ids, key=lambda ii: tris[ii][4])
            n_ns = len(ns_s)
            j_start = 0
            for ia in huge_s:
                ta = tris[ia]
                a_xmin = ta[4] - eps
                a_xmax = ta[5] + eps
                a_ymin = ta[6] - eps
                a_ymax = ta[7] + eps
                a_zmin = ta[8] - eps
                a_zmax = ta[9] + eps
                # Advance start pointer only if ta's xmin is strictly past previous
                k = j_start
                while k < n_ns and tris[ns_s[k]][5] < a_xmin:
                    k += 1
                j_start = k
                while k < n_ns:
                    ib = ns_s[k]
                    tb = tris[ib]
                    if tb[4] > a_xmax:
                        break
                    if tb[6] <= a_ymax and tb[7] >= a_ymin and tb[8] <= a_zmax and tb[9] >= a_zmin:
                        _record_pair(ia, ib)
                    k += 1

    return zfight_count


# ---------------------------------------------------------------------------
# GLB Binary / Schema Reader
# ---------------------------------------------------------------------------

def _get_buffer_view(
    gltf: Dict[str, Any],
    bin_data: bytes,
    bv_idx: Any,
    required_min_stride: int,
    stats: Dict[str, int],
) -> Optional[Tuple[int, int, int]]:
    """Validate bufferView and return (byte_offset, byte_length, byte_stride).

    Returns None and increments parse_errors or truncated_buffers on failure.
    """
    bvs = gltf.get("bufferViews")
    if not isinstance(bvs, list) or not _is_strict_int(bv_idx) or bv_idx < 0 or bv_idx >= len(bvs):
        stats["parse_errors"] += 1
        return None
    bv = bvs[bv_idx]
    if not isinstance(bv, dict):
        stats["parse_errors"] += 1
        return None

    buf_idx = bv.get("buffer", 0)
    if not _is_strict_int(buf_idx) or buf_idx != 0:
        stats["parse_errors"] += 1
        return None

    bv_offset = bv.get("byteOffset", 0)
    if not _is_strict_int(bv_offset) or bv_offset < 0:
        stats["parse_errors"] += 1
        return None

    bv_len = bv.get("byteLength")
    if not _is_strict_int(bv_len) or bv_len < 0:
        stats["parse_errors"] += 1
        return None

    stride = bv.get("byteStride")
    if stride is not None:
        if not _is_strict_int(stride) or stride < required_min_stride:
            stats["parse_errors"] += 1
            return None
    else:
        stride = 0

    if bv_offset + bv_len > len(bin_data):
        stats["truncated_buffers"] += 1
        return None

    return (bv_offset, bv_len, stride)


def _read_positions(
    gltf: Dict[str, Any],
    bin_data: bytes,
    acc_idx: Any,
    stats: Dict[str, int],
) -> Optional[List[Tuple[float, float, float]]]:
    accessors = gltf.get("accessors")
    if not isinstance(accessors, list) or not _is_strict_int(acc_idx) or acc_idx < 0 or acc_idx >= len(accessors):
        stats["parse_errors"] += 1
        return None
    acc = accessors[acc_idx]
    if not isinstance(acc, dict):
        stats["parse_errors"] += 1
        return None
    if acc.get("componentType") != COMP_FLOAT or acc.get("type") != "VEC3":
        stats["parse_errors"] += 1
        return None
    count = acc.get("count")
    if not _is_strict_int(count) or count < 0:
        stats["parse_errors"] += 1
        return None
    if count == 0:
        return []

    bv_idx = acc.get("bufferView")
    bv_info = _get_buffer_view(gltf, bin_data, bv_idx, 12, stats)
    if bv_info is None:
        return None
    bv_offset, bv_len, bv_stride = bv_info

    acc_offset = acc.get("byteOffset", 0)
    if not _is_strict_int(acc_offset) or acc_offset < 0:
        stats["parse_errors"] += 1
        return None

    elem_size = 12
    stride = bv_stride if bv_stride > 0 else elem_size
    needed_in_bv = acc_offset + (count - 1) * stride + elem_size
    if needed_in_bv > bv_len:
        stats["truncated_buffers"] += 1
        return None

    base = bv_offset + acc_offset
    if base + (count - 1) * stride + elem_size > len(bin_data):
        stats["truncated_buffers"] += 1
        return None

    if stride == elem_size:
        flat = struct.unpack_from(f"<{count * 3}f", bin_data, base)
        return [(flat[i], flat[i + 1], flat[i + 2]) for i in range(0, count * 3, 3)]

    unpack3 = struct.Struct("<3f").unpack_from
    return [unpack3(bin_data, base + i * stride) for i in range(count)]


def _read_indices(
    gltf: Dict[str, Any],
    bin_data: bytes,
    acc_idx: Any,
    stats: Dict[str, int],
) -> Optional[Sequence[int]]:
    accessors = gltf.get("accessors")
    if not isinstance(accessors, list) or not _is_strict_int(acc_idx) or acc_idx < 0 or acc_idx >= len(accessors):
        stats["parse_errors"] += 1
        return None
    acc = accessors[acc_idx]
    if not isinstance(acc, dict):
        stats["parse_errors"] += 1
        return None
    comp = acc.get("componentType")
    if comp not in INDEX_FORMATS or acc.get("type") != "SCALAR":
        stats["parse_errors"] += 1
        return None
    csz, fmt_char = INDEX_FORMATS[comp]
    count = acc.get("count")
    if not _is_strict_int(count) or count < 0:
        stats["parse_errors"] += 1
        return None
    if count == 0:
        return ()

    bv_idx = acc.get("bufferView")
    bv_info = _get_buffer_view(gltf, bin_data, bv_idx, csz, stats)
    if bv_info is None:
        return None
    bv_offset, bv_len, bv_stride = bv_info

    acc_offset = acc.get("byteOffset", 0)
    if not _is_strict_int(acc_offset) or acc_offset < 0:
        stats["parse_errors"] += 1
        return None

    stride = bv_stride if bv_stride > 0 else csz
    needed_in_bv = acc_offset + (count - 1) * stride + csz
    if needed_in_bv > bv_len:
        stats["truncated_buffers"] += 1
        return None

    base = bv_offset + acc_offset
    if base + (count - 1) * stride + csz > len(bin_data):
        stats["truncated_buffers"] += 1
        return None

    if stride == csz:
        return struct.unpack_from(f"<{count}{fmt_char}", bin_data, base)

    unpack1 = struct.Struct(f"<{fmt_char}").unpack_from
    return [unpack1(bin_data, base + i * stride)[0] for i in range(count)]


def _audit_glb_file(path: str, eps: float) -> Dict[str, Any]:
    stats: Dict[str, int] = {
        "files_checked": 1,
        "triangles_checked": 0,
        "zfight_pairs": 0,
        "degenerate_triangles": 0,
        "nan_inf_vertices": 0,
        "non_finite_transforms": 0,
        "truncated_buffers": 0,
        "out_of_range_indices": 0,
        "node_cycles": 0,
        "hierarchy_expansion_limit": 0,
        "parse_errors": 0,
    }
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except OSError:
        stats["parse_errors"] += 1
        return stats

    if len(data) < 12:
        stats["truncated_buffers"] += 1
        return stats

    magic, version, total_len = struct.unpack_from("<4sII", data, 0)
    if magic != GLB_MAGIC or version != GLB_VERSION:
        stats["parse_errors"] += 1
        return stats
    if total_len > len(data):
        stats["truncated_buffers"] += 1
        return stats

    offset = 12
    json_bytes: Optional[bytes] = None
    bin_bytes = b""
    while offset < total_len:
        if offset + 8 > total_len:
            stats["truncated_buffers"] += 1
            return stats
        clen, ctype = struct.unpack_from("<II", data, offset)
        offset += 8
        if offset + clen > total_len:
            stats["truncated_buffers"] += 1
            return stats
        chunk = data[offset:offset + clen]
        offset += clen
        if ctype == CHUNK_JSON:
            json_bytes = chunk
        elif ctype == CHUNK_BIN:
            bin_bytes = chunk

    if json_bytes is None:
        stats["parse_errors"] += 1
        return stats

    try:
        gltf = json.loads(json_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        stats["parse_errors"] += 1
        return stats

    if not isinstance(gltf, dict):
        stats["parse_errors"] += 1
        return stats

    # Validate top-level container types
    for key in ("nodes", "meshes", "accessors", "bufferViews", "scenes", "buffers"):
        if key in gltf and not isinstance(gltf[key], list):
            stats["parse_errors"] += 1
            return stats

    nodes = gltf.get("nodes") or []
    meshes = gltf.get("meshes") or []
    scenes = gltf.get("scenes")

    # Pre-parse mesh primitives
    parsed_meshes: Dict[int, List[Tuple[List[Tuple[float, float, float]], Sequence[int]]]] = {}
    for m_idx, mesh in enumerate(meshes):
        if not isinstance(mesh, dict):
            stats["parse_errors"] += 1
            continue
        prims = mesh.get("primitives")
        if prims is None:
            continue
        if not isinstance(prims, list):
            stats["parse_errors"] += 1
            continue
        prim_list: List[Tuple[List[Tuple[float, float, float]], Sequence[int]]] = []
        for prim in prims:
            if not isinstance(prim, dict):
                stats["parse_errors"] += 1
                continue
            mode = prim.get("mode", 4)
            if not _is_strict_int(mode):
                stats["parse_errors"] += 1
                continue
            if mode != 4:
                continue
            attrs = prim.get("attributes")
            if not isinstance(attrs, dict) or "POSITION" not in attrs:
                continue
            positions = _read_positions(gltf, bin_bytes, attrs["POSITION"], stats)
            if positions is None:
                continue
            if "indices" in prim:
                indices = _read_indices(gltf, bin_bytes, prim["indices"], stats)
                if indices is None:
                    continue
            else:
                indices = range(len(positions))
            prim_list.append((positions, indices))
        parsed_meshes[m_idx] = prim_list

    # Pure cycle detection across ALL nodes (even when scenes is absent or [])
    n_nodes = len(nodes)
    if n_nodes > 0:
        color = [0] * n_nodes  # 0=unvisited, 1=visiting, 2=done
        for root in range(n_nodes):
            if color[root] != 0:
                continue
            stack: List[Tuple[int, int]] = [(root, 0)]
            color[root] = 1
            while stack:
                u, ci = stack[-1]
                node = nodes[u]
                if not isinstance(node, dict):
                    stats["parse_errors"] += 1
                    color[u] = 2
                    stack.pop()
                    continue
                children = node.get("children")
                if children is None:
                    color[u] = 2
                    stack.pop()
                    continue
                if not isinstance(children, list):
                    stats["parse_errors"] += 1
                    color[u] = 2
                    stack.pop()
                    continue
                if ci < len(children):
                    stack[-1] = (u, ci + 1)
                    ch = children[ci]
                    if not _is_strict_int(ch) or ch < 0 or ch >= n_nodes:
                        stats["parse_errors"] += 1
                        continue
                    if color[ch] == 1:
                        stats["node_cycles"] += 1
                    elif color[ch] == 0:
                        color[ch] = 1
                        stack.append((ch, 0))
                else:
                    color[u] = 2
                    stack.pop()

    # Determine scenes to audit independently
    scene_roots_list: List[List[int]] = []
    if isinstance(scenes, list) and len(scenes) > 0:
        for sc in scenes:
            if not isinstance(sc, dict):
                stats["parse_errors"] += 1
                continue
            sc_nodes = sc.get("nodes")
            if sc_nodes is None:
                continue
            if not isinstance(sc_nodes, list):
                stats["parse_errors"] += 1
                continue
            roots = []
            for r in sc_nodes:
                if _is_strict_int(r) and 0 <= r < n_nodes:
                    roots.append(r)
                else:
                    stats["parse_errors"] += 1
            scene_roots_list.append(roots)
    elif n_nodes > 0 and scenes is None:
        # No scenes array: audit root nodes (nodes not referenced as children)
        child_set = set()
        for nd in nodes:
            if isinstance(nd, dict) and isinstance(nd.get("children"), list):
                for ch in nd["children"]:
                    if _is_strict_int(ch):
                        child_set.add(ch)
        roots = [i for i in range(n_nodes) if i not in child_set]
        if roots:
            scene_roots_list.append(roots)
    elif n_nodes == 0 and parsed_meshes:
        # No nodes at all: audit meshes directly using CLI eps
        seen_raw_nan = set()
        tris: List[Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float], float, float, float, float, float, float]] = []
        for m_idx, prim_list in parsed_meshes.items():
            for p_idx, (positions, indices) in enumerate(prim_list):
                nv = len(positions)
                finite_mask = [
                    math.isfinite(p[0]) and math.isfinite(p[1]) and math.isfinite(p[2])
                    for p in positions
                ]
                for vi, ok in enumerate(finite_mask):
                    if not ok:
                        key = (m_idx, p_idx, vi)
                        if key not in seen_raw_nan:
                            seen_raw_nan.add(key)
                            stats["nan_inf_vertices"] += 1
                ni = len(indices)
                for k in range(0, ni - 2, 3):
                    i0, i1, i2 = indices[k], indices[k + 1], indices[k + 2]
                    if i0 >= nv or i1 >= nv or i2 >= nv or i0 < 0 or i1 < 0 or i2 < 0:
                        stats["out_of_range_indices"] += 1
                        continue
                    stats["triangles_checked"] += 1
                    if not (finite_mask[i0] and finite_mask[i1] and finite_mask[i2]):
                        continue
                    v0, v1, v2 = positions[i0], positions[i1], positions[i2]
                    nx, ny, nz, area = _safe_triangle_normal_and_area(v0, v1, v2)
                    if area <= DEGEN_AREA_EPS:
                        stats["degenerate_triangles"] += 1
                        continue
                    x0, y0, z0 = v0
                    x1, y1, z1 = v1
                    x2, y2, z2 = v2
                    tris.append((
                        v0, v1, v2, (nx, ny, nz),
                        min(x0, x1, x2), max(x0, x1, x2),
                        min(y0, y1, y2), max(y0, y1, y2),
                        min(z0, z1, z2), max(z0, z1, z2),
                    ))
        if len(tris) >= 2:
            stats["zfight_pairs"] += _detect_zfight_in_scene(tris, eps)
        return stats

    # Traverse each scene independently
    # Track raw NaN/Inf vertices per (mesh_idx, prim_idx, v_idx) once (not inflated by instancing)
    seen_raw_nan = set()
    # Pre-check raw NaN/Inf vertices in referenced meshes
    raw_finite_cache: Dict[Tuple[int, int], List[bool]] = {}
    for m_idx, prim_list in parsed_meshes.items():
        for p_idx, (positions, _) in enumerate(prim_list):
            fmask = [
                math.isfinite(p[0]) and math.isfinite(p[1]) and math.isfinite(p[2])
                for p in positions
            ]
            raw_finite_cache[(m_idx, p_idx)] = fmask

    for roots in scene_roots_list:
        visits = 0
        hit_limit = False
        scene_tris: List[Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float], float, float, float, float, float, float]] = []

        # Iterative DFS with active path set to prevent infinite loops on cyclic nodes
        stack: List[Tuple[int, Tuple[float, ...], Tuple[int, ...]]] = []
        for r in reversed(roots):
            stack.append((r, IDENTITY_MAT, (r,)))

        while stack:
            visits += 1
            if visits > MAX_HIERARCHY_VISITS:
                stats["hierarchy_expansion_limit"] += 1
                hit_limit = True
                break
            u, parent_mat, path = stack.pop()
            node = nodes[u]
            if not isinstance(node, dict):
                continue
            local_mat, ok_mat = _node_local_matrix(node)
            if not ok_mat:
                stats["parse_errors"] += 1
                continue
            try:
                if _is_identity_mat(parent_mat):
                    world_mat = local_mat
                elif _is_identity_mat(local_mat):
                    world_mat = parent_mat
                else:
                    world_mat = _mat4_mul(parent_mat, local_mat)
            except OverflowError:
                stats["non_finite_transforms"] += 1
                continue

            world_finite = _mat_is_finite(world_mat)
            if not world_finite:
                stats["non_finite_transforms"] += 1

            mesh_idx = node.get("mesh")
            if mesh_idx is not None:
                if not _is_strict_int(mesh_idx) or mesh_idx not in parsed_meshes:
                    if not _is_strict_int(mesh_idx) or mesh_idx < 0 or mesh_idx >= len(meshes):
                        stats["parse_errors"] += 1
                else:
                    is_id = _is_identity_mat(world_mat)
                    for p_idx, (positions, indices) in enumerate(parsed_meshes[mesh_idx]):
                        nv = len(positions)
                        fmask = raw_finite_cache[(mesh_idx, p_idx)]
                        # Count raw non-finite vertices
                        for vi, vok in enumerate(fmask):
                            if not vok:
                                rk = (mesh_idx, p_idx, vi)
                                if rk not in seen_raw_nan:
                                    seen_raw_nan.add(rk)
                                    stats["nan_inf_vertices"] += 1
                        if not world_finite:
                            # Count triangles as checked, skip Z-fight
                            stats["triangles_checked"] += len(indices) // 3
                            continue

                        if is_id:
                            tpos = positions
                            tfinite = fmask
                        else:
                            tpos = [_transform_point(world_mat, p[0], p[1], p[2]) for p in positions]
                            tfinite = [
                                math.isfinite(p[0]) and math.isfinite(p[1]) and math.isfinite(p[2])
                                for p in tpos
                            ]
                            for vi, (raw_ok, tr_ok) in enumerate(zip(fmask, tfinite)):
                                if raw_ok and not tr_ok:
                                    stats["non_finite_transforms"] += 1

                        ni = len(indices)
                        for k in range(0, ni - 2, 3):
                            i0, i1, i2 = indices[k], indices[k + 1], indices[k + 2]
                            if i0 >= nv or i1 >= nv or i2 >= nv or i0 < 0 or i1 < 0 or i2 < 0:
                                stats["out_of_range_indices"] += 1
                                continue
                            stats["triangles_checked"] += 1
                            if not (tfinite[i0] and tfinite[i1] and tfinite[i2]):
                                continue
                            v0, v1, v2 = tpos[i0], tpos[i1], tpos[i2]
                            nx, ny, nz, area = _safe_triangle_normal_and_area(v0, v1, v2)
                            if area <= DEGEN_AREA_EPS:
                                stats["degenerate_triangles"] += 1
                                continue
                            x0, y0, z0 = v0
                            x1, y1, z1 = v1
                            x2, y2, z2 = v2
                            scene_tris.append((
                                v0, v1, v2, (nx, ny, nz),
                                min(x0, x1, x2), max(x0, x1, x2),
                                min(y0, y1, y2), max(y0, y1, y2),
                                min(z0, z1, z2), max(z0, z1, z2),
                            ))

            children = node.get("children")
            if isinstance(children, list):
                path_set = set(path)
                for ch in reversed(children):
                    if _is_strict_int(ch) and 0 <= ch < n_nodes:
                        if ch not in path_set:
                            stack.append((ch, world_mat, path + (ch,)))

        if not hit_limit and len(scene_tris) >= 2:
            stats["zfight_pairs"] += _detect_zfight_in_scene(scene_tris, eps)

    return stats


def _audit_glb_dir(glb_dir: str, eps: float) -> Dict[str, Any]:
    totals: Dict[str, Any] = {
        "files_checked": 0,
        "triangles_checked": 0,
        "zfight_pairs": 0,
        "degenerate_triangles": 0,
        "nan_inf_vertices": 0,
        "non_finite_transforms": 0,
        "truncated_buffers": 0,
        "out_of_range_indices": 0,
        "node_cycles": 0,
        "hierarchy_expansion_limit": 0,
        "parse_errors": 0,
        "missing_dir": False,
    }
    if not os.path.isdir(glb_dir):
        totals["missing_dir"] = True
        totals["parse_errors"] = 1
        return totals

    glb_files: List[str] = []
    for root, _, files in os.walk(glb_dir):
        for fn in sorted(files):
            if fn.lower().endswith(".glb"):
                glb_files.append(os.path.join(root, fn))
    glb_files.sort()

    for path in glb_files:
        res = _audit_glb_file(path, eps)
        for k, v in res.items():
            totals[k] += v
    return totals


# ---------------------------------------------------------------------------
# Pure-Python Luau Lexer, Parser & Evaluator
# ---------------------------------------------------------------------------

class _LuauError(Exception):
    pass


class _ReturnSignal(Exception):
    def __init__(self, values: List[Any]):
        self.values = values


class _BreakSignal(Exception):
    pass


class _ContinueSignal(Exception):
    pass


class _Multi:
    __slots__ = ("values",)

    def __init__(self, values: List[Any]):
        self.values = values


def _first_val(v: Any) -> Any:
    if isinstance(v, _Multi):
        return v.values[0] if v.values else None
    return v


def _expand_vals(v: Any) -> List[Any]:
    if isinstance(v, _Multi):
        return list(v.values)
    return [v]


def _is_truthy(v: Any) -> bool:
    v = _first_val(v)
    return v is not None and v is not False


def _lkey(k: Any) -> Optional[Tuple[str, Any]]:
    """Tagged Lua table key so 1, true, and '1' never collide."""
    k = _first_val(k)
    if k is None:
        return None
    if isinstance(k, bool):
        return ("bool", k)
    if isinstance(k, (int, float)):
        if math.isnan(k):
            return None
        if math.isfinite(k) and k == math.trunc(k):
            return ("num", int(k))
        return ("num", float(k))
    if isinstance(k, str):
        return ("str", k)
    return ("obj", id(k))


def _untag_key(tk: Tuple[str, Any]) -> Any:
    return tk[1]


class _LuaTable:
    __slots__ = ("data", "mt")

    def __init__(self) -> None:
        self.data: Dict[Tuple[str, Any], Any] = {}
        self.mt: Optional[_LuaTable] = None

    def get(self, key: Any) -> Any:
        tk = _lkey(key)
        if tk is None:
            return None
        val = self.data.get(tk)
        if val is not None:
            return val
        if self.mt is not None:
            idx_fn = self.mt.get("__index")
            if isinstance(idx_fn, _LuaTable):
                return idx_fn.get(key)
        return None

    def set(self, key: Any, val: Any) -> None:
        tk = _lkey(key)
        if tk is None:
            return
        val = _first_val(val)
        if val is None:
            self.data.pop(tk, None)
        else:
            self.data[tk] = val

    def array_len(self) -> int:
        i = 1
        while ("num", i) in self.data:
            i += 1
        return i - 1

    def iter_all_values(self) -> List[Any]:
        """Iterate ALL values: array indices 1..n FIRST, then ALL remaining hash entries."""
        out: List[Any] = []
        seen: set = set()
        n = self.array_len()
        for i in range(1, n + 1):
            tk = ("num", i)
            seen.add(tk)
            out.append(self.data[tk])
        for tk, v in self.data.items():
            if tk not in seen:
                out.append(v)
        return out

    def iter_all_items(self) -> List[Tuple[Any, Any]]:
        out: List[Tuple[Any, Any]] = []
        seen: set = set()
        n = self.array_len()
        for i in range(1, n + 1):
            tk = ("num", i)
            seen.add(tk)
            out.append((i, self.data[tk]))
        for tk, v in self.data.items():
            if tk not in seen:
                out.append((tk[1], v))
        return out


class _LuaEnv:
    __slots__ = ("vars", "parent")

    def __init__(self, parent: Optional[_LuaEnv] = None):
        self.vars: Dict[str, Any] = {}
        self.parent = parent

    def get(self, name: str) -> Any:
        env: Optional[_LuaEnv] = self
        while env is not None:
            if name in env.vars:
                return env.vars[name]
            env = env.parent
        return None

    def set_existing(self, name: str, val: Any) -> None:
        val = _first_val(val)
        env: Optional[_LuaEnv] = self
        while env is not None:
            if name in env.vars:
                env.vars[name] = val
                return
            env = env.parent
        # Fallback: set in root (global)
        root = self
        while root.parent is not None:
            root = root.parent
        root.vars[name] = val

    def define(self, name: str, val: Any) -> None:
        self.vars[name] = _first_val(val)


class _LuaClosure:
    __slots__ = ("params", "has_vararg", "body", "env")

    def __init__(self, params: List[str], has_vararg: bool, body: List[Any], env: _LuaEnv):
        self.params = params
        self.has_vararg = has_vararg
        self.body = body
        self.env = env


_LUA_KEYWORDS = frozenset({
    "and", "break", "do", "else", "elseif", "end", "false", "for",
    "function", "if", "in", "local", "nil", "not", "or", "repeat",
    "return", "then", "true", "until", "while",
})

_LUA_OPS_3 = ("..=", "...")
_LUA_OPS_2 = (
    "==", "~=", "<=", ">=", "..", "//",
    "+=", "-=", "*=", "/=", "%=", "^=", "->", "::",
)
_LUA_OPS_1 = "+-*/%^#=<>,.;:()[]{}?&|"


def _match_long_bracket(src: str, pos: int) -> Optional[int]:
    """If src[pos:] starts with [=*[ return number of '=' signs, else None."""
    if pos >= len(src) or src[pos] != "[":
        return None
    j = pos + 1
    while j < len(src) and src[j] == "=":
        j += 1
    if j < len(src) and src[j] == "[":
        return j - pos - 1
    return None


def _read_long_string(src: str, pos: int, eq_count: int) -> Tuple[str, int]:
    start = pos + eq_count + 2
    closer = "]" + ("=" * eq_count) + "]"
    end = src.find(closer, start)
    if end == -1:
        raise _LuauError("Unterminated long bracket string/comment")
    content = src[start:end]
    if content.startswith("\r\n"):
        content = content[2:]
    elif content.startswith("\n"):
        content = content[1:]
    return (content, end + len(closer))


def _lex_luau(src: str) -> List[Tuple[str, Any]]:
    tokens: List[Tuple[str, Any]] = []
    n = len(src)
    i = 0
    while i < n:
        ch = src[i]
        if ch in " \t\r\n\f\v":
            i += 1
            continue
        # Comments
        if ch == "-" and i + 1 < n and src[i + 1] == "-":
            eq = _match_long_bracket(src, i + 2)
            if eq is not None:
                _, i = _read_long_string(src, i + 2, eq)
            else:
                nl = src.find("\n", i + 2)
                i = n if nl == -1 else nl + 1
            continue
        # Long bracket string
        if ch == "[":
            eq = _match_long_bracket(src, i)
            if eq is not None:
                s, i = _read_long_string(src, i, eq)
                tokens.append(("STR", s))
                continue
        # Quoted string
        if ch in ("'", '"'):
            q = ch
            i += 1
            chars: List[str] = []
            while i < n and src[i] != q:
                if src[i] == "\\" and i + 1 < n:
                    nxt = src[i + 1]
                    if nxt == "n":
                        chars.append("\n")
                        i += 2
                    elif nxt == "t":
                        chars.append("\t")
                        i += 2
                    elif nxt == "r":
                        chars.append("\r")
                        i += 2
                    elif nxt == "\\":
                        chars.append("\\")
                        i += 2
                    elif nxt == '"':
                        chars.append('"')
                        i += 2
                    elif nxt == "'":
                        chars.append("'")
                        i += 2
                    elif nxt == "0":
                        chars.append("\0")
                        i += 2
                    elif nxt == "x" and i + 3 < n:
                        hx = src[i + 2:i + 4]
                        try:
                            chars.append(chr(int(hx, 16)))
                            i += 4
                        except ValueError:
                            chars.append(nxt)
                            i += 2
                    elif nxt == "u" and i + 2 < n and src[i + 2] == "{":
                        close = src.find("}", i + 3)
                        if close != -1:
                            try:
                                chars.append(chr(int(src[i + 3:close], 16)))
                            except ValueError:
                                pass
                            i = close + 1
                        else:
                            chars.append(nxt)
                            i += 2
                    elif nxt == "\n":
                        chars.append("\n")
                        i += 2
                    elif nxt.isdigit():
                        j = i + 1
                        while j < n and j < i + 4 and src[j].isdigit():
                            j += 1
                        try:
                            chars.append(chr(int(src[i + 1:j])))
                        except ValueError:
                            pass
                        i = j
                    else:
                        chars.append(nxt)
                        i += 2
                else:
                    chars.append(src[i])
                    i += 1
            if i >= n:
                raise _LuauError("Unterminated string literal")
            i += 1
            tokens.append(("STR", "".join(chars)))
            continue
        # Numbers
        if ch.isdigit() or (ch == "." and i + 1 < n and src[i + 1].isdigit()):
            j = i
            if ch == "0" and i + 1 < n and src[i + 1] in ("x", "X"):
                j += 2
                while j < n and (src[j] in "0123456789abcdefABCDEF_"):
                    j += 1
                num_str = src[i:j].replace("_", "")
                tokens.append(("NUM", float(int(num_str, 16))))
                i = j
                continue
            if ch == "0" and i + 1 < n and src[i + 1] in ("b", "B"):
                j += 2
                while j < n and src[j] in "01_":
                    j += 1
                num_str = src[i:j].replace("_", "")
                tokens.append(("NUM", float(int(num_str, 2))))
                i = j
                continue
            while j < n and (src[j].isdigit() or src[j] == "_"):
                j += 1
            if j < n and src[j] == "." and (j + 1 >= n or src[j + 1] != "."):
                j += 1
                while j < n and (src[j].isdigit() or src[j] == "_"):
                    j += 1
            if j < n and src[j] in ("e", "E"):
                j += 1
                if j < n and src[j] in ("+", "-"):
                    j += 1
                while j < n and (src[j].isdigit() or src[j] == "_"):
                    j += 1
            num_str = src[i:j].replace("_", "")
            try:
                val = float(num_str)
            except ValueError:
                raise _LuauError(f"Invalid number literal: {num_str}")
            tokens.append(("NUM", val))
            i = j
            continue
        # Identifiers / keywords
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (src[j].isalnum() or src[j] == "_"):
                j += 1
            word = src[i:j]
            if word in _LUA_KEYWORDS:
                tokens.append(("KW", word))
            else:
                tokens.append(("ID", word))
            i = j
            continue
        # 3-char operators
        if i + 3 <= n:
            tri = src[i:i + 3]
            if tri in _LUA_OPS_3:
                tokens.append(("OP", tri))
                i += 3
                continue
        # 2-char operators
        if i + 2 <= n:
            bi = src[i:i + 2]
            if bi in _LUA_OPS_2:
                tokens.append(("OP", bi))
                i += 2
                continue
        # 1-char operators
        if ch in _LUA_OPS_1:
            tokens.append(("OP", ch))
            i += 1
            continue
        raise _LuauError(f"Unexpected character: {ch!r}")
    tokens.append(("EOF", None))
    return tokens


class _LuauParser:
    def __init__(self, tokens: List[Tuple[str, Any]]):
        self.tokens = tokens
        self.pos = 0

    def peek(self, off: int = 0) -> Tuple[str, Any]:
        idx = self.pos + off
        if idx >= len(self.tokens):
            return ("EOF", None)
        return self.tokens[idx]

    def advance(self) -> Tuple[str, Any]:
        t = self.peek()
        self.pos += 1
        return t

    def match(self, kind: str, val: Any = None) -> bool:
        k, v = self.peek()
        if k == kind and (val is None or v == val):
            self.pos += 1
            return True
        return False

    def expect(self, kind: str, val: Any = None) -> Tuple[str, Any]:
        k, v = self.peek()
        if k == kind and (val is None or v == val):
            self.pos += 1
            return (k, v)
        raise _LuauError(f"Expected ({kind}, {val}), got ({k}, {v})")

    def skip_type_expr(self) -> None:
        """Skip a Luau type annotation expression cleanly."""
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
                    depth_p = max(0, depth_p - 1)
                elif v == "{":
                    depth_b += 1
                elif v == "}":
                    if depth_p == 0 and depth_b == 0 and depth_a == 0:
                        break
                    depth_b = max(0, depth_b - 1)
                elif v == "<":
                    depth_a += 1
                elif v == ">":
                    if depth_p == 0 and depth_b == 0 and depth_a == 0:
                        break
                    depth_a = max(0, depth_a - 1)
                elif depth_p == 0 and depth_b == 0 and depth_a == 0:
                    if v in ("=", ",", ";", "]") or v in ("+=", "-=", "*=", "/=", "%=", "^=", "..="):
                        break
            elif k == "KW" and depth_p == 0 and depth_b == 0 and depth_a == 0:
                if v in (
                    "local", "function", "if", "elseif", "else", "end",
                    "for", "while", "repeat", "until", "return", "do", "then",
                    "break", "in",
                ):
                    break
            elif k == "ID" and depth_p == 0 and depth_b == 0 and depth_a == 0:
                # Could be start of next statement if previous token completed a type
                prev_k, prev_v = self.peek(-1)
                if prev_k in ("ID", "STR", "KW") and v not in ("and", "or"):
                    if prev_v not in ("|", "&", "->", "?", ":", "::", "="):
                        break
                if prev_k == "OP" and prev_v in (")", "}", ">", "?"):
                    break
            self.advance()

    def skip_type_alias_stmt(self) -> None:
        # type Name<...> = TypeExpr
        self.advance()  # name
        if self.match("OP", "<"):
            da = 1
            while da > 0 and self.peek()[0] != "EOF":
                t = self.advance()
                if t == ("OP", "<"):
                    da += 1
                elif t == ("OP", ">"):
                    da -= 1
        if self.match("OP", "="):
            self.skip_type_expr()

    def parse_block(self, stop_kws: Sequence[str] = ()) -> List[Any]:
        stmts: List[Any] = []
        stop = set(stop_kws)
        while True:
            while self.match("OP", ";"):
                pass
            k, v = self.peek()
            if k == "EOF":
                break
            if k == "KW" and v in stop:
                break
            stmts.append(self.parse_stmt())
        return stmts

    def parse_stmt(self) -> Any:
        k, v = self.peek()
        if k == "KW":
            if v == "local":
                self.advance()
                if self.match("KW", "function"):
                    name = self.expect("ID")[1]
                    fn_node = self.parse_func_body()
                    return ("local_func", name, fn_node)
                names: List[str] = []
                while True:
                    nm = self.expect("ID")[1]
                    if self.match("OP", ":"):
                        self.skip_type_expr()
                    names.append(nm)
                    if not self.match("OP", ","):
                        break
                exprs: List[Any] = []
                if self.match("OP", "="):
                    exprs = self.parse_expr_list()
                return ("local", names, exprs)
            if v == "function":
                self.advance()
                parts = [self.expect("ID")[1]]
                while self.match("OP", "."):
                    parts.append(self.expect("ID")[1])
                is_method = False
                if self.match("OP", ":"):
                    parts.append(self.expect("ID")[1])
                    is_method = True
                fn_node = self.parse_func_body(is_method=is_method)
                return ("func_def", parts, fn_node)
            if v == "if":
                self.advance()
                cond = self.parse_expr()
                self.expect("KW", "then")
                body = self.parse_block(("elseif", "else", "end"))
                branches = [(cond, body)]
                while self.match("KW", "elseif"):
                    ec = self.parse_expr()
                    self.expect("KW", "then")
                    eb = self.parse_block(("elseif", "else", "end"))
                    branches.append((ec, eb))
                else_body: List[Any] = []
                if self.match("KW", "else"):
                    else_body = self.parse_block(("end",))
                self.expect("KW", "end")
                return ("if", branches, else_body)
            if v == "for":
                self.advance()
                first = self.expect("ID")[1]
                if self.match("OP", ":"):
                    self.skip_type_expr()
                if self.match("OP", "="):
                    start = self.parse_expr()
                    self.expect("OP", ",")
                    end = self.parse_expr()
                    step = self.parse_expr() if self.match("OP", ",") else ("lit", 1.0)
                    self.expect("KW", "do")
                    body = self.parse_block(("end",))
                    self.expect("KW", "end")
                    return ("for_num", first, start, end, step, body)
                names = [first]
                while self.match("OP", ","):
                    nm = self.expect("ID")[1]
                    if self.match("OP", ":"):
                        self.skip_type_expr()
                    names.append(nm)
                self.expect("KW", "in")
                iters = self.parse_expr_list()
                self.expect("KW", "do")
                body = self.parse_block(("end",))
                self.expect("KW", "end")
                return ("for_in", names, iters, body)
            if v == "while":
                self.advance()
                cond = self.parse_expr()
                self.expect("KW", "do")
                body = self.parse_block(("end",))
                self.expect("KW", "end")
                return ("while", cond, body)
            if v == "repeat":
                self.advance()
                body = self.parse_block(("until",))
                self.expect("KW", "until")
                cond = self.parse_expr()
                return ("repeat", body, cond)
            if v == "do":
                self.advance()
                body = self.parse_block(("end",))
                self.expect("KW", "end")
                return ("do", body)
            if v == "return":
                self.advance()
                pk, pv = self.peek()
                if pk == "EOF" or (pk == "KW" and pv in ("end", "else", "elseif", "until")) or (pk == "OP" and pv == ";"):
                    return ("return", [])
                return ("return", self.parse_expr_list())
            if v == "break":
                self.advance()
                return ("break",)

        # Contextual Luau keywords: export type / type / continue
        if k == "ID" and v == "export" and self.peek(1) == ("ID", "type"):
            self.advance()
            self.advance()
            self.skip_type_alias_stmt()
            return ("nop",)
        if k == "ID" and v == "type" and self.peek(1)[0] == "ID":
            # Disambiguate `type Foo = ...` vs `type(x)`
            self.advance()
            self.skip_type_alias_stmt()
            return ("nop",)
        if k == "ID" and v == "continue":
            pk, pv = self.peek(1)
            if pk == "EOF" or (pk == "KW" and pv in ("end", "else", "elseif", "until")) or (pk == "OP" and pv == ";") or pk in ("ID", "KW"):
                self.advance()
                return ("continue",)

        # Assignment or function call
        expr = self.parse_suffixed()
        pk, pv = self.peek()
        if pk == "OP" and pv in ("+=", "-=", "*=", "/=", "%=", "^=", "..="):
            op = self.advance()[1]
            rhs = self.parse_expr()
            return ("aug_assign", expr, op, rhs)
        if pk == "OP" and pv in (",", "="):
            targets = [expr]
            while self.match("OP", ","):
                targets.append(self.parse_suffixed())
            self.expect("OP", "=")
            rhs_list = self.parse_expr_list()
            return ("assign", targets, rhs_list)
        return ("expr_stmt", expr)

    def parse_func_body(self, is_method: bool = False) -> Any:
        # Optional generic type params <T, U>
        if self.match("OP", "<"):
            da = 1
            while da > 0 and self.peek()[0] != "EOF":
                t = self.advance()
                if t == ("OP", "<"):
                    da += 1
                elif t == ("OP", ">"):
                    da -= 1
        self.expect("OP", "(")
        params: List[str] = ["self"] if is_method else []
        has_vararg = False
        if not self.match("OP", ")"):
            while True:
                if self.match("OP", "..."):
                    has_vararg = True
                    if self.match("OP", ":"):
                        self.skip_type_expr()
                    self.expect("OP", ")")
                    break
                p = self.expect("ID")[1]
                if self.match("OP", ":"):
                    self.skip_type_expr()
                params.append(p)
                if not self.match("OP", ","):
                    self.expect("OP", ")")
                    break
        # Optional return type annotation
        if self.match("OP", ":"):
            self.skip_type_expr()
        body = self.parse_block(("end",))
        self.expect("KW", "end")
        return ("func", params, has_vararg, body)

    def parse_expr_list(self) -> List[Any]:
        exprs = [self.parse_expr()]
        while self.match("OP", ","):
            exprs.append(self.parse_expr())
        return exprs

    def parse_expr(self) -> Any:
        return self.parse_or()

    def parse_or(self) -> Any:
        left = self.parse_and()
        while self.match("KW", "or"):
            right = self.parse_and()
            left = ("bin", "or", left, right)
        return left

    def parse_and(self) -> Any:
        left = self.parse_cmp()
        while self.match("KW", "and"):
            right = self.parse_cmp()
            left = ("bin", "and", left, right)
        return left

    def parse_cmp(self) -> Any:
        left = self.parse_concat()
        while True:
            pk, pv = self.peek()
            if pk == "OP" and pv in ("<", ">", "<=", ">=", "~=", "=="):
                op = self.advance()[1]
                right = self.parse_concat()
                left = ("bin", op, left, right)
            else:
                break
        return left

    def parse_concat(self) -> Any:
        left = self.parse_add()
        if self.match("OP", ".."):
            right = self.parse_concat()
            return ("bin", "..", left, right)
        return left

    def parse_add(self) -> Any:
        left = self.parse_mul()
        while True:
            pk, pv = self.peek()
            if pk == "OP" and pv in ("+", "-"):
                op = self.advance()[1]
                right = self.parse_mul()
                left = ("bin", op, left, right)
            else:
                break
        return left

    def parse_mul(self) -> Any:
        left = self.parse_unary()
        while True:
            pk, pv = self.peek()
            if pk == "OP" and pv in ("*", "/", "//", "%"):
                op = self.advance()[1]
                right = self.parse_unary()
                left = ("bin", op, left, right)
            else:
                break
        return left

    def parse_unary(self) -> Any:
        """Lua/Luau precedence: ^ binds TIGHTER than unary -, not, #."""
        pk, pv = self.peek()
        if (pk == "KW" and pv == "not") or (pk == "OP" and pv in ("-", "#")):
            op = self.advance()[1]
            operand = self.parse_unary()
            return ("un", op, operand)
        return self.parse_power()

    def parse_power(self) -> Any:
        base = self.parse_suffixed()
        if self.match("OP", "^"):
            exp = self.parse_unary()
            return ("bin", "^", base, exp)
        return base

    def parse_suffixed(self) -> Any:
        node = self.parse_primary()
        while True:
            if self.match("OP", "."):
                field = self.expect("ID")[1]
                node = ("index", node, ("lit", field))
            elif self.match("OP", "["):
                key = self.parse_expr()
                self.expect("OP", "]")
                node = ("index", node, key)
            elif self.match("OP", ":"):
                method = self.expect("ID")[1]
                args = self.parse_call_args()
                node = ("method_call", node, method, args)
            elif self.peek() == ("OP", "(") or self.peek() == ("OP", "{") or self.peek()[0] == "STR":
                args = self.parse_call_args()
                node = ("call", node, args)
            elif self.match("OP", "::"):
                # Luau type assertion: expr :: Type
                self.skip_type_expr()
            else:
                break
        return node

    def parse_call_args(self) -> List[Any]:
        if self.match("OP", "("):
            if self.match("OP", ")"):
                return []
            args = self.parse_expr_list()
            self.expect("OP", ")")
            return args
        if self.peek() == ("OP", "{"):
            return [self.parse_table()]
        if self.peek()[0] == "STR":
            return [("lit", self.advance()[1])]
        raise _LuauError(f"Expected call args, got {self.peek()}")

    def parse_primary(self) -> Any:
        k, v = self.peek()
        if k == "OP" and v == "(":
            self.advance()
            expr = self.parse_expr()
            self.expect("OP", ")")
            return ("paren", expr)
        if k == "NUM":
            self.advance()
            return ("lit", v)
        if k == "STR":
            self.advance()
            return ("lit", v)
        if k == "KW":
            if v == "nil":
                self.advance()
                return ("lit", None)
            if v == "true":
                self.advance()
                return ("lit", True)
            if v == "false":
                self.advance()
                return ("lit", False)
            if v == "function":
                self.advance()
                return self.parse_func_body()
            if v == "if":
                # Luau if-then-else expression
                self.advance()
                cond = self.parse_expr()
                self.expect("KW", "then")
                t_expr = self.parse_expr()
                elifs = []
                while self.match("KW", "elseif"):
                    ec = self.parse_expr()
                    self.expect("KW", "then")
                    ev = self.parse_expr()
                    elifs.append((ec, ev))
                self.expect("KW", "else")
                f_expr = self.parse_expr()
                return ("if_expr", cond, t_expr, elifs, f_expr)
        if k == "OP" and v == "{":
            return self.parse_table()
        if k == "OP" and v == "...":
            self.advance()
            return ("vararg",)
        if k == "ID":
            self.advance()
            return ("var", v)
        raise _LuauError(f"Unexpected token in expression: ({k}, {v})")

    def parse_table(self) -> Any:
        self.expect("OP", "{")
        entries: List[Tuple[Optional[Any], Any]] = []
        while not self.match("OP", "}"):
            if self.match("OP", "["):
                key = self.parse_expr()
                self.expect("OP", "]")
                self.expect("OP", "=")
                val = self.parse_expr()
                entries.append((key, val))
            elif self.peek()[0] == "ID" and self.peek(1) == ("OP", "="):
                key_name = self.advance()[1]
                self.advance()  # =
                val = self.parse_expr()
                entries.append((("lit", key_name), val))
            else:
                val = self.parse_expr()
                entries.append((None, val))
            if not (self.match("OP", ",") or self.match("OP", ";")):
                self.expect("OP", "}")
                break
        return ("table", entries)


# ---------------------------------------------------------------------------
# Luau Evaluator
# ---------------------------------------------------------------------------

def _to_num(v: Any) -> float:
    v = _first_val(v)
    if isinstance(v, bool):
        raise _LuauError("Attempt to perform arithmetic on boolean")
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            pass
    raise _LuauError(f"Cannot convert {type(v).__name__} to number")


def _lua_tostring(v: Any) -> str:
    v = _first_val(v)
    if v is None:
        return "nil"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        if math.isfinite(v) and v == math.trunc(v) and abs(v) < 1e15:
            return str(int(v))
        return str(v)
    return str(v)


def _lua_eq(a: Any, b: Any) -> bool:
    a = _first_val(a)
    b = _first_val(b)
    if a is None or b is None:
        return a is b
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    return type(a) is type(b) and a == b


def _lua_lt(a: Any, b: Any) -> bool:
    a = _first_val(a)
    b = _first_val(b)
    if isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b, (int, float)) and not isinstance(b, bool):
        return a < b
    if isinstance(a, str) and isinstance(b, str):
        return a < b
    raise _LuauError("Attempt to compare incompatible types")


def _safe_pow(a: float, b: float) -> float:
    try:
        res = a ** b
        if isinstance(res, complex):
            return float("nan")
        return float(res)
    except OverflowError:
        return float("inf") if a >= 0 or (b == int(b) and int(b) % 2 == 0) else float("-inf")
    except ZeroDivisionError:
        return float("inf")
    except ValueError:
        return float("nan")


def _safe_div(a: float, b: float) -> float:
    if b == 0.0:
        if a == 0.0 or math.isnan(a):
            return float("nan")
        return math.copysign(float("inf"), a)
    try:
        return a / b
    except OverflowError:
        return math.copysign(float("inf"), a * b)


def _safe_idiv(a: float, b: float) -> float:
    if b == 0.0:
        return float("nan")
    try:
        return float(math.floor(a / b))
    except (OverflowError, ValueError):
        return float("nan")


def _safe_mod(a: float, b: float) -> float:
    if b == 0.0 or math.isnan(a) or math.isnan(b):
        return float("nan")
    try:
        return a - math.floor(a / b) * b
    except (OverflowError, ValueError):
        return float("nan")


class _LuauVM:
    def __init__(self) -> None:
        self.steps = 0
        self.globals = self._build_globals()

    def _tick(self) -> None:
        self.steps += 1
        if self.steps > MAX_LUAU_STEPS:
            raise _LuauError("Luau execution step limit exceeded")

    def _build_globals(self) -> _LuaEnv:
        env = _LuaEnv()

        # math library with safe wrappers
        mt = _LuaTable()
        mt.set("pi", math.pi)
        mt.set("huge", float("inf"))
        mt.set("maxinteger", (1 << 63) - 1)
        mt.set("mininteger", -(1 << 63))
        mt.set("abs", lambda args: abs(_to_num(args[0])) if args else 0.0)
        mt.set("floor", lambda args: math.floor(_to_num(args[0])) if math.isfinite(_to_num(args[0])) else _to_num(args[0]))
        mt.set("ceil", lambda args: math.ceil(_to_num(args[0])) if math.isfinite(_to_num(args[0])) else _to_num(args[0]))

        def _m_sqrt(args: List[Any]) -> float:
            x = _to_num(args[0])
            if x < 0.0:
                return float("nan")
            return math.sqrt(x)

        def _m_log(args: List[Any]) -> float:
            x = _to_num(args[0])
            if x < 0.0 or math.isnan(x):
                return float("nan")
            if x == 0.0:
                return float("-inf")
            if len(args) >= 2 and args[1] is not None:
                b = _to_num(args[1])
                if b <= 0.0 or b == 1.0 or not math.isfinite(b):
                    return float("nan")
                try:
                    return math.log(x, b)
                except (ValueError, ZeroDivisionError, OverflowError):
                    return float("nan")
            try:
                return math.log(x)
            except (ValueError, OverflowError):
                return float("nan")

        def _m_log10(args: List[Any]) -> float:
            x = _to_num(args[0])
            if x < 0.0 or math.isnan(x):
                return float("nan")
            if x == 0.0:
                return float("-inf")
            try:
                return math.log10(x)
            except (ValueError, OverflowError):
                return float("nan")

        def _m_exp(args: List[Any]) -> float:
            x = _to_num(args[0])
            try:
                return math.exp(x)
            except OverflowError:
                return float("inf") if x > 0 else 0.0

        def _m_ldexp(args: List[Any]) -> float:
            x = _to_num(args[0])
            e = _to_num(args[1])
            if not math.isfinite(x) or not math.isfinite(e):
                return float("nan") if math.isnan(x) or math.isnan(e) else (float("inf") if e > 0 and x != 0 else 0.0)
            try:
                ei = int(e)
                return math.ldexp(x, ei)
            except OverflowError:
                return math.copysign(float("inf"), x)
            except (ValueError, TypeError):
                return float("nan")

        def _m_frexp(args: List[Any]) -> _Multi:
            x = _to_num(args[0])
            if not math.isfinite(x):
                return _Multi([x, 0.0])
            m, e = math.frexp(x)
            return _Multi([m, float(e)])

        def _m_modf(args: List[Any]) -> _Multi:
            x = _to_num(args[0])
            if not math.isfinite(x):
                return _Multi([x, float("nan") if math.isnan(x) else 0.0])
            f, i = math.modf(x)
            return _Multi([i, f])

        def _m_fmod(args: List[Any]) -> float:
            a = _to_num(args[0])
            b = _to_num(args[1])
            if b == 0.0 or not math.isfinite(a) or not math.isfinite(b):
                return float("nan")
            return math.fmod(a, b)

        def _m_sin(args: List[Any]) -> float:
            x = _to_num(args[0])
            return math.sin(x) if math.isfinite(x) else float("nan")

        def _m_cos(args: List[Any]) -> float:
            x = _to_num(args[0])
            return math.cos(x) if math.isfinite(x) else float("nan")

        def _m_tan(args: List[Any]) -> float:
            x = _to_num(args[0])
            return math.tan(x) if math.isfinite(x) else float("nan")

        def _m_asin(args: List[Any]) -> float:
            x = _to_num(args[0])
            return math.asin(x) if -1.0 <= x <= 1.0 else float("nan")

        def _m_acos(args: List[Any]) -> float:
            x = _to_num(args[0])
            return math.acos(x) if -1.0 <= x <= 1.0 else float("nan")

        def _m_atan(args: List[Any]) -> float:
            y = _to_num(args[0])
            if len(args) >= 2 and args[1] is not None:
                return math.atan2(y, _to_num(args[1]))
            return math.atan(y)

        def _m_clamp(args: List[Any]) -> float:
            x, lo, hi = _to_num(args[0]), _to_num(args[1]), _to_num(args[2])
            if x < lo:
                return lo
            if x > hi:
                return hi
            return x

        mt.set("sqrt", _m_sqrt)
        mt.set("log", _m_log)
        mt.set("log10", _m_log10)
        mt.set("exp", _m_exp)
        mt.set("ldexp", _m_ldexp)
        mt.set("frexp", _m_frexp)
        mt.set("modf", _m_modf)
        mt.set("fmod", _m_fmod)
        mt.set("sin", _m_sin)
        mt.set("cos", _m_cos)
        mt.set("tan", _m_tan)
        mt.set("asin", _m_asin)
        mt.set("acos", _m_acos)
        mt.set("atan", _m_atan)
        mt.set("atan2", lambda args: math.atan2(_to_num(args[0]), _to_num(args[1])))
        mt.set("deg", lambda args: math.degrees(_to_num(args[0])))
        mt.set("rad", lambda args: math.radians(_to_num(args[0])))
        mt.set("pow", lambda args: _safe_pow(_to_num(args[0]), _to_num(args[1])))
        mt.set("min", lambda args: min(_to_num(a) for a in args) if args else float("inf"))
        mt.set("max", lambda args: max(_to_num(a) for a in args) if args else float("-inf"))
        mt.set("clamp", _m_clamp)
        mt.set("sign", lambda args: 0.0 if _to_num(args[0]) == 0.0 else (1.0 if _to_num(args[0]) > 0.0 else -1.0))
        mt.set("round", lambda args: float(math.floor(_to_num(args[0]) + 0.5)) if math.isfinite(_to_num(args[0])) else _to_num(args[0]))
        mt.set("noise", lambda args: 0.0)
        mt.set("random", lambda args: 0.5)
        env.define("math", mt)

        # string library
        st = _LuaTable()
        st.set("len", lambda args: float(len(str(args[0]))))
        st.set("lower", lambda args: str(args[0]).lower())
        st.set("upper", lambda args: str(args[0]).upper())
        st.set("rep", lambda args: str(args[0]) * int(_to_num(args[1])))
        st.set("reverse", lambda args: str(args[0])[::-1])

        def _s_sub(args: List[Any]) -> str:
            s = str(args[0])
            n = len(s)
            i = int(_to_num(args[1]))
            j = int(_to_num(args[2])) if len(args) >= 3 and args[2] is not None else n
            if i < 0:
                i = n + 1 + i
            if j < 0:
                j = n + 1 + j
            if i < 1:
                i = 1
            if j > n:
                j = n
            if i > j:
                return ""
            return s[i - 1:j]

        def _s_find(args: List[Any]) -> Any:
            s = str(args[0])
            pat = str(args[1])
            init = int(_to_num(args[2])) if len(args) >= 3 and args[2] is not None else 1
            plain = _is_truthy(args[3]) if len(args) >= 4 else False
            if init < 0:
                init = max(1, len(s) + 1 + init)
            start = max(0, init - 1)
            if plain:
                idx = s.find(pat, start)
                if idx == -1:
                    return None
                return _Multi([float(idx + 1), float(idx + len(pat))])
            # Simple Lua pattern -> regex conversion for common patterns
            try:
                rx = _lua_pattern_to_regex(pat)
                m = re.search(rx, s[start:])
                if not m:
                    return None
                res = [float(start + m.start() + 1), float(start + m.end())]
                res.extend(m.groups())
                return _Multi(res)
            except re.error:
                idx = s.find(pat, start)
                if idx == -1:
                    return None
                return _Multi([float(idx + 1), float(idx + len(pat))])

        def _s_match(args: List[Any]) -> Any:
            s = str(args[0])
            pat = str(args[1])
            init = int(_to_num(args[2])) if len(args) >= 3 and args[2] is not None else 1
            start = max(0, init - 1)
            try:
                rx = _lua_pattern_to_regex(pat)
                m = re.search(rx, s[start:])
                if not m:
                    return None
                if m.groups():
                    return _Multi(list(m.groups()))
                return m.group(0)
            except re.error:
                return None

        def _s_gsub(args: List[Any]) -> _Multi:
            s = str(args[0])
            pat = str(args[1])
            repl = args[2]
            try:
                rx = _lua_pattern_to_regex(pat)
                if isinstance(repl, str):
                    out, cnt = re.subn(rx, repl, s)
                    return _Multi([out, float(cnt)])
                out, cnt = re.subn(rx, lambda m: _lua_tostring(self._call(repl, [m.group(0)])), s)
                return _Multi([out, float(cnt)])
            except re.error:
                return _Multi([s, 0.0])

        def _s_format(args: List[Any]) -> str:
            fmt = str(args[0])
            vals = args[1:]
            idx = 0

            def _rep(m: re.Match) -> str:
                nonlocal idx
                spec = m.group(0)
                if spec == "%%":
                    return "%"
                if idx >= len(vals):
                    return spec
                v = vals[idx]
                idx += 1
                if spec.endswith(("d", "i", "u", "o", "x", "X")):
                    try:
                        return spec % int(_to_num(v))
                    except Exception:
                        return str(v)
                if spec.endswith(("f", "e", "E", "g", "G")):
                    try:
                        return spec % _to_num(v)
                    except Exception:
                        return str(v)
                return spec % _lua_tostring(v)

            return re.sub(r"%%|%[-+ #0]*\d*(?:\.\d+)?[diuoxXfFeEgGscq]", _rep, fmt)

        def _s_split(args: List[Any]) -> _LuaTable:
            s = str(args[0])
            sep = str(args[1]) if len(args) >= 2 and args[1] is not None else ","
            parts = s.split(sep) if sep else list(s)
            res = _LuaTable()
            for i, p in enumerate(parts, 1):
                res.set(i, p)
            return res

        st.set("sub", _s_sub)
        st.set("find", _s_find)
        st.set("match", _s_match)
        st.set("gsub", _s_gsub)
        st.set("format", _s_format)
        st.set("split", _s_split)
        st.set("byte", lambda args: float(ord(str(args[0])[int(_to_num(args[1])) - 1])) if len(args) >= 2 else float(ord(str(args[0])[0])))
        st.set("char", lambda args: "".join(chr(int(_to_num(a))) for a in args))
        env.define("string", st)

        # table library
        tb = _LuaTable()

        def _t_insert(args: List[Any]) -> None:
            t = args[0]
            if not isinstance(t, _LuaTable):
                raise _LuauError("table.insert expects table")
            n = t.array_len()
            if len(args) == 2:
                t.set(n + 1, args[1])
            elif len(args) >= 3:
                pos = int(_to_num(args[1]))
                val = args[2]
                for i in range(n, pos - 1, -1):
                    t.set(i + 1, t.get(i))
                t.set(pos, val)

        def _t_remove(args: List[Any]) -> Any:
            t = args[0]
            if not isinstance(t, _LuaTable):
                return None
            n = t.array_len()
            pos = int(_to_num(args[1])) if len(args) >= 2 and args[1] is not None else n
            if pos < 1 or pos > n:
                return None
            val = t.get(pos)
            for i in range(pos, n):
                t.set(i, t.get(i + 1))
            t.set(n, None)
            return val

        def _t_concat(args: List[Any]) -> str:
            t = args[0]
            if not isinstance(t, _LuaTable):
                return ""
            sep = str(args[1]) if len(args) >= 2 and args[1] is not None else ""
            i = int(_to_num(args[2])) if len(args) >= 3 and args[2] is not None else 1
            j = int(_to_num(args[3])) if len(args) >= 4 and args[3] is not None else t.array_len()
            return sep.join(_lua_tostring(t.get(k)) for k in range(i, j + 1))

        def _t_sort(args: List[Any]) -> None:
            t = args[0]
            if not isinstance(t, _LuaTable):
                return
            comp = args[1] if len(args) >= 2 else None
            n = t.array_len()
            items = [t.get(i) for i in range(1, n + 1)]
            if comp is None:
                from functools import cmp_to_key

                def _cmp(a: Any, b: Any) -> int:
                    if _lua_lt(a, b):
                        return -1
                    if _lua_lt(b, a):
                        return 1
                    return 0

                items.sort(key=cmp_to_key(_cmp))
            else:
                from functools import cmp_to_key

                def _cmp_fn(a: Any, b: Any) -> int:
                    if _is_truthy(self._call(comp, [a, b])):
                        return -1
                    if _is_truthy(self._call(comp, [b, a])):
                        return 1
                    return 0

                items.sort(key=cmp_to_key(_cmp_fn))
            for i, val in enumerate(items, 1):
                t.set(i, val)

        def _t_unpack(args: List[Any]) -> _Multi:
            t = args[0]
            if not isinstance(t, _LuaTable):
                return _Multi([])
            i = int(_to_num(args[1])) if len(args) >= 2 and args[1] is not None else 1
            j = int(_to_num(args[2])) if len(args) >= 3 and args[2] is not None else t.array_len()
            return _Multi([t.get(k) for k in range(i, j + 1)])

        def _t_pack(args: List[Any]) -> _LuaTable:
            t = _LuaTable()
            for i, v in enumerate(args, 1):
                t.set(i, v)
            t.set("n", float(len(args)))
            return t

        def _t_clone(args: List[Any]) -> _LuaTable:
            src = args[0]
            out = _LuaTable()
            if isinstance(src, _LuaTable):
                out.data = dict(src.data)
                out.mt = src.mt
            return out

        def _t_find(args: List[Any]) -> Any:
            t = args[0]
            needle = args[1]
            if not isinstance(t, _LuaTable):
                return None
            init = int(_to_num(args[2])) if len(args) >= 3 and args[2] is not None else 1
            n = t.array_len()
            for i in range(init, n + 1):
                if _lua_eq(t.get(i), needle):
                    return float(i)
            return None

        tb.set("insert", _t_insert)
        tb.set("remove", _t_remove)
        tb.set("concat", _t_concat)
        tb.set("sort", _t_sort)
        tb.set("unpack", _t_unpack)
        tb.set("pack", _t_pack)
        tb.set("clone", _t_clone)
        tb.set("find", _t_find)
        env.define("table", tb)
        env.define("unpack", _t_unpack)

        # Roblox Vector3 / CFrame / Color3 / Enum stubs
        vec3 = _LuaTable()

        def _v3_new(args: List[Any]) -> _LuaTable:
            t = _LuaTable()
            x = _to_num(args[0]) if len(args) >= 1 and args[0] is not None else 0.0
            y = _to_num(args[1]) if len(args) >= 2 and args[1] is not None else 0.0
            z = _to_num(args[2]) if len(args) >= 3 and args[2] is not None else 0.0
            t.set("X", x)
            t.set("Y", y)
            t.set("Z", z)
            t.set("x", x)
            t.set("y", y)
            t.set("z", z)
            t.set(1, x)
            t.set(2, y)
            t.set(3, z)
            return t

        vec3.set("new", _v3_new)
        vec3.set("zero", _v3_new([0.0, 0.0, 0.0]))
        vec3.set("one", _v3_new([1.0, 1.0, 1.0]))
        env.define("Vector3", vec3)

        enum_tbl = _LuaTable()
        part_type = _LuaTable()
        for nm in ("Block", "Ball", "Cylinder", "Wedge", "CornerWedge"):
            part_type.set(nm, nm)
        enum_tbl.set("PartType", part_type)
        env.define("Enum", enum_tbl)

        # Core globals
        def _ipairs(args: List[Any]) -> _Multi:
            t = args[0]
            def _it(a: List[Any]) -> _Multi:
                tbl, idx = a[0], int(_to_num(a[1])) + 1
                if isinstance(tbl, _LuaTable):
                    v = tbl.get(idx)
                    if v is not None:
                        return _Multi([float(idx), v])
                return _Multi([None])
            return _Multi([_it, t, 0.0])

        def _next(args: List[Any]) -> _Multi:
            t = args[0]
            if not isinstance(t, _LuaTable):
                return _Multi([None])
            k = args[1] if len(args) >= 2 else None
            keys = list(t.data.keys())
            if k is None:
                if not keys:
                    return _Multi([None])
                tk = keys[0]
                return _Multi([_untag_key(tk), t.data[tk]])
            ltk = _lkey(k)
            try:
                pos = keys.index(ltk)
            except ValueError:
                return _Multi([None])
            if pos + 1 >= len(keys):
                return _Multi([None])
            ntk = keys[pos + 1]
            return _Multi([_untag_key(ntk), t.data[ntk]])

        def _pairs(args: List[Any]) -> _Multi:
            return _Multi([_next, args[0], None])

        def _tonumber(args: List[Any]) -> Any:
            v = args[0] if args else None
            if len(args) >= 2 and args[1] is not None:
                base = int(_to_num(args[1]))
                try:
                    return float(int(str(v).strip(), base))
                except ValueError:
                    return None
            if isinstance(v, bool) or v is None:
                return None
            if isinstance(v, (int, float)):
                return float(v)
            try:
                return float(str(v).strip())
            except ValueError:
                return None

        def _type(args: List[Any]) -> str:
            v = args[0] if args else None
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
            if isinstance(v, _LuaClosure) or callable(v):
                return "function"
            return "userdata"

        def _select(args: List[Any]) -> Any:
            if not args:
                return None
            idx = args[0]
            rest = args[1:]
            if idx == "#":
                return float(len(rest))
            k = int(_to_num(idx))
            if k < 0:
                k = len(rest) + 1 + k
            if k < 1 or k > len(rest):
                return _Multi([])
            return _Multi(rest[k - 1:])

        def _pcall(args: List[Any]) -> _Multi:
            fn = args[0]
            try:
                res = self._call(fn, args[1:])
                return _Multi([True] + _expand_vals(res))
            except Exception as exc:
                return _Multi([False, str(exc)])

        def _assert(args: List[Any]) -> _Multi:
            if not args or not _is_truthy(args[0]):
                msg = _lua_tostring(args[1]) if len(args) >= 2 else "assertion failed!"
                raise _LuauError(msg)
            return _Multi(args)

        def _setmetatable(args: List[Any]) -> Any:
            t, mt_val = args[0], args[1] if len(args) >= 2 else None
            if isinstance(t, _LuaTable):
                t.mt = mt_val if isinstance(mt_val, _LuaTable) else None
            return t

        env.define("ipairs", _ipairs)
        env.define("pairs", _pairs)
        env.define("next", _next)
        env.define("tonumber", _tonumber)
        env.define("tostring", lambda args: _lua_tostring(args[0]) if args else "nil")
        env.define("type", _type)
        env.define("typeof", _type)
        env.define("select", _select)
        env.define("pcall", _pcall)
        env.define("xpcall", _pcall)
        env.define("assert", _assert)
        env.define("error", lambda args: (_ for _ in ()).throw(_LuauError(_lua_tostring(args[0]) if args else "error")))
        env.define("rawget", lambda args: args[0].data.get(_lkey(args[1])) if isinstance(args[0], _LuaTable) else None)
        env.define("rawset", lambda args: (args[0].set(args[1], args[2]), args[0])[1] if isinstance(args[0], _LuaTable) else None)
        env.define("rawequal", lambda args: _lua_eq(args[0], args[1]))
        env.define("rawlen", lambda args: float(args[0].array_len()) if isinstance(args[0], _LuaTable) else float(len(str(args[0]))))
        env.define("setmetatable", _setmetatable)
        env.define("getmetatable", lambda args: args[0].mt if isinstance(args[0], _LuaTable) else None)
        env.define("print", lambda args: None)
        env.define("warn", lambda args: None)
        return env

    def _call(self, fn: Any, args: List[Any]) -> Any:
        fn = _first_val(fn)
        if callable(fn):
            return fn(args)
        if isinstance(fn, _LuaClosure):
            c_env = _LuaEnv(fn.env)
            for i, p in enumerate(fn.params):
                c_env.define(p, args[i] if i < len(args) else None)
            if fn.has_vararg:
                c_env.vars["..."] = args[len(fn.params):]
            try:
                self._exec_block(fn.body, c_env)
            except _ReturnSignal as rs:
                if not rs.values:
                    return None
                if len(rs.values) == 1:
                    return rs.values[0]
                return _Multi(rs.values)
            return None
        raise _LuauError(f"Attempt to call non-function ({type(fn).__name__})")

    def _eval_expr_list(self, exprs: List[Any], env: _LuaEnv) -> List[Any]:
        if not exprs:
            return []
        out: List[Any] = []
        for i in range(len(exprs) - 1):
            out.append(_first_val(self._eval(exprs[i], env)))
        out.extend(_expand_vals(self._eval(exprs[-1], env)))
        return out

    def _assign_target(self, target: Any, val: Any, env: _LuaEnv) -> None:
        kind = target[0]
        val = _first_val(val)
        if kind == "var":
            env.set_existing(target[1], val)
        elif kind == "index":
            obj = _first_val(self._eval(target[1], env))
            key = _first_val(self._eval(target[2], env))
            if not isinstance(obj, _LuaTable):
                raise _LuauError("Attempt to index non-table")
            obj.set(key, val)
        else:
            raise _LuauError(f"Invalid assignment target: {kind}")

    def _eval_binop(self, op: str, lv: Any, rv: Any) -> Any:
        lv = _first_val(lv)
        rv = _first_val(rv)
        if op == "+":
            return _to_num(lv) + _to_num(rv)
        if op == "-":
            return _to_num(lv) - _to_num(rv)
        if op == "*":
            return _to_num(lv) * _to_num(rv)
        if op == "/":
            return _safe_div(_to_num(lv), _to_num(rv))
        if op == "//":
            return _safe_idiv(_to_num(lv), _to_num(rv))
        if op == "%":
            return _safe_mod(_to_num(lv), _to_num(rv))
        if op == "^":
            return _safe_pow(_to_num(lv), _to_num(rv))
        if op == "..":
            return _lua_tostring(lv) + _lua_tostring(rv)
        if op == "==":
            return _lua_eq(lv, rv)
        if op == "~=":
            return not _lua_eq(lv, rv)
        if op == "<":
            return _lua_lt(lv, rv)
        if op == ">":
            return _lua_lt(rv, lv)
        if op == "<=":
            return _lua_lt(lv, rv) or _lua_eq(lv, rv)
        if op == ">=":
            return _lua_lt(rv, lv) or _lua_eq(lv, rv)
        raise _LuauError(f"Unknown binary op: {op}")

    def _eval(self, node: Any, env: _LuaEnv) -> Any:
        self._tick()
        kind = node[0]
        if kind == "lit":
            return node[1]
        if kind == "var":
            return env.get(node[1])
        if kind == "vararg":
            e: Optional[_LuaEnv] = env
            while e is not None:
                if "..." in e.vars:
                    return _Multi(e.vars["..."])
                e = e.parent
            return _Multi([])
        if kind == "paren":
            return _first_val(self._eval(node[1], env))
        if kind == "un":
            op = node[1]
            v = _first_val(self._eval(node[2], env))
            if op == "-":
                return -_to_num(v)
            if op == "not":
                return not _is_truthy(v)
            if op == "#":
                if isinstance(v, _LuaTable):
                    return float(v.array_len())
                if isinstance(v, str):
                    return float(len(v))
                raise _LuauError("Attempt to get length of invalid type")
        if kind == "bin":
            op = node[1]
            if op == "and":
                lv = _first_val(self._eval(node[2], env))
                if not _is_truthy(lv):
                    return lv
                return self._eval(node[3], env)
            if op == "or":
                lv = _first_val(self._eval(node[2], env))
                if _is_truthy(lv):
                    return lv
                return self._eval(node[3], env)
            lv = self._eval(node[2], env)
            rv = self._eval(node[3], env)
            return self._eval_binop(op, lv, rv)
        if kind == "index":
            obj = _first_val(self._eval(node[1], env))
            key = _first_val(self._eval(node[2], env))
            if isinstance(obj, _LuaTable):
                return obj.get(key)
            if isinstance(obj, str):
                s_tbl = self.globals.get("string")
                if isinstance(s_tbl, _LuaTable):
                    return s_tbl.get(key)
            raise _LuauError(f"Attempt to index {type(obj).__name__}")
        if kind == "call":
            fn = _first_val(self._eval(node[1], env))
            args = self._eval_expr_list(node[2], env)
            return self._call(fn, args)
        if kind == "method_call":
            obj = _first_val(self._eval(node[1], env))
            mname = node[2]
            if isinstance(obj, _LuaTable):
                fn = obj.get(mname)
            elif isinstance(obj, str):
                s_tbl = self.globals.get("string")
                fn = s_tbl.get(mname) if isinstance(s_tbl, _LuaTable) else None
            else:
                raise _LuauError(f"Attempt to call method on {type(obj).__name__}")
            args = [obj] + self._eval_expr_list(node[3], env)
            return self._call(fn, args)
        if kind == "func":
            return _LuaClosure(node[1], node[2], node[3], env)
        if kind == "table":
            tbl = _LuaTable()
            entries = node[1]
            arr_i = 1
            for idx_e, (k_expr, v_expr) in enumerate(entries):
                if k_expr is None:
                    if idx_e == len(entries) - 1:
                        vals = _expand_vals(self._eval(v_expr, env))
                        for vv in vals:
                            tbl.set(arr_i, vv)
                            arr_i += 1
                    else:
                        val = _first_val(self._eval(v_expr, env))
                        tbl.set(arr_i, val)
                        arr_i += 1
                else:
                    k = _first_val(self._eval(k_expr, env))
                    v = _first_val(self._eval(v_expr, env))
                    tbl.set(k, v)
            return tbl
        if kind == "if_expr":
            if _is_truthy(self._eval(node[1], env)):
                return self._eval(node[2], env)
            for ec, ev in node[3]:
                if _is_truthy(self._eval(ec, env)):
                    return self._eval(ev, env)
            return self._eval(node[4], env)
        raise _LuauError(f"Unknown expr node: {kind}")

    def _exec_block(self, stmts: List[Any], env: _LuaEnv) -> None:
        for st in stmts:
            self._tick()
            kind = st[0]
            if kind == "nop":
                continue
            elif kind == "local":
                names, exprs = st[1], st[2]
                vals = self._eval_expr_list(exprs, env)
                for i, nm in enumerate(names):
                    env.define(nm, vals[i] if i < len(vals) else None)
            elif kind == "local_func":
                name, fnode = st[1], st[2]
                env.define(name, None)
                env.define(name, _LuaClosure(fnode[1], fnode[2], fnode[3], env))
            elif kind == "func_def":
                parts, fnode = st[1], st[2]
                closure = _LuaClosure(fnode[1], fnode[2], fnode[3], env)
                if len(parts) == 1:
                    env.set_existing(parts[0], closure)
                else:
                    cur = env.get(parts[0])
                    for p in parts[1:-1]:
                        if not isinstance(cur, _LuaTable):
                            raise _LuauError(f"Cannot index {p}")
                        cur = cur.get(p)
                    if not isinstance(cur, _LuaTable):
                        raise _LuauError(f"Cannot assign method/field {parts[-1]}")
                    cur.set(parts[-1], closure)
            elif kind == "assign":
                targets, rhs_exprs = st[1], st[2]
                vals = self._eval_expr_list(rhs_exprs, env)
                for i, tgt in enumerate(targets):
                    self._assign_target(tgt, vals[i] if i < len(vals) else None, env)
            elif kind == "aug_assign":
                tgt, op, rhs = st[1], st[2], st[3]
                cur = self._eval(tgt, env)
                rv = self._eval(rhs, env)
                base_op = op[:-1]
                self._assign_target(tgt, self._eval_binop(base_op, cur, rv), env)
            elif kind == "expr_stmt":
                self._eval(st[1], env)
            elif kind == "if":
                ran = False
                for cond, body in st[1]:
                    if _is_truthy(self._eval(cond, env)):
                        self._exec_block(body, _LuaEnv(env))
                        ran = True
                        break
                if not ran and st[2]:
                    self._exec_block(st[2], _LuaEnv(env))
            elif kind == "do":
                self._exec_block(st[1], _LuaEnv(env))
            elif kind == "while":
                while _is_truthy(self._eval(st[1], env)):
                    try:
                        self._exec_block(st[2], _LuaEnv(env))
                    except _ContinueSignal:
                        continue
                    except _BreakSignal:
                        break
            elif kind == "repeat":
                while True:
                    sub = _LuaEnv(env)
                    try:
                        self._exec_block(st[1], sub)
                    except _ContinueSignal:
                        pass
                    except _BreakSignal:
                        break
                    if _is_truthy(self._eval(st[2], sub)):
                        break
            elif kind == "for_num":
                var, s_e, e_e, st_e, body = st[1], st[2], st[3], st[4], st[5]
                cur = _to_num(self._eval(s_e, env))
                limit = _to_num(self._eval(e_e, env))
                step = _to_num(self._eval(st_e, env))
                if step == 0.0:
                    raise _LuauError("For loop step cannot be zero")
                while (step > 0 and cur <= limit) or (step < 0 and cur >= limit):
                    sub = _LuaEnv(env)
                    sub.define(var, cur)
                    try:
                        self._exec_block(body, sub)
                    except _ContinueSignal:
                        pass
                    except _BreakSignal:
                        break
                    cur += step
            elif kind == "for_in":
                names, iters, body = st[1], st[2], st[3]
                ivals = self._eval_expr_list(iters, env)
                fn = ivals[0] if len(ivals) >= 1 else None
                state = ivals[1] if len(ivals) >= 2 else None
                ctrl = ivals[2] if len(ivals) >= 3 else None
                while True:
                    self._tick()
                    res = _expand_vals(self._call(fn, [state, ctrl]))
                    if not res or res[0] is None:
                        break
                    ctrl = res[0]
                    sub = _LuaEnv(env)
                    for i, nm in enumerate(names):
                        sub.define(nm, res[i] if i < len(res) else None)
                    try:
                        self._exec_block(body, sub)
                    except _ContinueSignal:
                        pass
                    except _BreakSignal:
                        break
            elif kind == "return":
                vals = self._eval_expr_list(st[1], env)
                raise _ReturnSignal(vals)
            elif kind == "break":
                raise _BreakSignal()
            elif kind == "continue":
                raise _ContinueSignal()

    def run(self, src: str) -> Any:
        tokens = _lex_luau(src)
        parser = _LuauParser(tokens)
        stmts = parser.parse_block()
        if parser.peek()[0] != "EOF":
            raise _LuauError(f"Unexpected trailing token: {parser.peek()}")
        try:
            self._exec_block(stmts, self.globals)
        except _ReturnSignal as rs:
            return rs.values[0] if rs.values else None
        return None


def _lua_pattern_to_regex(pat: str) -> str:
    """Convert basic Lua pattern classes to Python regex."""
    out: List[str] = []
    i = 0
    n = len(pat)
    cls_map = {
        "a": "A-Za-z", "d": "0-9", "w": "A-Za-z0-9_", "s": r"\s",
        "l": "a-z", "u": "A-Z", "A": "^A-Za-z", "D": "^0-9",
        "W": "^A-Za-z0-9_", "S": r"\S",
    }
    while i < n:
        c = pat[i]
        if c == "%" and i + 1 < n:
            nxt = pat[i + 1]
            if nxt in cls_map:
                out.append(f"[{cls_map[nxt]}]")
            else:
                out.append(re.escape(nxt))
            i += 2
        elif c == "-":
            # Lua lazy quantifier when following a quantified atom
            if out and out[-1] in ("*", "+", "?", "]", "."):
                out.append("*?")
            else:
                out.append(re.escape(c))
            i += 1
        elif c in (".", "*", "+", "?", "^", "$", "(", ")", "[", "]"):
            out.append(c)
            i += 1
        else:
            out.append(re.escape(c))
            i += 1
    return "".join(out)


# ---------------------------------------------------------------------------
# Luau Block Preset Audit
# ---------------------------------------------------------------------------

def _extract_vec3(val: Any, default: Tuple[float, float, float]) -> Tuple[Tuple[float, float, float], bool]:
    """Extract (x, y, z) from a Lua table (array or {x,y,z}/{X,Y,Z}). Returns (vec, ok)."""
    if val is None:
        return (default, True)
    if isinstance(val, _LuaTable):
        x = val.get(1)
        if x is None:
            x = val.get("x")
        if x is None:
            x = val.get("X")
        y = val.get(2)
        if y is None:
            y = val.get("y")
        if y is None:
            y = val.get("Y")
        z = val.get(3)
        if z is None:
            z = val.get("z")
        if z is None:
            z = val.get("Z")
        if x is None and y is None and z is None:
            return (default, True)
        try:
            fx = float(x) if x is not None else 0.0
            fy = float(y) if y is not None else 0.0
            fz = float(z) if z is not None else 0.0
            if isinstance(x, bool) or isinstance(y, bool) or isinstance(z, bool):
                return (default, False)
            return ((fx, fy, fz), True)
        except (TypeError, ValueError):
            return (default, False)
    return (default, False)


def _lookup_alias(tbl: _LuaTable, keys: Tuple[str, ...]) -> Any:
    """Explicit None-check lookup (NEVER falsy `or`!)."""
    for k in keys:
        v = tbl.get(k)
        if v is not None:
            return v
    return None


def _euler_deg_to_mat3(rx: float, ry: float, rz: float) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]:
    """Build 3x3 rotation matrix from Euler degrees (XYZ intrinsic / Roblox style)."""
    ax = math.radians(rx)
    ay = math.radians(ry)
    az = math.radians(rz)
    cx, sx = math.cos(ax), math.sin(ax)
    cy, sy = math.cos(ay), math.sin(ay)
    cz, sz = math.cos(az), math.sin(az)
    # R = Rx * Ry * Rz
    return (
        (cy * cz, -cy * sz, sy),
        (cx * sz + sx * sy * cz, cx * cz - sx * sy * sz, -sx * cy),
        (sx * sz - cx * sy * cz, sx * cz + cx * sy * sz, cx * cy),
    )


def _mat3_mul_vec(
    m: Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]],
    x: float, y: float, z: float,
) -> Tuple[float, float, float]:
    return (
        m[0][0] * x + m[0][1] * y + m[0][2] * z,
        m[1][0] * x + m[1][1] * y + m[1][2] * z,
        m[2][0] * x + m[2][1] * y + m[2][2] * z,
    )


def _block_faces(
    part_idx: int,
    pos: Tuple[float, float, float],
    size: Tuple[float, float, float],
    rot: Tuple[float, float, float],
) -> List[Tuple[int, Tuple[float, float, float], List[Tuple[float, float, float]], float, float, float, float, float, float]]:
    """Return 6 oriented faces for a Block part.

    Each face: (part_idx, unit_normal, [v0,v1,v2,v3], xmin, xmax, ymin, ymax, zmin, zmax).
    """
    px, py, pz = pos
    hx, hy, hz = 0.5 * size[0], 0.5 * size[1], 0.5 * size[2]
    rm = _euler_deg_to_mat3(rot[0], rot[1], rot[2])

    local_faces = (
        ((1.0, 0.0, 0.0), ((hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (hx, -hy, hz))),
        ((-1.0, 0.0, 0.0), ((-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz), (-hx, -hy, -hz))),
        ((0.0, 1.0, 0.0), ((-hx, hy, -hz), (-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz))),
        ((0.0, -1.0, 0.0), ((-hx, -hy, hz), (-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz))),
        ((0.0, 0.0, 1.0), ((-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz))),
        ((0.0, 0.0, -1.0), ((hx, -hy, -hz), (-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz))),
    )
    out = []
    for ln, lverts in local_faces:
        wn = _mat3_mul_vec(rm, ln[0], ln[1], ln[2])
        wverts = []
        xs = []
        ys = []
        zs = []
        for vx, vy, vz in lverts:
            rv = _mat3_mul_vec(rm, vx, vy, vz)
            wx, wy, wz = px + rv[0], py + rv[1], pz + rv[2]
            wverts.append((wx, wy, wz))
            xs.append(wx)
            ys.append(wy)
            zs.append(wz)
        out.append((part_idx, wn, wverts, min(xs), max(xs), min(ys), max(ys), min(zs), max(zs)))
    return out


def _faces_overlap_area(
    fa: Tuple[int, Tuple[float, float, float], List[Tuple[float, float, float]], float, float, float, float, float, float],
    fb: Tuple[int, Tuple[float, float, float], List[Tuple[float, float, float]], float, float, float, float, float, float],
    eps: float,
) -> bool:
    if fa[0] == fb[0]:
        return False
    na = fa[1]
    nb = fb[1]
    dot = na[0] * nb[0] + na[1] * nb[1] + na[2] * nb[2]
    if abs(dot) < COS_COPLANAR_MAX_ANGLE:
        return False
    va = fa[2]
    vb = fb[2]
    a0 = va[0]
    for pt in vb:
        if abs(_safe_plane_dist(na, a0, pt)) > eps:
            return False

    # Project onto dominant axis of na
    ax, ay, az = abs(na[0]), abs(na[1]), abs(na[2])
    if ax >= ay and ax >= az:
        pa = [(v[1], v[2]) for v in va]
        pb = [(v[1], v[2]) for v in vb]
    elif ay >= az:
        pa = [(v[0], v[2]) for v in va]
        pb = [(v[0], v[2]) for v in vb]
    else:
        pa = [(v[0], v[1]) for v in va]
        pb = [(v[0], v[1]) for v in vb]

    clipped = _clip_convex_poly_2d(pb, pa)
    if len(clipped) < 3:
        return False
    return _poly_area_2d(clipped) > BLOCK_FACE_AREA_EPS


def _audit_preset_table(preset: _LuaTable, eps: float, stats: Dict[str, int]) -> None:
    parts_tbl = _lookup_alias(preset, ("parts", "Parts"))
    if not isinstance(parts_tbl, _LuaTable):
        return

    faces: List[Tuple[int, Tuple[float, float, float], List[Tuple[float, float, float]], float, float, float, float, float, float]] = []
    # Iterate ALL entries (BOTH array indices AND dict/hash entries!)
    all_parts = parts_tbl.iter_all_values()
    for p_idx, part in enumerate(all_parts):
        if not isinstance(part, _LuaTable):
            continue
        stats["parts_checked"] += 1

        pos_raw = _lookup_alias(part, POS_ALIAS_KEYS)
        size_raw = _lookup_alias(part, SIZE_ALIAS_KEYS)
        rot_raw = _lookup_alias(part, ROT_ALIAS_KEYS)
        shape_raw = _lookup_alias(part, SHAPE_ALIAS_KEYS)

        pos, pos_ok = _extract_vec3(pos_raw, (0.0, 0.0, 0.0))
        size, size_ok = _extract_vec3(size_raw, (1.0, 1.0, 1.0))
        rot, rot_ok = _extract_vec3(rot_raw, (0.0, 0.0, 0.0))

        if not pos_ok or not size_ok:
            stats["parse_errors"] += 1
            continue

        px, py, pz = pos
        sx, sy, sz = size
        rx, ry, rz = rot

        rot_finite = rot_ok and math.isfinite(rx) and math.isfinite(ry) and math.isfinite(rz)
        if not rot_finite:
            stats["non_finite_rotations"] += 1

        # Independent OOB and non-positive size checks (never skip OOB when size <= 0!)
        pos_finite = math.isfinite(px) and math.isfinite(py) and math.isfinite(pz)
        if not pos_finite or abs(px) > 40.0 or abs(pz) > 40.0 or py < -18.0 or py > 56.0:
            stats["out_of_bounds_parts"] += 1

        size_finite = math.isfinite(sx) and math.isfinite(sy) and math.isfinite(sz)
        if not size_finite or sx <= 0.0 or sy <= 0.0 or sz <= 0.0:
            stats["non_positive_sizes"] += 1

        # Determine shape (exclude non-Block shapes from Block face overlap)
        shape = "Block"
        if shape_raw is None:
            for sk in ("s", "S"):
                sv = part.get(sk)
                if isinstance(sv, str):
                    shape_raw = sv
                    break
        if shape_raw is not None:
            s_str = str(shape_raw)
            if s_str.startswith("Enum.PartType."):
                s_str = s_str.split(".")[-1]
            shape = s_str
        if shape.lower() != "block":
            continue

        if not (pos_finite and size_finite and rot_finite and sx > 0.0 and sy > 0.0 and sz > 0.0):
            continue

        faces.extend(_block_faces(p_idx, pos, size, rot))

    # Fast 3D AABB sweep-and-prune for Block face overlaps
    if len(faces) >= 2:
        faces.sort(key=lambda f: f[3])
        nf = len(faces)
        for i in range(nf):
            fa = faces[i]
            a_xmax = fa[4] + eps
            a_ymin = fa[5] - eps
            a_ymax = fa[6] + eps
            a_zmin = fa[7] - eps
            a_zmax = fa[8] + eps
            for j in range(i + 1, nf):
                fb = faces[j]
                if fb[3] > a_xmax:
                    break
                if fb[5] > a_ymax or fb[6] < a_ymin:
                    continue
                if fb[7] > a_zmax or fb[8] < a_zmin:
                    continue
                if _faces_overlap_area(fa, fb, eps):
                    stats["zfight_pairs"] += 1


def _audit_luau_file(path: str, eps: float) -> Dict[str, int]:
    stats: Dict[str, int] = {
        "files_checked": 1,
        "presets_checked": 0,
        "parts_checked": 0,
        "zfight_pairs": 0,
        "out_of_bounds_parts": 0,
        "non_positive_sizes": 0,
        "non_finite_rotations": 0,
        "parse_errors": 0,
    }
    try:
        with open(path, "r", encoding="utf-8") as fh:
            src = fh.read()
    except OSError:
        stats["parse_errors"] += 1
        return stats

    try:
        vm = _LuauVM()
        result = vm.run(src)
    except Exception:
        stats["parse_errors"] += 1
        return stats

    if not isinstance(result, _LuaTable):
        return stats

    # Single preset returned directly (`return { parts = { ... } }`)
    if _lookup_alias(result, ("parts", "Parts")) is not None:
        stats["presets_checked"] += 1
        _audit_preset_table(result, eps, stats)
        return stats

    # List/dict/mixed presets table (`return { {parts=...}, RoomA = {parts=...} }`)
    for entry in result.iter_all_values():
        if isinstance(entry, _LuaTable) and _lookup_alias(entry, ("parts", "Parts")) is not None:
            stats["presets_checked"] += 1
            _audit_preset_table(entry, eps, stats)
    return stats


def _audit_blocks_dir(blocks_dir: str, eps: float) -> Dict[str, Any]:
    totals: Dict[str, Any] = {
        "files_checked": 0,
        "presets_checked": 0,
        "parts_checked": 0,
        "zfight_pairs": 0,
        "out_of_bounds_parts": 0,
        "non_positive_sizes": 0,
        "non_finite_rotations": 0,
        "parse_errors": 0,
        "missing_dir": False,
    }
    if not os.path.isdir(blocks_dir):
        totals["missing_dir"] = True
        totals["parse_errors"] = 1
        return totals

    luau_files: List[str] = []
    for root, _, files in os.walk(blocks_dir):
        for fn in sorted(files):
            if fn.lower().endswith(".luau"):
                luau_files.append(os.path.join(root, fn))
    luau_files.sort()

    for path in luau_files:
        res = _audit_luau_file(path, eps)
        for k, v in res.items():
            totals[k] += v
    return totals


# ---------------------------------------------------------------------------
# CLI & Main Entrypoint
# ---------------------------------------------------------------------------

class _JsonAwareParser(argparse.ArgumentParser):
    def __init__(self, *args: Any, json_mode: bool = False, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._json_mode = json_mode

    def error(self, message: str) -> None:
        if self._json_mode:
            print(json.dumps({"error": message, "ok": False}))
        else:
            sys.stderr.write(f"error: {message}\n")
        sys.exit(1)


def _emit_error(msg: str, json_mode: bool) -> int:
    if json_mode:
        print(json.dumps({"error": msg, "ok": False}))
    else:
        sys.stderr.write(f"error: {msg}\n")
    return 1


def _preprocess_argv(argv: List[str]) -> Tuple[List[str], Optional[float], Optional[str]]:
    """Pre-extract --eps so negative values like `--eps -1e-3` don't trip argparse."""
    out: List[str] = []
    eps_val: Optional[float] = None
    eps_err: Optional[str] = None
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == "--eps":
            if i + 1 >= len(argv):
                eps_err = "argument --eps: expected one argument"
                break
            raw = argv[i + 1]
            try:
                eps_val = float(raw)
            except ValueError:
                eps_err = f"argument --eps: invalid float value: {raw!r}"
                break
            i += 2
            continue
        if tok.startswith("--eps="):
            raw = tok[len("--eps="):]
            try:
                eps_val = float(raw)
            except ValueError:
                eps_err = f"argument --eps: invalid float value: {raw!r}"
                break
            i += 1
            continue
        out.append(tok)
        i += 1
    return (out, eps_val, eps_err)


def main(argv: Optional[List[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    json_mode = "--json" in raw_argv

    try:
        cleaned_argv, pre_eps, pre_err = _preprocess_argv(raw_argv)
        if pre_err is not None:
            return _emit_error(pre_err, json_mode)

        parser = _JsonAwareParser(
            description="Pure-Python 3 GLB + Luau 3D Z-Fighting & Geometry Auditor",
            json_mode=json_mode,
        )
        parser.add_argument("--glb-dir", default=".", help="Directory containing .glb files")
        parser.add_argument("--blocks-dir", default=".", help="Directory containing .luau block presets")
        parser.add_argument("--eps", type=float, default=1e-3, help="Coplanarity epsilon (default 1e-3)")
        parser.add_argument("--json", action="store_true", help="Emit JSON output on stdout")
        parser.add_argument("--strict", action="store_true", help="Exit 1 if any defect or error is found")
        parser.add_argument("--skip-glb", action="store_true", help="Skip GLB audit")
        parser.add_argument("--skip-blocks", action="store_true", help="Skip Luau block audit")

        args = parser.parse_args(cleaned_argv)
        json_mode = bool(args.json)
        eps = pre_eps if pre_eps is not None else args.eps

        if not math.isfinite(eps) or eps <= 0.0 or eps < MIN_VALID_EPS:
            return _emit_error(
                f"invalid --eps value: {eps!r} (must be finite and >= {MIN_VALID_EPS})",
                json_mode,
            )

        glb_res: Dict[str, Any] = {
            "files_checked": 0,
            "triangles_checked": 0,
            "zfight_pairs": 0,
            "degenerate_triangles": 0,
            "nan_inf_vertices": 0,
            "non_finite_transforms": 0,
            "truncated_buffers": 0,
            "out_of_range_indices": 0,
            "node_cycles": 0,
            "hierarchy_expansion_limit": 0,
            "parse_errors": 0,
            "missing_dir": False,
        }
        blocks_res: Dict[str, Any] = {
            "files_checked": 0,
            "presets_checked": 0,
            "parts_checked": 0,
            "zfight_pairs": 0,
            "out_of_bounds_parts": 0,
            "non_positive_sizes": 0,
            "non_finite_rotations": 0,
            "parse_errors": 0,
            "missing_dir": False,
        }

        if not args.skip_glb:
            glb_res = _audit_glb_dir(args.glb_dir, eps)
        if not args.skip_blocks:
            blocks_res = _audit_blocks_dir(args.blocks_dir, eps)

        glb_defects = (
            glb_res["zfight_pairs"]
            + glb_res["degenerate_triangles"]
            + glb_res["nan_inf_vertices"]
            + glb_res["non_finite_transforms"]
            + glb_res["truncated_buffers"]
            + glb_res["out_of_range_indices"]
            + glb_res["node_cycles"]
            + glb_res["hierarchy_expansion_limit"]
            + glb_res["parse_errors"]
        )
        block_defects = (
            blocks_res["zfight_pairs"]
            + blocks_res["out_of_bounds_parts"]
            + blocks_res["non_positive_sizes"]
            + blocks_res["non_finite_rotations"]
            + blocks_res["parse_errors"]
        )
        total_defects = glb_defects + block_defects

        report = {
            "eps": eps,
            "glb": glb_res,
            "blocks": blocks_res,
            "zfight_pairs": glb_res["zfight_pairs"] + blocks_res["zfight_pairs"],
            "degenerate_triangles": glb_res["degenerate_triangles"],
            "nan_inf_vertices": glb_res["nan_inf_vertices"],
            "non_finite_transforms": glb_res["non_finite_transforms"],
            "truncated_buffers": glb_res["truncated_buffers"],
            "out_of_range_indices": glb_res["out_of_range_indices"],
            "node_cycles": glb_res["node_cycles"],
            "hierarchy_expansion_limit": glb_res["hierarchy_expansion_limit"],
            "out_of_bounds_parts": blocks_res["out_of_bounds_parts"],
            "non_positive_sizes": blocks_res["non_positive_sizes"],
            "non_finite_rotations": blocks_res["non_finite_rotations"],
            "parse_errors": glb_res["parse_errors"] + blocks_res["parse_errors"],
            "total_defects": total_defects,
            "ok": total_defects == 0,
        }

        if json_mode:
            print(json.dumps(report))
        else:
            print(
                f"GLB: {glb_res['files_checked']} files, {glb_res['triangles_checked']} tris, "
                f"zfight={glb_res['zfight_pairs']}, degen={glb_res['degenerate_triangles']}, "
                f"nan_inf={glb_res['nan_inf_vertices']}, nf_xform={glb_res['non_finite_transforms']}, "
                f"trunc={glb_res['truncated_buffers']}, oor_idx={glb_res['out_of_range_indices']}, "
                f"cycles={glb_res['node_cycles']}, hier_lim={glb_res['hierarchy_expansion_limit']}, "
                f"err={glb_res['parse_errors']}"
            )
            print(
                f"Blocks: {blocks_res['files_checked']} files, {blocks_res['presets_checked']} presets, "
                f"{blocks_res['parts_checked']} parts, zfight={blocks_res['zfight_pairs']}, "
                f"oob={blocks_res['out_of_bounds_parts']}, nonpos={blocks_res['non_positive_sizes']}, "
                f"nf_rot={blocks_res['non_finite_rotations']}, err={blocks_res['parse_errors']}"
            )
            print(f"Total defects: {total_defects} ({'OK' if total_defects == 0 else 'FAIL'})")

        if args.strict and total_defects > 0:
            return 1
        return 0
    except SystemExit as se:
        code = se.code
        return int(code) if isinstance(code, int) else 1
    except Exception as exc:
        return _emit_error(f"{type(exc).__name__}: {exc}", json_mode)


if __name__ == "__main__":
    sys.exit(main())
