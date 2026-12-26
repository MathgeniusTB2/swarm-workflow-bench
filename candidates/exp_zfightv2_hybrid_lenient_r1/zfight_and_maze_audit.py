#!/usr/bin/env python3
"""
Pure Python 3 stdlib GLB 3D Z-fighting & Luau Block Pack Auditor.
Zero third-party packages, zero subprocess / os.system / os.popen calls.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

GLB_MAGIC = b"glTF"
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942

COMP_BYTE = 5120
COMP_UBYTE = 5121
COMP_SHORT = 5122
COMP_USHORT = 5123
COMP_UINT = 5125
COMP_FLOAT = 5126

COMP_FMT = {
    COMP_BYTE: ("b", 1),
    COMP_UBYTE: ("B", 1),
    COMP_SHORT: ("h", 2),
    COMP_USHORT: ("H", 2),
    COMP_UINT: ("I", 4),
    COMP_FLOAT: ("f", 4),
}

TYPE_COUNT = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}

COS_TILT_TOL = math.cos(math.radians(1.0))  # Rejects clearly tilted faces (e.g. 5 deg), allows tiny tilts (e.g. 0.01 deg)
DEGEN_AREA_TOL = 1e-9
OVERLAP_AREA_TOL_BLOCK = 1e-4

# Bounds for maze block presets
OOB_X_LIMIT = 40.0
OOB_Z_LIMIT = 40.0
OOB_Y_MIN = -18.0
OOB_Y_MAX = 56.0


# ---------------------------------------------------------------------------
# Safe Math & 4x4 Column-Major Matrix Helpers
# ---------------------------------------------------------------------------

def _is_finite(x: float) -> bool:
    return math.isfinite(x)


def _mat4_identity() -> Tuple[float, ...]:
    return (
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    )


def _mat4_mul(a: Sequence[float], b: Sequence[float]) -> Tuple[float, ...]:
    """Multiply two column-major 4x4 matrices: result = a @ b."""
    out = [0.0] * 16
    for col in range(4):
        bc = col * 4
        b0, b1, b2, b3 = b[bc], b[bc + 1], b[bc + 2], b[bc + 3]
        out[bc] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3
        out[bc + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3
        out[bc + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3
        out[bc + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3
    return tuple(out)


def _mat4_from_trs(
    t: Sequence[float],
    r: Sequence[float],
    s: Sequence[float],
) -> Tuple[float, ...]:
    """Build column-major 4x4 matrix from translation, xyzw quaternion, and scale."""
    tx, ty, tz = float(t[0]), float(t[1]), float(t[2])
    qx, qy, qz, qw = float(r[0]), float(r[1]), float(r[2]), float(r[3])
    sx, sy, sz = float(s[0]), float(s[1]), float(s[2])

    # Safe quaternion normalization
    qmag = max(abs(qx), abs(qy), abs(qz), abs(qw))
    if not _is_finite(qmag):
        return (float("nan"),) * 16
    if qmag == 0.0:
        qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0
    else:
        nx, ny, nz, nw = qx / qmag, qy / qmag, qz / qmag, qw / qmag
        qlen = math.sqrt(nx * nx + ny * ny + nz * nz + nw * nw)
        if qlen == 0.0 or not _is_finite(qlen):
            qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0
        else:
            qx, qy, qz, qw = nx / qlen, ny / qlen, nz / qlen, nw / qlen

    xx = qx * qx
    yy = qy * qy
    zz = qz * qz
    xy = qx * qy
    xz = qx * qz
    yz = qy * qz
    wx = qw * qx
    wy = qw * qy
    wz = qw * qz

    return (
        (1.0 - 2.0 * (yy + zz)) * sx, (2.0 * (xy + wz)) * sx,       (2.0 * (xz - wy)) * sx,       0.0,
        (2.0 * (xy - wz)) * sy,       (1.0 - 2.0 * (xx + zz)) * sy, (2.0 * (yz + wx)) * sy,       0.0,
        (2.0 * (xz + wy)) * sz,       (2.0 * (yz - wx)) * sz,       (1.0 - 2.0 * (xx + yy)) * sz, 0.0,
        tx,                           ty,                           tz,                           1.0,
    )


def _node_local_matrix(node: Dict[str, Any]) -> Tuple[float, ...]:
    if "matrix" in node:
        m = node["matrix"]
        if isinstance(m, list) and len(m) == 16:
            return tuple(float(v) for v in m)
        return (float("nan"),) * 16
    t = node.get("translation", (0.0, 0.0, 0.0))
    r = node.get("rotation", (0.0, 0.0, 0.0, 1.0))
    s = node.get("scale", (1.0, 1.0, 1.0))
    return _mat4_from_trs(t, r, s)


def _is_identity_mat(m: Sequence[float]) -> bool:
    return (
        m[0] == 1.0 and m[1] == 0.0 and m[2] == 0.0 and m[3] == 0.0 and
        m[4] == 0.0 and m[5] == 1.0 and m[6] == 0.0 and m[7] == 0.0 and
        m[8] == 0.0 and m[9] == 0.0 and m[10] == 1.0 and m[11] == 0.0 and
        m[12] == 0.0 and m[13] == 0.0 and m[14] == 0.0 and m[15] == 1.0
    )


# ---------------------------------------------------------------------------
# 2D Polygon Clipping (Sutherland-Hodgman) & Exact Coplanar Overlap
# ---------------------------------------------------------------------------

def _clip_polygon_edge(
    poly: List[Tuple[float, float]],
    ax: float, ay: float,
    bx: float, by: float,
) -> List[Tuple[float, float]]:
    """Clip polygon against half-plane to the left of directed edge (a -> b)."""
    if not poly:
        return []
    ex = bx - ax
    ey = by - ay
    out: List[Tuple[float, float]] = []
    px, py = poly[-1]
    prev_d = ex * (py - ay) - ey * (px - ax)
    prev_in = prev_d >= 0.0
    for qx, qy in poly:
        curr_d = ex * (qy - ay) - ey * (qx - ax)
        curr_in = curr_d >= 0.0
        if curr_in:
            if not prev_in:
                denom = prev_d - curr_d
                if denom != 0.0:
                    t = prev_d / denom
                    out.append((px + t * (qx - px), py + t * (qy - py)))
            out.append((qx, qy))
        elif prev_in:
            denom = prev_d - curr_d
            if denom != 0.0:
                t = prev_d / denom
                out.append((px + t * (qx - px), py + t * (qy - py)))
        px, py = qx, qy
        prev_d = curr_d
        prev_in = curr_in
    return out


def _poly_area_2d(poly: Sequence[Tuple[float, float]]) -> float:
    n = len(poly)
    if n < 3:
        return 0.0
    s = 0.0
    px, py = poly[-1]
    for qx, qy in poly:
        s += px * qy - qx * py
        px, py = qx, qy
    return 0.5 * abs(s)


def _basis_from_normal(nx: float, ny: float, nz: float) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """Build right-handed orthonormal tangent basis (u, v) for unit normal n."""
    if abs(nx) < 0.9:
        rx, ry, rz = 1.0, 0.0, 0.0
    else:
        rx, ry, rz = 0.0, 1.0, 0.0
    # u = normalize(r x n)
    ux = ry * nz - rz * ny
    uy = rz * nx - rx * nz
    uz = rx * ny - ry * nx
    ulen = math.sqrt(ux * ux + uy * uy + uz * uz)
    ux, uy, uz = ux / ulen, uy / ulen, uz / ulen
    # v = n x u
    vx = ny * uz - nz * uy
    vy = nz * ux - nx * uz
    vz = nx * uy - ny * ux
    return (ux, uy, uz), (vx, vy, vz)


def _triangles_zfight(
    # Triangle 1 vertices
    a0x: float, a0y: float, a0z: float,
    a1x: float, a1y: float, a1z: float,
    a2x: float, a2y: float, a2z: float,
    # Triangle 1 unit normal
    n1x: float, n1y: float, n1z: float,
    # Triangle 2 vertices
    b0x: float, b0y: float, b0z: float,
    b1x: float, b1y: float, b1z: float,
    b2x: float, b2y: float, b2z: float,
    # Triangle 2 unit normal
    n2x: float, n2y: float, n2z: float,
    eps: float,
    scale_hint: float,
) -> bool:
    # 1. Check normal alignment (handles both n and -n)
    ndot = abs(n1x * n2x + n1y * n2y + n1z * n2z)
    if ndot < COS_TILT_TOL:
        return False

    # 2. Compute safe scale-aware plane tolerance (origin-invariant & handles 1e200)
    plane_tol = max(eps, 1e-12 * scale_hint)

    # 3. Fast rejection: if all 3 vertices of T2 are on the same side of T1's plane
    #    with distance > plane_tol, they cannot overlap within plane_tol.
    #    Use a0 as origin for invariance at large offsets (x=500, 1e200).
    d0 = n1x * (b0x - a0x) + n1y * (b0y - a0y) + n1z * (b0z - a0z)
    d1 = n1x * (b1x - a0x) + n1y * (b1y - a0y) + n1z * (b1z - a0z)
    d2 = n1x * (b2x - a0x) + n1y * (b2y - a0y) + n1z * (b2z - a0z)
    if (d0 > plane_tol and d1 > plane_tol and d2 > plane_tol) or (
        d0 < -plane_tol and d1 < -plane_tol and d2 < -plane_tol
    ):
        return False

    # 4. Also check T1 vertices against T2's plane for symmetry (important for huge vs tiny).
    e0 = n2x * (a0x - b0x) + n2y * (a0y - b0y) + n2z * (a0z - b0z)
    e1 = n2x * (a1x - b0x) + n2y * (a1y - b0y) + n2z * (a1z - b0z)
    e2 = n2x * (a2x - b0x) + n2y * (a2y - b0y) + n2z * (a2z - b0z)
    if (e0 > plane_tol and e1 > plane_tol and e2 > plane_tol) or (
        e0 < -plane_tol and e1 < -plane_tol and e2 < -plane_tol
    ):
        return False

    # 5. Project both triangles to T1's tangent plane (u, v) centered at a0.
    #    Scale down relative coordinates so 2D clipping never overflows at 1e200.
    coord_scale = max(
        abs(a1x - a0x), abs(a1y - a0y), abs(a1z - a0z),
        abs(a2x - a0x), abs(a2y - a0y), abs(a2z - a0z),
        abs(b0x - a0x), abs(b0y - a0y), abs(b0z - a0z),
        abs(b1x - a0x), abs(b1y - a0y), abs(b1z - a0z),
        abs(b2x - a0x), abs(b2y - a0y), abs(b2z - a0z),
    )
    if coord_scale == 0.0 or not _is_finite(coord_scale):
        return False
    inv_s = 1.0 / coord_scale

    (ux, uy, uz), (vx, vy, vz) = _basis_from_normal(n1x, n1y, n1z)

    def proj(px: float, py: float, pz: float) -> Tuple[float, float]:
        rx = (px - a0x) * inv_s
        ry = (py - a0y) * inv_s
        rz = (pz - a0z) * inv_s
        return (rx * ux + ry * uy + rz * uz, rx * vx + ry * vy + rz * vz)

    t1 = [proj(a0x, a0y, a0z), proj(a1x, a1y, a1z), proj(a2x, a2y, a2z)]
    t2 = [proj(b0x, b0y, b0z), proj(b1x, b1y, b1z), proj(b2x, b2y, b2z)]

    # Ensure CCW winding for clipping
    def ensure_ccw(tri: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        (x0, y0), (x1, y1), (x2, y2) = tri
        cross = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        if cross < 0.0:
            return [tri[0], tri[2], tri[1]]
        return tri

    t1 = ensure_ccw(t1)
    t2 = ensure_ccw(t2)

    poly = t2
    for i in range(3):
        p_a = t1[i]
        p_b = t1[(i + 1) % 3]
        poly = _clip_polygon_edge(poly, p_a[0], p_a[1], p_b[0], p_b[1])
        if len(poly) < 3:
            return False

    area_norm = _poly_area_2d(poly)
    # In normalized units (where max span is 1.0), reject touching/edge-share noise.
    # For normal scales, also guard against tiny world overlap <= 1e-6.
    if area_norm <= 1e-7:
        return False
    if coord_scale < 1e100:
        world_area = area_norm * coord_scale * coord_scale
        if world_area <= 1e-6:
            return False

    # 6. Check plane separation across the actual overlap polygon vertices
    #    (reconstruct 3D point on T1's plane and measure distance to T2's plane).
    #    For slightly tilted crossing triangles whose overlap-region separation <= eps,
    #    accept; if separation exceeds plane_tol across the overlap region, reject.
    max_sep = 0.0
    for pu, pv in poly:
        # World point on T1 plane: a0 + coord_scale * (pu * u + pv * v)
        sx = pu * ux + pv * vx
        sy = pu * uy + pv * vy
        sz = pu * uz + pv * vz
        px = a0x + sx * coord_scale
        py = a0y + sy * coord_scale
        pz = a0z + sz * coord_scale
        sep = abs(n2x * (px - b0x) + n2y * (py - b0y) + n2z * (pz - b0z))
        if sep > max_sep:
            max_sep = sep

    if max_sep > plane_tol:
        return False

    return True


def _quad_overlap_area_2d(
    q1: List[Tuple[float, float]],
    q2: List[Tuple[float, float]],
) -> float:
    """Compute 2D intersection area of two convex CCW quads."""
    poly = q2
    n = len(q1)
    for i in range(n):
        pa = q1[i]
        pb = q1[(i + 1) % n]
        poly = _clip_polygon_edge(poly, pa[0], pa[1], pb[0], pb[1])
        if len(poly) < 3:
            return 0.0
    return _poly_area_2d(poly)


# ---------------------------------------------------------------------------
# GLB Parser & Auditor
# ---------------------------------------------------------------------------

def _parse_glb(filepath: str) -> Tuple[Optional[Dict[str, Any]], bytes, Optional[str]]:
    try:
        with open(filepath, "rb") as f:
            data = f.read()
    except OSError as e:
        return None, b"", f"IO error reading GLB: {e}"

    if len(data) < 12:
        return None, b"", "Truncated GLB header (< 12 bytes)"

    magic, version, length = struct.unpack_from("<4sII", data, 0)
    if magic != GLB_MAGIC:
        return None, b"", f"Invalid GLB magic: {magic!r}"
    if version != 2:
        return None, b"", f"Unsupported glTF version: {version}"
    if length > len(data):
        return None, b"", f"Truncated GLB file: header length {length} > actual {len(data)}"

    offset = 12
    gltf: Optional[Dict[str, Any]] = None
    bin_chunk = b""

    while offset < length:
        if offset + 8 > length:
            return None, b"", "Truncated GLB chunk header"
        chunk_len, chunk_type = struct.unpack_from("<II", data, offset)
        offset += 8
        if offset + chunk_len > length:
            return None, b"", "Truncated GLB chunk body"
        chunk_data = data[offset:offset + chunk_len]
        offset += chunk_len
        if chunk_type == CHUNK_JSON:
            try:
                gltf = json.loads(chunk_data.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as e:
                return None, b"", f"Invalid JSON chunk: {e}"
        elif chunk_type == CHUNK_BIN:
            bin_chunk = chunk_data

    if gltf is None:
        return None, b"", "Missing JSON chunk in GLB"
    if not isinstance(gltf, dict):
        return None, b"", "JSON chunk root is not an object"

    return gltf, bin_chunk, None


def _read_accessor_raw(
    gltf: Dict[str, Any],
    bin_chunk: bytes,
    accessor_idx: int,
    expected_type: Optional[str] = None,
    allowed_comp_types: Optional[Sequence[int]] = None,
) -> Tuple[Optional[Sequence[Any]], Optional[str]]:
    accessors = gltf.get("accessors", [])
    if not isinstance(accessors, list) or accessor_idx < 0 or accessor_idx >= len(accessors):
        return None, f"Accessor index {accessor_idx} out of range"

    acc = accessors[accessor_idx]
    if not isinstance(acc, dict):
        return None, f"Accessor {accessor_idx} is not an object"

    comp_type = acc.get("componentType")
    if comp_type not in COMP_FMT:
        return None, f"Unsupported componentType {comp_type}"
    if allowed_comp_types is not None and comp_type not in allowed_comp_types:
        return None, f"Disallowed componentType {comp_type}"

    acc_type = acc.get("type")
    if acc_type not in TYPE_COUNT:
        return None, f"Unsupported accessor type {acc_type}"
    if expected_type is not None and acc_type != expected_type:
        return None, f"Expected accessor type {expected_type}, got {acc_type}"

    count = acc.get("count", 0)
    if not isinstance(count, int) or count < 0:
        return None, f"Invalid accessor count {count}"
    if count == 0:
        return [], None

    bv_idx = acc.get("bufferView")
    if bv_idx is None:
        return None, f"Accessor {accessor_idx} missing bufferView"

    buffer_views = gltf.get("bufferViews", [])
    if not isinstance(buffer_views, list) or bv_idx < 0 or bv_idx >= len(buffer_views):
        return None, f"bufferView index {bv_idx} out of range"

    bv = buffer_views[bv_idx]
    if not isinstance(bv, dict):
        return None, f"bufferView {bv_idx} is not an object"

    bv_offset = bv.get("byteOffset", 0)
    bv_length = bv.get("byteLength", 0)
    bv_stride = bv.get("byteStride")
    acc_offset = acc.get("byteOffset", 0)

    if bv_offset < 0 or bv_length < 0 or acc_offset < 0:
        return None, "Negative bufferView/accessor offset or length"

    fmt_char, comp_size = COMP_FMT[comp_type]
    num_comps = TYPE_COUNT[acc_type]
    elem_size = comp_size * num_comps

    if bv_stride is None or bv_stride == 0:
        stride = elem_size
    else:
        if bv_stride < elem_size:
            return None, f"byteStride {bv_stride} < element size {elem_size}"
        stride = bv_stride

    start = bv_offset + acc_offset
    end_needed = start + (count - 1) * stride + elem_size
    bv_end = bv_offset + bv_length

    if end_needed > bv_end or bv_end > len(bin_chunk) or end_needed > len(bin_chunk):
        return None, (
            f"Truncated buffer slice for accessor {accessor_idx}: "
            f"need {end_needed}, bv_end={bv_end}, bin_len={len(bin_chunk)}"
        )

    if stride == elem_size:
        total_vals = count * num_comps
        return struct.unpack_from(f"<{total_vals}{fmt_char}", bin_chunk, start), None

    # Strided read
    out: List[Any] = []
    elem_fmt = f"<{num_comps}{fmt_char}"
    unpack_from = struct.unpack_from
    extend = out.extend
    pos = start
    for _ in range(count):
        extend(unpack_from(elem_fmt, bin_chunk, pos))
        pos += stride
    return out, None


def _detect_node_cycles(nodes: Sequence[Dict[str, Any]]) -> List[str]:
    """Detect any cycle in node.children across ALL nodes, even with no scenes."""
    cycles: List[str] = []
    n = len(nodes)
    # 0 = unvisited, 1 = visiting, 2 = done
    state = [0] * n
    for start in range(n):
        if state[start] != 0:
            continue
        stack: List[Tuple[int, int]] = [(start, 0)]
        state[start] = 1
        while stack:
            u, ci = stack[-1]
            node = nodes[u] if isinstance(nodes[u], dict) else {}
            children = node.get("children", [])
            if not isinstance(children, list):
                children = []
            if ci >= len(children):
                state[u] = 2
                stack.pop()
                continue
            stack[-1] = (u, ci + 1)
            c = children[ci]
            if not isinstance(c, int) or c < 0 or c >= n:
                continue
            if state[c] == 1:
                cycles.append(f"Cycle detected in node.children: node {u} -> {c}")
            elif state[c] == 0:
                state[c] = 1
                stack.append((c, 0))
    return cycles


def _compute_tri_geometry(
    x0: float, y0: float, z0: float,
    x1: float, y1: float, z1: float,
    x2: float, y2: float, z2: float,
) -> Tuple[int, float, float, float, float]:
    """
    Returns (status, nx, ny, nz, max_coord).
    status: 0=ok, 1=nan_inf, 2=degenerate.
    Safe against overflow at 1e200.
    """
    if not (
        _is_finite(x0) and _is_finite(y0) and _is_finite(z0) and
        _is_finite(x1) and _is_finite(y1) and _is_finite(z1) and
        _is_finite(x2) and _is_finite(y2) and _is_finite(z2)
    ):
        return 1, 0.0, 0.0, 0.0, 0.0

    e1x, e1y, e1z = x1 - x0, y1 - y0, z1 - z0
    e2x, e2y, e2z = x2 - x0, y2 - y0, z2 - z0

    s = max(abs(e1x), abs(e1y), abs(e1z), abs(e2x), abs(e2y), abs(e2z))
    if not _is_finite(s):
        return 1, 0.0, 0.0, 0.0, 0.0
    if s == 0.0:
        return 2, 0.0, 0.0, 0.0, 0.0

    inv_s = 1.0 / s
    u1x, u1y, u1z = e1x * inv_s, e1y * inv_s, e1z * inv_s
    u2x, u2y, u2z = e2x * inv_s, e2y * inv_s, e2z * inv_s

    nx = u1y * u2z - u1z * u2y
    ny = u1z * u2x - u1x * u2z
    nz = u1x * u2y - u1y * u2x

    nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
    if not _is_finite(nlen):
        return 1, 0.0, 0.0, 0.0, 0.0
    if nlen == 0.0:
        return 2, 0.0, 0.0, 0.0, 0.0

    # Area check: area = 0.5 * nlen * s * s
    if s < 1e150:
        area = 0.5 * nlen * s * s
        if area <= DEGEN_AREA_TOL:
            return 2, 0.0, 0.0, 0.0, 0.0

    inv_n = 1.0 / nlen
    max_coord = max(
        abs(x0), abs(y0), abs(z0),
        abs(x1), abs(y1), abs(z1),
        abs(x2), abs(y2), abs(z2),
    )
    return 0, nx * inv_n, ny * inv_n, nz * inv_n, max_coord


def _audit_scene_triangles(
    vx: List[float],
    vy: List[float],
    vz: List[float],
    nx_arr: List[float],
    ny_arr: List[float],
    nz_arr: List[float],
    bminx: List[float],
    bmaxx: List[float],
    bminy: List[float],
    bmaxy: List[float],
    bminz: List[float],
    bmaxz: List[float],
    max_coords: List[float],
    eps: float,
    filepath: str,
    scene_label: str,
) -> List[Dict[str, Any]]:
    """
    Fast 3D spatial-grid + large-triangle broadphase followed by exact
    coplanar overlap detection. Handles 250k+ mixed small/large triangles quickly
    and avoids normal-bucket boundary misses completely.
    """
    n = len(nx_arr)
    if n < 2:
        return []

    # Sample triangle extents to pick cell size & large-triangle threshold
    sample_step = max(1, n // 256)
    extents: List[float] = []
    for i in range(0, n, sample_step):
        dx = bmaxx[i] - bminx[i]
        dy = bmaxy[i] - bminy[i]
        dz = bmaxz[i] - bminz[i]
        e = dx if dx >= dy else dy
        if dz > e:
            e = dz
        if e > 0.0 and _is_finite(e):
            extents.append(e)

    if extents:
        extents.sort()
        med = extents[len(extents) // 2]
    else:
        med = 1.0

    # Ensure cell_size is sensible and never tiny relative to eps
    cell_size = max(med * 1.15, eps * 4.0)
    if not _is_finite(cell_size) or cell_size <= 0.0:
        cell_size = 1.0
    inv_cell = 1.0 / cell_size
    large_thresh = cell_size * 4.0

    pad = eps
    grid: Dict[int, List[int]] = {}
    large_tris: List[int] = []
    small_tris: List[int] = []

    # Pack 3D cell coords into a single int key (faster than 3-tuple hashing)
    floor = math.floor
    SHIFT = 21  # supports coords in [-1M, +1M] cells per axis cleanly
    MASK = (1 << SHIFT) - 1
    OFF = 1 << (SHIFT - 1)

    for i in range(n):
        minx = bminx[i]
        maxx = bmaxx[i]
        miny = bminy[i]
        maxy = bmaxy[i]
        minz = bminz[i]
        maxz = bmaxz[i]

        dx = maxx - minx
        dy = maxy - miny
        dz = maxz - minz
        e = dx if dx >= dy else dy
        if dz > e:
            e = dz

        if e > large_thresh or max_coords[i] > 1e10:
            large_tris.append(i)
            continue

        small_tris.append(i)
        ix0 = floor((minx - pad) * inv_cell) + OFF
        ix1 = floor((maxx + pad) * inv_cell) + OFF
        iy0 = floor((miny - pad) * inv_cell) + OFF
        iy1 = floor((maxy + pad) * inv_cell) + OFF
        iz0 = floor((minz - pad) * inv_cell) + OFF
        iz1 = floor((maxz + pad) * inv_cell) + OFF

        # If a triangle happens to span too many cells (e.g. odd aspect), put in large_tris
        if (ix1 - ix0 + 1) * (iy1 - iy0 + 1) * (iz1 - iz0 + 1) > 16:
            small_tris.pop()
            large_tris.append(i)
            continue

        for ix in range(ix0, ix1 + 1):
            kx = (ix & MASK) << (SHIFT * 2)
            for iy in range(iy0, iy1 + 1):
                kxy = kx | ((iy & MASK) << SHIFT)
                for iz in range(iz0, iz1 + 1):
                    key = kxy | (iz & MASK)
                    bucket = grid.get(key)
                    if bucket is None:
                        grid[key] = [i]
                    else:
                        bucket.append(i)

    issues: List[Dict[str, Any]] = []
    seen_pairs: set = set()
    zfight_fn = _triangles_zfight

    def check_pair(i: int, j: int) -> None:
        if i > j:
            i, j = j, i
        # AABB overlap check (fast rejection)
        if (
            bmaxx[i] + pad < bminx[j] or bmaxx[j] + pad < bminx[i] or
            bmaxy[i] + pad < bminy[j] or bmaxy[j] + pad < bminy[i] or
            bmaxz[i] + pad < bminz[j] or bmaxz[j] + pad < bminz[i]
        ):
            return
        # Normal dot fast rejection before dedup set / exact clip
        nd = nx_arr[i] * nx_arr[j] + ny_arr[i] * ny_arr[j] + nz_arr[i] * nz_arr[j]
        if nd < 0.0:
            nd = -nd
        if nd < COS_TILT_TOL:
            return
        pkey = (i << 20) | j
        if pkey in seen_pairs:
            return
        seen_pairs.add(pkey)

        bi = i * 3
        bj = j * 3
        sc = max_coords[i] if max_coords[i] >= max_coords[j] else max_coords[j]
        if zfight_fn(
            vx[bi], vy[bi], vz[bi],
            vx[bi + 1], vy[bi + 1], vz[bi + 1],
            vx[bi + 2], vy[bi + 2], vz[bi + 2],
            nx_arr[i], ny_arr[i], nz_arr[i],
            vx[bj], vy[bj], vz[bj],
            vx[bj + 1], vy[bj + 1], vz[bj + 1],
            vx[bj + 2], vy[bj + 2], vz[bj + 2],
            nx_arr[j], ny_arr[j], nz_arr[j],
            eps, sc,
        ):
            issues.append({
                "type": "zfight",
                "file": filepath,
                "scene": scene_label,
                "tri_a": i,
                "tri_b": j,
                "message": f"Coplanar overlapping triangles ({i}, {j}) in {scene_label}",
            })

    # 1. Small vs Small inside each spatial cell
    for bucket in grid.values():
        blen = len(bucket)
        if blen < 2:

            continue
        for a in range(blen):
            i = bucket[a]
            minxi = bminx[i] - pad
            maxxi = bmaxx[i] + pad
            minyi = bminy[i] - pad
            maxyi = bmaxy[i] + pad
            minzi = bminz[i] - pad
            maxzi = bmaxz[i] + pad
            nxi, nyi, nzi = nx_arr[i], ny_arr[i], nz_arr[i]
            for b in range(a + 1, blen):
                j = bucket[b]
                if (
                    maxxi < bminx[j] or bmaxx[j] < minxi or
                    maxyi < bminy[j] or bmaxy[j] < minyi or
                    maxzi < bminz[j] or bmaxz[j] < minzi
                ):
                    continue
                nd = nxi * nx_arr[j] + nyi * ny_arr[j] + nzi * nz_arr[j]
                if nd < COS_TILT_TOL and nd > -COS_TILT_TOL:
                    continue
                check_pair(i, j)

    # 2. Large vs Large
    n_large = len(large_tris)
    if n_large >= 2:
        for a in range(n_large):
            i = large_tris[a]
            for b in range(a + 1, n_large):
                check_pair(i, large_tris[b])

    # 3. Large vs Small
    if n_large > 0 and small_tris:
        for i in large_tris:
            minxi = bminx[i] - pad
            maxxi = bmaxx[i] + pad
            minyi = bminy[i] - pad
            maxyi = bmaxy[i] + pad
            minzi = bminz[i] - pad
            maxzi = bmaxz[i] + pad
            nxi, nyi, nzi = nx_arr[i], ny_arr[i], nz_arr[i]
            for j in small_tris:
                if (
                    maxxi < bminx[j] or bmaxx[j] < minxi or
                    maxyi < bminy[j] or bmaxy[j] < minyi or
                    maxzi < bminz[j] or bmaxz[j] < minzi
                ):
                    continue
                nd = nxi * nx_arr[j] + nyi * ny_arr[j] + nzi * nz_arr[j]
                if nd < COS_TILT_TOL and nd > -COS_TILT_TOL:
                    continue
                check_pair(i, j)

    return issues


def audit_glb_file(filepath: str, eps: float) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "file": filepath,
        "triangles": 0,
        "zfights": 0,
        "degenerate": 0,
        "nan_inf": 0,
        "parse_errors": 0,
        "cycles": 0,
        "issues": [],
    }

    gltf, bin_chunk, err = _parse_glb(filepath)
    if err or gltf is None:
        result["parse_errors"] += 1
        result["issues"].append({
            "type": "parse_error",
            "file": filepath,
            "message": err or "Unknown GLB parse error",
        })
        return result

    nodes = gltf.get("nodes", [])
    meshes = gltf.get("meshes", [])
    if not isinstance(nodes, list):
        nodes = []
    if not isinstance(meshes, list):
        meshes = []

    # Always detect node cycles across the entire nodes array (even if NO scenes array)
    cycle_msgs = _detect_node_cycles(nodes)
    for msg in cycle_msgs:
        result["cycles"] += 1
        result["issues"].append({
            "type": "cycle",
            "file": filepath,
            "message": msg,
        })

    # Cache parsed mesh primitives: mesh_idx -> list of (pos_flat, indices_or_None)
    mesh_cache: Dict[int, List[Tuple[Sequence[float], Optional[Sequence[int]]]]] = {}

    def get_mesh_prims(mesh_idx: int) -> List[Tuple[Sequence[float], Optional[Sequence[int]]]]:
        if mesh_idx in mesh_cache:
            return mesh_cache[mesh_idx]
        prims_out: List[Tuple[Sequence[float], Optional[Sequence[int]]]] = []
        if mesh_idx < 0 or mesh_idx >= len(meshes):
            result["parse_errors"] += 1
            result["issues"].append({
                "type": "parse_error",
                "file": filepath,
                "message": f"Mesh index {mesh_idx} out of range",
            })
            mesh_cache[mesh_idx] = prims_out
            return prims_out

        mesh = meshes[mesh_idx]
        if not isinstance(mesh, dict):
            mesh_cache[mesh_idx] = prims_out
            return prims_out

        for pi, prim in enumerate(mesh.get("primitives", [])):
            if not isinstance(prim, dict):
                continue
            mode = prim.get("mode", 4)
            if mode != 4:  # TRIANGLES only
                continue
            attrs = prim.get("attributes", {})
            if not isinstance(attrs, dict) or "POSITION" not in attrs:
                continue
            pos_acc_idx = attrs["POSITION"]
            pos_flat, perr = _read_accessor_raw(
                gltf, bin_chunk, pos_acc_idx,
                expected_type="VEC3",
                allowed_comp_types=(COMP_FLOAT,),
            )
            if perr or pos_flat is None:
                result["parse_errors"] += 1
                result["issues"].append({
                    "type": "parse_error",
                    "file": filepath,
                    "message": f"Mesh {mesh_idx} prim {pi} POSITION error: {perr}",
                })
                continue

            indices_flat: Optional[Sequence[int]] = None
            if "indices" in prim:
                idx_acc_idx = prim["indices"]
                indices_flat, ierr = _read_accessor_raw(
                    gltf, bin_chunk, idx_acc_idx,
                    expected_type="SCALAR",
                    allowed_comp_types=(COMP_UBYTE, COMP_USHORT, COMP_UINT),
                )
                if ierr or indices_flat is None:
                    result["parse_errors"] += 1
                    result["issues"].append({
                        "type": "parse_error",
                        "file": filepath,
                        "message": f"Mesh {mesh_idx} prim {pi} indices error: {ierr}",
                    })
                    continue

            prims_out.append((pos_flat, indices_flat))

        mesh_cache[mesh_idx] = prims_out
        return prims_out

    # Determine scenes to audit independently (multi-scene isolation)
    scenes = gltf.get("scenes", [])
    scene_groups: List[Tuple[str, List[int]]] = []
    if isinstance(scenes, list) and len(scenes) > 0:
        active_idx = gltf.get("scene")
        if isinstance(active_idx, int) and 0 <= active_idx < len(scenes):
            sc = scenes[active_idx]
            roots = sc.get("nodes", []) if isinstance(sc, dict) else []
            scene_groups.append((f"scene[{active_idx}]", [r for r in roots if isinstance(r, int)]))
        else:
            for si, sc in enumerate(scenes):
                if isinstance(sc, dict):
                    roots = sc.get("nodes", [])
                    scene_groups.append((f"scene[{si}]", [r for r in roots if isinstance(r, int)]))
    elif nodes:
        # No scenes array: audit root nodes (nodes not referenced as a child of another node)
        child_set = set()
        for nd in nodes:
            if isinstance(nd, dict):
                for c in nd.get("children", []):
                    if isinstance(c, int):
                        child_set.add(c)
        roots = [i for i in range(len(nodes)) if i not in child_set]
        if roots:
            scene_groups.append(("default", roots))

    for scene_label, root_nodes in scene_groups:
        # Flat arrays per scene
        vx: List[float] = []
        vy: List[float] = []
        vz: List[float] = []
        nx_arr: List[float] = []
        ny_arr: List[float] = []
        nz_arr: List[float] = []
        bminx: List[float] = []
        bmaxx: List[float] = []
        bminy: List[float] = []
        bmaxy: List[float] = []
        bminz: List[float] = []
        bmaxz: List[float] = []
        max_coords: List[float] = []

        # Iterative DFS with active path set to avoid hanging on cycles while allowing instancing
        stack: List[Tuple[int, Tuple[float, ...], frozenset]] = []
        ident = _mat4_identity()
        for r in root_nodes:
            if 0 <= r < len(nodes):
                stack.append((r, ident, frozenset((r,))))

        while stack:
            node_idx, parent_mat, path = stack.pop()
            node = nodes[node_idx]
            if not isinstance(node, dict):
                continue

            local_mat = _node_local_matrix(node)
            if _is_identity_mat(parent_mat):
                world_mat = local_mat
            elif _is_identity_mat(local_mat):
                world_mat = parent_mat
            else:
                world_mat = _mat4_mul(parent_mat, local_mat)

            mat_finite = all(_is_finite(v) for v in world_mat)

            if "mesh" in node and isinstance(node["mesh"], int):
                prims = get_mesh_prims(node["mesh"])
                m0, m1, m2 = world_mat[0], world_mat[1], world_mat[2]
                m4, m5, m6 = world_mat[4], world_mat[5], world_mat[6]
                m8, m9, m10 = world_mat[8], world_mat[9], world_mat[10]
                m12, m13, m14 = world_mat[12], world_mat[13], world_mat[14]
                is_id = _is_identity_mat(world_mat)

                for pos_flat, indices_flat in prims:
                    vcount = len(pos_flat) // 3
                    if not mat_finite:
                        # Non-finite transform corrupts all vertices in this mesh
                        tri_count = (len(indices_flat) // 3) if indices_flat is not None else (vcount // 3)
                        result["triangles"] += tri_count
                        result["nan_inf"] += max(1, tri_count)
                        result["issues"].append({
                            "type": "nan_inf",
                            "file": filepath,
                            "scene": scene_label,
                            "node": node_idx,
                            "message": f"Non-finite transform on node {node_idx} in {scene_label}",
                        })
                        continue

                    if indices_flat is not None:
                        num_idx = len(indices_flat)
                        num_tris = num_idx // 3
                        result["triangles"] += num_tris
                        for t in range(0, num_tris * 3, 3):
                            i0 = indices_flat[t]
                            i1 = indices_flat[t + 1]
                            i2 = indices_flat[t + 2]
                            if i0 >= vcount or i1 >= vcount or i2 >= vcount or i0 < 0 or i1 < 0 or i2 < 0:
                                result["parse_errors"] += 1
                                result["issues"].append({
                                    "type": "parse_error",
                                    "file": filepath,
                                    "scene": scene_label,
                                    "message": f"Out-of-range vertex index ({i0},{i1},{i2}) >= {vcount}",
                                })
                                continue
                            p0, p1, p2 = i0 * 3, i1 * 3, i2 * 3
                            px0, py0, pz0 = pos_flat[p0], pos_flat[p0 + 1], pos_flat[p0 + 2]
                            px1, py1, pz1 = pos_flat[p1], pos_flat[p1 + 1], pos_flat[p1 + 2]
                            px2, py2, pz2 = pos_flat[p2], pos_flat[p2 + 1], pos_flat[p2 + 2]
                            if is_id:
                                x0, y0, z0 = px0, py0, pz0
                                x1, y1, z1 = px1, py1, pz1
                                x2, y2, z2 = px2, py2, pz2
                            else:
                                x0 = m0 * px0 + m4 * py0 + m8 * pz0 + m12
                                y0 = m1 * px0 + m5 * py0 + m9 * pz0 + m13
                                z0 = m2 * px0 + m6 * py0 + m10 * pz0 + m14
                                x1 = m0 * px1 + m4 * py1 + m8 * pz1 + m12
                                y1 = m1 * px1 + m5 * py1 + m9 * pz1 + m13
                                z1 = m2 * px1 + m6 * py1 + m10 * pz1 + m14
                                x2 = m0 * px2 + m4 * py2 + m8 * pz2 + m12
                                y2 = m1 * px2 + m5 * py2 + m9 * pz2 + m13
                                z2 = m2 * px2 + m6 * py2 + m10 * pz2 + m14

                            st, tnx, tny, tnz, mc = _compute_tri_geometry(x0, y0, z0, x1, y1, z1, x2, y2, z2)
                            if st == 1:
                                result["nan_inf"] += 1
                                result["issues"].append({
                                    "type": "nan_inf",
                                    "file": filepath,
                                    "scene": scene_label,
                                    "message": f"NaN/Inf vertex in {scene_label}",
                                })
                                continue
                            if st == 2:
                                result["degenerate"] += 1
                                result["issues"].append({
                                    "type": "degenerate",
                                    "file": filepath,
                                    "scene": scene_label,
                                    "message": f"Degenerate zero-area triangle in {scene_label}",
                                })
                                continue

                            vx.append(x0); vx.append(x1); vx.append(x2)
                            vy.append(y0); vy.append(y1); vy.append(y2)
                            vz.append(z0); vz.append(z1); vz.append(z2)
                            nx_arr.append(tnx); ny_arr.append(tny); nz_arr.append(tnz)
                            bminx.append(x0 if (x0 <= x1 and x0 <= x2) else (x1 if x1 <= x2 else x2))
                            bmaxx.append(x0 if (x0 >= x1 and x0 >= x2) else (x1 if x1 >= x2 else x2))
                            bminy.append(y0 if (y0 <= y1 and y0 <= y2) else (y1 if y1 <= y2 else y2))
                            bmaxy.append(y0 if (y0 >= y1 and y0 >= y2) else (y1 if y1 >= y2 else y2))
                            bminz.append(z0 if (z0 <= z1 and z0 <= z2) else (z1 if z1 <= z2 else z2))
                            bmaxz.append(z0 if (z0 >= z1 and z0 >= z2) else (z1 if z1 >= z2 else z2))
                            max_coords.append(mc)
                    else:
                        num_tris = vcount // 3
                        result["triangles"] += num_tris
                        for t in range(0, num_tris * 9, 9):
                            px0, py0, pz0 = pos_flat[t], pos_flat[t + 1], pos_flat[t + 2]
                            px1, py1, pz1 = pos_flat[t + 3], pos_flat[t + 4], pos_flat[t + 5]
                            px2, py2, pz2 = pos_flat[t + 6], pos_flat[t + 7], pos_flat[t + 8]
                            if is_id:
                                x0, y0, z0 = px0, py0, pz0
                                x1, y1, z1 = px1, py1, pz1
                                x2, y2, z2 = px2, py2, pz2
                            else:
                                x0 = m0 * px0 + m4 * py0 + m8 * pz0 + m12
                                y0 = m1 * px0 + m5 * py0 + m9 * pz0 + m13
                                z0 = m2 * px0 + m6 * py0 + m10 * pz0 + m14
                                x1 = m0 * px1 + m4 * py1 + m8 * pz1 + m12
                                y1 = m1 * px1 + m5 * py1 + m9 * pz1 + m13
                                z1 = m2 * px1 + m6 * py1 + m10 * pz1 + m14
                                x2 = m0 * px2 + m4 * py2 + m8 * pz2 + m12
                                y2 = m1 * px2 + m5 * py2 + m9 * pz2 + m13
                                z2 = m2 * px2 + m6 * py2 + m10 * pz2 + m14

                            st, tnx, tny, tnz, mc = _compute_tri_geometry(x0, y0, z0, x1, y1, z1, x2, y2, z2)
                            if st == 1:
                                result["nan_inf"] += 1
                                result["issues"].append({
                                    "type": "nan_inf",
                                    "file": filepath,
                                    "scene": scene_label,
                                    "message": f"NaN/Inf vertex in {scene_label}",
                                })
                                continue
                            if st == 2:
                                result["degenerate"] += 1
                                result["issues"].append({
                                    "type": "degenerate",
                                    "file": filepath,
                                    "scene": scene_label,
                                    "message": f"Degenerate zero-area triangle in {scene_label}",
                                })
                                continue

                            vx.append(x0); vx.append(x1); vx.append(x2)
                            vy.append(y0); vy.append(y1); vy.append(y2)
                            vz.append(z0); vz.append(z1); vz.append(z2)
                            nx_arr.append(tnx); ny_arr.append(tny); nz_arr.append(tnz)
                            bminx.append(x0 if (x0 <= x1 and x0 <= x2) else (x1 if x1 <= x2 else x2))
                            bmaxx.append(x0 if (x0 >= x1 and x0 >= x2) else (x1 if x1 >= x2 else x2))
                            bminy.append(y0 if (y0 <= y1 and y0 <= y2) else (y1 if y1 <= y2 else y2))
                            bmaxy.append(y0 if (y0 >= y1 and y0 >= y2) else (y1 if y1 >= y2 else y2))
                            bminz.append(z0 if (z0 <= z1 and z0 <= z2) else (z1 if z1 <= z2 else z2))
                            bmaxz.append(z0 if (z0 >= z1 and z0 >= z2) else (z1 if z1 >= z2 else z2))
                            max_coords.append(mc)

            children = node.get("children", [])
            if isinstance(children, list):
                for c in children:
                    if not isinstance(c, int) or c < 0 or c >= len(nodes):
                        continue
                    if c in path:
                        # Already flagged in global cycle check; do not recurse infinitely
                        continue
                    stack.append((c, world_mat, path | {c}))

        scene_issues = _audit_scene_triangles(
            vx, vy, vz, nx_arr, ny_arr, nz_arr,
            bminx, bmaxx, bminy, bmaxy, bminz, bmaxz,
            max_coords, eps, filepath, scene_label,
        )
        result["zfights"] += len(scene_issues)
        result["issues"].extend(scene_issues)

    return result


def audit_glb_dir(glb_dir: str, eps: float) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "dir": glb_dir,
        "files_scanned": 0,
        "triangles_checked": 0,
        "zfights": 0,
        "degenerate": 0,
        "nan_inf": 0,
        "parse_errors": 0,
        "cycles": 0,
        "issues": [],
    }
    if not os.path.isdir(glb_dir):
        out["parse_errors"] += 1
        out["issues"].append({
            "type": "missing_dir",
            "file": glb_dir,
            "message": f"Missing GLB directory: {glb_dir}",
        })
        return out

    glb_files: List[str] = []
    for root, _, files in os.walk(glb_dir):
        for fn in sorted(files):
            if fn.lower().endswith(".glb"):
                glb_files.append(os.path.join(root, fn))
    glb_files.sort()

    for fp in glb_files:
        out["files_scanned"] += 1
        res = audit_glb_file(fp, eps)
        out["triangles_checked"] += res["triangles"]
        out["zfights"] += res["zfights"]
        out["degenerate"] += res["degenerate"]
        out["nan_inf"] += res["nan_inf"]
        out["parse_errors"] += res["parse_errors"]
        out["cycles"] += res["cycles"]
        out["issues"].extend(res["issues"])

    return out


# ---------------------------------------------------------------------------
# Pure-Python Luau Lexer, Parser & Interpreter
# ---------------------------------------------------------------------------

def _tkey(k: Any) -> Tuple[int, Any]:
    """Normalize Lua table keys so bool True/False never collide with int 1/0."""
    if isinstance(k, bool):
        return (1, k)
    if isinstance(k, int):
        return (2, k)
    if isinstance(k, float):
        if math.isfinite(k) and k.is_integer():
            return (2, int(k))
        if math.isnan(k):
            return (5, "nan")
        return (2, k)
    if isinstance(k, str):
        return (3, k)
    return (4, id(k))


class LuaTable:
    __slots__ = ("_map", "_keys")

    def __init__(self) -> None:
        self._map: Dict[Tuple[int, Any], Any] = {}
        self._keys: Dict[Tuple[int, Any], Any] = {}

    def get(self, key: Any, default: Any = None) -> Any:
        return self._map.get(_tkey(key), default)

    def set(self, key: Any, val: Any) -> None:
        tk = _tkey(key)
        if val is None:
            self._map.pop(tk, None)
            self._keys.pop(tk, None)
        else:
            self._map[tk] = val
            self._keys[tk] = key

    def raw_items(self) -> List[Tuple[Any, Any]]:
        return [(self._keys[tk], self._map[tk]) for tk in self._map]

    def length(self) -> int:
        i = 1
        while (2, i) in self._map:
            i += 1
        return i - 1

    def to_list(self) -> List[Any]:
        out: List[Any] = []
        i = 1
        while (2, i) in self._map:
            out.append(self._map[(2, i)])
            i += 1
        return out


class MultiVal:
    __slots__ = ("vals",)

    def __init__(self, vals: Tuple[Any, ...]) -> None:
        self.vals = vals


def _first_val(v: Any) -> Any:
    if isinstance(v, MultiVal):
        return v.vals[0] if v.vals else None
    return v


def _expand_vals(args: Sequence[Any]) -> List[Any]:
    out: List[Any] = []
    n = len(args)
    for idx, a in enumerate(args):
        if isinstance(a, MultiVal):
            if idx == n - 1:
                out.extend(a.vals)
            else:
                out.append(a.vals[0] if a.vals else None)
        else:
            out.append(a)
    return out


def _lua_truthy(v: Any) -> bool:
    return v is not None and v is not False


def _lua_tonum(v: Any) -> float:
    if isinstance(v, bool):
        raise ValueError("Cannot convert bool to number")
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        return float(v.strip())
    raise ValueError(f"Cannot convert {type(v).__name__} to number")


def _safe_div(a: float, b: float) -> float:
    if b == 0.0:
        if math.isnan(a) or a == 0.0:
            return float("nan")
        return math.copysign(float("inf"), a) * (1.0 if not math.copysign(1.0, b) < 0 else -1.0)
    try:
        return a / b
    except OverflowError:
        return math.copysign(float("inf"), a * b)


def _safe_mod(a: float, b: float) -> float:
    if b == 0.0 or math.isnan(a) or math.isnan(b):
        return float("nan")
    try:
        return a - math.floor(a / b) * b
    except (ValueError, OverflowError, ZeroDivisionError):
        return float("nan")


def _safe_pow(a: float, b: float) -> float:
    try:
        return float(math.pow(a, b))
    except ValueError:
        return float("nan")
    except OverflowError:
        return float("inf")


def _safe_sqrt(a: float) -> float:
    if math.isnan(a) or a < 0.0:
        return float("nan")
    return math.sqrt(a)


# --- Luau Tokenizer ---

KEYWORDS = {
    "and", "break", "continue", "do", "else", "elseif", "end",
    "false", "for", "function", "if", "in", "local", "nil",
    "not", "or", "repeat", "return", "then", "true", "until", "while",
}

Token = Tuple[str, Any, int]  # (kind, value, line)


def _match_long_bracket(src: str, pos: int) -> int:
    """If src[pos:] starts with [=[ , return number of '=' chars, else -1."""
    if pos >= len(src) or src[pos] != "[":
        return -1
    j = pos + 1
    while j < len(src) and src[j] == "=":
        j += 1
    if j < len(src) and src[j] == "[":
        return j - (pos + 1)
    return -1


def _read_long_bracket(src: str, pos: int, eq_count: int) -> Tuple[str, int]:
    """Read long bracket starting at '[' and return (content, new_pos)."""
    start = pos + 2 + eq_count
    if start < len(src) and src[start] == "\n":
        start += 1
    elif start + 1 < len(src) and src[start:start + 2] == "\r\n":
        start += 2
    closing = "]" + ("=" * eq_count) + "]"
    end = src.find(closing, start)
    if end == -1:
        raise SyntaxError("Unterminated long bracket string or comment")
    return src[start:end], end + len(closing)


def tokenize_luau(src: str) -> List[Token]:
    tokens: List[Token] = []
    n = len(src)
    i = 0
    line = 1

    multi_ops = (
        "...", "..=", "==", "~=", "<=", ">=", "//", "..",
        "->", "::", "+=", "-=", "*=", "/=", "%=", "^=",
    )

    while i < n:
        ch = src[i]
        # Whitespace
        if ch in " \t\r\f\v":
            i += 1
            continue
        if ch == "\n":
            line += 1
            i += 1
            continue
        # Comments
        if ch == "-" and i + 1 < n and src[i + 1] == "-":
            eq = _match_long_bracket(src, i + 2)
            if eq >= 0:
                content, i = _read_long_bracket(src, i + 2, eq)
                line += content.count("\n")
            else:
                j = src.find("\n", i + 2)
                i = n if j == -1 else j
            continue
        # Long bracket string
        if ch == "[":
            eq = _match_long_bracket(src, i)
            if eq >= 0:
                content, i = _read_long_bracket(src, i, eq)
                line += content.count("\n")
                tokens.append(("STR", content, line))
                continue
        # Quoted string
        if ch in ('"', "'"):
            quote = ch
            i += 1
            buf: List[str] = []
            while i < n and src[i] != quote:
                c = src[i]
                if c == "\\":
                    i += 1
                    if i >= n:
                        raise SyntaxError(f"Unterminated escape at line {line}")
                    ec = src[i]
                    esc = {
                        "n": "\n", "t": "\t", "r": "\r", "\\": "\\",
                        '"': '"', "'": "'", "a": "\a", "b": "\b", "f": "\f", "v": "\v",
                    }
                    if ec in esc:
                        buf.append(esc[ec])
                        i += 1
                    elif ec == "\n":
                        buf.append("\n")
                        line += 1
                        i += 1
                    elif ec.isdigit():
                        j = i
                        while j < n and j < i + 3 and src[j].isdigit():
                            j += 1
                        buf.append(chr(int(src[i:j]) & 0xFF))
                        i = j
                    else:
                        buf.append(ec)
                        i += 1
                else:
                    if c == "\n":
                        line += 1
                    buf.append(c)
                    i += 1
            if i >= n:
                raise SyntaxError(f"Unterminated string at line {line}")
            i += 1
            tokens.append(("STR", "".join(buf), line))
            continue
        # Number
        if ch.isdigit() or (ch == "." and i + 1 < n and src[i + 1].isdigit()):
            j = i
            if src[j] == "0" and j + 1 < n and src[j + 1] in "xX":
                j += 2
                while j < n and (src[j].isdigit() or src[j] in "abcdefABCDEF_"):
                    j += 1
                val = float(int(src[i:j].replace("_", ""), 16))
            else:
                while j < n and (src[j].isdigit() or src[j] == "_"):
                    j += 1
                if j < n and src[j] == "." and (j + 1 >= n or src[j + 1] != "."):
                    j += 1
                    while j < n and (src[j].isdigit() or src[j] == "_"):
                        j += 1
                if j < n and src[j] in "eE":
                    j += 1
                    if j < n and src[j] in "+-":
                        j += 1
                    while j < n and (src[j].isdigit() or src[j] == "_"):
                        j += 1
                num_str = src[i:j].replace("_", "")
                if "." in num_str or "e" in num_str or "E" in num_str:
                    val = float(num_str)
                else:
                    val = int(num_str)
            tokens.append(("NUM", val, line))
            i = j
            continue
        # Identifier / Keyword
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (src[j].isalnum() or src[j] == "_"):
                j += 1
            ident = src[i:j]
            if ident in KEYWORDS:
                tokens.append(("KW", ident, line))
            else:
                tokens.append(("ID", ident, line))
            i = j
            continue
        # Multi-char operators
        matched = False
        for op in multi_ops:
            if src.startswith(op, i):
                tokens.append(("OP", op, line))
                i += len(op)
                matched = True
                break
        if matched:
            continue
        # Single-char operators / punctuation
        if ch in "+-*/%^#=<>&|?:;,.()[]{}":
            tokens.append(("OP", ch, line))
            i += 1
            continue
        raise SyntaxError(f"Unexpected character {ch!r} at line {line}")

    tokens.append(("EOF", None, line))
    return tokens


# --- Luau Recursive Descent Parser (produces clean tuple AST) ---

class LuauParser:
    def __init__(self, tokens: List[Token]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self, off: int = 0) -> Token:
        idx = self.pos + off
        if idx >= len(self.tokens):
            return self.tokens[-1]
        return self.tokens[idx]

    def at(self, kind: str, val: Any = None) -> bool:
        t = self.peek()
        return t[0] == kind and (val is None or t[1] == val)

    def advance(self) -> Token:
        t = self.peek()
        if self.pos < len(self.tokens) - 1:
            self.pos += 1
        return t

    def expect(self, kind: str, val: Any = None) -> Token:
        t = self.peek()
        if t[0] != kind or (val is not None and t[1] != val):
            raise SyntaxError(f"Expected ({kind}, {val}), got ({t[0]}, {t[1]}) at line {t[2]}")
        return self.advance()

    # -- Type annotation skipping helpers --
    def _skip_generic_params(self) -> None:
        if not self.at("OP", "<"):
            return
        depth = 0
        while not self.at("EOF"):
            if self.at("OP", "<"):
                depth += 1
            elif self.at("OP", ">"):
                depth -= 1
                self.advance()
                if depth == 0:
                    return
                continue
            self.advance()

    def _skip_type(self) -> None:
        """Skip a Luau type expression."""
        self._skip_single_type()
        while self.at("OP", "|") or self.at("OP", "&"):
            self.advance()
            self._skip_single_type()

    def _skip_single_type(self) -> None:
        if self.at("OP", "|") or self.at("OP", "&"):
            self.advance()
        if self.at("ID", "typeof"):
            self.advance()
            if self.at("OP", "("):
                self._skip_balanced("(", ")")
        elif self.at("OP", "("):
            self._skip_balanced("(", ")")
            if self.at("OP", "->"):
                self.advance()
                self._skip_type()
        elif self.at("OP", "{"):
            self._skip_balanced("{", "}")
        elif self.at("OP", "<"):
            self._skip_generic_params()
            if self.at("OP", "("):
                self._skip_balanced("(", ")")
                if self.at("OP", "->"):
                    self.advance()
                    self._skip_type()
        elif self.at("ID") or self.at("KW", "nil") or self.at("KW", "true") or self.at("KW", "false") or self.at("STR"):
            self.advance()
            while self.at("OP", "."):
                self.advance()
                self.advance()
            if self.at("OP", "<"):
                self._skip_generic_params()
        # Optional suffix '?'
        while self.at("OP", "?"):
            self.advance()

    def _skip_balanced(self, open_op: str, close_op: str) -> None:
        self.expect("OP", open_op)
        depth = 1
        while not self.at("EOF") and depth > 0:
            if self.at("OP", open_op):
                depth += 1
            elif self.at("OP", close_op):
                depth -= 1
            self.advance()

    def _skip_type_decl(self) -> None:
        """Skip `type Foo<...> = ...` or `export type Foo<...> = ...`."""
        if self.at("ID", "export"):
            self.advance()
        self.expect("ID", "type")
        self.advance()  # type name
        if self.at("OP", "<"):
            self._skip_generic_params()
        self.expect("OP", "=")
        self._skip_type()
        if self.at("OP", ";"):
            self.advance()

    def parse(self) -> List[Any]:
        stmts = self.parse_block(set())
        if not self.at("EOF"):
            t = self.peek()
            raise SyntaxError(f"Unexpected token ({t[0]}, {t[1]}) at line {t[2]}")
        return stmts

    def parse_block(self, stop_kws: set) -> List[Any]:
        stmts: List[Any] = []
        while not self.at("EOF"):
            t = self.peek()
            if t[0] == "KW" and t[1] in stop_kws:
                break
            if self.at("OP", ";"):
                self.advance()
                continue
            stmt = self.parse_stmt()
            if stmt is not None:
                stmts.append(stmt)
            if self.at("OP", ";"):
                self.advance()
        return stmts

    def parse_stmt(self) -> Any:
        # Luau type aliases
        if self.at("ID", "type") and self.peek(1)[0] == "ID" and (
            self.peek(2)[1] in ("=", "<")
        ):
            self._skip_type_decl()
            return None
        if self.at("ID", "export") and self.peek(1)[1] == "type":
            self._skip_type_decl()
            return None

        if self.at("KW", "local"):
            return self.parse_local()
        if self.at("KW", "function"):
            return self.parse_func_decl(is_local=False)
        if self.at("KW", "if"):
            return self.parse_if()
        if self.at("KW", "for"):
            return self.parse_for()
        if self.at("KW", "while"):
            return self.parse_while()
        if self.at("KW", "repeat"):
            return self.parse_repeat()
        if self.at("KW", "do"):
            self.advance()
            body = self.parse_block({"end"})
            self.expect("KW", "end")
            return ("do", body)
        if self.at("KW", "return"):
            self.advance()
            if self.at("EOF") or self.at("OP", ";") or (self.peek()[0] == "KW" and self.peek()[1] in ("end", "else", "elseif", "until")):
                return ("return", [])
            return ("return", self.parse_explist())
        if self.at("KW", "break"):
            self.advance()
            return ("break",)
        if self.at("KW", "continue"):
            self.advance()
            return ("continue",)

        # Assignment or function call
        expr = self.parse_prefixexp()
        if self.at("OP", "=") or self.at("OP", ","):
            targets = [expr]
            while self.at("OP", ","):
                self.advance()
                targets.append(self.parse_prefixexp())
            self.expect("OP", "=")
            vals = self.parse_explist()
            return ("assign", targets, vals)
        # Compound assignments (+=, -=, *=, /=, %=, ^=, ..=)
        for cop in ("+=", "-=", "*=", "/=", "%=", "^=", "..="):
            if self.at("OP", cop):
                self.advance()
                val = self.parse_exp()
                return ("cassign", cop[:-1], expr, val)
        return ("callstmt", expr)

    def parse_local(self) -> Any:
        self.expect("KW", "local")
        if self.at("KW", "function"):
            return self.parse_func_decl(is_local=True)
        names: List[str] = []
        while True:
            names.append(self.expect("ID")[1])
            if self.at("OP", ":"):
                self.advance()
                self._skip_type()
            if self.at("OP", ","):
                self.advance()
            else:
                break
        vals: List[Any] = []
        if self.at("OP", "="):
            self.advance()
            vals = self.parse_explist()
        return ("local", names, vals)

    def parse_func_decl(self, is_local: bool) -> Any:
        self.expect("KW", "function")
        if is_local:
            name_node: Any = self.expect("ID")[1]
            is_method = False
        else:
            parts = [self.expect("ID")[1]]
            while self.at("OP", "."):
                self.advance()
                parts.append(self.expect("ID")[1])
            is_method = False
            if self.at("OP", ":"):
                self.advance()
                parts.append(self.expect("ID")[1])
                is_method = True
            name_node = parts
        func = self.parse_func_body(is_method=is_method)
        return ("funcdecl", is_local, name_node, func)

    def parse_func_body(self, is_method: bool = False) -> Any:
        if self.at("OP", "<"):
            self._skip_generic_params()
        self.expect("OP", "(")
        params: List[str] = []
        if is_method:
            params.append("self")
        vararg = False
        while not self.at("OP", ")"):
            if self.at("OP", "..."):
                self.advance()
                vararg = True
                if self.at("OP", ":"):
                    self.advance()
                    self._skip_type()
                break
            params.append(self.expect("ID")[1])
            if self.at("OP", ":"):
                self.advance()
                self._skip_type()
            if self.at("OP", ","):
                self.advance()
            else:
                break
        self.expect("OP", ")")
        if self.at("OP", ":"):
            self.advance()
            self._skip_type()
        body = self.parse_block({"end"})
        self.expect("KW", "end")
        return ("func", params, vararg, body)

    def parse_if(self) -> Any:
        self.expect("KW", "if")
        branches: List[Tuple[Any, List[Any]]] = []
        cond = self.parse_exp()
        self.expect("KW", "then")
        body = self.parse_block({"elseif", "else", "end"})
        branches.append((cond, body))
        while self.at("KW", "elseif"):
            self.advance()
            ec = self.parse_exp()
            self.expect("KW", "then")
            eb = self.parse_block({"elseif", "else", "end"})
            branches.append((ec, eb))
        else_body: Optional[List[Any]] = None
        if self.at("KW", "else"):
            self.advance()
            else_body = self.parse_block({"end"})
        self.expect("KW", "end")
        return ("if", branches, else_body)

    def parse_for(self) -> Any:
        self.expect("KW", "for")
        first = self.expect("ID")[1]
        if self.at("OP", ":"):
            self.advance()
            self._skip_type()
        if self.at("OP", "="):
            self.advance()
            start = self.parse_exp()
            self.expect("OP", ",")
            stop = self.parse_exp()
            step: Any = None
            if self.at("OP", ","):
                self.advance()
                step = self.parse_exp()
            self.expect("KW", "do")
            body = self.parse_block({"end"})
            self.expect("KW", "end")
            return ("fornum", first, start, stop, step, body)
        else:
            names = [first]
            while self.at("OP", ","):
                self.advance()
                names.append(self.expect("ID")[1])
                if self.at("OP", ":"):
                    self.advance()
                    self._skip_type()
            self.expect("KW", "in")
            iters = self.parse_explist()
            self.expect("KW", "do")
            body = self.parse_block({"end"})
            self.expect("KW", "end")
            return ("forin", names, iters, body)

    def parse_while(self) -> Any:
        self.expect("KW", "while")
        cond = self.parse_exp()
        self.expect("KW", "do")
        body = self.parse_block({"end"})
        self.expect("KW", "end")
        return ("while", cond, body)

    def parse_repeat(self) -> Any:
        self.expect("KW", "repeat")
        body = self.parse_block({"until"})
        self.expect("KW", "until")
        cond = self.parse_exp()
        return ("repeat", body, cond)

    def parse_explist(self) -> List[Any]:
        exps = [self.parse_exp()]
        while self.at("OP", ","):
            self.advance()
            exps.append(self.parse_exp())
        return exps

    # Precedence climbing
    _BIN_PREC = {
        "or": (1, 1),
        "and": (2, 2),
        "<": (3, 3), "<=": (3, 3), ">": (3, 3), ">=": (3, 3), "==": (3, 3), "~=": (3, 3),
        "..": (4, 4),  # right-assoc handled below
        "+": (5, 5), "-": (5, 5),
        "*": (6, 6), "/": (6, 6), "//": (6, 6), "%": (6, 6),
        "^": (8, 8),  # right-assoc handled below
    }

    def parse_exp(self, min_prec: int = 0) -> Any:
        left = self.parse_unary()
        # Luau type cast `::`
        while self.at("OP", "::"):
            self.advance()
            self._skip_type()
        while True:
            t = self.peek()
            op: Optional[str] = None
            if t[0] == "KW" and t[1] in ("and", "or"):
                op = t[1]
            elif t[0] == "OP" and t[1] in self._BIN_PREC:
                op = t[1]
            if op is None:
                break
            prec = self._BIN_PREC[op][0]
            if prec < min_prec:
                break
            self.advance()
            next_min = prec if op in ("..", "^") else prec + 1
            right = self.parse_exp(next_min)
            left = ("binop", op, left, right)
            while self.at("OP", "::"):
                self.advance()
                self._skip_type()
        return left

    def parse_unary(self) -> Any:
        if self.at("KW", "not"):
            self.advance()
            return ("unop", "not", self.parse_exp(7))
        if self.at("OP", "-"):
            self.advance()
            return ("unop", "-", self.parse_exp(7))
        if self.at("OP", "#"):
            self.advance()
            return ("unop", "#", self.parse_exp(7))
        if self.at("KW", "if"):
            # Luau if-then-else expression
            self.advance()
            c = self.parse_exp()
            self.expect("KW", "then")
            t_exp = self.parse_exp()
            elif_pairs: List[Tuple[Any, Any]] = []
            while self.at("KW", "elseif"):
                self.advance()
                ec = self.parse_exp()
                self.expect("KW", "then")
                et = self.parse_exp()
                elif_pairs.append((ec, et))
            self.expect("KW", "else")
            f_exp = self.parse_exp()
            return ("ifexp", [(c, t_exp)] + elif_pairs, f_exp)
        return self.parse_simple_exp()

    def parse_simple_exp(self) -> Any:
        t = self.peek()
        if t[0] == "NUM":
            self.advance()
            return ("lit", t[1])
        if t[0] == "STR":
            self.advance()
            return ("lit", t[1])
        if t[0] == "KW":
            if t[1] == "nil":
                self.advance()
                return ("lit", None)
            if t[1] == "true":
                self.advance()
                return ("lit", True)
            if t[1] == "false":
                self.advance()
                return ("lit", False)
            if t[1] == "function":
                self.advance()
                return self.parse_func_body()
        if self.at("OP", "..."):
            self.advance()
            return ("vararg",)
        if self.at("OP", "{"):
            return self.parse_table()
        return self.parse_prefixexp()

    def parse_prefixexp(self) -> Any:
        if self.at("OP", "("):
            self.advance()
            node: Any = self.parse_exp()
            self.expect("OP", ")")
        else:
            name = self.expect("ID")[1]
            node = ("var", name)

        while True:
            if self.at("OP", "."):
                self.advance()
                key = self.expect("ID")[1]
                node = ("index", node, ("lit", key))
            elif self.at("OP", "["):
                self.advance()
                key_exp = self.parse_exp()
                self.expect("OP", "]")
                node = ("index", node, key_exp)
            elif self.at("OP", ":"):
                self.advance()
                meth = self.expect("ID")[1]
                args = self.parse_call_args()
                node = ("method", node, meth, args)
            elif self.at("OP", "(") or self.at("OP", "{") or self.at("STR"):
                args = self.parse_call_args()
                node = ("call", node, args)
            else:
                break
        return node

    def parse_call_args(self) -> List[Any]:
        if self.at("OP", "("):
            self.advance()
            if self.at("OP", ")"):
                self.advance()
                return []
            args = self.parse_explist()
            self.expect("OP", ")")
            return args
        if self.at("OP", "{"):
            return [self.parse_table()]
        if self.at("STR"):
            return [("lit", self.advance()[1])]
        raise SyntaxError(f"Expected call arguments at line {self.peek()[2]}")

    def parse_table(self) -> Any:
        self.expect("OP", "{")
        entries: List[Tuple[Optional[Any], Any]] = []
        while not self.at("OP", "}"):
            if self.at("OP", "["):
                self.advance()
                key_exp = self.parse_exp()
                self.expect("OP", "]")
                self.expect("OP", "=")
                val_exp = self.parse_exp()
                entries.append((key_exp, val_exp))
            elif self.peek()[0] == "ID" and self.peek(1)[0] == "OP" and self.peek(1)[1] == "=":
                kname = self.advance()[1]
                self.advance()  # =
                val_exp = self.parse_exp()
                entries.append((("lit", kname), val_exp))
            else:
                val_exp = self.parse_exp()
                entries.append((None, val_exp))
            if self.at("OP", ",") or self.at("OP", ";"):
                self.advance()
            else:
                break
        self.expect("OP", "}")
        return ("table", entries)


# --- Luau Interpreter ---

class _BreakSignal(Exception):
    pass


class _ContinueSignal(Exception):
    pass


class _ReturnSignal(Exception):
    def __init__(self, val: Any) -> None:
        self.val = val


class _Env:
    __slots__ = ("vars", "parent")

    def __init__(self, parent: Optional[_Env] = None) -> None:
        self.vars: Dict[str, Any] = {}
        self.parent = parent

    def get(self, name: str) -> Any:
        env: Optional[_Env] = self
        while env is not None:
            if name in env.vars:
                return env.vars[name]
            env = env.parent
        return None

    def set_existing(self, name: str, val: Any) -> None:
        env: Optional[_Env] = self
        while env is not None:
            if name in env.vars:
                env.vars[name] = val
                return
            env = env.parent
        # Global write
        env_root = self
        while env_root.parent is not None:
            env_root = env_root.parent
        env_root.vars[name] = val

    def define(self, name: str, val: Any) -> None:
        self.vars[name] = val


class LuauClosure:
    __slots__ = ("params", "vararg", "body", "env")

    def __init__(self, params: List[str], vararg: bool, body: List[Any], env: _Env) -> None:
        self.params = params
        self.vararg = vararg
        self.body = body
        self.env = env


class LuauInterpreter:
    def __init__(self, max_steps: int = 500_000) -> None:
        self.max_steps = max_steps
        self.steps = 0
        self.globals = _Env()
        self._install_stdlib()

    def _step(self) -> None:
        self.steps += 1
        if self.steps > self.max_steps:
            raise RuntimeError("Luau execution step limit exceeded")

    def _install_stdlib(self) -> None:
        g = self.globals

        # math table
        m = LuaTable()
        m.set("pi", math.pi)
        m.set("huge", float("inf"))
        m.set("inf", float("inf"))
        m.set("abs", lambda x: abs(_lua_tonum(x)))
        m.set("floor", lambda x: float("nan") if math.isnan(_lua_tonum(x)) else (float(_lua_tonum(x)) if math.isinf(_lua_tonum(x)) else math.floor(_lua_tonum(x))))
        m.set("ceil", lambda x: float("nan") if math.isnan(_lua_tonum(x)) else (float(_lua_tonum(x)) if math.isinf(_lua_tonum(x)) else math.ceil(_lua_tonum(x))))
        m.set("sqrt", lambda x: _safe_sqrt(_lua_tonum(x)))
        m.set("sin", lambda x: float("nan") if not math.isfinite(_lua_tonum(x)) else math.sin(_lua_tonum(x)))
        m.set("cos", lambda x: float("nan") if not math.isfinite(_lua_tonum(x)) else math.cos(_lua_tonum(x)))
        m.set("tan", lambda x: float("nan") if not math.isfinite(_lua_tonum(x)) else math.tan(_lua_tonum(x)))
        m.set("asin", lambda x: math.asin(_lua_tonum(x)) if -1.0 <= _lua_tonum(x) <= 1.0 else float("nan"))
        m.set("acos", lambda x: math.acos(_lua_tonum(x)) if -1.0 <= _lua_tonum(x) <= 1.0 else float("nan"))
        m.set("atan", lambda x: math.atan(_lua_tonum(x)))
        m.set("atan2", lambda y, x: math.atan2(_lua_tonum(y), _lua_tonum(x)))
        m.set("rad", lambda x: math.radians(_lua_tonum(x)))
        m.set("deg", lambda x: math.degrees(_lua_tonum(x)))
        m.set("exp", lambda x: float("inf") if _lua_tonum(x) > 709 else math.exp(_lua_tonum(x)))
        m.set("log", lambda x, base=None: (
            float("nan") if _lua_tonum(x) < 0 else (
                float("-inf") if _lua_tonum(x) == 0 else (
                    math.log(_lua_tonum(x)) if base is None else _safe_div(math.log(_lua_tonum(x)), math.log(_lua_tonum(base)))
                )
            )
        ))
        m.set("pow", lambda a, b: _safe_pow(_lua_tonum(a), _lua_tonum(b)))
        m.set("min", lambda *args: min(_lua_tonum(a) for a in args))
        m.set("max", lambda *args: max(_lua_tonum(a) for a in args))
        m.set("clamp", lambda x, lo, hi: max(_lua_tonum(lo), min(_lua_tonum(hi), _lua_tonum(x))))
        m.set("round", lambda x: float("nan") if not math.isfinite(_lua_tonum(x)) else round(_lua_tonum(x)))
        m.set("sign", lambda x: 0 if _lua_tonum(x) == 0 else (1 if _lua_tonum(x) > 0 else (-1 if _lua_tonum(x) < 0 else float("nan"))))
        m.set("fmod", lambda a, b: float("nan") if b == 0 else math.fmod(_lua_tonum(a), _lua_tonum(b)))
        g.define("math", m)

        # table library
        tb = LuaTable()

        def tbl_insert(t: LuaTable, a: Any, b: Any = None) -> None:
            if not isinstance(t, LuaTable):
                return
            ln = t.length()
            if b is None:
                t.set(ln + 1, a)
            else:
                idx = int(a)
                for k in range(ln, idx - 1, -1):
                    t.set(k + 1, t.get(k))
                t.set(idx, b)

        def tbl_remove(t: LuaTable, pos: Any = None) -> Any:
            if not isinstance(t, LuaTable):
                return None
            ln = t.length()
            if ln == 0:
                return None
            idx = ln if pos is None else int(pos)
            val = t.get(idx)
            for k in range(idx, ln):
                t.set(k, t.get(k + 1))
            t.set(ln, None)
            return val

        def tbl_concat(t: LuaTable, sep: str = "", i: int = 1, j: Optional[int] = None) -> str:
            if not isinstance(t, LuaTable):
                return ""
            end = t.length() if j is None else int(j)
            return str(sep).join(str(t.get(k, "")) for k in range(int(i), end + 1))

        def tbl_clone(t: LuaTable) -> LuaTable:
            nt = LuaTable()
            if isinstance(t, LuaTable):
                for k, v in t.raw_items():
                    nt.set(k, v)
            return nt

        def tbl_find(t: LuaTable, needle: Any, init: int = 1) -> Optional[int]:
            if not isinstance(t, LuaTable):
                return None
            ln = t.length()
            for k in range(int(init), ln + 1):
                if t.get(k) == needle:
                    return k
            return None

        def tbl_unpack(t: LuaTable, i: int = 1, j: Optional[int] = None) -> Any:
            if not isinstance(t, LuaTable):
                return MultiVal(())
            end = t.length() if j is None else int(j)
            return MultiVal(tuple(t.get(k) for k in range(int(i), end + 1)))

        def tbl_clear(t: LuaTable) -> None:
            if isinstance(t, LuaTable):
                t._map.clear()
                t._keys.clear()

        tb.set("insert", tbl_insert)
        tb.set("remove", tbl_remove)
        tb.set("concat", tbl_concat)
        tb.set("clone", tbl_clone)
        tb.set("find", tbl_find)
        tb.set("unpack", tbl_unpack)
        tb.set("clear", tbl_clear)
        g.define("table", tb)

        # string library
        st = LuaTable()

        def str_find(s: str, pat: str, init: int = 1, plain: bool = False) -> Any:
            s = str(s)
            pat = str(pat)
            idx0 = int(init) - 1 if int(init) > 0 else max(0, len(s) + int(init))
            pos = s.find(pat, idx0)
            if pos == -1:
                return None
            return MultiVal((pos + 1, pos + len(pat)))

        st.set("find", str_find)
        st.set("sub", lambda s, i, j=None: str(s)[(int(i) - 1 if int(i) > 0 else int(i)):(None if j is None else (int(j) if int(j) >= 0 else (len(str(s)) + int(j) + 1)))])
        st.set("len", lambda s: len(str(s)))
        st.set("lower", lambda s: str(s).lower())
        st.set("upper", lambda s: str(s).upper())
        st.set("rep", lambda s, n: str(s) * max(0, int(n)))
        st.set("reverse", lambda s: str(s)[::-1])
        st.set("format", lambda fmt, *args: _lua_format(str(fmt), args))
        g.define("string", st)

        # Core builtins
        def _ipairs_iter(t: LuaTable) -> Any:
            state = [0]

            def nxt(_s: Any = None, _k: Any = None) -> Any:
                state[0] += 1
                v = t.get(state[0]) if isinstance(t, LuaTable) else None
                if v is None:
                    return None
                return MultiVal((state[0], v))

            return MultiVal((nxt, t, 0))

        def _pairs_iter(t: LuaTable) -> Any:
            items = t.raw_items() if isinstance(t, LuaTable) else []
            idx = [0]

            def nxt(_s: Any = None, _k: Any = None) -> Any:
                if idx[0] >= len(items):
                    return None
                k, v = items[idx[0]]
                idx[0] += 1
                return MultiVal((k, v))

            return MultiVal((nxt, t, None))

        def _lua_type(v: Any) -> str:
            if v is None:
                return "nil"
            if isinstance(v, bool):
                return "boolean"
            if isinstance(v, (int, float)):
                return "number"
            if isinstance(v, str):
                return "string"
            if isinstance(v, LuaTable):
                return "table"
            if isinstance(v, LuauClosure) or callable(v):
                return "function"
            return "userdata"

        def _tonumber(v: Any, base: Any = None) -> Optional[float]:
            try:
                if base is not None:
                    return float(int(str(v).strip(), int(base)))
                return _lua_tonum(v)
            except (ValueError, TypeError):
                return None

