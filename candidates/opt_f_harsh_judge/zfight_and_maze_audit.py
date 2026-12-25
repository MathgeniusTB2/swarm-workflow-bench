#!/usr/bin/env python3
"""Standalone pure-Python 3 stdlib GLB + Luau 3D Z-fighting & geometry auditor.

Zero third-party packages and zero external process invocations.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import re
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

COMPONENT_SIZE = {
    5120: 1,  # BYTE
    5121: 1,  # UNSIGNED_BYTE
    5122: 2,  # SHORT
    5123: 2,  # UNSIGNED_SHORT
    5125: 4,  # UNSIGNED_INT
    5126: 4,  # FLOAT
}

INDEX_STRUCT_FMT = {
    5121: "<B",
    5123: "<H",
    5125: "<I",
}

TYPE_COMPONENT_COUNT = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}

# Coplanarity angle gate: admit tiny tilts (0.01 deg), reject clear tilts (5 deg).
COS_COPLANAR_LIMIT = math.cos(math.radians(1.0))
NORM_BIN_SIZE = 0.02
AREA_DEGEN_EPS = 1e-9
GLB_OVERLAP_AREA_EPS = 1e-6
BLOCK_OVERLAP_AREA_EPS = 1e-4
MAX_SMALL_CELLS = 16
MAX_SCENE_NODE_VISITS = 100_000


# ---------------------------------------------------------------------------
# Vector / Matrix / Quaternion / 2D Geometry Helpers
# ---------------------------------------------------------------------------

Vec3 = tuple[float, float, float]
Vec2 = tuple[float, float]
Mat4 = tuple[float, ...]  # 16 floats, row-major

IDENTITY_MAT4: Mat4 = (
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
)


def _mat4_mul(a: Mat4, b: Mat4) -> Mat4:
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


def _mat4_from_trs(t: Vec3, q: tuple[float, float, float, float], s: Vec3) -> Mat4:
    tx, ty, tz = t
    qx, qy, qz, qw = q
    sx, sy, sz = s
    if not (math.isfinite(qx) and math.isfinite(qy) and math.isfinite(qz) and math.isfinite(qw)):
        nan = float("nan")
        return (nan,) * 16
    max_q = max(abs(qx), abs(qy), abs(qz), abs(qw))
    if max_q == 0.0 or (max_q <= 1e-12 and (qx*qx + qy*qy + qz*qz + qw*qw) <= 1e-24):
        qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0
    else:
        qx_s, qy_s, qz_s, qw_s = qx / max_q, qy / max_q, qz / max_q, qw / max_q
        inv_n = 1.0 / math.sqrt(qx_s*qx_s + qy_s*qy_s + qz_s*qz_s + qw_s*qw_s)
        qx = qx_s * inv_n
        qy = qy_s * inv_n
        qz = qz_s * inv_n
        qw = qw_s * inv_n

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


def _mat4_from_col_major(vals: list[float]) -> Mat4:
    return (
        vals[0], vals[4], vals[8],  vals[12],
        vals[1], vals[5], vals[9],  vals[13],
        vals[2], vals[6], vals[10], vals[14],
        vals[3], vals[7], vals[11], vals[15],
    )


def _is_identity(m: Mat4) -> bool:
    return m == IDENTITY_MAT4


def _v_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _v_dot(a: Vec3, b: Vec3) -> float:
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]


def _v_cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1]*b[2] - a[2]*b[1],
        a[2]*b[0] - a[0]*b[2],
        a[0]*b[1] - a[1]*b[0],
    )


def _v_norm(a: Vec3) -> float:
    return math.sqrt(a[0]*a[0] + a[1]*a[1] + a[2]*a[2])


def _ortho_basis(n: Vec3) -> tuple[Vec3, Vec3]:
    """Build deterministic orthonormal basis (u, v) perpendicular to unit normal n."""
    nx, ny, nz = n
    if abs(nx) <= abs(ny) and abs(nx) <= abs(nz):
        ux, uy, uz = 0.0, -nz, ny
    elif abs(ny) <= abs(nz):
        ux, uy, uz = nz, 0.0, -nx
    else:
        ux, uy, uz = -ny, nx, 0.0
    ul = math.sqrt(ux*ux + uy*uy + uz*uz)
    if ul <= 1e-30:
        return (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)
    u = (ux / ul, uy / ul, uz / ul)
    v = _v_cross(n, u)
    return u, v


def _canonical_normal(n: Vec3) -> Vec3:
    """Map n and -n to the same hemisphere using largest magnitude component."""
    nx, ny, nz = n
    ax, ay, az = abs(nx), abs(ny), abs(nz)
    if ax >= ay and ax >= az:
        if nx < 0.0:
            return (-nx, -ny, -nz)
    elif ay >= az:
        if ny < 0.0:
            return (-nx, -ny, -nz)
    else:
        if nz < 0.0:
            return (-nx, -ny, -nz)
    return (nx, ny, nz)


def _poly2d_signed_area(poly: list[Vec2]) -> float:
    n = len(poly)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return 0.5 * s


def _ensure_ccw(poly: list[Vec2]) -> list[Vec2]:
    if _poly2d_signed_area(poly) < 0.0:
        return list(reversed(poly))
    return poly


def _clip_poly_convex(subject: list[Vec2], clip: list[Vec2]) -> list[Vec2]:
    """Sutherland-Hodgman clip of subject polygon against CCW convex clip polygon."""
    output = subject
    if not output:
        return output
    cn = len(clip)
    for i in range(cn):
        ax, ay = clip[i]
        bx, by = clip[(i + 1) % cn]
        ex = bx - ax
        ey = by - ay
        inp = output
        output = []
        if not inp:
            break
        sx, sy = inp[-1]
        s_side = ex * (sy - ay) - ey * (sx - ax)
        for px, py in inp:
            p_side = ex * (py - ay) - ey * (px - ax)
            if p_side >= -1e-12:
                if s_side < -1e-12:
                    denom = s_side - p_side
                    if abs(denom) > 1e-30:
                        t = s_side / denom
                        output.append((sx + t * (px - sx), sy + t * (py - sy)))
                output.append((px, py))
            elif s_side >= -1e-12:
                denom = s_side - p_side
                if abs(denom) > 1e-30:
                    t = s_side / denom
                    output.append((sx + t * (px - sx), sy + t * (py - sy)))
            sx, sy = px, py
            s_side = p_side
    return output


def _tri_pair_coplanar_overlap(
    p0a: Vec3, p1a: Vec3, p2a: Vec3, na: Vec3,
    p0b: Vec3, p1b: Vec3, p2b: Vec3, nb: Vec3,
    eps: float,
    area_eps: float = GLB_OVERLAP_AREA_EPS,
) -> tuple[bool, float]:
    """Exact origin-invariant coplanar overlap check for two triangles."""
    dot_n = abs(_v_dot(na, nb))
    if dot_n < COS_COPLANAR_LIMIT:
        return False, 0.0

    # Local orthonormal frame centered at p0a with normal na.
    u, v = _ortho_basis(na)
    ox, oy, oz = p0a
    ux, uy, uz = u
    vx, vy, vz = v

    a0 = (0.0, 0.0)
    d1x, d1y, d1z = p1a[0] - ox, p1a[1] - oy, p1a[2] - oz
    d2x, d2y, d2z = p2a[0] - ox, p2a[1] - oy, p2a[2] - oz
    a1 = (d1x*ux + d1y*uy + d1z*uz, d1x*vx + d1y*vy + d1z*vz)
    a2 = (d2x*ux + d2y*uy + d2z*uz, d2x*vx + d2y*vy + d2z*vz)

    b0x, b0y, b0z = p0b[0] - ox, p0b[1] - oy, p0b[2] - oz
    b1x, b1y, b1z = p1b[0] - ox, p1b[1] - oy, p1b[2] - oz
    b2x, b2y, b2z = p2b[0] - ox, p2b[1] - oy, p2b[2] - oz
    b0 = (b0x*ux + b0y*uy + b0z*uz, b0x*vx + b0y*vy + b0z*vz)
    b1 = (b1x*ux + b1y*uy + b1z*uz, b1x*vx + b1y*vy + b1z*vz)
    b2 = (b2x*ux + b2y*uy + b2z*uz, b2x*vx + b2y*vy + b2z*vz)

    # Fast 2D AABB reject in local frame.
    au_min = min(0.0, a1[0], a2[0])
    au_max = max(0.0, a1[0], a2[0])
    bu_min = min(b0[0], b1[0], b2[0])
    bu_max = max(b0[0], b1[0], b2[0])
    if au_max <= bu_min + 1e-12 or bu_max <= au_min + 1e-12:
        return False, 0.0

    av_min = min(0.0, a1[1], a2[1])
    av_max = max(0.0, a1[1], a2[1])
    bv_min = min(b0[1], b1[1], b2[1])
    bv_max = max(b0[1], b1[1], b2[1])
    if av_max <= bv_min + 1e-12 or bv_max <= av_min + 1e-12:
        return False, 0.0

    tri_a = _ensure_ccw([a0, a1, a2])
    tri_b = _ensure_ccw([b0, b1, b2])
    inter = _clip_poly_convex(tri_a, tri_b)
    if len(inter) < 3:
        return False, 0.0
    area = abs(_poly2d_signed_area(inter))
    if area <= area_eps:
        return False, 0.0

    # Check plane separation across the overlap polygon vertices against plane B.
    nbx, nby, nbz = nb
    pbx, pby, pbz = p0b
    dx0 = ox - pbx
    dy0 = oy - pby
    dz0 = oz - pbz
    base_d = dx0 * nbx + dy0 * nby + dz0 * nbz
    du_d = ux * nbx + uy * nby + uz * nbz
    dv_d = vx * nbx + vy * nby + vz * nbz
    min_signed = math.inf
    max_signed = -math.inf
    for iu, iv in inter:
        d = base_d + iu * du_d + iv * dv_d
        if d < min_signed:
            min_signed = d
        if d > max_signed:
            max_signed = d
    if min_signed <= eps and max_signed >= -eps:
        return True, area
    return False, 0.0


def _poly_pair_coplanar_overlap(
    poly_a: list[Vec3], na: Vec3,
    poly_b: list[Vec3], nb: Vec3,
    eps: float,
    area_eps: float = BLOCK_OVERLAP_AREA_EPS,
) -> tuple[bool, float]:
    """Exact origin-invariant coplanar overlap check for two convex polygons (e.g. box faces)."""
    if abs(_v_dot(na, nb)) < COS_COPLANAR_LIMIT:
        return False, 0.0

    u, v = _ortho_basis(na)
    ox, oy, oz = poly_a[0]
    ux, uy, uz = u
    vx, vy, vz = v

    a2d = [
        ((p[0] - ox)*ux + (p[1] - oy)*uy + (p[2] - oz)*uz,
         (p[0] - ox)*vx + (p[1] - oy)*vy + (p[2] - oz)*vz)
        for p in poly_a
    ]
    b2d = [
        ((p[0] - ox)*ux + (p[1] - oy)*uy + (p[2] - oz)*uz,
         (p[0] - ox)*vx + (p[1] - oy)*vy + (p[2] - oz)*vz)
        for p in poly_b
    ]

    au_min = min(p[0] for p in a2d)
    au_max = max(p[0] for p in a2d)
    bu_min = min(p[0] for p in b2d)
    bu_max = max(p[0] for p in b2d)
    if au_max <= bu_min + 1e-12 or bu_max <= au_min + 1e-12:
        return False, 0.0

    av_min = min(p[1] for p in a2d)
    av_max = max(p[1] for p in a2d)
    bv_min = min(p[1] for p in b2d)
    bv_max = max(p[1] for p in b2d)
    if av_max <= bv_min + 1e-12 or bv_max <= av_min + 1e-12:
        return False, 0.0

    inter = _clip_poly_convex(_ensure_ccw(a2d), _ensure_ccw(b2d))
    if len(inter) < 3:
        return False, 0.0
    area = abs(_poly2d_signed_area(inter))
    if area <= area_eps:
        return False, 0.0

    nbx, nby, nbz = nb
    pbx, pby, pbz = poly_b[0]
    dx0 = ox - pbx
    dy0 = oy - pby
    dz0 = oz - pbz
    base_d = dx0 * nbx + dy0 * nby + dz0 * nbz
    du_d = ux * nbx + uy * nby + uz * nbz
    dv_d = vx * nbx + vy * nby + vz * nbz
    min_signed = math.inf
    max_signed = -math.inf
    for iu, iv in inter:
        d = base_d + iu * du_d + iv * dv_d
        if d < min_signed:
            min_signed = d
        if d > max_signed:
            max_signed = d
    if min_signed <= eps and max_signed >= -eps:
        return True, area
    return False, 0.0


# ---------------------------------------------------------------------------
# GLB Parsing & Hardening
# ---------------------------------------------------------------------------

class _GlbParseError(Exception):
    pass


def _as_nonneg_int(val: Any, name: str) -> int:
    if not isinstance(val, int) or isinstance(val, bool):
        raise _GlbParseError(f"{name} must be an integer, got {type(val).__name__}")
    if val < 0:
        raise _GlbParseError(f"{name} must be non-negative, got {val}")
    return val


def _as_number(val: Any, name: str) -> float:
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        raise _GlbParseError(f"{name} must be a number, got {type(val).__name__}")
    return float(val)


def _as_dict(val: Any, name: str) -> dict[str, Any]:
    if not isinstance(val, dict):
        raise _GlbParseError(f"{name} must be an object, got {type(val).__name__}")
    return val


def _as_list(val: Any, name: str) -> list[Any]:
    if not isinstance(val, list):
        raise _GlbParseError(f"{name} must be an array, got {type(val).__name__}")
    return val


def _parse_glb_file(path: Path) -> tuple[dict[str, Any], bytes]:
    data = path.read_bytes()
    if len(data) < 12:
        raise _GlbParseError("GLB file shorter than 12-byte header")
    magic, version, total_len = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF":
        raise _GlbParseError(f"Invalid GLB magic: {magic!r}")
    if version != 2:
        raise _GlbParseError(f"Unsupported glTF version: {version}")
    if total_len < 12 or total_len > len(data):
        raise _GlbParseError(f"Truncated GLB: header length {total_len} > file size {len(data)}")

    offset = 12
    gltf_json: dict[str, Any] | None = None
    bin_chunk = b""

    while offset < total_len:
        if offset + 8 > total_len:
            raise _GlbParseError("Truncated GLB chunk header")
        chunk_len, chunk_type = struct.unpack_from("<I4s", data, offset)
        offset += 8
        chunk_end = offset + chunk_len
        if chunk_end > total_len or chunk_end > len(data):
            raise _GlbParseError(f"Truncated GLB chunk {chunk_type!r}: length {chunk_len}")
        chunk_data = data[offset:chunk_end]
        offset = chunk_end

        if chunk_type == b"JSON":
            try:
                parsed = json.loads(chunk_data.decode("utf-8"))
            except Exception as exc:
                raise _GlbParseError(f"Invalid GLB JSON chunk: {exc}") from exc
            gltf_json = _as_dict(parsed, "glTF root")
        elif chunk_type == b"BIN\x00":
            bin_chunk = chunk_data

    if gltf_json is None:
        raise _GlbParseError("Missing JSON chunk in GLB")
    return gltf_json, bin_chunk


def _get_accessor_view_bounds(
    gltf: dict[str, Any],
    acc_idx_raw: Any,
    bin_len: int,
    expected_type: str,
    allowed_comp_types: set[int],
    label: str,
) -> tuple[int, int, int, int, int]:
    """Return (start_offset, count, stride, component_type, elem_size)."""
    acc_idx = _as_nonneg_int(acc_idx_raw, f"{label}.accessor")
    accessors = _as_list(gltf.get("accessors", []), "accessors")
    if acc_idx >= len(accessors):
        raise _GlbParseError(f"{label} accessor index {acc_idx} out of range ({len(accessors)})")
    acc = _as_dict(accessors[acc_idx], f"accessors[{acc_idx}]")

    comp_type = _as_nonneg_int(acc.get("componentType"), f"accessors[{acc_idx}].componentType")
    if comp_type not in allowed_comp_types:
        raise _GlbParseError(f"accessors[{acc_idx}] unsupported componentType {comp_type}")

    acc_type = acc.get("type")
    if acc_type != expected_type:
        raise _GlbParseError(f"accessors[{acc_idx}] expected type {expected_type}, got {acc_type!r}")

    count = _as_nonneg_int(acc.get("count"), f"accessors[{acc_idx}].count")
    acc_off = _as_nonneg_int(acc.get("byteOffset", 0), f"accessors[{acc_idx}].byteOffset")

    if "bufferView" not in acc:
        raise _GlbParseError(f"accessors[{acc_idx}] missing bufferView")
    bv_idx = _as_nonneg_int(acc["bufferView"], f"accessors[{acc_idx}].bufferView")
    buffer_views = _as_list(gltf.get("bufferViews", []), "bufferViews")
    if bv_idx >= len(buffer_views):
        raise _GlbParseError(f"accessors[{acc_idx}] bufferView index {bv_idx} out of range")
    bv = _as_dict(buffer_views[bv_idx], f"bufferViews[{bv_idx}]")

    buf_idx = _as_nonneg_int(bv.get("buffer", 0), f"bufferViews[{bv_idx}].buffer")
    if buf_idx != 0:
        raise _GlbParseError(f"bufferViews[{bv_idx}] references unsupported external buffer {buf_idx}")

    bv_off = _as_nonneg_int(bv.get("byteOffset", 0), f"bufferViews[{bv_idx}].byteOffset")
    bv_len = _as_nonneg_int(bv.get("byteLength"), f"bufferViews[{bv_idx}].byteLength")
    bv_end = bv_off + bv_len
    if bv_off > bin_len or bv_end > bin_len:
        raise _GlbParseError(f"bufferViews[{bv_idx}] exceeds BIN chunk bounds ({bv_off}..{bv_end} > {bin_len})")

    elem_size = COMPONENT_SIZE[comp_type] * TYPE_COMPONENT_COUNT[expected_type]
    stride_raw = bv.get("byteStride")
    if stride_raw is None:
        stride = elem_size
    else:
        stride = _as_nonneg_int(stride_raw, f"bufferViews[{bv_idx}].byteStride")
        if stride == 0:
            stride = elem_size
        elif stride < elem_size:
            raise _GlbParseError(f"bufferViews[{bv_idx}].byteStride {stride} < element size {elem_size}")

    start = bv_off + acc_off
    if count > 0:
        last_end = start + (count - 1) * stride + elem_size
        if start < bv_off or last_end > bv_end or last_end > bin_len:
            raise _GlbParseError(
                f"accessors[{acc_idx}] exceeds bufferView bounds ({start}..{last_end} vs {bv_off}..{bv_end})"
            )
    elif start > bv_end:
        raise _GlbParseError(f"accessors[{acc_idx}] byteOffset exceeds bufferView bounds")

    return start, count, stride, comp_type, elem_size


def _read_vec3_positions(gltf: dict[str, Any], bin_chunk: bytes, acc_idx_raw: Any, label: str) -> list[Vec3]:
    start, count, stride, _comp_type, elem_size = _get_accessor_view_bounds(
        gltf, acc_idx_raw, len(bin_chunk), "VEC3", {5126}, label
    )
    if count == 0:
        return []
    unpack = struct.unpack_from
    if stride == elem_size:
        out: list[Vec3] = []
        off = start
        for _ in range(count):
            out.append(unpack("<3f", bin_chunk, off))
            off += 12
        return out
    return [unpack("<3f", bin_chunk, start + i * stride) for i in range(count)]


def _read_indices(gltf: dict[str, Any], bin_chunk: bytes, acc_idx_raw: Any, label: str) -> list[int]:
    start, count, stride, comp_type, elem_size = _get_accessor_view_bounds(
        gltf, acc_idx_raw, len(bin_chunk), "SCALAR", {5121, 5123, 5125}, label
    )
    if count == 0:
        return []
    fmt = INDEX_STRUCT_FMT[comp_type]
    unpack = struct.unpack_from
    if stride == elem_size:
        out: list[int] = []
        off = start
        for _ in range(count):
            out.append(unpack(fmt, bin_chunk, off)[0])
            off += elem_size
        return out
    return [unpack(fmt, bin_chunk, start + i * stride)[0] for i in range(count)]


def _node_local_matrix(node: dict[str, Any], node_idx: int) -> Mat4:
    if "matrix" in node:
        mat_raw = _as_list(node["matrix"], f"nodes[{node_idx}].matrix")
        if len(mat_raw) != 16:
            raise _GlbParseError(f"nodes[{node_idx}].matrix must have 16 elements")
        vals = [_as_number(x, f"nodes[{node_idx}].matrix[{i}]") for i, x in enumerate(mat_raw)]
        return _mat4_from_col_major(vals)

    t: Vec3 = (0.0, 0.0, 0.0)
    if "translation" in node:
        tr = _as_list(node["translation"], f"nodes[{node_idx}].translation")
        if len(tr) != 3:
            raise _GlbParseError(f"nodes[{node_idx}].translation must have 3 elements")
        t = (_as_number(tr[0], "tx"), _as_number(tr[1], "ty"), _as_number(tr[2], "tz"))

    q: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    if "rotation" in node:
        qr = _as_list(node["rotation"], f"nodes[{node_idx}].rotation")
        if len(qr) != 4:
            raise _GlbParseError(f"nodes[{node_idx}].rotation must have 4 elements")
        q = (
            _as_number(qr[0], "qx"),
            _as_number(qr[1], "qy"),
            _as_number(qr[2], "qz"),
            _as_number(qr[3], "qw"),
        )

    s: Vec3 = (1.0, 1.0, 1.0)
    if "scale" in node:
        sr = _as_list(node["scale"], f"nodes[{node_idx}].scale")
        if len(sr) != 3:
            raise _GlbParseError(f"nodes[{node_idx}].scale must have 3 elements")
        s = (_as_number(sr[0], "sx"), _as_number(sr[1], "sy"), _as_number(sr[2], "sz"))

    return _mat4_from_trs(t, q, s)


# ---------------------------------------------------------------------------
# Fast Scalable Coplanar Slab Broadphase (ZERO Large-Tri Grid Blowup)
# ---------------------------------------------------------------------------

def _nkey_rep_normal(nkey: tuple[int, int, int]) -> Vec3:
    ix, iy, iz = nkey
    l = math.sqrt(ix*ix + iy*iy + iz*iz)
    if l <= 1e-30:
        return (0.0, 1.0, 0.0)
    return (ix / l, iy / l, iz / l)


def _check_uv_list_large_vs_small(
    large: list[tuple[float, float, float, float, int]],
    small: list[tuple[float, float, float, float, int]],
    tris: list[tuple[Vec3, Vec3, Vec3, Vec3]],
    eps: float,
    found_pairs: set[tuple[int, int]],
    pair_limit: int,
) -> None:
    """2-list sweep-and-prune along u between large and small triangles.

    ZERO grid-cell iteration: independent of W / cell_size even for [-1e9, 1e9] spans.
    """
    if not large or not small:
        return
    small_sorted = sorted(small, key=lambda x: x[0])
    s_umin = [x[0] for x in small_sorted]
    # Prefix max of u_max enables instant early exit when scanning backwards.
    prefix_max_umax: list[float] = []
    cur_max = -math.inf
    for item in small_sorted:
        if item[1] > cur_max:
            cur_max = item[1]
        prefix_max_umax.append(cur_max)

    bisect_right = bisect.bisect_right
    for lu0, lu1, lv0, lv1, li in large:
        if len(found_pairs) >= pair_limit:
            return
        hi = bisect_right(s_umin, lu1 + 1e-9) - 1
        t_l = tris[li]
        for k in range(hi, -1, -1):
            if prefix_max_umax[k] < lu0 - 1e-9:
                break
            su0, su1, sv0, sv1, si = small_sorted[k]
            if su1 <= lu0 + 1e-12 or sv1 <= lv0 + 1e-12 or lv1 <= sv0 + 1e-12:
                continue
            pair = (li, si) if li < si else (si, li)
            if pair in found_pairs:
                continue
            t_s = tris[si]
            ok, _area = _tri_pair_coplanar_overlap(
                t_l[0], t_l[1], t_l[2], t_l[3],
                t_s[0], t_s[1], t_s[2], t_s[3],
                eps,
            )
            if ok:
                found_pairs.add(pair)
                if len(found_pairs) >= pair_limit:
                    return


def _check_uv_list_sweep_self(
    items: list[tuple[float, float, float, float, int]],
    tris: list[tuple[Vec3, Vec3, Vec3, Vec3]],
    eps: float,
    found_pairs: set[tuple[int, int]],
    pair_limit: int,
) -> None:
    """1D sweep-and-prune sorted by u_min within a single list."""
    n = len(items)
    if n < 2:
        return
    ordered = sorted(items, key=lambda x: x[0])
    for i in range(n):
        if len(found_pairs) >= pair_limit:
            return
        au0, au1, av0, av1, ai = ordered[i]
        t_a = tris[ai]
        limit_u = au1 + 1e-9
        for j in range(i + 1, n):
            bu0, bu1, bv0, bv1, bi = ordered[j]
            if bu0 > limit_u:
                break
            if bv1 <= av0 + 1e-12 or av1 <= bv0 + 1e-12:
                continue
            pair = (ai, bi) if ai < bi else (bi, ai)
            if pair in found_pairs:
                continue
            t_b = tris[bi]
            ok, _area = _tri_pair_coplanar_overlap(
                t_a[0], t_a[1], t_a[2], t_a[3],
                t_b[0], t_b[1], t_b[2], t_b[3],
                eps,
            )
            if ok:
                found_pairs.add(pair)
                if len(found_pairs) >= pair_limit:
                    return


def _audit_slab_2d(
    indices: list[int],
    tris: list[tuple[Vec3, Vec3, Vec3, Vec3]],
    u_axis: Vec3,
    v_axis: Vec3,
    eps: float,
    found_pairs: set[tuple[int, int]],
    pair_limit: int,
) -> None:
    """Audit triangles in one coplanar slab using adaptive grid (small) + sweep (large)."""
    n = len(indices)
    if n < 2 or len(found_pairs) >= pair_limit:
        return

    ux, uy, uz = u_axis
    vx, vy, vz = v_axis

    # Project each triangle into (u, v) AABB.
    proj: list[tuple[float, float, float, float, int]] = []
    for idx in indices:
        p0, p1, p2, _nm = tris[idx]
        u0 = p0[0]*ux + p0[1]*uy + p0[2]*uz
        u1 = p1[0]*ux + p1[1]*uy + p1[2]*uz
        u2 = p2[0]*ux + p2[1]*uy + p2[2]*uz
        v0 = p0[0]*vx + p0[1]*vy + p0[2]*vz
        v1 = p1[0]*vx + p1[1]*vy + p1[2]*vz
        v2 = p2[0]*vx + p2[1]*vy + p2[2]*vz
        umin = u0 if u0 < u1 else u1
        if u2 < umin:
            umin = u2
        umax = u0 if u0 > u1 else u1
        if u2 > umax:
            umax = u2
        vmin = v0 if v0 < v1 else v1
        if v2 < vmin:
            vmin = v2
        vmax = v0 if v0 > v1 else v1
        if v2 > vmax:
            vmax = v2
        proj.append((umin, umax, vmin, vmax, idx))

    if n <= 16:
        _check_uv_list_sweep_self(proj, tris, eps, found_pairs, pair_limit)
        return

    # Adaptive cell size from deterministic strided median span (clamped >= 1e-4).
    step = max(1, (n + 511) // 512)
    spans: list[float] = []
    for k in range(0, n, step):
        umin, umax, vmin, vmax, _idx = proj[k]
        du = umax - umin
        dv = vmax - vmin
        spans.append(du if du > dv else dv)
    spans.sort()
    cell_size = spans[len(spans) // 2]
    if cell_size < 1e-4:
        cell_size = 1e-4
    inv_cs = 1.0 / cell_size
    mfloor = math.floor

    small: list[tuple[float, float, float, float, int]] = []
    large: list[tuple[float, float, float, float, int]] = []
    grid: dict[tuple[int, int], list[tuple[float, float, float, float, int]]] = {}

    for item in proj:
        umin, umax, vmin, vmax, ai = item
        cx0 = mfloor(umin * inv_cs)
        cx1 = mfloor(umax * inv_cs)
        cy0 = mfloor(vmin * inv_cs)
        cy1 = mfloor(vmax * inv_cs)
        nx = cx1 - cx0 + 1
        ny = cy1 - cy0 + 1
        if nx * ny > MAX_SMALL_CELLS:
            large.append(item)
            continue

        small.append(item)
        t_a = tris[ai]
        multi_cell = (nx > 1 or ny > 1)
        seen: set[int] | None = set() if multi_cell else None

        for cx in range(cx0, cx1 + 1):
            for cy in range(cy0, cy1 + 1):
                key = (cx, cy)
                bucket = grid.get(key)
                if bucket is not None:
                    for bu0, bu1, bv0, bv1, bi in bucket:
                        if seen is not None:
                            if bi in seen:
                                continue
                            seen.add(bi)
                        if umax <= bu0 + 1e-12 or bu1 <= umin + 1e-12 or vmax <= bv0 + 1e-12 or bv1 <= vmin + 1e-12:
                            continue
                        pair = (ai, bi) if ai < bi else (bi, ai)
                        if pair in found_pairs:
                            continue
                        t_b = tris[bi]
                        ok, _area = _tri_pair_coplanar_overlap(
                            t_a[0], t_a[1], t_a[2], t_a[3],
                            t_b[0], t_b[1], t_b[2], t_b[3],
                            eps,
                        )
                        if ok:
                            found_pairs.add(pair)
                            if len(found_pairs) >= pair_limit:
                                return
                    bucket.append(item)
                else:
                    grid[key] = [item]

    if large:
        _check_uv_list_sweep_self(large, tris, eps, found_pairs, pair_limit)
        if len(found_pairs) < pair_limit and small:
            _check_uv_list_large_vs_small(large, small, tris, eps, found_pairs, pair_limit)


def _find_zfight_pairs(
    tris: list[tuple[Vec3, Vec3, Vec3, Vec3]],
    eps: float,
    pair_limit: int = 5000,
) -> set[tuple[int, int]]:
    """Find coplanar overlapping triangle pairs in a single scene."""
    if len(tris) < 2:
        return set()

    slab_h = max(4.0 * eps, 0.004)
    inv_slab_h = 1.0 / slab_h
    inv_norm_bin = 1.0 / NORM_BIN_SIZE
    mfloor = math.floor

    # Group triangles by quantized canonical normal bin.
    norm_bins: dict[tuple[int, int, int], list[int]] = {}
    for idx, (_p0, _p1, _p2, n) in enumerate(tris):
        cn = _canonical_normal(n)
        key = (
            int(round(cn[0] * inv_norm_bin)),
            int(round(cn[1] * inv_norm_bin)),
            int(round(cn[2] * inv_norm_bin)),
        )
        b = norm_bins.get(key)
        if b is not None:
            b.append(idx)
        else:
            norm_bins[key] = [idx]

    found_pairs: set[tuple[int, int]] = set()
    active_keys = list(norm_bins.keys())
    active_key_set = set(active_keys)

    def _process_bin_group(bin_indices: list[int], n_ref: Vec3) -> None:
        if len(bin_indices) < 2 or len(found_pairs) >= pair_limit:
            return
        nx, ny, nz = n_ref
        u_axis, v_axis = _ortho_basis(n_ref)
        slabs: dict[int, list[int]] = {}
        reg_h: list[tuple[float, float, int]] = []
        wide_h: list[tuple[float, float, int]] = []

        for idx in bin_indices:
            p0, p1, p2, _nm = tris[idx]
            h0 = p0[0]*nx + p0[1]*ny + p0[2]*nz
            h1 = p1[0]*nx + p1[1]*ny + p1[2]*nz
            h2 = p2[0]*nx + p2[1]*ny + p2[2]*nz
            hmin = h0 if h0 < h1 else h1
            if h2 < hmin:
                hmin = h2
            hmax = h0 if h0 > h1 else h1
            if h2 > hmax:
                hmax = h2
            s0 = mfloor((hmin - eps) * inv_slab_h)
            s1 = mfloor((hmax + eps) * inv_slab_h)
            if s1 - s0 <= 8:
                for sk in range(s0, s1 + 1):
                    sb = slabs.get(sk)
                    if sb is not None:
                        sb.append(idx)
                    else:
                        slabs[sk] = [idx]
                reg_h.append((hmin, hmax, idx))
            else:
                wide_h.append((hmin - eps, hmax + eps, idx))

        for sk, sb in slabs.items():
            if len(sb) >= 2:
                _audit_slab_2d(sb, tris, u_axis, v_axis, eps, found_pairs, pair_limit)
                if len(found_pairs) >= pair_limit:
                    return

        if wide_h and len(found_pairs) < pair_limit:
            # Project wide_h once into (umin, umax, vmin, vmax, hmin_w, hmax_w, idx).
            ux, uy, uz = u_axis
            vx, vy, vz = v_axis
            wide_uvh: list[tuple[float, float, float, float, float, float, int]] = []
            min_wh = math.inf
            max_wh = -math.inf
            for hmin_w, hmax_w, widx in wide_h:
                if hmin_w < min_wh:
                    min_wh = hmin_w
                if hmax_w > max_wh:
                    max_wh = hmax_w
                p0, p1, p2, _nm = tris[widx]
                u0 = p0[0]*ux + p0[1]*uy + p0[2]*uz
                u1 = p1[0]*ux + p1[1]*uy + p1[2]*uz
                u2 = p2[0]*ux + p2[1]*uy + p2[2]*uz
                v0 = p0[0]*vx + p0[1]*vy + p0[2]*vz
                v1 = p1[0]*vx + p1[1]*vy + p1[2]*vz
                v2 = p2[0]*vx + p2[1]*vy + p2[2]*vz
                umin = u0 if u0 < u1 else u1
                if u2 < umin:
                    umin = u2
                umax = u0 if u0 > u1 else u1
                if u2 > umax:
                    umax = u2
                vmin = v0 if v0 < v1 else v1
                if v2 < vmin:
                    vmin = v2
                vmax = v0 if v0 > v1 else v1
                if v2 > vmax:
                    vmax = v2
                wide_uvh.append((umin, umax, vmin, vmax, hmin_w, hmax_w, widx))

            # 1) wide_h vs wide_h via 1D sweep-and-prune along u_min.
            if len(wide_uvh) >= 2:
                wide_uvh.sort(key=lambda x: x[0])
                nw = len(wide_uvh)
                for i in range(nw):
                    if len(found_pairs) >= pair_limit:
                        return
                    au0, au1, av0, av1, ah0, ah1, ai = wide_uvh[i]
                    t_a = tris[ai]
                    limit_u = au1 + 1e-9
                    for j in range(i + 1, nw):
                        bu0, bu1, bv0, bv1, bh0, bh1, bi = wide_uvh[j]
                        if bu0 > limit_u:
                            break
                        if bh1 < ah0 or ah1 < bh0:
                            continue
                        if bv1 <= av0 + 1e-12 or av1 <= bv0 + 1e-12:
                            continue
                        pair = (ai, bi) if ai < bi else (bi, ai)
                        if pair in found_pairs:
                            continue
                        t_b = tris[bi]
                        ok, _area = _tri_pair_coplanar_overlap(
                            t_a[0], t_a[1], t_a[2], t_a[3],
                            t_b[0], t_b[1], t_b[2], t_b[3],
                            eps,
                        )
                        if ok:
                            found_pairs.add(pair)
                            if len(found_pairs) >= pair_limit:
                                return

            # 2) wide_h vs regular slab triangles via a single 2-list sweep-and-prune along u_min.
            if reg_h and len(found_pairs) < pair_limit:
                reg_uvh: list[tuple[float, float, float, float, float, float, int]] = []
                for rh0, rh1, ridx in reg_h:
                    if rh1 < min_wh or rh0 > max_wh:
                        continue
                    p0, p1, p2, _nm = tris[ridx]
                    u0 = p0[0]*ux + p0[1]*uy + p0[2]*uz
                    u1 = p1[0]*ux + p1[1]*uy + p1[2]*uz
                    u2 = p2[0]*ux + p2[1]*uy + p2[2]*uz
                    v0 = p0[0]*vx + p0[1]*vy + p0[2]*vz
                    v1 = p1[0]*vx + p1[1]*vy + p1[2]*vz
                    v2 = p2[0]*vx + p2[1]*vy + p2[2]*vz
                    umin = u0 if u0 < u1 else u1
                    if u2 < umin:
                        umin = u2
                    umax = u0 if u0 > u1 else u1
                    if u2 > umax:
                        umax = u2
                    vmin = v0 if v0 < v1 else v1
                    if v2 < vmin:
                        vmin = v2
                    vmax = v0 if v0 > v1 else v1
                    if v2 > vmax:
                        vmax = v2
                    reg_uvh.append((umin, umax, vmin, vmax, rh0, rh1, ridx))

                if reg_uvh:
                    reg_uvh.sort(key=lambda x: x[0])
                    r_umin = [x[0] for x in reg_uvh]
                    prefix_max_umax: list[float] = []
                    cur_max = -math.inf
                    for item in reg_uvh:
                        if item[1] > cur_max:
                            cur_max = item[1]
                        prefix_max_umax.append(cur_max)
                    bisect_right = bisect.bisect_right
                    for wu0, wu1, wv0, wv1, wh0, wh1, widx in wide_uvh:
                        if len(found_pairs) >= pair_limit:
                            return
                        hi = bisect_right(r_umin, wu1 + 1e-9) - 1
                        t_w = tris[widx]
                        for k in range(hi, -1, -1):
                            if prefix_max_umax[k] < wu0 - 1e-9:
                                break
                            ru0, ru1, rv0, rv1, rh0, rh1, ridx = reg_uvh[k]
                            if rh1 < wh0 or wh1 < rh0:
                                continue
                            if ru1 <= wu0 + 1e-12 or rv1 <= wv0 + 1e-12 or wv1 <= rv0 + 1e-12:
                                continue
                            pair = (widx, ridx) if widx < ridx else (ridx, widx)
                            if pair in found_pairs:
                                continue
                            t_r = tris[ridx]
                            ok, _area = _tri_pair_coplanar_overlap(
                                t_w[0], t_w[1], t_w[2], t_w[3],
                                t_r[0], t_r[1], t_r[2], t_r[3],
                                eps,
                            )
                            if ok:
                                found_pairs.add(pair)
                                if len(found_pairs) >= pair_limit:
                                    return

    # 1. Within each normal bin.
    for key in active_keys:
        if len(found_pairs) >= pair_limit:
            break
        indices = norm_bins[key]
        if len(indices) >= 2:
            _process_bin_group(indices, _nkey_rep_normal(key))

    # 2. Cross-bin neighbors (handles bin boundary splits and 45-degree canonical-sign ties).
    max_bin = int(round(inv_norm_bin))
    for key in active_keys:
        if len(found_pairs) >= pair_limit:
            break
        ix, iy, iz = key
        # Check whether near a canonical sign-flip tie.
        ax, ay, az = abs(ix), abs(iy), abs(iz)
        near_tie = (abs(ax - ay) <= 2) or (abs(ax - az) <= 2) or (abs(ay - az) <= 2)
        neighbor_keys: list[tuple[int, int, int]] = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    nk = (ix + dx, iy + dy, iz + dz)
                    if nk != key and nk in active_key_set and nk > key:
                        neighbor_keys.append(nk)
                    if near_tie:
                        neg_nk = (-(ix + dx), -(iy + dy), -(iz + dz))
                        if neg_nk != key and neg_nk in active_key_set and neg_nk > key:
                            neighbor_keys.append(neg_nk)
        if not neighbor_keys:
            continue
        seen_nk: set[tuple[int, int, int]] = set()
        for nk in neighbor_keys:
            if nk in seen_nk or len(found_pairs) >= pair_limit:
                continue
            seen_nk.add(nk)
            n_ref = _nkey_rep_normal(key)
            combined = norm_bins[key] + norm_bins[nk]
            _process_bin_group(combined, n_ref)

    return found_pairs


def audit_single_glb(path: Path, eps: float) -> dict[str, Any]:
    report: dict[str, Any] = {
        "file": str(path),
        "scenes": 0,
        "triangles": 0,
        "nan_inf_vertices": 0,
        "degenerate_triangles": 0,
        "zfight_pairs": 0,
        "parse_errors": [],
    }
    try:
        gltf, bin_chunk = _parse_glb_file(path)
        nodes = _as_list(gltf.get("nodes", []), "nodes") if "nodes" in gltf else []
        meshes = _as_list(gltf.get("meshes", []), "meshes") if "meshes" in gltf else []

        # Determine scenes to audit independently.
        scene_roots_list: list[list[int]] = []
        has_implicit_scene = False
        if "scenes" in gltf:
            scenes = _as_list(gltf["scenes"], "scenes")
            for s_idx, sc_raw in enumerate(scenes):
                sc = _as_dict(sc_raw, f"scenes[{s_idx}]")
                root_raw = _as_list(sc.get("nodes", []), f"scenes[{s_idx}].nodes")
                roots = [_as_nonneg_int(r, f"scenes[{s_idx}].nodes[{i}]") for i, r in enumerate(root_raw)]
                scene_roots_list.append(roots)
        elif nodes:
            has_implicit_scene = True
            referenced: set[int] = set()
            for n_idx, n_raw in enumerate(nodes):
                if isinstance(n_raw, dict) and isinstance(n_raw.get("children"), list):
                    for ch in n_raw["children"]:
                        if isinstance(ch, int) and not isinstance(ch, bool) and 0 <= ch < len(nodes):
                            referenced.add(ch)
            scene_roots_list.append([i for i in range(len(nodes)) if i not in referenced])

        report["scenes"] = len(scene_roots_list)

        # Cache decoded mesh primitives so instanced meshes aren't re-parsed.
        prim_cache: dict[int, list[tuple[list[Vec3], list[int] | None]]] = {}

        def _get_mesh_prims(mesh_idx: int) -> list[tuple[list[Vec3], list[int] | None]]:
            if mesh_idx in prim_cache:
                return prim_cache[mesh_idx]
            if mesh_idx >= len(meshes):
                raise _GlbParseError(f"mesh index {mesh_idx} out of range ({len(meshes)})")
            mesh_obj = _as_dict(meshes[mesh_idx], f"meshes[{mesh_idx}]")
            prims_raw = _as_list(mesh_obj.get("primitives", []), f"meshes[{mesh_idx}].primitives")
            out: list[tuple[list[Vec3], list[int] | None]] = []
            for p_idx, p_raw in enumerate(prims_raw):
                prim = _as_dict(p_raw, f"meshes[{mesh_idx}].primitives[{p_idx}]")
                mode_raw = prim.get("mode", 4)
                mode = _as_nonneg_int(mode_raw, f"meshes[{mesh_idx}].primitives[{p_idx}].mode")
                if mode != 4:
                    continue
                attrs = _as_dict(prim.get("attributes", {}), f"meshes[{mesh_idx}].primitives[{p_idx}].attributes")
                if "POSITION" not in attrs:
                    continue
                pos = _read_vec3_positions(
                    gltf, bin_chunk, attrs["POSITION"], f"meshes[{mesh_idx}].primitives[{p_idx}].POSITION"
                )
                idxs: list[int] | None = None
                if "indices" in prim:
                    idxs = _read_indices(
                        gltf, bin_chunk, prim["indices"], f"meshes[{mesh_idx}].primitives[{p_idx}].indices"
                    )
                out.append((pos, idxs))
            prim_cache[mesh_idx] = out
            return out

        nan_inf_seen: set[tuple[Any, ...]] = set()
        total_tris = 0
        total_degen = 0
        total_zfights = 0

        for s_idx, roots in enumerate(scene_roots_list):
            scene_tris: list[tuple[Vec3, Vec3, Vec3, Vec3]] = []
            visit_count = 0
            visited_nodes: set[int] = set()

            def _visit_node(node_idx: int, parent_mat: Mat4, active_stack: set[int]) -> None:
                nonlocal visit_count, total_tris, total_degen
                if node_idx in active_stack:
                    report["parse_errors"].append(f"Cyclic node reference detected at node {node_idx}")
                    return
                if node_idx < 0 or node_idx >= len(nodes):
                    report["parse_errors"].append(f"Node index {node_idx} out of range ({len(nodes)})")
                    return
                visit_count += 1
                if visit_count > MAX_SCENE_NODE_VISITS:
                    report["parse_errors"].append(f"Scene {s_idx} exceeded node visit limit")
                    return

                visited_nodes.add(node_idx)
                active_stack.add(node_idx)
                try:
                    node_obj = _as_dict(nodes[node_idx], f"nodes[{node_idx}]")
                    local_mat = _node_local_matrix(node_obj, node_idx)
                    world_mat = local_mat if _is_identity(parent_mat) else _mat4_mul(parent_mat, local_mat)

                    if "mesh" in node_obj:
                        mesh_idx = _as_nonneg_int(node_obj["mesh"], f"nodes[{node_idx}].mesh")
                        prims = _get_mesh_prims(mesh_idx)
                        is_id = _is_identity(world_mat)
                        m0, m1, m2, m3, m4, m5, m6, m7, m8, m9, m10, m11 = world_mat[:12]

                        for p_idx, (positions, idxs) in enumerate(prims):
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

                            n_verts = len(tpos)
                            # Track finite flags & deduplicate NaN/Inf vertices.
                            isfin = math.isfinite
                            fin_flags = [False] * n_verts
                            for vi, (vx, vy, vz) in enumerate(tpos):
                                if isfin(vx) and isfin(vy) and isfin(vz):
                                    fin_flags[vi] = True
                                else:
                                    nan_inf_seen.add((s_idx, node_idx, mesh_idx, p_idx, vi))

                            if idxs is not None:
                                tri_len = (len(idxs) // 3) * 3
                                for k in range(0, tri_len, 3):
                                    i0 = idxs[k]
                                    i1 = idxs[k + 1]
                                    i2 = idxs[k + 2]
                                    if i0 >= n_verts or i1 >= n_verts or i2 >= n_verts:
                                        report["parse_errors"].append(
                                            f"Out-of-range vertex index in mesh {mesh_idx} prim {p_idx}"
                                        )
                                        continue
                                    total_tris += 1
                                    if not (fin_flags[i0] and fin_flags[i1] and fin_flags[i2]):
                                        continue
                                    p0 = tpos[i0]
                                    p1 = tpos[i1]
                                    p2 = tpos[i2]
                                    e1x, e1y, e1z = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
                                    e2x, e2y, e2z = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
                                    nx = e1y * e2z - e1z * e2y
                                    ny = e1z * e2x - e1x * e2z
                                    nz = e1x * e2y - e1y * e2x
                                    nlen = math.sqrt(nx*nx + ny*ny + nz*nz)
                                    if not isfin(nlen) or 0.5 * nlen <= AREA_DEGEN_EPS:
                                        total_degen += 1
                                        continue
                                    inv_nl = 1.0 / nlen
                                    scene_tris.append((p0, p1, p2, (nx * inv_nl, ny * inv_nl, nz * inv_nl)))
                            else:
                                tri_len = (n_verts // 3) * 3
                                for k in range(0, tri_len, 3):
                                    total_tris += 1
                                    if not (fin_flags[k] and fin_flags[k + 1] and fin_flags[k + 2]):
                                        continue
                                    p0 = tpos[k]
                                    p1 = tpos[k + 1]
                                    p2 = tpos[k + 2]
                                    e1x, e1y, e1z = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
                                    e2x, e2y, e2z = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
                                    nx = e1y * e2z - e1z * e2y
                                    ny = e1z * e2x - e1x * e2z
                                    nz = e1x * e2y - e1y * e2x
                                    nlen = math.sqrt(nx*nx + ny*ny + nz*nz)
                                    if not isfin(nlen) or 0.5 * nlen <= AREA_DEGEN_EPS:
                                        total_degen += 1
                                        continue
                                    inv_nl = 1.0 / nlen
                                    scene_tris.append((p0, p1, p2, (nx * inv_nl, ny * inv_nl, nz * inv_nl)))

                    if "children" in node_obj:
                        children = _as_list(node_obj["children"], f"nodes[{node_idx}].children")
                        for ci, ch_raw in enumerate(children):
                            ch_idx = _as_nonneg_int(ch_raw, f"nodes[{node_idx}].children[{ci}]")
                            _visit_node(ch_idx, world_mat, active_stack)
                finally:
                    active_stack.remove(node_idx)

            active_stack: set[int] = set()
            for root_idx in roots:
                _visit_node(root_idx, IDENTITY_MAT4, active_stack)
            if has_implicit_scene:
                for ni in range(len(nodes)):
                    if ni not in visited_nodes:
                        _visit_node(ni, IDENTITY_MAT4, active_stack)

            pairs = _find_zfight_pairs(scene_tris, eps)
            total_zfights += len(pairs)

        report["triangles"] = total_tris
        report["nan_inf_vertices"] = len(nan_inf_seen)
        report["degenerate_triangles"] = total_degen
        report["zfight_pairs"] = total_zfights
    except Exception as exc:
        report["parse_errors"].append(f"{type(exc).__name__}: {exc}")

    return report


# ---------------------------------------------------------------------------
# Pure-Python Luau Lexer, Parser & Interpreter
# ---------------------------------------------------------------------------

class _LuauError(Exception):
    pass


class _BreakSignal(Exception):
    pass


class _ContinueSignal(Exception):
    pass


class _ReturnSignal(Exception):
    def __init__(self, values: list[Any]):
        self.values = values


class _MultiReturn(tuple):
    __slots__ = ()


def _lua_key_norm(key: Any) -> tuple[str, Any]:
    """Normalize a Lua table key so booleans never collide with numbers."""
    if isinstance(key, bool):
        return ("b", key)
    if isinstance(key, float):
        if math.isnan(key):
            raise _LuauError("table index is NaN")
        if math.isfinite(key) and key.is_integer():
            return ("n", int(key))
        return ("n", key)
    if isinstance(key, int):
        return ("n", key)
    return ("o", key)


def _lua_eq(a: Any, b: Any) -> bool:
    """Lua equality: booleans are never equal to numbers."""
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    return a == b


class _LuaTable:
    """Lua/Luau table supporting both array (1-indexed) and dict keys."""

    def __init__(self, items: list[Any] | None = None, mapping: dict[Any, Any] | None = None):
        self.data: dict[tuple[str, Any], Any] = {}
        if items:
            for i, v in enumerate(items, 1):
                if v is not None:
                    self.data[("n", i)] = v
        if mapping:
            for k, v in mapping.items():
                if k is not None and v is not None:
                    self.data[_lua_key_norm(k)] = v

    def get(self, key: Any, default: Any = None) -> Any:
        if key is None:
            return default
        if isinstance(key, float) and math.isnan(key):
            return default
        return self.data.get(_lua_key_norm(key), default)

    def set(self, key: Any, val: Any) -> None:
        if key is None:
            raise _LuauError("table index is nil")
        nkey = _lua_key_norm(key)
        if val is None:
            self.data.pop(nkey, None)
        else:
            self.data[nkey] = val

    def clone(self) -> "_LuaTable":
        t = _LuaTable()
        t.data = dict(self.data)
        return t

    def clear(self) -> None:
        self.data.clear()

    def raw_keys(self) -> list[Any]:
        return [nk[1] for nk in self.data.keys()]

    def iter_items(self) -> list[tuple[Any, Any]]:
        return [(nk[1], v) for nk, v in self.data.items()]

    def length(self) -> int:
        n = 0
        while ("n", n + 1) in self.data:
            n += 1
        return n

    def to_python_list(self) -> list[Any]:
        return [self.data[("n", i)] for i in range(1, self.length() + 1)]


class _LuaFunc:
    def __init__(self, params: list[str], is_vararg: bool, body: list[Any], closure: "_LuaEnv"):
        self.params = params
        self.is_vararg = is_vararg
        self.body = body
        self.closure = closure


class _LuaEnv:
    def __init__(self, parent: "_LuaEnv | None" = None, varargs: list[Any] | None = None):
        self.parent = parent
        self.vars: dict[str, Any] = {}
        self.varargs: list[Any] | None = varargs

    def get(self, name: str) -> Any:
        if name in self.vars:
            return self.vars[name]
        if self.parent is not None:
            return self.parent.get(name)
        return None

    def set_local(self, name: str, val: Any) -> None:
        self.vars[name] = val

    def set_var(self, name: str, val: Any) -> None:
        env: _LuaEnv | None = self
        while env is not None:
            if name in env.vars:
                env.vars[name] = val
                return
            env = env.parent
        # Global assignment
        root = self
        while root.parent is not None:
            root = root.parent
        root.vars[name] = val

    def get_varargs(self) -> list[Any]:
        env: _LuaEnv | None = self
        while env is not None:
            if env.varargs is not None:
                return list(env.varargs)
            env = env.parent
        return []


def _lua_truthy(val: Any) -> bool:
    return val is not None and val is not False


def _lua_to_num(val: Any, context: str = "number") -> float:
    if isinstance(val, bool) or val is None:
        raise _LuauError(f"attempt to convert {type(val).__name__} to {context}")
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        try:
            return float(val.strip())
        except ValueError as exc:
            raise _LuauError(f"invalid number string {val!r} for {context}") from exc
    raise _LuauError(f"attempt to perform arithmetic on {type(val).__name__}")


def _lua_to_str(val: Any) -> str:
    if val is None:
        return "nil"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, float):
        if math.isnan(val):
            return "nan"
        if math.isinf(val):
            return "inf" if val > 0 else "-inf"
        if val.is_integer():
            return str(int(val))
        return repr(val)
    if isinstance(val, int):
        return str(val)
    if isinstance(val, str):
        return val
    return f"table: {id(val):x}"


def _safe_lua_div(a: float, b: float) -> float:
    if b == 0.0:
        if a == 0.0 or math.isnan(a):
            return float("nan")
        return float("inf") if a > 0.0 else float("-inf")
    return a / b


def _safe_lua_idiv(a: float, b: float) -> float:
    if b == 0.0:
        if a == 0.0 or math.isnan(a):
            return float("nan")
        return float("inf") if a > 0.0 else float("-inf")
    return math.floor(a / b)


def _safe_lua_mod(a: float, b: float) -> float:
    if b == 0.0 or math.isnan(a) or math.isnan(b) or math.isinf(a):
        return float("nan")
    return a - math.floor(a / b) * b


def _safe_lua_pow(a: float, b: float) -> float:
    if math.isnan(a) or math.isnan(b):
        return float("nan")
    if a < 0.0 and math.isfinite(b) and not b.is_integer():
        return float("nan")
    try:
        res = a ** b
    except ZeroDivisionError:
        return float("inf")
    except OverflowError:
        if a < 0.0 and math.isfinite(b) and b.is_integer() and int(b) % 2 != 0:
            return float("-inf")
        return float("inf")
    except ValueError:
        return float("nan")
    if isinstance(res, complex):
        return float("nan")
    return float(res)


_FMT_SPEC_RE = re.compile(r"%([-+ #0]*)(\d*)(?:\.(\d+))?([diuoxXfeEgGcspq%])")


def _lua_string_format(fmt: Any, *args: Any) -> str:
    if not isinstance(fmt, str):
        raise _LuauError(f"bad argument #1 to 'format' (string expected, got {type(fmt).__name__})")
    out: list[str] = []
    pos = 0
    arg_idx = 0
    n_args = len(args)
    for m in _FMT_SPEC_RE.finditer(fmt):
        if m.start() > pos:
            out.append(fmt[pos:m.start()])
        flags, width, prec, spec = m.group(1), m.group(2), m.group(3), m.group(4)
        if spec == "%":
            out.append("%")
        else:
            if arg_idx >= n_args:
                raise _LuauError(f"bad argument #{arg_idx + 2} to 'format' (no value)")
            val = args[arg_idx]
            arg_idx += 1
            py_fmt = "%" + flags + width + (f".{prec}" if prec else "")
            try:
                if spec in ("d", "i"):
                    if isinstance(val, bool) or not isinstance(val, (int, float)):
                        if isinstance(val, str):
                            try:
                                iv = int(float(val.strip()))
                            except Exception as exc:
                                raise _LuauError(f"bad argument #{arg_idx + 1} to 'format' (number expected, got string)") from exc
                        else:
                            raise _LuauError(f"bad argument #{arg_idx + 1} to 'format' (number expected)")
                    else:
                        if not math.isfinite(float(val)):
                            raise _LuauError(f"bad argument #{arg_idx + 1} to 'format' (finite number expected)")
                        iv = int(val)
                    out.append((py_fmt + "d") % iv)
                elif spec in ("u", "o", "x", "X"):
                    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                        raise _LuauError(f"bad argument #{arg_idx + 1} to 'format' (number expected)")
                    iv = int(val)
                    if spec == "u":
                        out.append((py_fmt + "d") % (iv & 0xFFFFFFFF if iv < 0 else iv))
                    else:
                        out.append((py_fmt + spec) % iv)
                elif spec in ("f", "e", "E", "g", "G"):
                    fv = _lua_to_num(val, "format")
                    out.append((py_fmt + spec) % fv)
                elif spec == "c":
                    fv = int(_lua_to_num(val, "format"))
                    out.append(chr(fv & 0xFF))
                elif spec == "q":
                    out.append(json.dumps(_lua_to_str(val)))
                else:  # s, p
                    out.append((py_fmt + "s") % _lua_to_str(val))
            except _LuauError:
                raise
            except (TypeError, ValueError, OverflowError) as exc:
                raise _LuauError(f"string.format error: {exc}") from exc
        pos = m.end()
    # Reject trailing/unrecognized '%' specifiers
    rem = fmt[pos:]
    if "%" in rem:
        raise _LuauError(f"invalid conversion in format string: {rem!r}")
    out.append(rem)
    return "".join(out)


# Lexer
_LUA_KEYWORDS = {
    "and", "break", "continue", "do", "else", "elseif", "end",
    "false", "for", "function", "if", "in", "local", "nil",
    "not", "or", "repeat", "return", "then", "true", "until", "while",
}

_TWO_THREE_OPS = (
    "...", "..=", "//=", "+=", "-=", "*=", "/=", "%=", "^=",
    "==", "~=", "<=", ">=", "..", "//", "::", "->",
)


@dataclass
class _Tok:
    kind: str
    val: Any
    pos: int


def _match_long_bracket(src: str, pos: int) -> int | None:
    """If src[pos:] starts with [===[, return count of '=' signs; else None."""
    if pos >= len(src) or src[pos] != "[":
        return None
    j = pos + 1
    while j < len(src) and src[j] == "=":
        j += 1
    if j < len(src) and src[j] == "[":
        return j - pos - 1
    return None


def _tokenize_luau(src: str) -> list[_Tok]:
    toks: list[_Tok] = []
    n = len(src)
    i = 0

    while i < n:
        ch = src[i]
        # Whitespace
        if ch in " \t\r\n\f\v":
            i += 1
            continue

        # Comments
        if ch == "-" and i + 1 < n and src[i + 1] == "-":
            i += 2
            eq_cnt = _match_long_bracket(src, i)
            if eq_cnt is not None:
                i += eq_cnt + 2
                closer = "]" + ("=" * eq_cnt) + "]"
                end_idx = src.find(closer, i)
                if end_idx == -1:
                    raise _LuauError("unfinished long comment")
                i = end_idx + len(closer)
            else:
                nl = src.find("\n", i)
                i = n if nl == -1 else nl + 1
            continue

        # Long string
        if ch == "[":
            eq_cnt = _match_long_bracket(src, i)
            if eq_cnt is not None:
                start = i
                i += eq_cnt + 2
                if i < n and src[i] == "\n":
                    i += 1
                closer = "]" + ("=" * eq_cnt) + "]"
                end_idx = src.find(closer, i)
                if end_idx == -1:
                    raise _LuauError("unfinished long string")
                toks.append(_Tok("STR", src[i:end_idx], start))
                i = end_idx + len(closer)
                continue

        # Quoted string
        if ch in ('"', "'"):
            start = i
            quote = ch
            i += 1
            buf: list[str] = []
            while i < n and src[i] != quote:
                c = src[i]
                if c == "\\":
                    i += 1
                    if i >= n:
                        raise _LuauError("unfinished escape sequence")
                    esc = src[i]
                    esc_map = {
                        "n": "\n", "r": "\r", "t": "\t", "\\": "\\",
                        '"': '"', "'": "'", "a": "\a", "b": "\b", "f": "\f", "v": "\v",
                    }
                    if esc in esc_map:
                        buf.append(esc_map[esc])
                        i += 1
                    elif esc == "\n":
                        buf.append("\n")
                        i += 1
                    elif esc == "x" and i + 2 < n:
                        try:
                            buf.append(chr(int(src[i+1:i+3], 16)))
                            i += 3
                        except ValueError as exc:
                            raise _LuauError("invalid hex escape") from exc
                    elif esc.isdigit():
                        j = i
                        while j < n and j < i + 3 and src[j].isdigit():
                            j += 1
                        buf.append(chr(int(src[i:j]) & 0xFF))
                        i = j
                    else:
                        buf.append(esc)
                        i += 1
                else:
                    buf.append(c)
                    i += 1
            if i >= n:
                raise _LuauError("unfinished string")
            i += 1
            toks.append(_Tok("STR", "".join(buf), start))
            continue

        # Numbers (hex, binary, decimal, scientific, underscores)
        if ch.isdigit() or (ch == "." and i + 1 < n and src[i + 1].isdigit()):
            start = i
            if ch == "0" and i + 1 < n and src[i + 1] in ("x", "X"):
                i += 2
                while i < n and (src[i] in "0123456789abcdefABCDEF_"):
                    i += 1
                raw = src[start:i].replace("_", "")
                toks.append(_Tok("NUM", float(int(raw, 16)), start))
                continue
            if ch == "0" and i + 1 < n and src[i + 1] in ("b", "B"):
                i += 2
                while i < n and src[i] in "01_":
                    i += 1
                raw = src[start:i].replace("_", "")
                toks.append(_Tok("NUM", float(int(raw, 2)), start))
                continue
            while i < n and (src[i].isdigit() or src[i] == "_"):
                i += 1
            if i < n and src[i] == "." and not (i + 1 < n and src[i + 1] == "."):
                i += 1
                while i < n and (src[i].isdigit() or src[i] == "_"):
                    i += 1
            if i < n and src[i] in ("e", "E"):
                i += 1
                if i < n and src[i] in ("+", "-"):
                    i += 1
                while i < n and (src[i].isdigit() or src[i] == "_"):
                    i += 1
            raw = src[start:i].replace("_", "")
            toks.append(_Tok("NUM", float(raw), start))
            continue

        # Identifiers / keywords
        if ch.isalpha() or ch == "_":
            start = i
            while i < n and (src[i].isalnum() or src[i] == "_"):
                i += 1
            word = src[start:i]
            if word in _LUA_KEYWORDS:
                toks.append(_Tok("KW", word, start))
            else:
                toks.append(_Tok("ID", word, start))
            continue

        # Multi-char operators
        matched = False
        for op in _TWO_THREE_OPS:
            if src.startswith(op, i):
                toks.append(_Tok("OP", op, i))
                i += len(op)
                matched = True
                break
        if matched:
            continue

        # Single-char punctuation/operators
        toks.append(_Tok("OP", ch, i))
        i += 1

    toks.append(_Tok("EOF", None, n))
    return toks


class _LuauParser:
    def __init__(self, toks: list[_Tok]):
        self.toks = toks
        self.pos = 0

    def cur(self) -> _Tok:
        return self.toks[self.pos]

    def peek(self, offset: int = 1) -> _Tok:
        idx = self.pos + offset
        if idx >= len(self.toks):
            return self.toks[-1]
        return self.toks[idx]

    def advance(self) -> _Tok:
        t = self.toks[self.pos]
        if self.pos < len(self.toks) - 1:
            self.pos += 1
        return t

    def match(self, kind: str, val: Any = None) -> bool:
        t = self.cur()
        if t.kind == kind and (val is None or t.val == val):
            self.advance()
            return True
        return False

    def expect(self, kind: str, val: Any = None) -> _Tok:
        t = self.cur()
        if t.kind == kind and (val is None or t.val == val):
            return self.advance()
        raise _LuauError(f"unexpected token {t.kind}({t.val!r}) at pos {t.pos}, expected {kind}({val!r})")

    # --- Luau Type Annotation Skipper ---
    def _skip_type(self) -> None:
        """Skip a Luau type expression (supports generics, tables, unions, tuples, functions)."""
        self._skip_single_type()
        while self.match("OP", "|") or self.match("OP", "&"):
            self._skip_single_type()

    def _skip_single_type(self) -> None:
        t = self.cur()
        if t.kind == "OP" and t.val == "(":
            depth = 0
            while self.cur().kind != "EOF":
                if self.match("OP", "("):
                    depth += 1
                elif self.match("OP", ")"):
                    depth -= 1
                    if depth == 0:
                        break
                else:
                    self.advance()
            if self.match("OP", "->"):
                self._skip_type()
        elif t.kind == "OP" and t.val == "{":
            depth = 0
            while self.cur().kind != "EOF":
                if self.match("OP", "{"):
                    depth += 1
                elif self.match("OP", "}"):
                    depth -= 1
                    if depth == 0:
                        break
                else:
                    self.advance()
        elif t.kind == "KW" and t.val == "typeof":
            self.advance()
            if self.match("OP", "("):
                depth = 1
                while self.cur().kind != "EOF" and depth > 0:
                    if self.match("OP", "("):
                        depth += 1
                    elif self.match("OP", ")"):
                        depth -= 1
                    else:
                        self.advance()
        elif t.kind in ("ID", "KW", "STR"):
            self.advance()
            while self.match("OP", "."):
                if self.cur().kind in ("ID", "KW"):
                    self.advance()
            if self.match("OP", "<"):
                depth = 1
                while self.cur().kind != "EOF" and depth > 0:
                    if self.match("OP", "<"):
                        depth += 1
                    elif self.match("OP", ">"):
                        depth -= 1
                    else:
                        self.advance()
        elif t.kind == "OP" and t.val == "...":
            self.advance()
        if self.match("OP", "?"):
            pass

    def _skip_opt_type_ann(self) -> None:
        if self.cur().kind == "OP" and self.cur().val == ":":
            self.advance()
            self._skip_type()

    def _skip_opt_return_type(self) -> None:
        if self.cur().kind == "OP" and self.cur().val in (":", "->"):
            self.advance()
            self._skip_type()

    def _skip_type_decl(self) -> None:
        # Already consumed 'type' (or 'export' 'type')
        if self.cur().kind == "ID":
            self.advance()
        if self.match("OP", "<"):
            depth = 1
            while self.cur().kind != "EOF" and depth > 0:
                if self.match("OP", "<"):
                    depth += 1
                elif self.match("OP", ">"):
                    depth -= 1
                else:
                    self.advance()
        if self.match("OP", "="):
            self._skip_type()

    # --- Parsing ---
    def parse_chunk(self) -> list[Any]:
        stmts = self._parse_block()
        return stmts

    def _parse_block(self, stop_kws: set[str] | None = None) -> list[Any]:
        stops = stop_kws or set()
        stmts: list[Any] = []
        while self.cur().kind != "EOF":
            while self.match("OP", ";"):
                pass
            t = self.cur()
            if t.kind == "EOF" or (t.kind == "KW" and t.val in stops):
                break
            stmt = self._parse_stmt()
            if stmt is not None:
                stmts.append(stmt)
        return stmts

    def _parse_stmt(self) -> Any:
        t = self.cur()

        # Luau type / export type declarations
        if t.kind == "ID" and t.val == "export" and self.peek().kind == "ID" and self.peek().val == "type":
            self.advance()
            self.advance()
            self._skip_type_decl()
            return None
        if t.kind == "ID" and t.val == "type" and self.peek().kind == "ID":
            # Only treat as type declaration if followed by `Name = ...` or `Name<...> = ...`
            if (self.peek(2).kind == "OP" and self.peek(2).val in ("=", "<")):
                self.advance()
                self._skip_type_decl()
                return None

        if t.kind == "KW":
            kw = t.val
            if kw == "local":
                self.advance()
                if self.match("KW", "function"):
                    name = self.expect("ID").val
                    params, is_vararg, body = self._parse_func_body()
                    return ("local_func", name, params, is_vararg, body)
                names: list[str] = []
                while True:
                    names.append(self.expect("ID").val)
                    self._skip_opt_type_ann()
                    if not self.match("OP", ","):
                        break
                exprs: list[Any] = []
                if self.match("OP", "="):
                    exprs = self._parse_expr_list()
                return ("local", names, exprs)

            if kw == "function":
                self.advance()
                parts = [self.expect("ID").val]
                while self.match("OP", "."):
                    parts.append(self.expect("ID").val)
                is_method = False
                if self.match("OP", ":"):
                    parts.append(self.expect("ID").val)
                    is_method = True
                params, is_vararg, body = self._parse_func_body()
                if is_method:
                    params = ["self"] + params
                return ("func_def", parts, params, is_vararg, body)

            if kw == "if":
                return self._parse_if()

            if kw == "while":
                self.advance()
                cond = self._parse_expr()
                self.expect("KW", "do")
                body = self._parse_block({"end"})
                self.expect("KW", "end")
                return ("while", cond, body)

            if kw == "repeat":
                self.advance()
                body = self._parse_block({"until"})
                self.expect("KW", "until")
                cond = self._parse_expr()
                return ("repeat", body, cond)

            if kw == "for":
                self.advance()
                first_name = self.expect("ID").val
                self._skip_opt_type_ann()
                if self.match("OP", "="):
                    start_e = self._parse_expr()
                    self.expect("OP", ",")
                    end_e = self._parse_expr()
                    step_e = self._parse_expr() if self.match("OP", ",") else ("num", 1.0)
                    self.expect("KW", "do")
                    body = self._parse_block({"end"})
                    self.expect("KW", "end")
                    return ("for_num", first_name, start_e, end_e, step_e, body)
                names = [first_name]
                while self.match("OP", ","):
                    names.append(self.expect("ID").val)
                    self._skip_opt_type_ann()
                self.expect("KW", "in")
                iters = self._parse_expr_list()
                self.expect("KW", "do")
                body = self._parse_block({"end"})
                self.expect("KW", "end")
                return ("for_in", names, iters, body)

            if kw == "do":
                self.advance()
                body = self._parse_block({"end"})
                self.expect("KW", "end")
                return ("do", body)

            if kw == "return":
                self.advance()
                if (
                    self.cur().kind == "EOF"
                    or self.cur().kind == "OP" and self.cur().val == ";"
                    or (self.cur().kind == "KW" and self.cur().val in {"end", "else", "elseif", "until"})
                ):
                    return ("return", [])
                return ("return", self._parse_expr_list())

            if kw == "break":
                self.advance()
                return ("break",)

            if kw == "continue":
                self.advance()
                return ("continue",)

        # Expression statement, assignment, or compound assignment
        expr = self._parse_suffixed_expr()
        if self.cur().kind == "OP" and self.cur().val in ("+=", "-=", "*=", "/=", "//=", "%=", "^=", "..="):
            op = self.advance().val[:-1]
            rhs = self._parse_expr()
            return ("compound", expr, op, rhs)

        if self.cur().kind == "OP" and self.cur().val in (",", "="):
            targets = [expr]
            while self.match("OP", ","):
                targets.append(self._parse_suffixed_expr())
            self.expect("OP", "=")
            values = self._parse_expr_list()
            return ("assign", targets, values)

        return ("expr_stmt", expr)

    def _parse_if(self) -> Any:
        self.expect("KW", "if")
        cond = self._parse_expr()
        self.expect("KW", "then")
        then_body = self._parse_block({"elseif", "else", "end"})
        branches = [(cond, then_body)]
        while self.match("KW", "elseif"):
            ec = self._parse_expr()
            self.expect("KW", "then")
            eb = self._parse_block({"elseif", "else", "end"})
            branches.append((ec, eb))
        else_body: list[Any] = []
        if self.match("KW", "else"):
            else_body = self._parse_block({"end"})
        self.expect("KW", "end")
        return ("if", branches, else_body)

    def _parse_func_body(self) -> tuple[list[str], bool, list[Any]]:
        # Skip optional generic type parameters <T, U>
        if self.match("OP", "<"):
            depth = 1
            while self.cur().kind != "EOF" and depth > 0:
                if self.match("OP", "<"):
                    depth += 1
                elif self.match("OP", ">"):
                    depth -= 1
                else:
                    self.advance()

        self.expect("OP", "(")
        params: list[str] = []
        is_vararg = False
        while not self.match("OP", ")"):
            if self.match("OP", "..."):
                is_vararg = True
                self._skip_opt_type_ann()
                self.expect("OP", ")")
                break
            pname = self.expect("ID").val
            self._skip_opt_type_ann()
            params.append(pname)
            if not self.match("OP", ","):
                self.expect("OP", ")")
                break
        self._skip_opt_return_type()
        body = self._parse_block({"end"})
        self.expect("KW", "end")
        return params, is_vararg, body

    def _parse_expr_list(self) -> list[Any]:
        exprs = [self._parse_expr()]
        while self.match("OP", ","):
            exprs.append(self._parse_expr())
        return exprs

    def _parse_expr(self) -> Any:
        return self._parse_or()

    def _parse_or(self) -> Any:
        left = self._parse_and()
        while self.match("KW", "or"):
            right = self._parse_and()
            left = ("binop", "or", left, right)
        return left

    def _parse_and(self) -> Any:
        left = self._parse_cmp()
        while self.match("KW", "and"):
            right = self._parse_cmp()
            left = ("binop", "and", left, right)
        return left

    def _parse_cmp(self) -> Any:
        left = self._parse_concat()
        while self.cur().kind == "OP" and self.cur().val in ("==", "~=", "<", "<=", ">", ">="):
            op = self.advance().val
            right = self._parse_concat()
            left = ("binop", op, left, right)
        return left

    def _parse_concat(self) -> Any:
        left = self._parse_add()
        if self.match("OP", ".."):
            right = self._parse_concat()
            return ("binop", "..", left, right)
        return left

    def _parse_add(self) -> Any:
        left = self._parse_mul()
        while self.cur().kind == "OP" and self.cur().val in ("+", "-"):
            op = self.advance().val
            right = self._parse_mul()
            left = ("binop", op, left, right)
        return left

    def _parse_mul(self) -> Any:
        left = self._parse_unary()
        while self.cur().kind == "OP" and self.cur().val in ("*", "/", "//", "%"):
            op = self.advance().val
            right = self._parse_unary()
            left = ("binop", op, left, right)
        return left

    def _parse_unary(self) -> Any:
        if self.match("KW", "not"):
            return ("unop", "not", self._parse_unary())
        if self.cur().kind == "OP" and self.cur().val in ("-", "#"):
            op = self.advance().val
            return ("unop", op, self._parse_unary())
        return self._parse_pow()

    def _parse_pow(self) -> Any:
        base = self._parse_as()
        if self.match("OP", "^"):
            exp = self._parse_unary()
            return ("binop", "^", base, exp)
        return base

    def _parse_as(self) -> Any:
        expr = self._parse_suffixed_expr()
        while self.match("OP", "::"):
            self._skip_type()
        return expr

    def _parse_suffixed_expr(self) -> Any:
        expr = self._parse_primary_expr()
        while True:
            t = self.cur()
            if self.match("OP", "."):
                key = self.expect("ID").val if self.cur().kind == "ID" else self.expect("KW").val
                expr = ("index", expr, ("str", key))
            elif self.match("OP", "["):
                kexpr = self._parse_expr()
                self.expect("OP", "]")
                expr = ("index", expr, kexpr)
            elif self.match("OP", ":"):
                mname = self.expect("ID").val
                args = self._parse_call_args()
                expr = ("method_call", expr, mname, args)
            elif t.kind == "OP" and t.val in ("(", "{") or t.kind == "STR":
                args = self._parse_call_args()
                expr = ("call", expr, args)
            else:
                break
        return expr

    def _parse_call_args(self) -> list[Any]:
        t = self.cur()
        if self.match("OP", "("):
            if self.match("OP", ")"):
                return []
            args = self._parse_expr_list()
            self.expect("OP", ")")
            return args
        if t.kind == "OP" and t.val == "{":
            return [self._parse_table()]
        if t.kind == "STR":
            return [("str", self.advance().val)]
        raise _LuauError(f"expected function arguments at pos {t.pos}")

    def _parse_primary_expr(self) -> Any:
        t = self.cur()
        if t.kind == "NUM":
            self.advance()
            return ("num", t.val)
        if t.kind == "STR":
            self.advance()
            return ("str", t.val)
        if t.kind == "KW":
            if t.val == "nil":
                self.advance()
                return ("nil",)
            if t.val == "true":
                self.advance()
                return ("bool", True)
            if t.val == "false":
                self.advance()
                return ("bool", False)
            if t.val == "function":
                self.advance()
                params, is_vararg, body = self._parse_func_body()
                return ("anon_func", params, is_vararg, body)
            if t.val == "if":
                # Luau if-expression: if cond then a elseif c2 then b else c
                self.advance()
                cond = self._parse_expr()
                self.expect("KW", "then")
                a = self._parse_expr()
                branches = [(cond, a)]
                while self.match("KW", "elseif"):
                    ec = self._parse_expr()
                    self.expect("KW", "then")
                    ea = self._parse_expr()
                    branches.append((ec, ea))
                self.expect("KW", "else")
                b = self._parse_expr()
                return ("if_expr", branches, b)
        if t.kind == "OP":
            if t.val == "...":
                self.advance()
                return ("vararg",)
            if t.val == "(":
                self.advance()
                inner = self._parse_expr()
                self.expect("OP", ")")
                return ("paren", inner)
            if t.val == "{":
                return self._parse_table()
        if t.kind == "ID":
            self.advance()
            return ("var", t.val)
        raise _LuauError(f"unexpected token {t.kind}({t.val!r}) at pos {t.pos}")

    def _parse_table(self) -> Any:
        self.expect("OP", "{")
        entries: list[tuple[Any | None, Any]] = []
        while not self.match("OP", "}"):
            if self.match("OP", "["):
                key = self._parse_expr()
                self.expect("OP", "]")
                self.expect("OP", "=")
                val = self._parse_expr()
                entries.append((key, val))
            elif self.cur().kind == "ID" and self.peek().kind == "OP" and self.peek().val == "=":
                key = ("str", self.advance().val)
                self.advance()  # '='
                val = self._parse_expr()
                entries.append((key, val))
            else:
                val = self._parse_expr()
                entries.append((None, val))
            if not (self.match("OP", ",") or self.match("OP", ";")):
                self.expect("OP", "}")
                break
        return ("table", entries)


class _LuauInterpreter:
    def __init__(self, step_limit: int = 200_000):
        self.step_limit = step_limit
        self.steps = 0
        self.global_env = self._build_globals()

    def _tick(self) -> None:
        self.steps += 1
        if self.steps > self.step_limit:
            raise _LuauError("execution step limit exceeded")

    def _build_globals(self) -> _LuaEnv:
        env = _LuaEnv()

        def _wrap_math(fn: Callable[..., Any]) -> Callable[..., Any]:
            def inner(*args: Any) -> Any:
                try:
                    return fn(*args)
                except _LuauError:
                    raise
                except ValueError:
                    return float("nan")
                except OverflowError:
                    return float("inf")
                except Exception as exc:
                    raise _LuauError(f"math error: {exc}") from exc
            return inner

        def _m_log(x: Any, b: Any = None) -> float:
            xv = _lua_to_num(x)
            if xv == 0.0:
                if b is None:
                    return float("-inf")
                bv = _lua_to_num(b)
                if math.isnan(bv) or bv <= 0.0 or bv == 1.0:
                    return float("nan")
                return float("-inf") if bv > 1.0 else float("inf")
            return math.log(xv) if b is None else math.log(xv, _lua_to_num(b))

        def _m_log10(x: Any) -> float:
            xv = _lua_to_num(x)
            if xv == 0.0:
                return float("-inf")
            return math.log10(xv)

        def _m_clamp(x: Any, lo: Any, hi: Any) -> float:
            xv, lov, hiv = _lua_to_num(x), _lua_to_num(lo), _lua_to_num(hi)
            return lov if xv < lov else (hiv if xv > hiv else xv)

        def _m_sign(x: Any) -> float:
            xv = _lua_to_num(x)
            return 1.0 if xv > 0.0 else (-1.0 if xv < 0.0 else 0.0)

        def _m_modf(x: Any) -> _MultiReturn:
            frac, int_part = math.modf(_lua_to_num(x))
            return _MultiReturn((float(int_part), float(frac)))

        def _m_frexp(x: Any) -> _MultiReturn:
            m, e = math.frexp(_lua_to_num(x))
            return _MultiReturn((float(m), float(e)))

        math_tbl = _LuaTable(mapping={
            "pi": math.pi,
            "huge": float("inf"),
            "abs": _wrap_math(lambda x: abs(_lua_to_num(x))),
            "acos": _wrap_math(lambda x: math.acos(_lua_to_num(x))),
            "asin": _wrap_math(lambda x: math.asin(_lua_to_num(x))),
            "atan": _wrap_math(lambda x: math.atan(_lua_to_num(x))),
            "atan2": _wrap_math(lambda y, x: math.atan2(_lua_to_num(y), _lua_to_num(x))),
            "ceil": _wrap_math(lambda x: float(math.ceil(_lua_to_num(x)))),
            "cos": _wrap_math(lambda x: math.cos(_lua_to_num(x))),
            "cosh": _wrap_math(lambda x: math.cosh(_lua_to_num(x))),
            "deg": _wrap_math(lambda x: math.degrees(_lua_to_num(x))),
            "exp": _wrap_math(lambda x: math.exp(_lua_to_num(x))),
            "floor": _wrap_math(lambda x: float(math.floor(_lua_to_num(x)))),
            "fmod": _wrap_math(lambda x, y: math.fmod(_lua_to_num(x), _lua_to_num(y))),
            "frexp": _wrap_math(_m_frexp),
            "log": _wrap_math(_m_log),
            "log10": _wrap_math(_m_log10),
            "max": _wrap_math(lambda *args: max(_lua_to_num(a) for a in args) if args else None),
            "min": _wrap_math(lambda *args: min(_lua_to_num(a) for a in args) if args else None),
            "modf": _wrap_math(_m_modf),
            "pow": _wrap_math(lambda x, y: _safe_lua_pow(_lua_to_num(x), _lua_to_num(y))),
            "rad": _wrap_math(lambda x: math.radians(_lua_to_num(x))),
            "round": _wrap_math(lambda x: float(round(_lua_to_num(x)))),
            "sin": _wrap_math(lambda x: math.sin(_lua_to_num(x))),
            "sinh": _wrap_math(lambda x: math.sinh(_lua_to_num(x))),
            "sqrt": _wrap_math(lambda x: math.sqrt(_lua_to_num(x))),
            "tan": _wrap_math(lambda x: math.tan(_lua_to_num(x))),
            "tanh": _wrap_math(lambda x: math.tanh(_lua_to_num(x))),
            "clamp": _wrap_math(_m_clamp),
            "sign": _wrap_math(_m_sign),
            "isfinite": _wrap_math(lambda x: math.isfinite(_lua_to_num(x))),
            "isnan": _wrap_math(lambda x: math.isnan(_lua_to_num(x))),
            "isinf": _wrap_math(lambda x: math.isinf(_lua_to_num(x))),
        })

        def _s_sub(s: Any, i: Any, j: Any = -1) -> str:
            if not isinstance(s, str):
                raise _LuauError("string.sub expects a string")
            ii = int(_lua_to_num(i))
            jj = int(_lua_to_num(j))
            ln = len(s)
            if ii < 0:
                ii = ln + ii + 1
            if jj < 0:
                jj = ln + jj + 1
            if ii < 1:
                ii = 1
            if jj > ln:
                jj = ln
            if ii > jj:
                return ""
            return s[ii - 1:jj]

        def _s_find(s: Any, pat: Any, init: Any = 1, plain: Any = False) -> _MultiReturn:
            if not isinstance(s, str) or not isinstance(pat, str):
                raise _LuauError("string.find expects strings")
            start = max(int(_lua_to_num(init)) - 1, 0)
            if _lua_truthy(plain):
                idx = s.find(pat, start)
                if idx == -1:
                    return _MultiReturn((None,))
                return _MultiReturn((float(idx + 1), float(idx + len(pat))))
            try:
                m = re.search(pat, s[start:])
            except re.error:
                idx = s.find(pat, start)
                if idx == -1:
                    return _MultiReturn((None,))
                return _MultiReturn((float(idx + 1), float(idx + len(pat))))
            if m is None:
                return _MultiReturn((None,))
            return _MultiReturn((float(start + m.start() + 1), float(start + m.end())))

        def _s_len(s: Any) -> float:
            if not isinstance(s, str):
                raise _LuauError("string.len expects a string")
            return float(len(s))

        def _s_lower(s: Any) -> str:
            if not isinstance(s, str):
                raise _LuauError("string.lower expects a string")
            return s.lower()

        def _s_upper(s: Any) -> str:
            if not isinstance(s, str):
                raise _LuauError("string.upper expects a string")
            return s.upper()

        def _s_rep(s: Any, n: Any, sep: str = "") -> str:
            if not isinstance(s, str) or not isinstance(sep, str):
                raise _LuauError("string.rep expects string")
            cnt = int(_lua_to_num(n))
            if cnt <= 0:
                return ""
            if cnt > 10_000:
                raise _LuauError("string.rep count too large")
            return sep.join([s] * cnt)

        def _s_reverse(s: Any) -> str:
            if not isinstance(s, str):
                raise _LuauError("string.reverse expects a string")
            return s[::-1]

        def _s_split(s: Any, sep: Any = ",") -> _LuaTable:
            if not isinstance(s, str) or not isinstance(sep, str):
                raise _LuauError("string.split expects strings")
            if sep == "":
                return _LuaTable(items=list(s))
            return _LuaTable(items=s.split(sep))

        def _s_char(*codes: Any) -> str:
            try:
                return "".join(chr(int(_lua_to_num(c)) & 0xFF) for c in codes)
            except Exception as exc:
                raise _LuauError(f"string.char error: {exc}") from exc

        def _s_byte(s: Any, i: Any = 1, j: Any = None) -> _MultiReturn:
            if not isinstance(s, str):
                raise _LuauError("string.byte expects a string")
            ii = int(_lua_to_num(i))
            jj = ii if j is None else int(_lua_to_num(j))
            ln = len(s)
            if ii < 0:
                ii = ln + ii + 1
            if jj < 0:
                jj = ln + jj + 1
            ii = max(ii, 1)
            jj = min(jj, ln)
            return _MultiReturn(float(ord(ch)) for ch in s[ii - 1:jj])

        def _s_format_multi(fmt: Any, *args: Any) -> str:
            return _lua_string_format(fmt, *args)

        string_tbl = _LuaTable(mapping={
            "format": _s_format_multi,
            "sub": _s_sub,
            "find": _s_find,
            "len": _s_len,
            "lower": _s_lower,
            "upper": _s_upper,
            "rep": _s_rep,
            "reverse": _s_reverse,
            "split": _s_split,
            "char": _s_char,
            "byte": _s_byte,
        })

        def _t_insert(tbl: Any, *args: Any) -> None:
            if not isinstance(tbl, _LuaTable):
                raise _LuauError("table.insert expects a table")
            n = tbl.length()
            if len(args) == 1:
                tbl.set(n + 1, args[0])
            elif len(args) >= 2:
                pos = int(_lua_to_num(args[0]))
                val = args[1]
                for i in range(n, pos - 1, -1):
                    tbl.set(i + 1, tbl.get(i))
                tbl.set(pos, val)

        def _t_remove(tbl: Any, pos: Any = None) -> Any:
            if not isinstance(tbl, _LuaTable):
                raise _LuauError("table.remove expects a table")
            n = tbl.length()
            if n == 0:
                return None
            p = n if pos is None else int(_lua_to_num(pos))
            val = tbl.get(p)
            for i in range(p, n):
                tbl.set(i, tbl.get(i + 1))
            tbl.set(n, None)
            return val

        def _t_concat(tbl: Any, sep: Any = "", i: Any = 1, j: Any = None) -> str:
            if not isinstance(tbl, _LuaTable):
                raise _LuauError("table.concat expects a table")
            ii = int(_lua_to_num(i))
            jj = tbl.length() if j is None else int(_lua_to_num(j))
            return _lua_to_str(sep).join(_lua_to_str(tbl.get(k)) for k in range(ii, jj + 1))

        def _t_unpack(tbl: Any, i: Any = 1, j: Any = None) -> _MultiReturn:
            if not isinstance(tbl, _LuaTable):
                raise _LuauError("table.unpack expects a table")
            ii = int(_lua_to_num(i))
            jj = tbl.length() if j is None else int(_lua_to_num(j))
            return _MultiReturn(tbl.get(k) for k in range(ii, jj + 1))

        def _t_clone(tbl: Any) -> _LuaTable:
            if not isinstance(tbl, _LuaTable):
                raise _LuauError("table.clone expects a table")
            return tbl.clone()

        def _t_pack(*args: Any) -> _LuaTable:
            t = _LuaTable(items=list(args))
            t.set("n", float(len(args)))
            return t

        def _t_clear(tbl: Any) -> None:
            if not isinstance(tbl, _LuaTable):
                raise _LuauError("table.clear expects a table")
            tbl.clear()

        def _t_find(tbl: Any, val: Any, init: Any = 1) -> float | None:
            if not isinstance(tbl, _LuaTable):
                raise _LuauError("table.find expects a table")
            n = tbl.length()
            for i in range(int(_lua_to_num(init)), n + 1):
                if _lua_eq(tbl.get(i), val):
                    return float(i)
            return None

        table_tbl = _LuaTable(mapping={
            "insert": _t_insert,
            "remove": _t_remove,
            "concat": _t_concat,
            "unpack": _t_unpack,
            "clone": _t_clone,
            "pack": _t_pack,
            "clear": _t_clear,
            "find": _t_find,
            "freeze": lambda t: t,
        })

        def _g_pairs(tbl: Any) -> _MultiReturn:
            if not isinstance(tbl, _LuaTable):
                raise _LuauError("pairs expects a table")
            items = tbl.iter_items()
            idx = 0

            def _iter(_t: Any, _k: Any) -> _MultiReturn:
                nonlocal idx
                if idx >= len(items):
                    return _MultiReturn((None,))
                k, v = items[idx]
                idx += 1
                return _MultiReturn((k, v))

            return _MultiReturn((_iter, tbl, None))

        def _g_ipairs(tbl: Any) -> _MultiReturn:
            if not isinstance(tbl, _LuaTable):
                raise _LuauError("ipairs expects a table")

            def _iter(t: Any, i: Any) -> _MultiReturn:
                ni = int(_lua_to_num(i)) + 1
                v = t.get(ni)
                if v is None:
                    return _MultiReturn((None,))
                return _MultiReturn((float(ni), v))

            return _MultiReturn((_iter, tbl, 0.0))

        def _g_tonumber(val: Any, base: Any = None) -> float | None:
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                return float(val)
            if isinstance(val, str):
                s = val.strip()
                if base is not None:
                    try:
                        return float(int(s, int(_lua_to_num(base))))
                    except Exception:
                        return None
                try:
                    return float(s)
                except ValueError:
                    return None
            return None

        def _g_type(val: Any) -> str:
            if val is None:
                return "nil"
            if isinstance(val, bool):
                return "boolean"
            if isinstance(val, (int, float)):
                return "number"
            if isinstance(val, str):
                return "string"
            if isinstance(val, _LuaTable):
                return "table"
            return "function"

        def _g_select(idx: Any, *args: Any) -> Any:
            if idx == "#":
                return float(len(args))
            ii = int(_lua_to_num(idx))
            if ii < 0:
                ii = len(args) + ii + 1
            return _MultiReturn(args[max(ii - 1, 0):])

        def _g_pcall(fn: Any, *args: Any) -> _MultiReturn:
            try:
                res = self._call_value(fn, list(args))
                return _MultiReturn([True] + res)
            except _LuauError as exc:
                return _MultiReturn((False, str(exc)))

        def _g_assert(cond: Any, msg: Any = "assertion failed") -> Any:
            if not _lua_truthy(cond):
                raise _LuauError(_lua_to_str(msg))
            return cond

        def _g_error(msg: Any = "error") -> None:
            raise _LuauError(_lua_to_str(msg))

        env.set_local("math", math_tbl)
        env.set_local("string", string_tbl)
        env.set_local("table", table_tbl)
        env.set_local("pairs", _g_pairs)
        env.set_local("ipairs", _g_ipairs)
        env.set_local("tonumber", _g_tonumber)
        env.set_local("tostring", _lua_to_str)
        env.set_local("type", _g_type)
        env.set_local("typeof", _g_type)
        env.set_local("select", _g_select)
        env.set_local("unpack", _t_unpack)
        env.set_local("pcall", _g_pcall)
        env.set_local("assert", _g_assert)
        env.set_local("error", _g_error)
        env.set_local("print", lambda *a: None)
        env.set_local("warn", lambda *a: None)
        return env

    def run_chunk(self, stmts: list[Any]) -> Any:
        try:
            self._exec_block(stmts, self.global_env)
            return None
        except _ReturnSignal as ret:
            return ret.values[0] if ret.values else None

    def _exec_block(self, stmts: list[Any], env: _LuaEnv) -> None:
        for stmt in stmts:
            self._tick()
            self._exec_stmt(stmt, env)

    def _exec_stmt(self, stmt: Any, env: _LuaEnv) -> None:
        kind = stmt[0]

        if kind == "local":
            _, names, exprs = stmt
            vals = self._eval_expr_list_multi(exprs, env)
            for i, name in enumerate(names):
                env.set_local(name, vals[i] if i < len(vals) else None)

        elif kind == "local_func":
            _, name, params, is_vararg, body = stmt
            fn = _LuaFunc(params, is_vararg, body, env)
            env.set_local(name, fn)

        elif kind == "func_def":
            _, parts, params, is_vararg, body = stmt
            fn = _LuaFunc(params, is_vararg, body, env)
            if len(parts) == 1:
                env.set_var(parts[0], fn)
            else:
                obj = env.get(parts[0])
                for p in parts[1:-1]:
                    if not isinstance(obj, _LuaTable):
                        raise _LuauError(f"attempt to index non-table for {p}")
                    obj = obj.get(p)
                if not isinstance(obj, _LuaTable):
                    raise _LuauError(f"attempt to assign field {parts[-1]} on non-table")
                obj.set(parts[-1], fn)

        elif kind == "assign":
            _, targets, exprs = stmt
            vals = self._eval_expr_list_multi(exprs, env)
            for i, target in enumerate(targets):
                self._assign_target(target, vals[i] if i < len(vals) else None, env)

        elif kind == "compound":
            _, target, op, rhs = stmt
            cur_val = self._eval_expr_one(target, env)
            rhs_val = self._eval_expr_one(rhs, env)
            new_val = self._eval_binop(op, cur_val, rhs_val)
            self._assign_target(target, new_val, env)

        elif kind == "expr_stmt":
            self._eval_expr_multi(stmt[1], env)

        elif kind == "do":
            self._exec_block(stmt[1], _LuaEnv(parent=env))

        elif kind == "if":
            _, branches, else_body = stmt
            for cond, body in branches:
                if _lua_truthy(self._eval_expr_one(cond, env)):
                    self._exec_block(body, _LuaEnv(parent=env))
                    return
            if else_body:
                self._exec_block(else_body, _LuaEnv(parent=env))

        elif kind == "while":
            _, cond, body = stmt
            while _lua_truthy(self._eval_expr_one(cond, env)):
                self._tick()
                try:
                    self._exec_block(body, _LuaEnv(parent=env))
                except _BreakSignal:
                    break
                except _ContinueSignal:
                    continue

        elif kind == "repeat":
            _, body, cond = stmt
            while True:
                self._tick()
                loop_env = _LuaEnv(parent=env)
                try:
                    self._exec_block(body, loop_env)
                except _BreakSignal:
                    break
                except _ContinueSignal:
                    pass
                if _lua_truthy(self._eval_expr_one(cond, loop_env)):
                    break

        elif kind == "for_num":
            _, name, start_e, end_e, step_e, body = stmt
            start_v = _lua_to_num(self._eval_expr_one(start_e, env), "for start")
            end_v = _lua_to_num(self._eval_expr_one(end_e, env), "for limit")
            step_v = _lua_to_num(self._eval_expr_one(step_e, env), "for step")
            if step_v == 0.0:
                raise _LuauError("'for' step is zero")
            i = start_v
            while (step_v > 0.0 and i <= end_v) or (step_v < 0.0 and i >= end_v):
                self._tick()
                loop_env = _LuaEnv(parent=env)
                loop_env.set_local(name, i)
                try:
                    self._exec_block(body, loop_env)
                except _BreakSignal:
                    break
                except _ContinueSignal:
                    pass
                i += step_v

        elif kind == "for_in":
            _, names, iters, body = stmt
            iv = self._eval_expr_list_multi(iters, env)
            iter_fn = iv[0] if len(iv) > 0 else None
            state = iv[1] if len(iv) > 1 else None
            ctrl = iv[2] if len(iv) > 2 else None
            while True:
                self._tick()
                res = self._call_value(iter_fn, [state, ctrl])
                ctrl = res[0] if res else None
                if ctrl is None:
                    break
                loop_env = _LuaEnv(parent=env)
                for j, nm in enumerate(names):
                    loop_env.set_local(nm, res[j] if j < len(res) else None)
                try:
                    self._exec_block(body, loop_env)
                except _BreakSignal:
                    break
                except _ContinueSignal:
                    continue

        elif kind == "return":
            vals = self._eval_expr_list_multi(stmt[1], env)
            raise _ReturnSignal(vals)

        elif kind == "break":
            raise _BreakSignal()

        elif kind == "continue":
            raise _ContinueSignal()

    def _assign_target(self, target: Any, val: Any, env: _LuaEnv) -> None:
        tk = target[0]
        if tk == "var":
            env.set_var(target[1], val)
        elif tk == "index":
            obj = self._eval_expr_one(target[1], env)
            key = self._eval_expr_one(target[2], env)
            if not isinstance(obj, _LuaTable):
                raise _LuauError(f"attempt to index {type(obj).__name__}")
            obj.set(key, val)
        else:
            raise _LuauError("invalid assignment target")

    def _eval_expr_list_multi(self, exprs: list[Any], env: _LuaEnv) -> list[Any]:
        if not exprs:
            return []
        out: list[Any] = []
        for i, e in enumerate(exprs):
            if i == len(exprs) - 1:
                out.extend(self._eval_expr_multi(e, env))
            else:
                out.append(self._eval_expr_one(e, env))
        return out

    def _eval_expr_one(self, expr: Any, env: _LuaEnv) -> Any:
        vals = self._eval_expr_multi(expr, env)
        return vals[0] if vals else None

    def _eval_expr_multi(self, expr: Any, env: _LuaEnv) -> list[Any]:
        kind = expr[0]

        if kind in ("num", "str", "bool"):
            return [expr[1]]
        if kind == "nil":
            return [None]
        if kind == "var":
            return [env.get(expr[1])]
        if kind == "vararg":
            return env.get_varargs()
        if kind == "paren":
            # Parentheses force adjustment to a single value.
            return [self._eval_expr_one(expr[1], env)]
        if kind == "anon_func":
            _, params, is_vararg, body = expr
            return [_LuaFunc(params, is_vararg, body, env)]

        if kind == "table":
            tbl = _LuaTable()
            arr_idx = 1
            entries = expr[1]
            n_ent = len(entries)
            for i, (key_e, val_e) in enumerate(entries):
                if key_e is None:
                    if i == n_ent - 1:
                        vals = self._eval_expr_multi(val_e, env)
                        for v in vals:
                            if v is not None:
                                tbl.set(arr_idx, v)
                            arr_idx += 1
                    else:
                        v = self._eval_expr_one(val_e, env)
                        if v is not None:
                            tbl.set(arr_idx, v)
                        arr_idx += 1
                else:
                    k = self._eval_expr_one(key_e, env)
                    v = self._eval_expr_one(val_e, env)
                    tbl.set(k, v)
            return [tbl]

        if kind == "index":
            obj = self._eval_expr_one(expr[1], env)
            key = self._eval_expr_one(expr[2], env)
            if isinstance(obj, _LuaTable):
                return [obj.get(key)]
            if isinstance(obj, str) and key in ("format", "sub", "find", "len", "lower", "upper", "rep", "reverse", "split", "char", "byte"):
                st = env.get("string")
                if isinstance(st, _LuaTable):
                    return [st.get(key)]
            raise _LuauError(f"attempt to index {type(obj).__name__} with {key!r}")

        if kind == "call":
            fn = self._eval_expr_one(expr[1], env)
            args = self._eval_expr_list_multi(expr[2], env)
            return self._call_value(fn, args)

        if kind == "method_call":
            obj = self._eval_expr_one(expr[1], env)
            mname = expr[2]
            args = self._eval_expr_list_multi(expr[3], env)
            if isinstance(obj, _LuaTable):
                fn = obj.get(mname)
            elif isinstance(obj, str):
                st = env.get("string")
                fn = st.get(mname) if isinstance(st, _LuaTable) else None
            else:
                fn = None
            return self._call_value(fn, [obj] + args)

        if kind == "unop":
            op = expr[1]
            v = self._eval_expr_one(expr[2], env)
            if op == "not":
                return [not _lua_truthy(v)]
            if op == "-":
                return [-_lua_to_num(v, "unary -")]
            if op == "#":
                if isinstance(v, _LuaTable):
                    return [float(v.length())]
                if isinstance(v, str):
                    return [float(len(v))]
                raise _LuauError(f"attempt to get length of {type(v).__name__}")

        if kind == "binop":
            op, le, re_ = expr[1], expr[2], expr[3]
            if op == "and":
                lv = self._eval_expr_one(le, env)
                return [self._eval_expr_one(re_, env) if _lua_truthy(lv) else lv]
            if op == "or":
                lv = self._eval_expr_one(le, env)
                return [lv if _lua_truthy(lv) else self._eval_expr_one(re_, env)]
            lv = self._eval_expr_one(le, env)
            rv = self._eval_expr_one(re_, env)
            return [self._eval_binop(op, lv, rv)]

        if kind == "if_expr":
            _, branches, else_e = expr
            for cond, a_e in branches:
                if _lua_truthy(self._eval_expr_one(cond, env)):
                    return [self._eval_expr_one(a_e, env)]
            return [self._eval_expr_one(else_e, env)]

        raise _LuauError(f"unknown expression kind {kind!r}")

    def _eval_binop(self, op: str, lv: Any, rv: Any) -> Any:
        if op == "+":
            return _lua_to_num(lv) + _lua_to_num(rv)
        if op == "-":
            return _lua_to_num(lv) - _lua_to_num(rv)
        if op == "*":
            return _lua_to_num(lv) * _lua_to_num(rv)
        if op == "/":
            return _safe_lua_div(_lua_to_num(lv), _lua_to_num(rv))
        if op == "//":
            return _safe_lua_idiv(_lua_to_num(lv), _lua_to_num(rv))
        if op == "%":
            return _safe_lua_mod(_lua_to_num(lv), _lua_to_num(rv))
        if op == "^":
            return _safe_lua_pow(_lua_to_num(lv), _lua_to_num(rv))
        if op == "..":
            return _lua_to_str(lv) + _lua_to_str(rv)
        if op == "==":
            return _lua_eq(lv, rv)
        if op == "~=":
            return not _lua_eq(lv, rv)
        if op == "<":
            if isinstance(lv, str) and isinstance(rv, str):
                return lv < rv
            return _lua_to_num(lv) < _lua_to_num(rv)
        if op == "<=":
            if isinstance(lv, str) and isinstance(rv, str):
                return lv <= rv
            return _lua_to_num(lv) <= _lua_to_num(rv)
        if op == ">":
            if isinstance(lv, str) and isinstance(rv, str):
                return lv > rv
            return _lua_to_num(lv) > _lua_to_num(rv)
        if op == ">=":
            if isinstance(lv, str) and isinstance(rv, str):
                return lv >= rv
            return _lua_to_num(lv) >= _lua_to_num(rv)
        raise _LuauError(f"unknown binary operator {op!r}")

    def _call_value(self, fn: Any, args: list[Any]) -> list[Any]:
        if isinstance(fn, _LuaFunc):
            self._tick()
            n_params = len(fn.params)
            varargs = args[n_params:] if fn.is_vararg else None
            call_env = _LuaEnv(parent=fn.closure, varargs=varargs)
            for i, p in enumerate(fn.params):
                call_env.set_local(p, args[i] if i < len(args) else None)
            try:
                self._exec_block(fn.body, call_env)
                return []
            except _ReturnSignal as ret:
                return ret.values
        if callable(fn):
            try:
                res = fn(*args)
            except _LuauError:
                raise
            except Exception as exc:
                raise _LuauError(f"builtin call error: {exc}") from exc
            if isinstance(res, _MultiReturn):
                return list(res)
            return [res]
        raise _LuauError(f"attempt to call a {type(fn).__name__} value")


# ---------------------------------------------------------------------------
# Luau Block Pack Geometry Auditor
# ---------------------------------------------------------------------------

def _euler_deg_to_mat3(rx: float, ry: float, rz: float) -> tuple[float, ...]:
    ax = math.radians(rx)
    ay = math.radians(ry)
    az = math.radians(rz)
    cx, sx = math.cos(ax), math.sin(ax)
    cy, sy = math.cos(ay), math.sin(ay)
    cz, sz = math.cos(az), math.sin(az)

    # R = Ry * Rx * Rz (standard yaw-pitch-roll)
    r00 = cy * cz + sy * sx * sz
    r01 = -cy * sz + sy * sx * cz
    r02 = sy * cx
    r10 = cx * sz
    r11 = cx * cz
    r12 = -sx
    r20 = -sy * cz + cy * sx * sz
    r21 = sy * sz + cy * sx * cz
    r22 = cy * cx
    return (r00, r01, r02, r10, r11, r12, r20, r21, r22)


def _block_faces(
    p: Vec3,
    sz: Vec3,
    rot_deg: Vec3,
) -> list[tuple[list[Vec3], Vec3]]:
    px, py, pz = p
    hx, hy, hz = sz[0] * 0.5, sz[1] * 0.5, sz[2] * 0.5
    r = _euler_deg_to_mat3(rot_deg[0], rot_deg[1], rot_deg[2])

    def _xform(lx: float, ly: float, lz: float) -> Vec3:
        return (
            px + r[0]*lx + r[1]*ly + r[2]*lz,
            py + r[3]*lx + r[4]*ly + r[5]*lz,
            pz + r[6]*lx + r[7]*ly + r[8]*lz,
        )

    def _xnorm(lx: float, ly: float, lz: float) -> Vec3:
        return (
            r[0]*lx + r[1]*ly + r[2]*lz,
            r[3]*lx + r[4]*ly + r[5]*lz,
            r[6]*lx + r[7]*ly + r[8]*lz,
        )

    c = [
        _xform(-hx, -hy, -hz),  # 0
        _xform( hx, -hy, -hz),  # 1
        _xform( hx,  hy, -hz),  # 2
        _xform(-hx,  hy, -hz),  # 3
        _xform(-hx, -hy,  hz),  # 4
        _xform( hx, -hy,  hz),  # 5
        _xform( hx,  hy,  hz),  # 6
        _xform(-hx,  hy,  hz),  # 7
    ]
    return [
        ([c[4], c[5], c[6], c[7]], _xnorm(0.0, 0.0, 1.0)),   # +Z
        ([c[1], c[0], c[3], c[2]], _xnorm(0.0, 0.0, -1.0)),  # -Z
        ([c[5], c[1], c[2], c[6]], _xnorm(1.0, 0.0, 0.0)),   # +X
        ([c[0], c[4], c[7], c[3]], _xnorm(-1.0, 0.0, 0.0)),  # -X
        ([c[3], c[7], c[6], c[2]], _xnorm(0.0, 1.0, 0.0)),   # +Y
        ([c[0], c[1], c[5], c[4]], _xnorm(0.0, -1.0, 0.0)),  # -Y
    ]


def _extract_vec3(tbl: Any, default: Vec3) -> Vec3:
    if not isinstance(tbl, _LuaTable):
        return default
    x = tbl.get(1)
    y = tbl.get(2)
    z = tbl.get(3)
    try:
        return (
            float(x) if x is not None and not isinstance(x, bool) else default[0],
            float(y) if y is not None and not isinstance(y, bool) else default[1],
            float(z) if z is not None and not isinstance(z, bool) else default[2],
        )
    except Exception:
        return (float("nan"), float("nan"), float("nan"))


def _extract_presets_from_return(ret: Any) -> list[tuple[str, _LuaTable]]:
    """Extract preset tables from a Luau return value.

    Handles:
      - A single preset table with a `parts` key.
      - An array of preset tables `{ { id=..., parts=... }, ... }`.
      - A string/dict-keyed preset map `{ Wall = { parts=... }, Corner = { parts=... } }`.
    """
    if not isinstance(ret, _LuaTable):
        return []
    presets: list[tuple[str, _LuaTable]] = []
    seen_ids: set[int] = set()

    def _add(label: str, tbl: _LuaTable) -> None:
        tid = id(tbl)
        if tid in seen_ids:
            return
        seen_ids.add(tid)
        pid = tbl.get("id")
        presets.append((str(pid) if pid is not None else label, tbl))

    if isinstance(ret.get("parts"), _LuaTable):
        _add("preset_0", ret)
        return presets

    # Array entries first (1..n)
    arr_len = ret.length()
    for i in range(1, arr_len + 1):
        v = ret.get(i)
        if isinstance(v, _LuaTable) and isinstance(v.get("parts"), _LuaTable):
            _add(f"preset_{i}", v)

    # Dict / string-keyed entries
    for k, v in ret.iter_items():
        if isinstance(k, int) and not isinstance(k, bool) and 1 <= k <= arr_len:
            continue
        if isinstance(v, _LuaTable) and isinstance(v.get("parts"), _LuaTable):
            _add(str(k), v)

    return presets


def audit_single_luau(path: Path, eps: float) -> dict[str, Any]:
    report: dict[str, Any] = {
        "file": str(path),
        "presets": 0,
        "parts": 0,
        "oob_parts": 0,
        "non_positive_parts": 0,
        "zfight_pairs": 0,
        "parse_errors": [],
    }
    try:
        src = path.read_text(encoding="utf-8")
        toks = _tokenize_luau(src)
        parser = _LuauParser(toks)
        stmts = parser.parse_chunk()
        interp = _LuauInterpreter()
        ret = interp.run_chunk(stmts)

        presets = _extract_presets_from_return(ret)
        report["presets"] = len(presets)

        for _preset_id, ptbl in presets:
            parts_tbl = ptbl.get("parts")
            if not isinstance(parts_tbl, _LuaTable):
                continue
            parts_list = parts_tbl.to_python_list()
            block_faces_by_part: list[tuple[int, list[tuple[list[Vec3], Vec3]]]] = []

            for part_idx, part in enumerate(parts_list):
                if not isinstance(part, _LuaTable):
                    continue
                report["parts"] += 1
                p = _extract_vec3(part.get("p"), (0.0, 0.0, 0.0))
                sz = _extract_vec3(part.get("sz"), (0.0, 0.0, 0.0))
                r = _extract_vec3(part.get("r"), (0.0, 0.0, 0.0))
                shape = part.get("s", "Block")

                px, py, pz = p
                sx, sy, szz = sz

                # Independent checks: NEVER skip OOB when size is non-positive!
                pos_finite = math.isfinite(px) and math.isfinite(py) and math.isfinite(pz)
                sz_finite = math.isfinite(sx) and math.isfinite(sy) and math.isfinite(szz)
                rot_finite = all(math.isfinite(c) for c in r)

                non_pos = (not sz_finite) or (sx <= 0.0 or sy <= 0.0 or szz <= 0.0)
                if non_pos:
                    report["non_positive_parts"] += 1

                oob = (not pos_finite) or (abs(px) > 40.0 or abs(pz) > 40.0 or py < -18.0 or py > 56.0)
                if oob:
                    report["oob_parts"] += 1

                if not rot_finite:
                    report["parse_errors"].append(
                        f"Preset '{_preset_id}' part #{part_idx}: non-finite rotation {r}"
                    )

                if shape == "Block" and not non_pos and pos_finite and rot_finite:
                    block_faces_by_part.append((part_idx, _block_faces(p, sz, r)))

            # Check coplanar overlapping faces between DIFFERENT parts in the same preset.
            n_bp = len(block_faces_by_part)
            for i in range(n_bp):
                _pi, faces_a = block_faces_by_part[i]
                for j in range(i + 1, n_bp):
                    _pj, faces_b = block_faces_by_part[j]
                    for poly_a, na in faces_a:
                        for poly_b, nb in faces_b:
                            ok, _area = _poly_pair_coplanar_overlap(
                                poly_a, na, poly_b, nb, eps, BLOCK_OVERLAP_AREA_EPS
                            )
                            if ok:
                                report["zfight_pairs"] += 1
    except Exception as exc:
        report["parse_errors"].append(f"{type(exc).__name__}: {exc}")

    return report


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Standalone pure-Python GLB & Luau 3D Z-fighting and geometry auditor"
    )
    ap.add_argument("--glb-dir", type=str, default=None, help="Directory containing .glb files")
    ap.add_argument("--blocks-dir", type=str, default=None, help="Directory containing .luau block preset files")
    ap.add_argument("--eps", type=float, default=1e-3, help="Coplanarity tolerance (default: 1e-3)")
    ap.add_argument("--json", action="store_true", help="Output structured JSON to stdout")
    ap.add_argument("--strict", action="store_true", help="Exit with code 1 if any defect or error is found")
    ap.add_argument("--skip-glb", action="store_true", help="Skip GLB auditing")
    ap.add_argument("--skip-blocks", action="store_true", help="Skip Luau block auditing")
    args = ap.parse_args(argv)

    eps = float(args.eps)
    glb_summary: dict[str, Any] = {
        "files_scanned": 0,
        "triangles": 0,
        "nan_inf_vertices": 0,
        "degenerate_triangles": 0,
        "zfight_pairs": 0,
        "parse_errors": 0,
        "missing_dir": False,
        "files": [],
    }
    blocks_summary: dict[str, Any] = {
        "files_scanned": 0,
        "presets": 0,
        "parts": 0,
        "oob_parts": 0,
        "non_positive_parts": 0,
        "zfight_pairs": 0,
        "parse_errors": 0,
        "missing_dir": False,
        "files": [],
    }

    if not args.skip_glb and args.glb_dir is not None:
        gdir = Path(args.glb_dir)
        if not gdir.is_dir():
            glb_summary["missing_dir"] = True
            glb_summary["parse_errors"] += 1
        else:
            glb_files = sorted(gdir.rglob("*.glb"))
            glb_summary["files_scanned"] = len(glb_files)
            for gf in glb_files:
                fr = audit_single_glb(gf, eps)
                glb_summary["files"].append(fr)
                glb_summary["triangles"] += fr["triangles"]
                glb_summary["nan_inf_vertices"] += fr["nan_inf_vertices"]
                glb_summary["degenerate_triangles"] += fr["degenerate_triangles"]
                glb_summary["zfight_pairs"] += fr["zfight_pairs"]
                glb_summary["parse_errors"] += len(fr["parse_errors"])

    if not args.skip_blocks and args.blocks_dir is not None:
        bdir = Path(args.blocks_dir)
        if not bdir.is_dir():
            blocks_summary["missing_dir"] = True
            blocks_summary["parse_errors"] += 1
        else:
            luau_files = sorted(bdir.rglob("*.luau"))
            blocks_summary["files_scanned"] = len(luau_files)
            for lf in luau_files:
                fr = audit_single_luau(lf, eps)
                blocks_summary["files"].append(fr)
                blocks_summary["presets"] += fr["presets"]
                blocks_summary["parts"] += fr["parts"]
                blocks_summary["oob_parts"] += fr["oob_parts"]
                blocks_summary["non_positive_parts"] += fr["non_positive_parts"]
                blocks_summary["zfight_pairs"] += fr["zfight_pairs"]
                blocks_summary["parse_errors"] += len(fr["parse_errors"])

    total_defects = (
        glb_summary["nan_inf_vertices"]
        + glb_summary["degenerate_triangles"]
        + glb_summary["zfight_pairs"]
        + glb_summary["parse_errors"]
        + blocks_summary["oob_parts"]
        + blocks_summary["non_positive_parts"]
        + blocks_summary["zfight_pairs"]
        + blocks_summary["parse_errors"]
    )

    result = {
        "eps": eps,
        "glb": glb_summary,
        "blocks": blocks_summary,
        "total_defects": total_defects,
    }

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(
            f"GLB: files={glb_summary['files_scanned']} tris={glb_summary['triangles']} "
            f"zfight={glb_summary['zfight_pairs']} degen={glb_summary['degenerate_triangles']} "
            f"nan_inf={glb_summary['nan_inf_vertices']} errors={glb_summary['parse_errors']}"
        )
        print(
            f"Blocks: files={blocks_summary['files_scanned']} presets={blocks_summary['presets']} "
            f"parts={blocks_summary['parts']} zfight={blocks_summary['zfight_pairs']} "
            f"oob={blocks_summary['oob_parts']} non_pos={blocks_summary['non_positive_parts']} "
            f"errors={blocks_summary['parse_errors']}"
        )
        print(f"Total defects: {total_defects}")

    if args.strict and total_defects > 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
