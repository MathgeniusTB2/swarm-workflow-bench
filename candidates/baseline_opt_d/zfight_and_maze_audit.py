#!/usr/bin/env python3
"""Standalone stdlib-only geometry & Z-fighting auditor for GLB 3D assets and Luau Block Packs."""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

GLB_MAGIC = b"glTF"
GLB_VERSION = 2
GLB_CHUNK_JSON = 0x4E4F534A
GLB_CHUNK_BIN = 0x004E4942

COMP_UNSIGNED_BYTE = 5121
COMP_UNSIGNED_SHORT = 5123
COMP_UNSIGNED_INT = 5125
COMP_FLOAT = 5126

NORM_TOL = 1e-4  # |dot(n1, n2)| >= 1 - NORM_TOL (theta_max ~= 0.01414 rad)
N_CELL = 0.05  # strictly > 2 * theta_max (~0.02828)

GLB_DEGEN_AREA_EPS = 1e-9
GLB_OVERLAP_AREA_EPS = 1e-8
BLOCK_OVERLAP_AREA_EPS = 1e-4

BLOCK_OOB_X = 40.0
BLOCK_OOB_Z = 40.0
BLOCK_OOB_Y_MIN = -18.0
BLOCK_OOB_Y_MAX = 56.0

# 27 neighbor offsets for seam-free cell lookup
_OFFSETS_27: Tuple[Tuple[int, int, int], ...] = tuple(
    (dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
)


# ---------------------------------------------------------------------------
# Linear Algebra Helpers (Pure Python, tuple-based for speed)
# ---------------------------------------------------------------------------

Vec3 = Tuple[float, float, float]
Mat4 = Tuple[float, ...]  # 16 floats, row-major internally


def _mat4_identity() -> Mat4:
    return (
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    )


def _mat4_mul(a: Mat4, b: Mat4) -> Mat4:
    return (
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
    )


def _mat4_from_col_major(m: Sequence[float]) -> Mat4:
    return (
        float(m[0]), float(m[4]), float(m[8]), float(m[12]),
        float(m[1]), float(m[5]), float(m[9]), float(m[13]),
        float(m[2]), float(m[6]), float(m[10]), float(m[14]),
        float(m[3]), float(m[7]), float(m[11]), float(m[15]),
    )


def _mat4_from_trs(
    t: Sequence[float],
    r: Sequence[float],
    s: Sequence[float],
) -> Mat4:
    tx, ty, tz = float(t[0]), float(t[1]), float(t[2])
    qx, qy, qz, qw = float(r[0]), float(r[1]), float(r[2]), float(r[3])
    sx, sy, sz = float(s[0]), float(s[1]), float(s[2])

    qlen = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if qlen > 0.0 and math.isfinite(qlen):
        inv = 1.0 / qlen
        qx *= inv
        qy *= inv
        qz *= inv
        qw *= inv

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
        0.0, 0.0, 0.0, 1.0,
    )


def _node_local_matrix(node: Dict[str, Any]) -> Mat4:
    mat = node.get("matrix")
    if mat is not None and len(mat) == 16:
        return _mat4_from_col_major(mat)
    t = node.get("translation", (0.0, 0.0, 0.0))
    r = node.get("rotation", (0.0, 0.0, 0.0, 1.0))
    s = node.get("scale", (1.0, 1.0, 1.0))
    return _mat4_from_trs(t, r, s)


def _transform_point(m: Mat4, x: float, y: float, z: float) -> Vec3:
    return (
        m[0] * x + m[1] * y + m[2] * z + m[3],
        m[4] * x + m[5] * y + m[6] * z + m[7],
        m[8] * x + m[9] * y + m[10] * z + m[11],
    )


def _rot_matrix_roblox_xyz_deg(rx_deg: float, ry_deg: float, rz_deg: float) -> Tuple[float, ...]:
    """Roblox CFrame.Angles(rx, ry, rz) intrinsic XYZ = Rx @ Ry @ Rz."""
    rx = math.radians(rx_deg)
    ry = math.radians(ry_deg)
    rz = math.radians(rz_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    return (
        cy * cz, -cy * sz, sy,
        sx * sy * cz + cx * sz, -sx * sy * sz + cx * cz, -sx * cy,
        -cx * sy * cz + sx * sz, cx * sy * sz + sx * cz, cx * cy,
    )


def _canonicalize_normal(nx: float, ny: float, nz: float) -> Vec3:
    ax, ay, az = abs(nx), abs(ny), abs(nz)
    if ax >= ay and ax >= az:
        if nx < 0.0:
            return (-nx, -ny, -nz)
    elif ay >= ax and ay >= az:
        if ny < 0.0:
            return (-nx, -ny, -nz)
    else:
        if nz < 0.0:
            return (-nx, -ny, -nz)
    return (nx, ny, nz)


def _normal_cell(nx: float, ny: float, nz: float) -> Tuple[int, int, int]:
    # Half-up rounding gives exact odd symmetry around 0 (avoids floor's -1 shift),
    # guaranteeing that |dot(n1, n2)| >= 1 - 1e-4 always lands in N(c1).
    inv = 1.0 / N_CELL
    return (
        math.floor(nx * inv + 0.5),
        math.floor(ny * inv + 0.5),
        math.floor(nz * inv + 0.5),
    )


def _build_orthonormal_basis(nx: float, ny: float, nz: float) -> Tuple[Vec3, Vec3]:
    if abs(nx) < 0.9:
        rx, ry, rz = 1.0, 0.0, 0.0
    else:
        rx, ry, rz = 0.0, 1.0, 0.0
    ux = ry * nz - rz * ny
    uy = rz * nx - rx * nz
    uz = rx * ny - ry * nx
    ulen = math.sqrt(ux * ux + uy * uy + uz * uz)
    if ulen > 0.0:
        inv = 1.0 / ulen
        ux *= inv
        uy *= inv
        uz *= inv
    vx = ny * uz - nz * uy
    vy = nz * ux - nx * uz
    vz = nx * uy - ny * ux
    return (ux, uy, uz), (vx, vy, vz)


def _polygon_area_2d(poly: Sequence[Tuple[float, float]]) -> float:
    n = len(poly)
    if n < 3:
        return 0.0
    acc = 0.0
    px, py = poly[n - 1]
    for qx, qy in poly:
        acc += px * qy - qx * py
        px, py = qx, qy
    return 0.5 * acc


def _ensure_ccw_2d(poly: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    if _polygon_area_2d(poly) < 0.0:
        poly.reverse()
    return poly


def _sutherland_hodgman_clip(
    subject: List[Tuple[float, float]],
    clip: List[Tuple[float, float]],
) -> List[Tuple[float, float]]:
    """Clip subject polygon against convex CCW clip polygon."""
    output = subject
    n_clip = len(clip)
    if n_clip < 3 or len(output) < 3:
        return []
    ax, ay = clip[n_clip - 1]
    for i in range(n_clip):
        bx, by = clip[i]
        ex, ey = bx - ax, by - ay
        inp = output
        output = []
        if not inp:
            return []
        sx, sy = inp[-1]
        s_cross = ex * (sy - ay) - ey * (sx - ax)
        s_in = s_cross >= 0.0
        for px, py in inp:
            p_cross = ex * (py - ay) - ey * (px - ax)
            p_in = p_cross >= 0.0
            if p_in:
                if not s_in:
                    denom = s_cross - p_cross
                    if denom != 0.0:
                        t = s_cross / denom
                        output.append((sx + t * (px - sx), sy + t * (py - sy)))
                output.append((px, py))
            elif s_in:
                denom = s_cross - p_cross
                if denom != 0.0:
                    t = s_cross / denom
                    output.append((sx + t * (px - sx), sy + t * (py - sy)))
            sx, sy = px, py
            s_cross = p_cross
            s_in = p_in
        ax, ay = bx, by
    return output


# ---------------------------------------------------------------------------
# Seam-Free, Origin-Invariant Coplanar Z-Fight Detector
# ---------------------------------------------------------------------------
# Face record tuple layout:
#   0: owner_id (int)          - distinctness key (tri idx or part idx)
#   1: verts (Tuple[Vec3,...]) - 3 (tri) or 4 (quad) world-space vertices
#   2: normal (Vec3)           - unit canonical normal
#   3: centroid (Vec3)         - arithmetic mean of verts
#   4: minx, 5: miny, 6: minz
#   7: maxx, 8: maxy, 9: maxz

FaceRec = Tuple[
    int,
    Tuple[Vec3, ...],
    Vec3,
    Vec3,
    float,
    float,
    float,
    float,
    float,
    float,
]


def _make_face_rec(owner_id: int, verts: Tuple[Vec3, ...], nx: float, ny: float, nz: float) -> FaceRec:
    n_len = len(verts)
    inv_n = 1.0 / n_len
    cx = 0.0
    cy = 0.0
    cz = 0.0
    x0, y0, z0 = verts[0]
    minx = maxx = x0
    miny = maxy = y0
    minz = maxz = z0
    for vx, vy, vz in verts:
        cx += vx
        cy += vy
        cz += vz
        if vx < minx:
            minx = vx
        elif vx > maxx:
            maxx = vx
        if vy < miny:
            miny = vy
        elif vy > maxy:
            maxy = vy
        if vz < minz:
            minz = vz
        elif vz > maxz:
            maxz = vz
    cn = _canonicalize_normal(nx, ny, nz)
    return (
        owner_id,
        verts,
        cn,
        (cx * inv_n, cy * inv_n, cz * inv_n),
        minx, miny, minz,
        maxx, maxy, maxz,
    )


def _check_coplanar_overlap(
    a: FaceRec,
    b: FaceRec,
    eps: float,
    area_eps: float,
    norm_min_dot: float,
) -> Optional[float]:
    nax, nay, naz = a[2]
    nbx, nby, nbz = b[2]
    dot_n = nax * nbx + nay * nby + naz * nbz
    if abs(dot_n) < norm_min_dot:
        return None

    cax, cay, caz = a[3]
    for vx, vy, vz in b[1]:
        if abs(nax * (vx - cax) + nay * (vy - cay) + naz * (vz - caz)) > eps:
            return None

    cbx, cby, cbz = b[3]
    for vx, vy, vz in a[1]:
        if abs(nbx * (vx - cbx) + nby * (vy - cby) + nbz * (vz - cbz)) > eps:
            return None

    # Origin-invariant projection onto orthonormal (u, v) centered at centroid of A
    (ux, uy, uz), (vx_b, vy_b, vz_b) = _build_orthonormal_basis(nax, nay, naz)
    poly_a: List[Tuple[float, float]] = [
        (
            (px - cax) * ux + (py - cay) * uy + (pz - caz) * uz,
            (px - cax) * vx_b + (py - cay) * vy_b + (pz - caz) * vz_b,
        )
        for px, py, pz in a[1]
    ]
    poly_b: List[Tuple[float, float]] = [
        (
            (px - cax) * ux + (py - cay) * uy + (pz - caz) * uz,
            (px - cax) * vx_b + (py - cay) * vy_b + (pz - caz) * vz_b,
        )
        for px, py, pz in b[1]
    ]
    _ensure_ccw_2d(poly_a)
    _ensure_ccw_2d(poly_b)
    clipped = _sutherland_hodgman_clip(poly_b, poly_a)
    if len(clipped) < 3:
        return None
    area = abs(_polygon_area_2d(clipped))
    if area > area_eps:
        return area
    return None


def _pick_dominant_axis(lists: Sequence[Sequence[FaceRec]]) -> int:
    min_c0 = min_c1 = min_c2 = float("inf")
    max_c0 = max_c1 = max_c2 = float("-inf")
    for lst in lists:
        for f in lst:
            cx, cy, cz = f[3]
            if cx < min_c0:
                min_c0 = cx
            if cx > max_c0:
                max_c0 = cx
            if cy < min_c1:
                min_c1 = cy
            if cy > max_c1:
                max_c1 = cy
            if cz < min_c2:
                min_c2 = cz
            if cz > max_c2:
                max_c2 = cz
    s0 = max_c0 - min_c0
    s1 = max_c1 - min_c1
    s2 = max_c2 - min_c2
    if s0 >= s1 and s0 >= s2:
        return 0
    if s1 >= s2:
        return 1
    return 2


def detect_zfight_pairs(
    faces: Sequence[FaceRec],
    eps: float,
    area_eps: float,
    norm_tol: float = NORM_TOL,
    max_samples: int = 10,
) -> Tuple[int, List[Dict[str, Any]]]:
    """Find all coplanar overlapping face pairs with distinct owner_id."""
    if len(faces) < 2:
        return 0, []

    buckets: Dict[Tuple[int, int, int], List[FaceRec]] = {}
    for f in faces:
        nx, ny, nz = f[2]
        cell = _normal_cell(nx, ny, nz)
        lst = buckets.get(cell)
        if lst is None:
            buckets[cell] = [f]
        else:
            lst.append(f)

    norm_min_dot = 1.0 - norm_tol
    total_pairs = 0
    samples: List[Dict[str, Any]] = []
    occupied = set(buckets.keys())

    sort_cache: Dict[Tuple[Tuple[int, int, int], int], List[FaceRec]] = {}

    def get_sorted(cell: Tuple[int, int, int], axis: int) -> List[FaceRec]:
        key = (cell, axis)
        s = sort_cache.get(key)
        if s is None:
            min_idx = 4 + axis
            s = sorted(buckets[cell], key=lambda item: item[min_idx])
            sort_cache[key] = s
        return s

    for c1 in sorted(occupied):
        kx, ky, kz = c1
        neighbors: Set[Tuple[int, int, int]] = set()
        for dx, dy, dz in _OFFSETS_27:
            nc1 = (kx + dx, ky + dy, kz + dz)
            if nc1 in occupied and nc1 >= c1:
                neighbors.add(nc1)
            nc2 = (-kx + dx, -ky + dy, -kz + dz)
            if nc2 in occupied and nc2 >= c1:
                neighbors.add(nc2)

        for c2 in sorted(neighbors):
            if c1 == c2:
                b1 = buckets[c1]
                if len(b1) < 2:
                    continue
                axis = _pick_dominant_axis((b1,))
                s1 = get_sorted(c1, axis)
                min_i = 4 + axis
                max_i = 7 + axis
                o1_i = 4 + ((axis + 1) % 3)
                o1_x = 7 + ((axis + 1) % 3)
                o2_i = 4 + ((axis + 2) % 3)
                o2_x = 7 + ((axis + 2) % 3)
                n1 = len(s1)
                for i in range(n1):
                    a = s1[i]
                    a_max = a[max_i] + eps
                    a_o1_min = a[o1_i] - eps
                    a_o1_max = a[o1_x] + eps
                    a_o2_min = a[o2_i] - eps
                    a_o2_max = a[o2_x] + eps
                    a_owner = a[0]
                    for j in range(i + 1, n1):
                        b = s1[j]
                        if b[min_i] > a_max:
                            break
                        if b[0] == a_owner:
                            continue
                        if b[o1_x] < a_o1_min or b[o1_i] > a_o1_max:
                            continue
                        if b[o2_x] < a_o2_min or b[o2_i] > a_o2_max:
                            continue
                        area = _check_coplanar_overlap(a, b, eps, area_eps, norm_min_dot)
                        if area is not None:
                            total_pairs += 1
                            if len(samples) < max_samples:
                                samples.append({
                                    "owner_a": a_owner,
                                    "owner_b": b[0],
                                    "overlap_area": round(area, 8),
                                    "centroid": [round(a[3][0], 4), round(a[3][1], 4), round(a[3][2], 4)],
                                })
            else:
                b1 = buckets[c1]
                b2 = buckets[c2]
                axis = _pick_dominant_axis((b1, b2))
                s1 = get_sorted(c1, axis)
                s2 = get_sorted(c2, axis)
                min_i = 4 + axis
                max_i = 7 + axis
                o1_i = 4 + ((axis + 1) % 3)
                o1_x = 7 + ((axis + 1) % 3)
                o2_i = 4 + ((axis + 2) % 3)
                o2_x = 7 + ((axis + 2) % 3)
                n2 = len(s2)
                j_start = 0
                running_s2_max = [0.0] * n2
                rmax = float("-inf")
                for k in range(n2):
                    val = s2[k][max_i]
                    if val > rmax:
                        rmax = val
                    running_s2_max[k] = rmax

                for a in s1:
                    a_min = a[min_i] - eps
                    a_max = a[max_i] + eps
                    while j_start < n2 and running_s2_max[j_start] < a_min:
                        j_start += 1
                    a_o1_min = a[o1_i] - eps
                    a_o1_max = a[o1_x] + eps
                    a_o2_min = a[o2_i] - eps
                    a_o2_max = a[o2_x] + eps
                    a_owner = a[0]
                    for j in range(j_start, n2):
                        b = s2[j]
                        if b[min_i] > a_max:
                            break
                        if b[max_i] < a_min:
                            continue
                        if b[0] == a_owner:
                            continue
                        if b[o1_x] < a_o1_min or b[o1_i] > a_o1_max:
                            continue
                        if b[o2_x] < a_o2_min or b[o2_i] > a_o2_max:
                            continue
                        area = _check_coplanar_overlap(a, b, eps, area_eps, norm_min_dot)
                        if area is not None:
                            total_pairs += 1
                            if len(samples) < max_samples:
                                samples.append({
                                    "owner_a": a_owner,
                                    "owner_b": b[0],
                                    "overlap_area": round(area, 8),
                                    "centroid": [round(a[3][0], 4), round(a[3][1], 4), round(a[3][2], 4)],
                                })

    return total_pairs, samples


# ---------------------------------------------------------------------------
# 1. GLB 2.0 Parser & Auditor
# ---------------------------------------------------------------------------

def _read_accessor_vec3_f32(
    gltf: Dict[str, Any],
    bin_data: bytes,
    accessor_idx: int,
) -> List[Vec3]:
    acc = gltf["accessors"][accessor_idx]
    if acc.get("componentType") != COMP_FLOAT or acc.get("type") != "VEC3":
        raise ValueError(
            f"Unsupported POSITION accessor {accessor_idx}: "
            f"componentType={acc.get('componentType')} type={acc.get('type')}"
        )
    count = int(acc["count"])
    bv_idx = acc.get("bufferView")
    if bv_idx is None:
        return [(0.0, 0.0, 0.0)] * count
    bv = gltf["bufferViews"][bv_idx]
    bv_offset = int(bv.get("byteOffset", 0))
    acc_offset = int(acc.get("byteOffset", 0))
    stride = int(bv.get("byteStride") or 12)
    base = bv_offset + acc_offset
    if stride == 12:
        raw = struct.unpack_from(f"<{count * 3}f", bin_data, base)
        return [(raw[i], raw[i + 1], raw[i + 2]) for i in range(0, count * 3, 3)]
    unpack_3f = struct.Struct("<3f").unpack_from
    return [unpack_3f(bin_data, base + i * stride) for i in range(count)]


def _read_accessor_indices(
    gltf: Dict[str, Any],
    bin_data: bytes,
    accessor_idx: int,
) -> List[int]:
    acc = gltf["accessors"][accessor_idx]
    comp_type = int(acc["componentType"])
    count = int(acc["count"])
    bv_idx = acc.get("bufferView")
    if bv_idx is None:
        return [0] * count
    bv = gltf["bufferViews"][bv_idx]
    bv_offset = int(bv.get("byteOffset", 0))
    acc_offset = int(acc.get("byteOffset", 0))
    base = bv_offset + acc_offset

    if comp_type == COMP_UNSIGNED_BYTE:
        elem_size, fmt = 1, "B"
    elif comp_type == COMP_UNSIGNED_SHORT:
        elem_size, fmt = 2, "H"
    elif comp_type == COMP_UNSIGNED_INT:
        elem_size, fmt = 4, "I"
    else:
        raise ValueError(f"Unsupported index componentType={comp_type} in accessor {accessor_idx}")

    stride = int(bv.get("byteStride") or elem_size)
    if stride == elem_size:
        return list(struct.unpack_from(f"<{count}{fmt}", bin_data, base))
    st = struct.Struct(f"<{fmt}").unpack_from
    return [st(bin_data, base + i * stride)[0] for i in range(count)]


def parse_glb(path: Path) -> Tuple[Dict[str, Any], bytes]:
    data = path.read_bytes()
    if len(data) < 12:
        raise ValueError(f"{path}: file too small for GLB header ({len(data)} bytes)")
    magic, version, total_len = struct.unpack_from("<4sII", data, 0)
    if magic != GLB_MAGIC:
        raise ValueError(f"{path}: invalid GLB magic {magic!r}")
    if version != GLB_VERSION:
        raise ValueError(f"{path}: unsupported GLB version {version}")
    if total_len != len(data):
        raise ValueError(f"{path}: GLB length mismatch header={total_len} actual={len(data)}")

    offset = 12
    gltf_json: Optional[Dict[str, Any]] = None
    bin_data = b""
    while offset < len(data):
        if offset + 8 > len(data):
            raise ValueError(f"{path}: truncated GLB chunk header at offset {offset}")
        chunk_len, chunk_type = struct.unpack_from("<II", data, offset)
        offset += 8
        if offset + chunk_len > len(data):
            raise ValueError(f"{path}: truncated GLB chunk body at offset {offset}")
        chunk_bytes = data[offset : offset + chunk_len]
        offset += chunk_len
        if chunk_type == GLB_CHUNK_JSON:
            gltf_json = json.loads(chunk_bytes.decode("utf-8"))
        elif chunk_type == GLB_CHUNK_BIN:
            bin_data = chunk_bytes

    if gltf_json is None:
        raise ValueError(f"{path}: missing GLB JSON chunk")
    return gltf_json, bin_data


def _collect_node_instances(gltf: Dict[str, Any]) -> List[Tuple[int, Mat4]]:
    """Return list of (mesh_index, world_matrix) traversing all scenes and child hierarchies."""
    nodes = gltf.get("nodes") or []
    scenes = gltf.get("scenes") or []
    instances: List[Tuple[int, Mat4]] = []

    def visit(node_idx: int, parent_mat: Mat4, visiting: Set[int]) -> None:
        if node_idx in visiting:
            raise ValueError(f"Cycle detected in glTF node hierarchy at node {node_idx}")
        visiting.add(node_idx)
        node = nodes[node_idx]
        local_mat = _node_local_matrix(node)
        world_mat = _mat4_mul(parent_mat, local_mat)
        mesh_idx = node.get("mesh")
        if mesh_idx is not None:
            instances.append((int(mesh_idx), world_mat))
        for child_idx in node.get("children") or ():
            visit(int(child_idx), world_mat, visiting)
        visiting.remove(node_idx)

    ident = _mat4_identity()
    if scenes:
        for scene in scenes:
            for root_idx in scene.get("nodes") or ():
                visit(int(root_idx), ident, set())
    elif nodes:
        referenced: Set[int] = set()
        for n in nodes:
            for c in n.get("children") or ():
                referenced.add(int(c))
        for idx in range(len(nodes)):
            if idx not in referenced:
                visit(idx, ident, set())
    return instances


def audit_glb_file(path: Path, eps: float) -> Dict[str, Any]:
    gltf, bin_data = parse_glb(path)
    meshes = gltf.get("meshes") or []
    instances = _collect_node_instances(gltf)

    mesh_prims_cache: Dict[int, List[Tuple[List[Vec3], List[int]]]] = {}
    for mesh_idx, _ in instances:
        if mesh_idx in mesh_prims_cache:
            continue
        mesh = meshes[mesh_idx]
        decoded_prims: List[Tuple[List[Vec3], List[int]]] = []
        for prim in mesh.get("primitives") or ():
            mode = prim.get("mode", 4)
            if mode != 4:
                continue
            pos_idx = (prim.get("attributes") or {}).get("POSITION")
            if pos_idx is None:
                continue
            positions = _read_accessor_vec3_f32(gltf, bin_data, int(pos_idx))
            idx_acc = prim.get("indices")
            if idx_acc is not None:
                indices = _read_accessor_indices(gltf, bin_data, int(idx_acc))
            else:
                indices = list(range(len(positions)))
            decoded_prims.append((positions, indices))
        mesh_prims_cache[mesh_idx] = decoded_prims

    nan_vertices = 0
    degenerate_triangles = 0
    total_triangles = 0
    faces: List[FaceRec] = []
    tri_id = 0
    isfinite = math.isfinite
    sqrt = math.sqrt

    for mesh_idx, world_mat in instances:
        for positions, indices in mesh_prims_cache[mesh_idx]:
            world_verts: List[Vec3] = []
            world_finite: List[bool] = []
            for vx, vy, vz in positions:
                tx, ty, tz = _transform_point(world_mat, vx, vy, vz)
                ok = isfinite(tx) and isfinite(ty) and isfinite(tz)
                if not ok:
                    nan_vertices += 1
                world_verts.append((tx, ty, tz))
                world_finite.append(ok)

            n_tri = len(indices) // 3
            total_triangles += n_tri
            for t in range(0, n_tri * 3, 3):
                i0 = indices[t]
                i1 = indices[t + 1]
                i2 = indices[t + 2]
                if not (world_finite[i0] and world_finite[i1] and world_finite[i2]):
                    continue
                v0 = world_verts[i0]
                v1 = world_verts[i1]
                v2 = world_verts[i2]
                e1x = v1[0] - v0[0]
                e1y = v1[1] - v0[1]
                e1z = v1[2] - v0[2]
                e2x = v2[0] - v0[0]
                e2y = v2[1] - v0[1]
                e2z = v2[2] - v0[2]
                cx = e1y * e2z - e1z * e2y
                cy = e1z * e2x - e1x * e2z
                cz = e1x * e2y - e1y * e2x
                cross_len = sqrt(cx * cx + cy * cy + cz * cz)
                area = 0.5 * cross_len
                if area <= GLB_DEGEN_AREA_EPS:
                    degenerate_triangles += 1
                    continue
                inv_l = 1.0 / cross_len
                faces.append(
                    _make_face_rec(
                        tri_id,
                        (v0, v1, v2),
                        cx * inv_l,
                        cy * inv_l,
                        cz * inv_l,
                    )
                )
                tri_id += 1

    zfight_count, zfight_samples = detect_zfight_pairs(
        faces,
        eps=eps,
        area_eps=GLB_OVERLAP_AREA_EPS,
        norm_tol=NORM_TOL,
    )
    return {
        "file": str(path.name),
        "instances": len(instances),
        "triangles": total_triangles,
        "nan_vertices": nan_vertices,
        "degenerate_triangles": degenerate_triangles,
        "zfight_pairs": zfight_count,
        "zfight_samples": zfight_samples,
    }


# ---------------------------------------------------------------------------
# 2. Pure-Python Luau Subset Lexer / Parser / Evaluator (stdlib only)
# ---------------------------------------------------------------------------

class LuaReturn(Exception):
    def __init__(self, values: List[Any]):
        super().__init__()
        self.values = values


class LuaBreak(Exception):
    pass


class LuaTable:
    """Combined 1-based array + dictionary matching Lua table semantics."""

    __slots__ = ("array", "map")

    def __init__(
        self,
        array: Optional[List[Any]] = None,
        mapping: Optional[Dict[Any, Any]] = None,
    ):
        self.array: List[Any] = array if array is not None else []
        self.map: Dict[Any, Any] = mapping if mapping is not None else {}

    def get(self, key: Any) -> Any:
        if isinstance(key, (int, float)) and not isinstance(key, bool):
            ik = int(key)
            if ik == key and 1 <= ik <= len(self.array):
                return self.array[ik - 1]
        return self.map.get(key)

    def set(self, key: Any, value: Any) -> None:
        if isinstance(key, (int, float)) and not isinstance(key, bool):
            ik = int(key)
            if ik == key and ik >= 1:
                if ik <= len(self.array):
                    self.array[ik - 1] = value
                    return
                if ik == len(self.array) + 1:
                    if value is not None:
                        self.array.append(value)
                    return
        if value is None:
            self.map.pop(key, None)
        else:
            self.map[key] = value

    def length(self) -> int:
        return len(self.array)

    def to_py(self) -> Any:
        if self.array and not self.map:
            return [v.to_py() if isinstance(v, LuaTable) else v for v in self.array]
        out: Dict[Any, Any] = {}
        for i, v in enumerate(self.array, 1):
            out[i] = v.to_py() if isinstance(v, LuaTable) else v
        for k, v in self.map.items():
            out[k] = v.to_py() if isinstance(v, LuaTable) else v
        return out


class LuaEnv:
    __slots__ = ("vars", "parent")

    def __init__(self, parent: Optional["LuaEnv"] = None):
        self.vars: Dict[str, Any] = {}
        self.parent = parent

    def get(self, name: str) -> Any:
        env: Optional[LuaEnv] = self
        while env is not None:
            if name in env.vars:
                return env.vars[name]
            env = env.parent
        return None

    def set_local(self, name: str, value: Any) -> None:
        self.vars[name] = value

    def assign(self, name: str, value: Any) -> None:
        env: Optional[LuaEnv] = self
        while env is not None:
            if name in env.vars:
                env.vars[name] = value
                return
            env = env.parent
        self.vars[name] = value


class LuaFunction:
    __slots__ = ("params", "is_vararg", "body", "closure")

    def __init__(self, params: List[str], is_vararg: bool, body: List[Any], closure: LuaEnv):
        self.params = params
        self.is_vararg = is_vararg
        self.body = body
        self.closure = closure


def _lua_truthy(val: Any) -> bool:
    return val is not None and val is not False


def _first_val(val: Any) -> Any:
    if isinstance(val, tuple):
        return val[0] if val else None
    return val


def _expand_vals(values: List[Any]) -> List[Any]:
    out: List[Any] = []
    n = len(values)
    for i, v in enumerate(values):
        if isinstance(v, tuple):
            if i == n - 1:
                out.extend(v)
            else:
                out.append(v[0] if v else None)
        else:
            out.append(v)
    return out


_LUA_KEYWORDS = frozenset({
    "and", "break", "do", "else", "elseif", "end", "false", "for",
    "function", "goto", "if", "in", "local", "nil", "not", "or",
    "repeat", "return", "then", "true", "until", "while",
})

_LUA_MULTI_OPS = ("...", "==", "~=", "<=", ">=", "..", "//")


def strip_luau_comments(src: str) -> str:
    """Strip -- line comments and --[[ ... ]] block comments without breaking strings."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch in ('"', "'"):
            quote = ch
            out.append(ch)
            i += 1
            while i < n:
                c = src[i]
                out.append(c)
                if c == "\\" and i + 1 < n:
                    i += 1
                    out.append(src[i])
                elif c == quote:
                    i += 1
                    break
                i += 1
            continue
        if ch == "[" and i + 1 < n and src[i + 1] in ("[", "="):
            j = i + 1
            while j < n and src[j] == "=":
                j += 1
            if j < n and src[j] == "[":
                eq_count = j - (i + 1)
                close_pat = "]" + ("=" * eq_count) + "]"
                end_idx = src.find(close_pat, j + 1)
                if end_idx == -1:
                    out.append(src[i:])
                    break
                end_pos = end_idx + len(close_pat)
                out.append(src[i:end_pos])
                i = end_pos
                continue
        if ch == "-" and i + 1 < n and src[i + 1] == "-":
            if i + 2 < n and src[i + 2] == "[":
                j = i + 3
                while j < n and src[j] == "=":
                    j += 1
                if j < n and src[j] == "[":
                    eq_count = j - (i + 3)
                    close_pat = "]" + ("=" * eq_count) + "]"
                    end_idx = src.find(close_pat, j + 1)
                    if end_idx == -1:
                        break
                    skipped = src[i : end_idx + len(close_pat)]
                    nl = skipped.count("\n")
                    if nl:
                        out.append("\n" * nl)
                    i = end_idx + len(close_pat)
                    continue
            nl_idx = src.find("\n", i + 2)
            if nl_idx == -1:
                break
            out.append("\n")
            i = nl_idx + 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _tokenize_luau(src: str) -> List[Tuple[str, Any, int]]:
    clean = strip_luau_comments(src)
    tokens: List[Tuple[str, Any, int]] = []
    i = 0
    n = len(clean)
    line = 1
    while i < n:
        ch = clean[i]
        if ch in " \t\r\f\v":
            i += 1
            continue
        if ch == "\n":
            line += 1
            i += 1
            continue
        if ch in ('"', "'"):
            quote = ch
            i += 1
            buf: List[str] = []
            while i < n and clean[i] != quote:
                c = clean[i]
                if c == "\\" and i + 1 < n:
                    nxt = clean[i + 1]
                    esc = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", '"': '"', "'": "'"}.get(nxt, nxt)
                    buf.append(esc)
                    i += 2
                else:
                    if c == "\n":
                        line += 1
                    buf.append(c)
                    i += 1
            i += 1
            tokens.append(("STR", "".join(buf), line))
            continue
        if ch == "[" and i + 1 < n and clean[i + 1] in ("[", "="):
            j = i + 1
            while j < n and clean[j] == "=":
                j += 1
            if j < n and clean[j] == "[":
                eq_count = j - (i + 1)
                close_pat = "]" + ("=" * eq_count) + "]"
                end_idx = clean.find(close_pat, j + 1)
                if end_idx == -1:
                    raise SyntaxError(f"Unterminated long string at line {line}")
                s = clean[j + 1 : end_idx]
                line += s.count("\n")
                if s.startswith("\n"):
                    s = s[1:]
                tokens.append(("STR", s, line))
                i = end_idx + len(close_pat)
                continue
        if ch.isdigit() or (ch == "." and i + 1 < n and clean[i + 1].isdigit()):
            j = i
            if ch == "0" and j + 1 < n and clean[j + 1] in ("x", "X"):
                j += 2
                while j < n and clean[j] in "0123456789abcdefABCDEF_":
                    j += 1
                tokens.append(("NUM", float(int(clean[i:j].replace("_", ""), 16)), line))
                i = j
                continue
            while j < n and (clean[j].isdigit() or clean[j] == "_"):
                j += 1
            if j < n and clean[j] == "." and not (j + 1 < n and clean[j + 1] == "."):
                j += 1
                while j < n and (clean[j].isdigit() or clean[j] == "_"):
                    j += 1
            if j < n and clean[j] in ("e", "E"):
                j += 1
                if j < n and clean[j] in ("+", "-"):
                    j += 1
                while j < n and clean[j].isdigit():
                    j += 1
            num_str = clean[i:j].replace("_", "")
            val = float(num_str) if ("." in num_str or "e" in num_str or "E" in num_str) else int(num_str)
            tokens.append(("NUM", val, line))
            i = j
            continue
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (clean[j].isalnum() or clean[j] == "_"):
                j += 1
            word = clean[i:j]
            if word in _LUA_KEYWORDS:
                tokens.append(("KW", word, line))
            else:
                tokens.append(("ID", word, line))
            i = j
            continue
        matched = False
        for op in _LUA_MULTI_OPS:
            if clean.startswith(op, i):
                tokens.append(("OP", op, line))
                i += len(op)
                matched = True
                break
        if matched:
            continue
        tokens.append(("OP", ch, line))
        i += 1
    tokens.append(("EOF", None, line))
    return tokens


class _LuauParser:
    def __init__(self, tokens: List[Tuple[str, Any, int]]):
        self.tokens = tokens
        self.pos = 0

    def peek(self, offset: int = 0) -> Tuple[str, Any, int]:
        idx = self.pos + offset
        if idx >= len(self.tokens):
            return self.tokens[-1]
        return self.tokens[idx]

    def advance(self) -> Tuple[str, Any, int]:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def match_kw(self, kw: str) -> bool:
        t = self.peek()
        if t[0] == "KW" and t[1] == kw:
            self.pos += 1
            return True
        return False

    def match_op(self, op: str) -> bool:
        t = self.peek()
        if t[0] == "OP" and t[1] == op:
            self.pos += 1
            return True
        return False

    def expect_kw(self, kw: str) -> None:
        t = self.advance()
        if t[0] != "KW" or t[1] != kw:
            raise SyntaxError(f"Expected keyword '{kw}', got {t[1]!r} at line {t[2]}")

    def expect_op(self, op: str) -> None:
        t = self.advance()
        if t[0] != "OP" or t[1] != op:
            raise SyntaxError(f"Expected '{op}', got {t[1]!r} at line {t[2]}")

    def expect_id(self) -> str:
        t = self.advance()
        if t[0] != "ID":
            raise SyntaxError(f"Expected identifier, got {t[1]!r} at line {t[2]}")
        return t[1]

    def parse_block(self, stop_kws: Tuple[str, ...] = ()) -> List[Any]:
        stmts: List[Any] = []
        while True:
            while self.match_op(";"):
                pass
            t = self.peek()
            if t[0] == "EOF":
                break
            if t[0] == "KW" and t[1] in stop_kws:
                break
            stmts.append(self.parse_stmt())
        return stmts

    def parse_stmt(self) -> Any:
        t = self.peek()
        if t[0] == "KW":
            kw = t[1]
            if kw == "local":
                self.advance()
                if self.match_kw("function"):
                    name = self.expect_id()
                    params, is_vararg, body = self.parse_func_body()
                    return ("local_func", name, params, is_vararg, body)
                names = [self.expect_id()]
                while self.match_op(","):
                    names.append(self.expect_id())
                exprs: List[Any] = []
                if self.match_op("="):
                    exprs = self.parse_expr_list()
                return ("local", names, exprs)
            if kw == "function":
                self.advance()
                target: Any = ("var", self.expect_id())
                while self.match_op("."):
                    target = ("index", target, ("str", self.expect_id()))
                if self.match_op(":"):
                    method_name = self.expect_id()
                    target = ("index", target, ("str", method_name))
                    params, is_vararg, body = self.parse_func_body()
                    params = ["self"] + params
                else:
                    params, is_vararg, body = self.parse_func_body()
                return ("assign", [target], [("func", params, is_vararg, body)])
            if kw == "return":
                self.advance()
                nt = self.peek()
                if nt[0] == "EOF" or (nt[0] == "KW" and nt[1] in ("end", "else", "elseif", "until")) or (nt[0] == "OP" and nt[1] == ";"):
                    return ("return", [])
                return ("return", self.parse_expr_list())
            if kw == "break":
                self.advance()
                return ("break",)
            if kw == "if":
                return self.parse_if()
            if kw == "for":
                return self.parse_for()
            if kw == "while":
                self.advance()
                cond = self.parse_expr()
                self.expect_kw("do")
                body = self.parse_block(("end",))
                self.expect_kw("end")
                return ("while", cond, body)
            if kw == "repeat":
                self.advance()
                body = self.parse_block(("until",))
                self.expect_kw("until")
                cond = self.parse_expr()
                return ("repeat", body, cond)
            if kw == "do":
                self.advance()
                body = self.parse_block(("end",))
                self.expect_kw("end")
                return ("do", body)

        expr = self.parse_suffixed_expr()
        if self.match_op("="):
            targets = [expr]
            rhs = self.parse_expr_list()
            return ("assign", targets, rhs)
        if self.match_op(","):
            targets = [expr]
            targets.append(self.parse_suffixed_expr())
            while self.match_op(","):
                targets.append(self.parse_suffixed_expr())
            self.expect_op("=")
            rhs = self.parse_expr_list()
            return ("assign", targets, rhs)
        return ("expr_stmt", expr)

    def parse_if(self) -> Any:
        self.expect_kw("if")
        branches: List[Tuple[Any, List[Any]]] = []
        cond = self.parse_expr()
        self.expect_kw("then")
        body = self.parse_block(("elseif", "else", "end"))
        branches.append((cond, body))
        while self.match_kw("elseif"):
            econd = self.parse_expr()
            self.expect_kw("then")
            ebody = self.parse_block(("elseif", "else", "end"))
            branches.append((econd, ebody))
        else_body: List[Any] = []
        if self.match_kw("else"):
            else_body = self.parse_block(("end",))
        self.expect_kw("end")
        return ("if", branches, else_body)

    def parse_for(self) -> Any:
        self.expect_kw("for")
        first = self.expect_id()
        if self.match_op("="):
            start = self.parse_expr()
            self.expect_op(",")
            stop = self.parse_expr()
            step: Any = ("num", 1)
            if self.match_op(","):
                step = self.parse_expr()
            self.expect_kw("do")
            body = self.parse_block(("end",))
            self.expect_kw("end")
            return ("for_num", first, start, stop, step, body)
        names = [first]
        while self.match_op(","):
            names.append(self.expect_id())
        self.expect_kw("in")
        iters = self.parse_expr_list()
        self.expect_kw("do")
        body = self.parse_block(("end",))
        self.expect_kw("end")
        return ("for_in", names, iters, body)

    def parse_func_body(self) -> Tuple[List[str], bool, List[Any]]:
        self.expect_op("(")
        params: List[str] = []
        is_vararg = False
        if not self.match_op(")"):
            while True:
                if self.match_op("..."):
                    is_vararg = True
                    break
                params.append(self.expect_id())
                if not self.match_op(","):
                    break
            self.expect_op(")")
        body = self.parse_block(("end",))
        self.expect_kw("end")
        return params, is_vararg, body

    def parse_expr_list(self) -> List[Any]:
        exprs = [self.parse_expr()]
        while self.match_op(","):
            exprs.append(self.parse_expr())
        return exprs

    def parse_expr(self) -> Any:
        return self.parse_or()

    def parse_or(self) -> Any:
        left = self.parse_and()
        while self.match_kw("or"):
            left = ("or", left, self.parse_and())
        return left

    def parse_and(self) -> Any:
        left = self.parse_cmp()
        while self.match_kw("and"):
            left = ("and", left, self.parse_cmp())
        return left

    def parse_cmp(self) -> Any:
        left = self.parse_concat()
        while True:
            t = self.peek()
            if t[0] == "OP" and t[1] in ("<", ">", "<=", ">=", "==", "~="):
                self.advance()
                left = ("bin", t[1], left, self.parse_concat())
            else:
                break
        return left

    def parse_concat(self) -> Any:
        left = self.parse_add()
        if self.match_op(".."):
            return ("bin", "..", left, self.parse_concat())
        return left

    def parse_add(self) -> Any:
        left = self.parse_mul()
        while True:
            t = self.peek()
            if t[0] == "OP" and t[1] in ("+", "-"):
                self.advance()
                left = ("bin", t[1], left, self.parse_mul())
            else:
                break
        return left

    def parse_mul(self) -> Any:
        left = self.parse_unary()
        while True:
            t = self.peek()
            if t[0] == "OP" and t[1] in ("*", "/", "//", "%"):
                self.advance()
                left = ("bin", t[1], left, self.parse_unary())
            else:
                break
        return left

    def parse_unary(self) -> Any:
        t = self.peek()
        if t[0] == "KW" and t[1] == "not":
            self.advance()
            return ("un", "not", self.parse_unary())
        if t[0] == "OP" and t[1] in ("-", "#"):
            self.advance()
            return ("un", t[1], self.parse_unary())
        return self.parse_pow()

    def parse_pow(self) -> Any:
        left = self.parse_suffixed_expr()
        if self.match_op("^"):
            return ("bin", "^", left, self.parse_unary())
        return left

    def parse_suffixed_expr(self) -> Any:
        node = self.parse_primary()
        while True:
            if self.match_op("."):
                node = ("index", node, ("str", self.expect_id()))
            elif self.match_op("["):
                key = self.parse_expr()
                self.expect_op("]")
                node = ("index", node, key)
            elif self.match_op(":"):
                method = self.expect_id()
                args = self.parse_call_args()
                node = ("method_call", node, method, args)
            elif (self.peek()[0] == "OP" and self.peek()[1] in ("(", "{")) or self.peek()[0] == "STR":
                args = self.parse_call_args()
                node = ("call", node, args)
            else:
                break
        return node

    def parse_call_args(self) -> List[Any]:
        t = self.peek()
        if t[0] == "OP" and t[1] == "(":
            self.advance()
            if self.match_op(")"):
                return []
            args = self.parse_expr_list()
            self.expect_op(")")
            return args
        if t[0] == "OP" and t[1] == "{":
            return [self.parse_table()]
        if t[0] == "STR":
            self.advance()
            return [("str", t[1])]
        raise SyntaxError(f"Expected call arguments, got {t[1]!r} at line {t[2]}")

    def parse_primary(self) -> Any:
        t = self.peek()
        if t[0] == "NUM":
            self.advance()
            return ("num", t[1])
        if t[0] == "STR":
            self.advance()
            return ("str", t[1])
        if t[0] == "KW":
            if t[1] == "nil":
                self.advance()
                return ("nil",)
            if t[1] == "true":
                self.advance()
                return ("bool", True)
            if t[1] == "false":
                self.advance()
                return ("bool", False)
            if t[1] == "function":
                self.advance()
                params, is_vararg, body = self.parse_func_body()
                return ("func", params, is_vararg, body)
        if t[0] == "OP":
            if t[1] == "(":
                self.advance()
                expr = self.parse_expr()
                self.expect_op(")")
                return ("paren", expr)
            if t[1] == "{":
                return self.parse_table()
            if t[1] == "...":
                self.advance()
                return ("vararg",)
        if t[0] == "ID":
            self.advance()
            return ("var", t[1])
        raise SyntaxError(f"Unexpected token {t[1]!r} at line {t[2]}")

    def parse_table(self) -> Any:
        self.expect_op("{")
        fields: List[Tuple[Optional[Any], Any]] = []
        while not self.match_op("}"):
            if self.match_op("["):
                k = self.parse_expr()
                self.expect_op("]")
                self.expect_op("=")
                v = self.parse_expr()
                fields.append((k, v))
            elif self.peek()[0] == "ID" and self.peek(1)[0] == "OP" and self.peek(1)[1] == "=":
                k_name = self.advance()[1]
                self.advance()
                v = self.parse_expr()
                fields.append((("str", k_name), v))
            else:
                v = self.parse_expr()
                fields.append((None, v))
            if not (self.match_op(",") or self.match_op(";")):
                self.expect_op("}")
                break
        return ("table", fields)


def _make_luau_globals() -> LuaEnv:
    env = LuaEnv()

    math_tbl = LuaTable(mapping={
        "pi": math.pi,
        "huge": math.inf,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "asin": math.asin,
        "acos": math.acos,
        "atan": lambda y, x=None: math.atan(y) if x is None else math.atan2(y, x),
        "atan2": math.atan2,
        "sqrt": math.sqrt,
        "abs": abs,
        "floor": math.floor,
        "ceil": math.ceil,
        "min": min,
        "max": max,
        "deg": math.degrees,
        "rad": math.radians,
        "fmod": math.fmod,
        "exp": math.exp,
        "log": lambda x, b=None: math.log(x) if b is None else math.log(x, b),
        "pow": math.pow,
        "clamp": lambda x, lo, hi: lo if x < lo else (hi if x > hi else x),
        "sign": lambda x: -1 if x < 0 else (1 if x > 0 else 0),
        "round": lambda x: math.floor(x + 0.5) if x >= 0 else math.ceil(x - 0.5),
    })

    def table_insert(t: LuaTable, *args: Any) -> None:
        if len(args) == 1:
            if args[0] is not None:
                t.array.append(args[0])
        elif len(args) >= 2:
            pos = int(args[0]) - 1
            t.array.insert(pos, args[1])

    def table_remove(t: LuaTable, pos: Optional[int] = None) -> Any:
        if not t.array:
            return None
        if pos is None:
            return t.array.pop()
        idx = int(pos) - 1
        if 0 <= idx < len(t.array):
            return t.array.pop(idx)
        return None

    def table_concat(t: LuaTable, sep: str = "") -> str:
        return str(sep).join(str(x) for x in t.array)

    table_tbl = LuaTable(mapping={
        "insert": table_insert,
        "remove": table_remove,
        "concat": table_concat,
        "unpack": lambda t, i=1, j=None: tuple(t.array[int(i) - 1 : (len(t.array) if j is None else int(j))]),
        "create": lambda n, v=None: LuaTable([v] * int(n)) if v is not None else LuaTable(),
    })

    def _ipairs(t: LuaTable) -> Tuple[Callable[..., Any], LuaTable, int]:
        def _it(tbl: LuaTable, i: int) -> Tuple[Any, ...]:
            nxt = i + 1
            if 1 <= nxt <= len(tbl.array):
                return (nxt, tbl.array[nxt - 1])
            return (None,)
        return (_it, t, 0)

    def _pairs(t: LuaTable) -> Tuple[Callable[..., Any], Dict[Any, Tuple[Any, Any]], None]:
        items: List[Tuple[Any, Any]] = [(i, v) for i, v in enumerate(t.array, 1)]
        items.extend(t.map.items())
        next_map: Dict[Any, Tuple[Any, Any]] = {}
        prev_k: Any = None
        for k, v in items:
            next_map[prev_k] = (k, v)
            prev_k = k

        def _it(nmap: Dict[Any, Tuple[Any, Any]], key: Any) -> Tuple[Any, ...]:
            pair = nmap.get(key)
            if pair is not None:
                return pair
            return (None,)

        return (_it, next_map, None)

    def _vector3_new(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> LuaTable:
        return LuaTable(array=[float(x), float(y), float(z)], mapping={"X": float(x), "Y": float(y), "Z": float(z)})

    env.vars["math"] = math_tbl
    env.vars["table"] = table_tbl
    env.vars["Vector3"] = LuaTable(mapping={"new": _vector3_new, "zero": _vector3_new(0, 0, 0)})
    env.vars["ipairs"] = _ipairs
    env.vars["pairs"] = _pairs
    env.vars["tonumber"] = lambda x: float(x) if isinstance(x, str) and ("." in x or "e" in x.lower()) else (int(x) if isinstance(x, str) else x)
    env.vars["tostring"] = lambda x: "nil" if x is None else ("true" if x is True else ("false" if x is False else str(x)))
    env.vars["type"] = lambda x: "nil" if x is None else ("boolean" if isinstance(x, bool) else ("number" if isinstance(x, (int, float)) else ("string" if isinstance(x, str) else ("table" if isinstance(x, LuaTable) else "function"))))
    env.vars["unpack"] = table_tbl.map["unpack"]
    return env


def _call_lua(fn: Any, args: List[Any], vararg_vals: Optional[List[Any]] = None) -> Tuple[Any, ...]:
    if isinstance(fn, LuaFunction):
        local = LuaEnv(fn.closure)
        for i, pname in enumerate(fn.params):
            local.set_local(pname, args[i] if i < len(args) else None)
        v_extra = args[len(fn.params) :] if fn.is_vararg else []
        try:
            _exec_block(fn.body, local, v_extra)
        except LuaReturn as ret:
            return tuple(ret.values)
        return ()
    if callable(fn):
        res = fn(*args)
        if isinstance(res, tuple):
            return res
        if res is None:
            return ()
        return (res,)
    raise TypeError(f"Attempt to call non-callable value: {fn!r}")


def _eval_expr(node: Any, env: LuaEnv, varargs: List[Any]) -> Any:
    kind = node[0]
    if kind == "num":
        return node[1]
    if kind == "str":
        return node[1]
    if kind == "bool":
        return node[1]
    if kind == "nil":
        return None
    if kind == "var":
        return env.get(node[1])
    if kind == "vararg":
        return tuple(varargs)
    if kind == "paren":
        return _first_val(_eval_expr(node[1], env, varargs))
    if kind == "func":
        return LuaFunction(node[1], node[2], node[3], env)
    if kind == "table":
        tbl = LuaTable()
        fields = node[1]
        for idx, (k_node, v_node) in enumerate(fields):
            if k_node is None:
                val = _eval_expr(v_node, env, varargs)
                if idx == len(fields) - 1 and isinstance(val, tuple):
                    for item in val:
                        tbl.array.append(item)
                else:
                    tbl.array.append(_first_val(val))
            else:
                k = _first_val(_eval_expr(k_node, env, varargs))
                v = _first_val(_eval_expr(v_node, env, varargs))
                tbl.set(k, v)
        return tbl
    if kind == "index":
        obj = _first_val(_eval_expr(node[1], env, varargs))
        key = _first_val(_eval_expr(node[2], env, varargs))
        if isinstance(obj, LuaTable):
            return obj.get(key)
        return None
    if kind == "call":
        fn = _first_val(_eval_expr(node[1], env, varargs))
        raw_args = [_eval_expr(a, env, varargs) for a in node[2]]
        return _call_lua(fn, _expand_vals(raw_args), varargs)
    if kind == "method_call":
        obj = _first_val(_eval_expr(node[1], env, varargs))
        method = obj.get(node[2]) if isinstance(obj, LuaTable) else None
        raw_args = [_eval_expr(a, env, varargs) for a in node[3]]
        return _call_lua(method, [obj] + _expand_vals(raw_args), varargs)
    if kind == "or":
        lv = _first_val(_eval_expr(node[1], env, varargs))
        if _lua_truthy(lv):
            return lv
        return _first_val(_eval_expr(node[2], env, varargs))
    if kind == "and":
        lv = _first_val(_eval_expr(node[1], env, varargs))
        if not _lua_truthy(lv):
            return lv
        return _first_val(_eval_expr(node[2], env, varargs))
    if kind == "un":
        op = node[1]
        v = _first_val(_eval_expr(node[2], env, varargs))
        if op == "not":
            return not _lua_truthy(v)
        if op == "-":
            return -v
        if op == "#":
            return v.length() if isinstance(v, LuaTable) else len(v)
    if kind == "bin":
        op = node[1]
        l = _first_val(_eval_expr(node[2], env, varargs))
        r = _first_val(_eval_expr(node[3], env, varargs))
        if op == "+":
            return l + r
        if op == "-":
            return l - r
        if op == "*":
            return l * r
        if op == "/":
            return l / r
        if op == "//":
            return math.floor(l / r)
        if op == "%":
            return l - math.floor(l / r) * r
        if op == "^":
            return l ** r
        if op == "..":
            return f"{l}{r}"
        if op == "==":
            return l == r
        if op == "~=":
            return l != r
        if op == "<":
            return l < r
        if op == "<=":
            return l <= r
        if op == ">":
            return l > r
        if op == ">=":
            return l >= r
    raise ValueError(f"Unknown expression node: {kind!r}")


def _assign_target(target: Any, value: Any, env: LuaEnv, varargs: List[Any]) -> None:
    if target[0] == "var":
        env.assign(target[1], value)
    elif target[0] == "index":
        obj = _first_val(_eval_expr(target[1], env, varargs))
        key = _first_val(_eval_expr(target[2], env, varargs))
        if isinstance(obj, LuaTable):
            obj.set(key, value)
    else:
        raise ValueError(f"Invalid assignment target: {target!r}")


def _exec_block(stmts: List[Any], env: LuaEnv, varargs: List[Any]) -> None:
    for st in stmts:
        kind = st[0]
        if kind == "local_func":
            _, name, params, is_vararg, body = st
            env.set_local(name, LuaFunction(params, is_vararg, body, env))
        elif kind == "local":
            _, names, exprs = st
            raw = [_eval_expr(e, env, varargs) for e in exprs]
            vals = _expand_vals(raw)
            for i, name in enumerate(names):
                env.set_local(name, vals[i] if i < len(vals) else None)
        elif kind == "assign":
            _, targets, exprs = st
            raw = [_eval_expr(e, env, varargs) for e in exprs]
            vals = _expand_vals(raw)
            for i, tgt in enumerate(targets):
                _assign_target(tgt, vals[i] if i < len(vals) else None, env, varargs)
        elif kind == "expr_stmt":
            _eval_expr(st[1], env, varargs)
        elif kind == "return":
            raw = [_eval_expr(e, env, varargs) for e in st[1]]
            raise LuaReturn(_expand_vals(raw))
        elif kind == "break":
            raise LuaBreak()
        elif kind == "do":
            _exec_block(st[1], LuaEnv(env), varargs)
        elif kind == "if":
            _, branches, else_body = st
            matched = False
            for cond, body in branches:
                if _lua_truthy(_first_val(_eval_expr(cond, env, varargs))):
                    _exec_block(body, LuaEnv(env), varargs)
                    matched = True
                    break
            if not matched and else_body:
                _exec_block(else_body, LuaEnv(env), varargs)
        elif kind == "for_num":
            _, name, start_e, stop_e, step_e, body = st
            start = _first_val(_eval_expr(start_e, env, varargs))
            stop = _first_val(_eval_expr(stop_e, env, varargs))
            step = _first_val(_eval_expr(step_e, env, varargs))
            cur = start
            while (step > 0 and cur <= stop) or (step < 0 and cur >= stop):
                inner = LuaEnv(env)
                inner.set_local(name, cur)
                try:
                    _exec_block(body, inner, varargs)
                except LuaBreak:
                    break
                cur += step
        elif kind == "for_in":
            _, names, iter_exprs, body = st
            raw = [_eval_expr(e, env, varargs) for e in iter_exprs]
            vals = _expand_vals(raw)
            it_fn = vals[0] if len(vals) > 0 else None
            state = vals[1] if len(vals) > 1 else None
            ctrl = vals[2] if len(vals) > 2 else None
            while True:
                res = _call_lua(it_fn, [state, ctrl])
                if not res or res[0] is None:
                    break
                ctrl = res[0]
                inner = LuaEnv(env)
                for i, nm in enumerate(names):
                    inner.set_local(nm, res[i] if i < len(res) else None)
                try:
                    _exec_block(body, inner, varargs)
                except LuaBreak:
                    break
        elif kind == "while":
            _, cond, body = st
            while _lua_truthy(_first_val(_eval_expr(cond, env, varargs))):
                try:
                    _exec_block(body, LuaEnv(env), varargs)
                except LuaBreak:
                    break
        elif kind == "repeat":
            _, body, cond = st
            while True:
                inner = LuaEnv(env)
                try:
                    _exec_block(body, inner, varargs)
                except LuaBreak:
                    break
                if _lua_truthy(_first_val(_eval_expr(cond, inner, varargs))):
                    break
        else:
            raise ValueError(f"Unknown statement node: {kind!r}")


def eval_luau_file(path: Path) -> Any:
    src = path.read_text(encoding="utf-8")
    tokens = _tokenize_luau(src)
    parser = _LuauParser(tokens)
    stmts = parser.parse_block()
    env = _make_luau_globals()
    try:
        _exec_block(stmts, env, [])
    except LuaReturn as ret:
        if not ret.values:
            return None
        val = ret.values[0]
        return val.to_py() if isinstance(val, LuaTable) else val
    return None


def _as_vec3(val: Any, default: Vec3 = (0.0, 0.0, 0.0)) -> Vec3:
    if val is None:
        return default
    if isinstance(val, dict):
        if "X" in val and "Y" in val and "Z" in val:
            return (float(val["X"]), float(val["Y"]), float(val["Z"]))
        return (float(val.get(1, default[0])), float(val.get(2, default[1])), float(val.get(3, default[2])))
    if isinstance(val, (list, tuple)) and len(val) >= 3:
        return (float(val[0]), float(val[1]), float(val[2]))
    return default


def _block_part_faces(
    part_idx: int,
    pos: Vec3,
    sz: Vec3,
    rot_deg: Vec3,
) -> List[FaceRec]:
    """Generate the 6 oriented quad faces of a Roblox Block part."""
    hx, hy, hz = sz[0] * 0.5, sz[1] * 0.5, sz[2] * 0.5
    px, py, pz = pos
    rx, ry, rz = rot_deg
    if rx == 0.0 and ry == 0.0 and rz == 0.0:
        r00, r01, r02 = 1.0, 0.0, 0.0
        r10, r11, r12 = 0.0, 1.0, 0.0
        r20, r21, r22 = 0.0, 0.0, 1.0
    else:
        r00, r01, r02, r10, r11, r12, r20, r21, r22 = _rot_matrix_roblox_xyz_deg(rx, ry, rz)

    def xform(lx: float, ly: float, lz: float) -> Vec3:
        return (
            px + r00 * lx + r01 * ly + r02 * lz,
            py + r10 * lx + r11 * ly + r12 * lz,
            pz + r20 * lx + r21 * ly + r22 * lz,
        )

    c000 = xform(-hx, -hy, -hz)
    c100 = xform(hx, -hy, -hz)
    c110 = xform(hx, hy, -hz)
    c010 = xform(-hx, hy, -hz)
    c001 = xform(-hx, -hy, hz)
    c101 = xform(hx, -hy, hz)
    c111 = xform(hx, hy, hz)
    c011 = xform(-hx, hy, hz)

    return [
        _make_face_rec(part_idx, (c100, c110, c111, c101), r00, r10, r20),    # +X
        _make_face_rec(part_idx, (c001, c011, c010, c000), -r00, -r10, -r20), # -X
        _make_face_rec(part_idx, (c010, c011, c111, c110), r01, r11, r21),    # +Y
        _make_face_rec(part_idx, (c001, c000, c100, c101), -r01, -r11, -r21), # -Y
        _make_face_rec(part_idx, (c001, c101, c111, c011), r02, r12, r22),    # +Z
        _make_face_rec(part_idx, (c100, c000, c010, c110), -r02, -r12, -r22), # -Z
    ]


def audit_block_pack(path: Path, eps: float) -> Dict[str, Any]:
    data = eval_luau_file(path)
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected list of presets, got {type(data).__name__}")

    preset_results: List[Dict[str, Any]] = []
    total_parts = 0
    total_oob = 0
    total_nonpos = 0
    total_zfight = 0

    for preset in data:
        if not isinstance(preset, dict):
            continue
        pid = str(preset.get("id", "unknown"))
        parts = preset.get("parts") or []
        oob_parts: List[int] = []
        nonpos_parts: List[int] = []
        faces: List[FaceRec] = []

        for idx, pt in enumerate(parts):
            total_parts += 1
            pos = _as_vec3(pt.get("p"))
            sz = _as_vec3(pt.get("sz"))
            rot = _as_vec3(pt.get("r"))
            shape = str(pt.get("s", "Block"))

            px, py, pz = pos
            sx, sy, sz_z = sz

            # ALWAYS run BOTH OOB and non-positive size checks on every part
            is_oob = (
                abs(px) > BLOCK_OOB_X
                or abs(pz) > BLOCK_OOB_Z
                or py < BLOCK_OOB_Y_MIN
                or py > BLOCK_OOB_Y_MAX
            )
            if is_oob:
                oob_parts.append(idx)

            is_nonpos = sx <= 0.0 or sy <= 0.0 or sz_z <= 0.0
            if is_nonpos:
                nonpos_parts.append(idx)

            # Skip face generation only when size is non-positive or shape != "Block"
            if is_nonpos or shape != "Block":
                continue

            faces.extend(_block_part_faces(idx, pos, sz, rot))

        zf_count, zf_samples = detect_zfight_pairs(
            faces,
            eps=eps,
            area_eps=BLOCK_OVERLAP_AREA_EPS,
            norm_tol=NORM_TOL,
        )
        total_oob += len(oob_parts)
        total_nonpos += len(nonpos_parts)
        total_zfight += zf_count

        preset_results.append({
            "id": pid,
            "parts": len(parts),
            "oob_count": len(oob_parts),
            "oob_parts": oob_parts,
            "non_positive_size_count": len(nonpos_parts),
            "non_positive_size_parts": nonpos_parts,
            "zfight_pairs": zf_count,
            "zfight_samples": zf_samples,
        })

    return {
        "file": str(path),
        "presets": len(preset_results),
        "parts": total_parts,
        "oob_count": total_oob,
        "non_positive_size_count": total_nonpos,
        "zfight_pairs": total_zfight,
        "preset_details": preset_results,
    }


# ---------------------------------------------------------------------------
# 3. CLI Entrypoint
# ---------------------------------------------------------------------------

def _default_repo_root() -> Path:
    cwd = Path.cwd()
    if (cwd / "assets").is_dir() or (cwd / "src").is_dir():
        return cwd
    return cwd


def main(argv: Optional[Sequence[str]] = None) -> int:
    t0 = time.perf_counter()
    repo_root = _default_repo_root()

    ap = argparse.ArgumentParser(
        description="Audit GLB 3D assets and Luau Block Packs for geometry defects and Z-fighting."
    )
    ap.add_argument(
        "--glb-dir",
        type=Path,
        default=repo_root / "assets" / "base_meshes_mountain_r6",
        help="Directory containing .glb files to audit",
    )
    ap.add_argument(
        "--blocks-dir",
        type=Path,
        default=repo_root / "src" / "ReplicatedStorage" / "Blocks",
        help="Directory containing T{1..5}/Pack*.luau files to audit",
    )
    ap.add_argument(
        "--eps",
        type=float,
        default=1e-3,
        help="Coplanar distance tolerance (default: 1e-3)",
    )
    ap.add_argument("--json", action="store_true", help="Emit JSON report only to stdout")
    ap.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if any Z-fight, degenerate, NaN, or block defect is found",
    )
    ap.add_argument("--skip-glb", action="store_true", help="Skip GLB audit")
    ap.add_argument("--skip-blocks", action="store_true", help="Skip Luau Block Pack audit")
    args = ap.parse_args(argv)

    glb_reports: List[Dict[str, Any]] = []
    glb_errors: List[Dict[str, str]] = []
    if not args.skip_glb:
        glb_dir: Path = args.glb_dir
        if not glb_dir.is_dir():
            glb_errors.append({"file": str(glb_dir), "error": "GLB directory not found"})
        else:
            for glb_path in sorted(glb_dir.glob("*.glb")):
                try:
                    glb_reports.append(audit_glb_file(glb_path, args.eps))
                except Exception as exc:
                    glb_errors.append({"file": str(glb_path), "error": str(exc)})

    block_reports: List[Dict[str, Any]] = []
    block_errors: List[Dict[str, str]] = []
    if not args.skip_blocks:
        blocks_dir: Path = args.blocks_dir
        if not blocks_dir.is_dir():
            block_errors.append({"file": str(blocks_dir), "error": "Blocks directory not found"})
        else:
            pack_files = sorted(blocks_dir.rglob("Pack*.luau"))
            for pack_path in pack_files:
                try:
                    block_reports.append(audit_block_pack(pack_path, args.eps))
                except Exception as exc:
                    block_errors.append({"file": str(pack_path), "error": str(exc)})

    elapsed = time.perf_counter() - t0

    glb_summary = {
        "files": len(glb_reports),
        "errors": len(glb_errors),
        "triangles": sum(r["triangles"] for r in glb_reports),
        "nan_vertices": sum(r["nan_vertices"] for r in glb_reports),
        "degenerate_triangles": sum(r["degenerate_triangles"] for r in glb_reports),
        "zfight_pairs": sum(r["zfight_pairs"] for r in glb_reports),
    }
    block_summary = {
        "files": len(block_reports),
        "errors": len(block_errors),
        "presets": sum(r["presets"] for r in block_reports),
        "parts": sum(r["parts"] for r in block_reports),
        "oob_count": sum(r["oob_count"] for r in block_reports),
        "non_positive_size_count": sum(r["non_positive_size_count"] for r in block_reports),
        "zfight_pairs": sum(r["zfight_pairs"] for r in block_reports),
    }

    has_defects = (
        glb_summary["errors"] > 0
        or glb_summary["nan_vertices"] > 0
        or glb_summary["degenerate_triangles"] > 0
        or glb_summary["zfight_pairs"] > 0
        or block_summary["errors"] > 0
        or block_summary["oob_count"] > 0
        or block_summary["non_positive_size_count"] > 0
        or block_summary["zfight_pairs"] > 0
    )

    if args.json:
        payload = {
            "elapsed_sec": round(elapsed, 4),
            "eps": args.eps,
            "norm_tol": NORM_TOL,
            "n_cell": N_CELL,
            "has_defects": has_defects,
            "glb": {
                "summary": glb_summary,
                "errors": glb_errors,
                "files": glb_reports,
            },
            "blocks": {
                "summary": block_summary,
                "errors": block_errors,
                "files": block_reports,
            },
        }
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
    else:
        print(f"Audit completed in {elapsed:.3f}s (eps={args.eps:g}, norm_tol={NORM_TOL:g}, n_cell={N_CELL:g})")
        if not args.skip_glb:
            print(
                f"GLB: {glb_summary['files']} files, {glb_summary['triangles']} tris, "
                f"{glb_summary['nan_vertices']} NaN/Inf verts, "
                f"{glb_summary['degenerate_triangles']} degenerate tris, "
                f"{glb_summary['zfight_pairs']} z-fight pairs, {glb_summary['errors']} errors"
            )
            for err in glb_errors:
                print(f"  [GLB ERROR] {err['file']}: {err['error']}")
            for r in glb_reports:
                if r["nan_vertices"] or r["degenerate_triangles"] or r["zfight_pairs"]:
                    print(
                        f"  {r['file']}: tris={r['triangles']} nan={r['nan_vertices']} "
                        f"degen={r['degenerate_triangles']} zfight={r['zfight_pairs']}"
                    )
        if not args.skip_blocks:
            print(
                f"Blocks: {block_summary['files']} files, {block_summary['presets']} presets, "
                f"{block_summary['parts']} parts, {block_summary['oob_count']} OOB, "
                f"{block_summary['non_positive_size_count']} non-pos sizes, "
                f"{block_summary['zfight_pairs']} z-fight pairs, {block_summary['errors']} errors"
            )
            for err in block_errors:
                print(f"  [BLOCK ERROR] {err['file']}: {err['error']}")
            for r in block_reports:
                if r["oob_count"] or r["non_positive_size_count"] or r["zfight_pairs"]:
                    rel = Path(r["file"]).name
                    parent = Path(r["file"]).parent.name
                    print(
                        f"  {parent}/{rel}: presets={r['presets']} oob={r['oob_count']} "
                        f"nonpos={r['non_positive_size_count']} zfight={r['zfight_pairs']}"
                    )
                    for pd in r["preset_details"]:
                        if pd["oob_count"] or pd["non_positive_size_count"] or pd["zfight_pairs"]:
                            print(
                                f"    {pd['id']}: oob={pd['oob_count']} "
                                f"nonpos={pd['non_positive_size_count']} zfight={pd['zfight_pairs']}"
                            )

    if args.strict and has_defects:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
