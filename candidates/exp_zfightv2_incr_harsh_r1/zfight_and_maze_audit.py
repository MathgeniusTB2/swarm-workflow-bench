#!/usr/bin/env python3
"""Pure Python 3 stdlib GLB 3D mesh & Luau block-pack Z-fight/defect auditor."""

import argparse
import json
import math
import os
import struct
import sys

# =============================================================================
# Shared 2D / 3D Geometry Helpers
# =============================================================================

_COS_TOL = 0.999  # ~2.56 deg: accepts 0.01 deg tilt, rejects 5 deg tilt
_ZERO_AREA_EPS = 1e-9
_BLOCK_OVERLAP_EPS = 1e-4
_TRI_OVERLAP_EPS = 1e-6


def _clip_poly_halfplane(poly, ax, ay, bx, by):
    """Clip 2D convex polygon against half-plane left of directed edge A->B."""
    n = len(poly)
    if n == 0:
        return poly
    ex = bx - ax
    ey = by - ay
    out = []
    px, py = poly[n - 1]
    pd = ex * (py - ay) - ey * (px - ax)
    pin = pd >= -1e-12
    for i in range(n):
        cx, cy = poly[i]
        cd = ex * (cy - ay) - ey * (cx - ax)
        cin = cd >= -1e-12
        if cin:
            if not pin:
                denom = pd - cd
                if denom != 0.0:
                    t = pd / denom
                    out.append((px + t * (cx - px), py + t * (cy - py)))
            out.append((cx, cy))
        elif pin:
            denom = pd - cd
            if denom != 0.0:
                t = pd / denom
                out.append((px + t * (cx - px), py + t * (cy - py)))
        px, py, pd, pin = cx, cy, cd, cin
    return out


def _poly_area_2d(poly):
    n = len(poly)
    if n < 3:
        return 0.0
    s = 0.0
    px, py = poly[n - 1]
    for i in range(n):
        cx, cy = poly[i]
        s += px * cy - cx * py
        px, py = cx, cy
    return 0.5 * abs(s)


def _ensure_ccw(poly):
    n = len(poly)
    if n < 3:
        return poly
    s = 0.0
    px, py = poly[n - 1]
    for i in range(n):
        cx, cy = poly[i]
        s += px * cy - cx * py
        px, py = cx, cy
    return poly[::-1] if s < 0.0 else poly


def _clip_convex_2d(subject, clipper):
    poly = _ensure_ccw(subject)
    clip = _ensure_ccw(clipper)
    m = len(clip)
    for i in range(m):
        ax, ay = clip[i]
        bx, by = clip[(i + 1) % m]
        poly = _clip_poly_halfplane(poly, ax, ay, bx, by)
        if len(poly) < 3:
            return []
    return poly


def _make_basis(nx, ny, nz):
    """Build orthonormal (U, V) basis perpendicular to unit normal (nx, ny, nz)."""
    if abs(nx) < 0.9:
        rx, ry, rz = 1.0, 0.0, 0.0
    else:
        rx, ry, rz = 0.0, 1.0, 0.0
    ux = ny * rz - nz * ry
    uy = nz * rx - nx * rz
    uz = nx * ry - ny * rx
    ulen = math.sqrt(ux * ux + uy * uy + uz * uz)
    if ulen == 0.0:
        return (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)
    inv = 1.0 / ulen
    ux *= inv
    uy *= inv
    uz *= inv
    vx = ny * uz - nz * uy
    vy = nz * ux - nx * uz
    vz = nx * uy - ny * ux
    return (ux, uy, uz), (vx, vy, vz)


# =============================================================================
# GLB 3D Parser & Auditor
# =============================================================================

_GLB_MAGIC = 0x46546C67
_CHUNK_JSON = 0x4E4F534A
_CHUNK_BIN = 0x004E4942
_IDX_FMTS = {5121: ("B", 1), 5123: ("H", 2), 5125: ("I", 4)}


def _mat4_identity():
    return (
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    )


def _mat4_mul(a, b):
    """Multiply two row-major 4x4 matrices (tuples of 16 floats)."""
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


def _node_local_matrix(node):
    """Build row-major 4x4 matrix from glTF node (matrix or TRS)."""
    if not isinstance(node, dict):
        return None, "invalid node entry (expected object)"
    if "matrix" in node:
        m = node["matrix"]
        if not isinstance(m, (list, tuple)) or len(m) != 16:
            return None, "invalid matrix length"
        try:
            # glTF matrix is column-major -> transpose to row-major
            rm = (
                float(m[0]), float(m[4]), float(m[8]),  float(m[12]),
                float(m[1]), float(m[5]), float(m[9]),  float(m[13]),
                float(m[2]), float(m[6]), float(m[10]), float(m[14]),
                float(m[3]), float(m[7]), float(m[11]), float(m[15]),
            )
        except (TypeError, ValueError):
            return None, "invalid matrix element type"
        if not all(math.isfinite(v) for v in rm):
            return (float("nan"),) * 16, None
        return rm, None

    t = node.get("translation", [0.0, 0.0, 0.0])
    r = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
    s = node.get("scale", [1.0, 1.0, 1.0])
    if not isinstance(t, (list, tuple)) or len(t) != 3:
        return None, "invalid translation field (expected length 3)"
    if not isinstance(r, (list, tuple)) or len(r) != 4:
        return None, "invalid rotation field (expected length 4)"
    if not isinstance(s, (list, tuple)) or len(s) != 3:
        return None, "invalid scale field (expected length 3)"
    try:
        tx, ty, tz = float(t[0]), float(t[1]), float(t[2])
        qx, qy, qz, qw = float(r[0]), float(r[1]), float(r[2]), float(r[3])
        sx, sy, sz = float(s[0]), float(s[1]), float(s[2])
    except (TypeError, ValueError):
        return None, "invalid TRS element type"

    # Reject non-finite TRS components before max() (Python max() can ignore NaN)
    if not all(math.isfinite(v) for v in (tx, ty, tz, qx, qy, qz, qw, sx, sy, sz)):
        return (float("nan"),) * 16, None

    # Normalize quaternion safely (handles unnormalized & large/small inputs)
    qmax = max(abs(qx), abs(qy), abs(qz), abs(qw))
    if not math.isfinite(qmax):
        return (float("nan"),) * 16, None
    if qmax == 0.0:
        qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0
    else:
        iq = 1.0 / qmax
        fx, fy, fz, fw = qx * iq, qy * iq, qz * iq, qw * iq
        qlen = math.sqrt(fx * fx + fy * fy + fz * fz + fw * fw)
        if not math.isfinite(qlen):
            return (float("nan"),) * 16, None
        if qlen == 0.0:
            qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0
        else:
            inv = 1.0 / qlen
            qx, qy, qz, qw = fx * inv, fy * inv, fz * inv, fw * inv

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
        (1.0 - 2.0 * (yy + zz)) * sx, (2.0 * (xy - wz)) * sy,       (2.0 * (xz + wy)) * sz,       tx,
        (2.0 * (xy + wz)) * sx,       (1.0 - 2.0 * (xx + zz)) * sy, (2.0 * (yz - wx)) * sz,       ty,
        (2.0 * (xz - wy)) * sx,       (2.0 * (yz + wx)) * sy,       (1.0 - 2.0 * (xx + yy)) * sz, tz,
        0.0,                          0.0,                          0.0,                          1.0,
    ), None


def _parse_glb(path):
    """Parse GLB file into (gltf_json_dict, bin_bytes, error_str)."""
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError as e:
        return None, None, f"I/O error: {e}"

    n = len(data)
    if n < 12:
        return None, None, "GLB header truncated"
    magic, version, total_len = struct.unpack_from("<III", data, 0)
    if magic != _GLB_MAGIC:
        return None, None, f"Invalid GLB magic: {hex(magic)}"
    if version != 2:
        return None, None, f"Unsupported glTF version: {version}"
    if total_len > n:
        return None, None, f"GLB truncated: declared {total_len}, actual {n}"

    offset = 12
    json_chunk = None
    bin_chunk = b""
    limit = min(total_len, n)
    while offset + 8 <= limit:
        clen, ctype = struct.unpack_from("<II", data, offset)
        offset += 8
        if offset + clen > limit:
            return None, None, "GLB chunk truncated"
        payload = data[offset:offset + clen]
        offset += clen
        if ctype == _CHUNK_JSON:
            json_chunk = payload
        elif ctype == _CHUNK_BIN:
            bin_chunk = payload

    if json_chunk is None:
        return None, None, "Missing JSON chunk in GLB"
    try:
        gltf = json.loads(json_chunk.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        return None, None, f"Invalid JSON chunk: {e}"
    if not isinstance(gltf, dict):
        return None, None, "JSON chunk root is not an object"
    return gltf, bin_chunk, None


def _is_strict_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _read_positions(gltf, bin_data, acc_idx):
    """Read FLOAT VEC3 positions from accessor. Returns (flat_xyz_list, count, err)."""
    accessors = gltf.get("accessors")
    if accessors is None:
        accessors = []
    elif not isinstance(accessors, list):
        return None, 0, "Invalid accessors field (expected list)"
    bvs = gltf.get("bufferViews")
    if bvs is None:
        bvs = []
    elif not isinstance(bvs, list):
        return None, 0, "Invalid bufferViews field (expected list)"
    if not _is_strict_int(acc_idx) or acc_idx < 0 or acc_idx >= len(accessors):
        return None, 0, f"Invalid POSITION accessor index: {acc_idx}"
    acc = accessors[acc_idx]
    if not isinstance(acc, dict):
        return None, 0, f"Invalid POSITION accessor entry at index {acc_idx} (expected object)"
    if acc.get("componentType") != 5126 or acc.get("type") != "VEC3":
        return None, 0, f"Unsupported POSITION accessor format: {acc.get('componentType')}/{acc.get('type')}"
    count = acc.get("count", 0)
    if not _is_strict_int(count) or count < 0:
        return None, 0, "Invalid POSITION count"
    if count == 0:
        return [], 0, None
    bv_idx = acc.get("bufferView")
    if not _is_strict_int(bv_idx) or bv_idx < 0 or bv_idx >= len(bvs):
        return None, 0, f"Invalid bufferView index: {bv_idx}"
    bv = bvs[bv_idx]
    if not isinstance(bv, dict):
        return None, 0, f"Invalid bufferView entry at index {bv_idx} (expected object)"
    bv_off = bv.get("byteOffset", 0)
    if not _is_strict_int(bv_off) or bv_off < 0:
        return None, 0, "Invalid bufferView byteOffset"
    bv_len = bv.get("byteLength")
    raw_stride = bv.get("byteStride")
    if raw_stride is None:
        stride = 12
    elif not _is_strict_int(raw_stride) or raw_stride < 12:
        return None, 0, f"Invalid byteStride {raw_stride} for VEC3 FLOAT"
    else:
        stride = raw_stride
    acc_off = acc.get("byteOffset", 0)
    if not _is_strict_int(acc_off) or acc_off < 0:
        return None, 0, "Invalid accessor byteOffset"
    start = bv_off + acc_off
    rel_end = acc_off + (count - 1) * stride + 12
    end = bv_off + rel_end
    if (
        start < 0
        or end > len(bin_data)
        or (bv_len is not None and (not _is_strict_int(bv_len) or bv_len < 0 or rel_end > bv_len))
    ):
        return None, 0, "Truncated POSITION buffer slice"

    if stride == 12:
        return list(struct.unpack_from(f"<{count * 3}f", bin_data, start)), count, None
    out = [0.0] * (count * 3)
    up = struct.unpack_from
    off = start
    j = 0
    for _ in range(count):
        x, y, z = up("<fff", bin_data, off)
        out[j] = x
        out[j + 1] = y
        out[j + 2] = z
        j += 3
        off += stride
    return out, count, None


def _read_indices(gltf, bin_data, acc_idx):
    """Read indices from accessor. Returns (list_of_int, err)."""
    accessors = gltf.get("accessors")
    if accessors is None:
        accessors = []
    elif not isinstance(accessors, list):
        return None, "Invalid accessors field (expected list)"
    bvs = gltf.get("bufferViews")
    if bvs is None:
        bvs = []
    elif not isinstance(bvs, list):
        return None, "Invalid bufferViews field (expected list)"
    if not _is_strict_int(acc_idx) or acc_idx < 0 or acc_idx >= len(accessors):
        return None, f"Invalid indices accessor index: {acc_idx}"
    acc = accessors[acc_idx]
    if not isinstance(acc, dict):
        return None, f"Invalid indices accessor entry at index {acc_idx} (expected object)"
    ctype = acc.get("componentType")
    if ctype not in _IDX_FMTS:
        return None, f"Unsupported index componentType: {ctype}"
    fmt, size = _IDX_FMTS[ctype]
    count = acc.get("count", 0)
    if not _is_strict_int(count) or count < 0:
        return None, "Invalid indices count"
    if count == 0:
        return [], None
    bv_idx = acc.get("bufferView")
    if not _is_strict_int(bv_idx) or bv_idx < 0 or bv_idx >= len(bvs):
        return None, f"Invalid indices bufferView index: {bv_idx}"
    bv = bvs[bv_idx]
    if not isinstance(bv, dict):
        return None, f"Invalid indices bufferView entry at index {bv_idx} (expected object)"
    bv_off = bv.get("byteOffset", 0)
    if not _is_strict_int(bv_off) or bv_off < 0:
        return None, "Invalid indices bufferView byteOffset"
    bv_len = bv.get("byteLength")
    acc_off = acc.get("byteOffset", 0)
    if not _is_strict_int(acc_off) or acc_off < 0:
        return None, "Invalid indices accessor byteOffset"
    start = bv_off + acc_off
    byte_need = count * size
    if (
        start < 0
        or start + byte_need > len(bin_data)
        or (bv_len is not None and (not _is_strict_int(bv_len) or bv_len < 0 or acc_off + byte_need > bv_len))
    ):
        return None, "Truncated indices buffer slice"
    return list(struct.unpack_from(f"<{count}{fmt}", bin_data, start)), None


def _detect_node_cycles(nodes):
    """3-color iterative DFS over ALL nodes to catch cycles even with no scenes."""
    n = len(nodes)
    color = [0] * n  # 0=white, 1=gray, 2=black
    cycles = []
    for root in range(n):
        if color[root] != 0:
            continue
        stack = [(root, 0)]
        color[root] = 1
        while stack:
            u, idx = stack[-1]
            node = nodes[u]
            children = node.get("children") if isinstance(node, dict) else None
            if not children or idx >= len(children):
                color[u] = 2
                stack.pop()
                continue
            stack[-1] = (u, idx + 1)
            v = children[idx]
            if not _is_strict_int(v) or v < 0 or v >= n:
                continue
            if color[v] == 1:
                cycles.append((u, v))
            elif color[v] == 0:
                color[v] = 1
                stack.append((v, 0))
    return cycles


def _audit_scene_triangles(
    ax_l, ay_l, az_l,
    bx_l, by_l, bz_l,
    cx_l, cy_l, cz_l,
    nx_l, ny_l, nz_l,
    minx_l, maxx_l, miny_l, maxy_l, minz_l, maxz_l,
    eps, max_report=200,
):
    """Fast tiered spatial-grid Z-fight detector over flat triangle arrays."""
    ntri = len(ax_l)
    if ntri < 2:
        return 0, []

    # Sample triangle spans to pick an effective small-triangle grid cell size
    step = max(1, ntri // 1000)
    spans = []
    for i in range(0, ntri, step):
        dx = maxx_l[i] - minx_l[i]
        dy = maxy_l[i] - miny_l[i]
        dz = maxz_l[i] - minz_l[i]
        sp = dx if dx >= dy else dy
        if dz > sp:
            sp = dz
        if math.isfinite(sp) and sp > 0.0:
            spans.append(sp)
    spans.sort()
    med_span = spans[len(spans) >> 1] if spans else 1.0
    cell_s = max(med_span * 2.0, eps * 4.0)
    if not math.isfinite(cell_s) or cell_s <= 0.0:
        cell_s = 1.0
    inv_cell = 1.0 / cell_s
    large_thresh = cell_s * 2.0

    _floor = math.floor
    _abs = abs
    _sqrt = math.sqrt
    _isfinite = math.isfinite
    _cos_tol = _COS_TOL
    _tri_ov = _TRI_OVERLAP_EPS

    grid = {}
    small_tris = []
    large_tris = []
    _grid_get = grid.get
    _append_small = small_tris.append
    _append_large = large_tris.append

    # Insert triangles into small spatial grid or large_tris
    for i in range(ntri):
        mnx = minx_l[i]
        mxx = maxx_l[i]
        mny = miny_l[i]
        mxy = maxy_l[i]
        mnz = minz_l[i]
        mxz = maxz_l[i]
        dx = mxx - mnx
        dy = mxy - mny
        dz = mxz - mnz
        sp = dx if dx >= dy else dy
        if dz > sp:
            sp = dz
        if not _isfinite(sp) or sp > large_thresh:
            _append_large(i)
            continue

        _append_small(i)
        ix0 = _floor((mnx - eps) * inv_cell)
        ix1 = _floor((mxx + eps) * inv_cell)
        iy0 = _floor((mny - eps) * inv_cell)
        iy1 = _floor((mxy + eps) * inv_cell)
        iz0 = _floor((mnz - eps) * inv_cell)
        iz1 = _floor((mxz + eps) * inv_cell)
        # Guard against pathological cell count (e.g. extreme eps)
        ncells = (ix1 - ix0 + 1) * (iy1 - iy0 + 1) * (iz1 - iz0 + 1)
        if ncells > 27:
            _append_large(i)
            small_tris.pop()
            continue
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                for iz in range(iz0, iz1 + 1):
                    key = (ix, iy, iz)
                    bkt = _grid_get(key)
                    if bkt is None:
                        grid[key] = [i]
                    else:
                        bkt.append(i)

    def _exact_check(i, j):
        # Normal alignment check (handles both same and opposite normals)
        dot_n = nx_l[i] * nx_l[j] + ny_l[i] * ny_l[j] + nz_l[i] * nz_l[j]
        if _abs(dot_n) < _cos_tol:
            return False

        # Compute local origin at triangle i vertex A (origin-invariant!)
        a1x, a1y, a1z = ax_l[i], ay_l[i], az_l[i]
        b1x, b1y, b1z = bx_l[i] - a1x, by_l[i] - a1y, bz_l[i] - a1z
        c1x, c1y, c1z = cx_l[i] - a1x, cy_l[i] - a1y, cz_l[i] - a1z
        a2x, a2y, a2z = ax_l[j] - a1x, ay_l[j] - a1y, az_l[j] - a1z
        b2x, b2y, b2z = bx_l[j] - a1x, by_l[j] - a1y, bz_l[j] - a1z
        c2x, c2y, c2z = cx_l[j] - a1x, cy_l[j] - a1y, cz_l[j] - a1z

        n1x, n1y, n1z = nx_l[i], ny_l[i], nz_l[i]
        n2x, n2y, n2z = nx_l[j], ny_l[j], nz_l[j]

        # Build 2D basis perpendicular to n1
        (ux, uy, uz), (vx, vy, vz) = _make_basis(n1x, n1y, n1z)

        p1 = [
            (0.0, 0.0),
            (b1x * ux + b1y * uy + b1z * uz, b1x * vx + b1y * vy + b1z * vz),
            (c1x * ux + c1y * uy + c1z * uz, c1x * vx + c1y * vy + c1z * vz),
        ]
        p2 = [
            (a2x * ux + a2y * uy + a2z * uz, a2x * vx + a2y * vy + a2z * vz),
            (b2x * ux + b2y * uy + b2z * uz, b2x * vx + b2y * vy + b2z * vz),
            (c2x * ux + c2y * uy + c2z * uz, c2x * vx + c2y * vy + c2z * vz),
        ]

        # Scale 2D coordinates if magnitudes are extreme (e.g. 1e200)
        max_2d = 0.0
        for px, py in p1:
            if _abs(px) > max_2d:
                max_2d = _abs(px)
            if _abs(py) > max_2d:
                max_2d = _abs(py)
        for px, py in p2:
            if _abs(px) > max_2d:
                max_2d = _abs(px)
            if _abs(py) > max_2d:
                max_2d = _abs(py)

        if max_2d == 0.0 or not _isfinite(max_2d):
            return False

        huge_mode = max_2d > 1e100
        if huge_mode:
            s2 = 1.0 / max_2d
            p1s = [(px * s2, py * s2) for px, py in p1]
            p2s = [(px * s2, py * s2) for px, py in p2]
            ov_poly = _clip_convex_2d(p1s, p2s)
            if len(ov_poly) < 3:
                return False
            area_s = _poly_area_2d(ov_poly)
            if area_s <= 1e-9:
                return False
            # Lift overlap vertices back to relative scale for plane sep check
            # Scale sep tolerance only in extreme coordinate regime
            coord_mag = max(_abs(a1x), _abs(a1y), _abs(a1z), max_2d)
            sep_tol = max(eps, coord_mag * 1e-12)
            inv_s2 = max_2d
            d0 = a2x * n2x + a2y * n2y + a2z * n2z
            has_pos = False
            has_neg = False
            min_abs_sep = float("inf")
            for pu, pv in ov_poly:
                rx = (pu * inv_s2) * ux + (pv * inv_s2) * vx
                ry = (pu * inv_s2) * uy + (pv * inv_s2) * vy
                rz = (pu * inv_s2) * uz + (pv * inv_s2) * vz
                s = (d0 - (rx * n2x + ry * n2y + rz * n2z)) / dot_n
                asep = _abs(s)
                if asep < min_abs_sep:
                    min_abs_sep = asep
                if s > 0.0:
                    has_pos = True
                elif s < 0.0:
                    has_neg = True
            return min_abs_sep <= sep_tol or (has_pos and has_neg)

        # Standard scale: clip directly in true 2D coordinates
        ov_poly = _clip_convex_2d(p1, p2)
        if len(ov_poly) < 3:
            return False
        area = _poly_area_2d(ov_poly)
        if area <= _tri_ov:
            return False

        # Exact overlap-region plane separation along n1 (detects zero-crossing tilts)
        d0 = a2x * n2x + a2y * n2y + a2z * n2z
        sep_tol = eps * 1.0001
        has_pos = False
        has_neg = False
        min_abs_sep = float("inf")
        for pu, pv in ov_poly:
            rx = pu * ux + pv * vx
            ry = pu * uy + pv * vy
            rz = pu * uz + pv * vz
            s = (d0 - (rx * n2x + ry * n2y + rz * n2z)) / dot_n
            asep = _abs(s)
            if asep < min_abs_sep:
                min_abs_sep = asep
            if s > 0.0:
                has_pos = True
            elif s < 0.0:
                has_neg = True
        return min_abs_sep <= sep_tol or (has_pos and has_neg)

    zfight_count = 0
    zfights = []
    seen = set()

    # 1. Small vs Small via spatial grid
    for bkt in grid.values():
        m = len(bkt)
        if m < 2:
            continue
        for bi in range(m):
            i = bkt[bi]
            imnx = minx_l[i] - eps
            imxx = maxx_l[i] + eps
            imny = miny_l[i] - eps
            imxy = maxy_l[i] + eps
            imnz = minz_l[i] - eps
            imxz = maxz_l[i] + eps
            for bj in range(bi + 1, m):
                j = bkt[bj]
                if maxx_l[j] < imnx or minx_l[j] > imxx:
                    continue
                if maxy_l[j] < imny or miny_l[j] > imxy:
                    continue
                if maxz_l[j] < imnz or minz_l[j] > imxz:
                    continue
                # Quick normal check before dedup set / clipping
                dn = nx_l[i] * nx_l[j] + ny_l[i] * ny_l[j] + nz_l[i] * nz_l[j]
                if dn < _cos_tol and dn > -_cos_tol:
                    continue
                pk = (i, j) if i < j else (j, i)
                if pk in seen:
                    continue
                seen.add(pk)
                if _exact_check(i, j):
                    zfight_count += 1
                    if len(zfights) < max_report:
                        zfights.append({"tri_a": pk[0], "tri_b": pk[1]})

    # 2. Large vs Large
    nl = len(large_tris)
    if nl > 1:
        for li in range(nl):
            i = large_tris[li]
            imnx = minx_l[i] - eps
            imxx = maxx_l[i] + eps
            imny = miny_l[i] - eps
            imxy = maxy_l[i] + eps
            imnz = minz_l[i] - eps
            imxz = maxz_l[i] + eps
            for lj in range(li + 1, nl):
                j = large_tris[lj]
                if maxx_l[j] < imnx or minx_l[j] > imxx:
                    continue
                if maxy_l[j] < imny or miny_l[j] > imxy:
                    continue
                if maxz_l[j] < imnz or minz_l[j] > imxz:
                    continue
                dn = nx_l[i] * nx_l[j] + ny_l[i] * ny_l[j] + nz_l[i] * nz_l[j]
                if dn < _cos_tol and dn > -_cos_tol:
                    continue
                if _exact_check(i, j):
                    zfight_count += 1
                    if len(zfights) < max_report:
                        pk = (i, j) if i < j else (j, i)
                        zfights.append({"tri_a": pk[0], "tri_b": pk[1]})

    # 3. Large vs Small
    if nl > 0 and small_tris:
        for i in large_tris:
