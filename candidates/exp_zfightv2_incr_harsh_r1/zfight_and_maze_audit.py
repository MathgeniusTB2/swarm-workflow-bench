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
            imnx = minx_l[i] - eps
            imxx = maxx_l[i] + eps
            imny = miny_l[i] - eps
            imxy = maxy_l[i] + eps
            imnz = minz_l[i] - eps
            imxz = maxz_l[i] + eps
            # Use small grid directly if large tri spans modest cells
            ix0 = _floor(imnx * inv_cell)
            ix1 = _floor(imxx * inv_cell)
            iy0 = _floor(imny * inv_cell)
            iy1 = _floor(imxy * inv_cell)
            iz0 = _floor(imnz * inv_cell)
            iz1 = _floor(imxz * inv_cell)
            span_cells = (ix1 - ix0 + 1) * (iy1 - iy0 + 1) * (iz1 - iz0 + 1)
            if span_cells <= 256 and _isfinite(span_cells):
                for ix in range(ix0, ix1 + 1):
                    for iy in range(iy0, iy1 + 1):
                        for iz in range(iz0, iz1 + 1):
                            bkt = _grid_get((ix, iy, iz))
                            if bkt is None:
                                continue
                            for j in bkt:
                                if maxx_l[j] < imnx or minx_l[j] > imxx:
                                    continue
                                if maxy_l[j] < imny or miny_l[j] > imxy:
                                    continue
                                if maxz_l[j] < imnz or minz_l[j] > imxz:
                                    continue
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
            else:
                # Very large triangle: scan small_tris directly (one linear pass)
                inxi, inyi, inzi = nx_l[i], ny_l[i], nz_l[i]
                for j in small_tris:
                    if maxx_l[j] < imnx or minx_l[j] > imxx:
                        continue
                    if maxy_l[j] < imny or miny_l[j] > imxy:
                        continue
                    if maxz_l[j] < imnz or minz_l[j] > imxz:
                        continue
                    dn = inxi * nx_l[j] + inyi * ny_l[j] + inzi * nz_l[j]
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

    return zfight_count, zfights


def audit_glb_dir(glb_dir, eps):
    result = {
        "scanned": True,
        "dir": glb_dir,
        "files": 0,
        "scenes": 0,
        "triangles": 0,
        "zfight_count": 0,
        "degenerate_count": 0,
        "nan_inf_count": 0,
        "cycle_count": 0,
        "parse_error_count": 0,
        "zfights": [],
        "degenerates": [],
        "nan_infs": [],
        "cycles": [],
        "parse_errors": [],
    }
    if not os.path.isdir(glb_dir):
        result["parse_error_count"] += 1
        result["parse_errors"].append({"file": glb_dir, "error": "GLB directory missing or not a directory"})
        return result

    glb_files = []
    for root, _, files in os.walk(glb_dir):
        for fn in sorted(files):
            if fn.lower().endswith(".glb"):
                glb_files.append(os.path.join(root, fn))
    glb_files.sort()

    for path in glb_files:
        result["files"] += 1
        rel = os.path.relpath(path, glb_dir)
        try:
            gltf, bin_data, err = _parse_glb(path)
            if err is not None:
                result["parse_error_count"] += 1
                result["parse_errors"].append({"file": rel, "error": err})
                continue

            nodes = gltf.get("nodes")
            if nodes is None:
                nodes = []
            elif not isinstance(nodes, list):
                result["parse_error_count"] += 1
                result["parse_errors"].append({"file": rel, "error": "Invalid nodes field (expected list)"})
                continue
            meshes = gltf.get("meshes")
            if meshes is None:
                meshes = []
            elif not isinstance(meshes, list):
                result["parse_error_count"] += 1
                result["parse_errors"].append({"file": rel, "error": "Invalid meshes field (expected list)"})
                continue
            scenes = gltf.get("scenes")
            if scenes is None:
                scenes = []
            elif not isinstance(scenes, list):
                result["parse_error_count"] += 1
                result["parse_errors"].append({"file": rel, "error": "Invalid scenes field (expected list)"})
                continue

            # Always detect cycles across ALL nodes (even with no scenes array)
            cycles = _detect_node_cycles(nodes)
            if cycles:
                for u, v in cycles:
                    result["cycle_count"] += 1
                    result["cycles"].append({"file": rel, "from_node": u, "to_node": v})

            # Cache decoded mesh primitives once per GLB
            mesh_cache = {}
            for m_idx, mesh in enumerate(meshes):
                if not isinstance(mesh, dict):
                    result["parse_error_count"] += 1
                    result["parse_errors"].append({"file": rel, "mesh": m_idx, "error": "Invalid mesh entry (expected object)"})
                    continue
                prims = mesh.get("primitives")
                if prims is None:
                    prims = []
                elif not isinstance(prims, list):
                    result["parse_error_count"] += 1
                    result["parse_errors"].append({"file": rel, "mesh": m_idx, "error": "Invalid primitives field (expected list)"})
                    continue
                decoded = []
                for p_idx, prim in enumerate(prims):
                    if not isinstance(prim, dict):
                        result["parse_error_count"] += 1
                        result["parse_errors"].append({"file": rel, "mesh": m_idx, "prim": p_idx, "error": "Invalid primitive entry (expected object)"})
                        continue
                    mode = prim.get("mode", 4)
                    if mode != 4:
                        continue
                    attrs = prim.get("attributes")
                    if attrs is None:
                        attrs = {}
                    elif not isinstance(attrs, dict):
                        result["parse_error_count"] += 1
                        result["parse_errors"].append({"file": rel, "mesh": m_idx, "prim": p_idx, "error": "Invalid attributes field (expected object)"})
                        continue
                    if "POSITION" not in attrs:
                        continue
                    pos, vcount, perr = _read_positions(gltf, bin_data, attrs["POSITION"])
                    if perr is not None:
                        result["parse_error_count"] += 1
                        result["parse_errors"].append({"file": rel, "mesh": m_idx, "prim": p_idx, "error": perr})
                        continue
                    if "indices" in prim:
                        indices, ierr = _read_indices(gltf, bin_data, prim["indices"])
                        if ierr is not None:
                            result["parse_error_count"] += 1
                            result["parse_errors"].append({"file": rel, "mesh": m_idx, "prim": p_idx, "error": ierr})
                            continue
                        # Guard against out-of-range vertex indices
                        bad_idx = False
                        for ix in indices:
                            if ix < 0 or ix >= vcount:
                                result["parse_error_count"] += 1
                                result["parse_errors"].append({
                                    "file": rel, "mesh": m_idx, "prim": p_idx,
                                    "error": f"Out-of-range vertex index {ix} (count={vcount})",
                                })
                                bad_idx = True
                                break
                        if bad_idx:
                            continue
                        decoded.append((pos, indices))
                    else:
                        if vcount % 3 != 0:
                            result["parse_error_count"] += 1
                            result["parse_errors"].append({
                                "file": rel, "mesh": m_idx, "prim": p_idx,
                                "error": f"Non-indexed triangle vertex count {vcount} not divisible by 3",
                            })
                        nt = vcount // 3
                        decoded.append((pos, list(range(nt * 3))))
                mesh_cache[m_idx] = decoded

            # Determine scenes to audit independently
            scene_roots = []
            if scenes:
                for s_idx, sc in enumerate(scenes):
                    if not isinstance(sc, dict):
                        result["parse_error_count"] += 1
                        result["parse_errors"].append({"file": rel, "scene": s_idx, "error": "Invalid scene entry (expected object)"})
                        continue
                    roots = sc.get("nodes")
                    if roots is None:
                        roots = []
                    elif not isinstance(roots, list):
                        result["parse_error_count"] += 1
                        result["parse_errors"].append({"file": rel, "scene": s_idx, "error": "Invalid scene nodes field (expected list)"})
                        continue
                    scene_roots.append((s_idx, [r for r in roots if _is_strict_int(r) and 0 <= r < len(nodes)]))
            elif nodes:
                # Find nodes with no parent (excluding pure cycle members)
                has_parent = set()
                for nd in nodes:
                    if not isinstance(nd, dict):
                        continue
                    ch_list = nd.get("children")
                    if not isinstance(ch_list, list):
                        continue
                    for ch in ch_list:
                        if _is_strict_int(ch):
                            has_parent.add(ch)
                roots = [i for i in range(len(nodes)) if i not in has_parent]
                if roots:
                    scene_roots.append((0, roots))

            _isfinite = math.isfinite
            _sqrt = math.sqrt
            _ident = _mat4_identity()

            for s_idx, roots in scene_roots:
                result["scenes"] += 1
                ax_l = []; ay_l = []; az_l = []
                bx_l = []; by_l = []; bz_l = []
                cx_l = []; cy_l = []; cz_l = []
                nx_l = []; ny_l = []; nz_l = []
                minx_l = []; maxx_l = []
                miny_l = []; maxy_l = []
                minz_l = []; maxz_l = []

                # Iterative traversal with path-based cycle protection
                stack = [(r, _ident, frozenset((r,))) for r in roots]
                while stack:
                    n_idx, parent_m, path_set = stack.pop()
                    node = nodes[n_idx]
                    if not isinstance(node, dict):
                        result["parse_error_count"] += 1
                        result["parse_errors"].append({
                            "file": rel, "node": n_idx,
                            "error": "Invalid node entry (expected object)",
                        })
                        continue
                    local_m, merr = _node_local_matrix(node)
                    if merr is not None:
                        result["parse_error_count"] += 1
                        result["parse_errors"].append({"file": rel, "node": n_idx, "error": merr})
                        continue
                    world_m = _mat4_mul(parent_m, local_m)
                    m_finite = all(_isfinite(v) for v in world_m)

                    m_idx = node.get("mesh")
                    if _is_strict_int(m_idx) and m_idx in mesh_cache:
                        m0, m1, m2, m3, m4, m5, m6, m7, m8, m9, m10, m11 = world_m[:12]
                        is_ident = (world_m == _ident)
                        for pos, indices in mesh_cache[m_idx]:
                            ni = len(indices)
                            # If transform itself is non-finite, flag all triangles
                            if not m_finite:
                                nt = ni // 3
                                result["triangles"] += nt
                                result["nan_inf_count"] += nt
                                if len(result["nan_infs"]) < 100:
                                    result["nan_infs"].append({
                                        "file": rel, "scene": s_idx, "node": n_idx,
                                        "reason": "Non-finite node transform matrix",
                                    })
                                continue

                            for k in range(0, ni - 2, 3):
                                i0 = indices[k] * 3
                                i1 = indices[k + 1] * 3
                                i2 = indices[k + 2] * 3
                                if is_ident:
                                    ax, ay, az = pos[i0], pos[i0 + 1], pos[i0 + 2]
                                    bx, by, bz = pos[i1], pos[i1 + 1], pos[i1 + 2]
                                    cx, cy, cz = pos[i2], pos[i2 + 1], pos[i2 + 2]
                                else:
                                    px, py, pz = pos[i0], pos[i0 + 1], pos[i0 + 2]
                                    ax = m0 * px + m1 * py + m2 * pz + m3
                                    ay = m4 * px + m5 * py + m6 * pz + m7
                                    az = m8 * px + m9 * py + m10 * pz + m11
                                    px, py, pz = pos[i1], pos[i1 + 1], pos[i1 + 2]
                                    bx = m0 * px + m1 * py + m2 * pz + m3
                                    by = m4 * px + m5 * py + m6 * pz + m7
                                    bz = m8 * px + m9 * py + m10 * pz + m11
                                    px, py, pz = pos[i2], pos[i2 + 1], pos[i2 + 2]
                                    cx = m0 * px + m1 * py + m2 * pz + m3
                                    cy = m4 * px + m5 * py + m6 * pz + m7
                                    cz = m8 * px + m9 * py + m10 * pz + m11

                                result["triangles"] += 1
                                if not (
                                    _isfinite(ax) and _isfinite(ay) and _isfinite(az)
                                    and _isfinite(bx) and _isfinite(by) and _isfinite(bz)
                                    and _isfinite(cx) and _isfinite(cy) and _isfinite(cz)
                                ):
                                    result["nan_inf_count"] += 1
                                    if len(result["nan_infs"]) < 100:
                                        result["nan_infs"].append({"file": rel, "scene": s_idx, "node": n_idx})
                                    continue

                                e1x = bx - ax; e1y = by - ay; e1z = bz - az
                                e2x = cx - ax; e2y = cy - ay; e2z = cz - az
                                max_c = max(abs(e1x), abs(e1y), abs(e1z), abs(e2x), abs(e2y), abs(e2z))
                                if max_c == 0.0:
                                    result["degenerate_count"] += 1
                                    if len(result["degenerates"]) < 100:
                                        result["degenerates"].append({"file": rel, "scene": s_idx, "node": n_idx})
                                    continue
                                # Normalize edge vectors before cross product (safe at 1e200!)
                                sc = 1.0 / max_c
                                f1x = e1x * sc; f1y = e1y * sc; f1z = e1z * sc
                                f2x = e2x * sc; f2y = e2y * sc; f2z = e2z * sc
                                nx = f1y * f2z - f1z * f2y
                                ny = f1z * f2x - f1x * f2z
                                nz = f1x * f2y - f1y * f2x
                                nlen = _sqrt(nx * nx + ny * ny + nz * nz)
                                if nlen == 0.0 or (max_c <= 1e150 and 0.5 * nlen * max_c * max_c <= _ZERO_AREA_EPS):
                                    result["degenerate_count"] += 1
                                    if len(result["degenerates"]) < 100:
                                        result["degenerates"].append({"file": rel, "scene": s_idx, "node": n_idx})
                                    continue

                                inv_n = 1.0 / nlen
                                nx_l.append(nx * inv_n)
                                ny_l.append(ny * inv_n)
                                nz_l.append(nz * inv_n)
                                ax_l.append(ax); ay_l.append(ay); az_l.append(az)
                                bx_l.append(bx); by_l.append(by); bz_l.append(bz)
                                cx_l.append(cx); cy_l.append(cy); cz_l.append(cz)
                                minx_l.append(ax if ax <= bx and ax <= cx else (bx if bx <= cx else cx))
                                maxx_l.append(ax if ax >= bx and ax >= cx else (bx if bx >= cx else cx))
                                miny_l.append(ay if ay <= by and ay <= cy else (by if by <= cy else cy))
                                maxy_l.append(ay if ay >= by and ay >= cy else (by if by >= cy else cy))
                                minz_l.append(az if az <= bz and az <= cz else (bz if bz <= cz else cz))
                                maxz_l.append(az if az >= bz and az >= cz else (bz if bz >= cz else cz))

                    ch_list = node.get("children")
                    if isinstance(ch_list, list):
                        for ch in ch_list:
                            if _is_strict_int(ch) and 0 <= ch < len(nodes) and ch not in path_set:
                                stack.append((ch, world_m, path_set | {ch}))

                zc, zfs = _audit_scene_triangles(
                    ax_l, ay_l, az_l,
                    bx_l, by_l, bz_l,
                    cx_l, cy_l, cz_l,
                    nx_l, ny_l, nz_l,
                    minx_l, maxx_l, miny_l, maxy_l, minz_l, maxz_l,
                    eps,
                )
                result["zfight_count"] += zc
                for zf in zfs:
                    zf["file"] = rel
                    zf["scene"] = s_idx
                    if len(result["zfights"]) < 200:
                        result["zfights"].append(zf)

        except Exception as exc:
            result["parse_error_count"] += 1
            result["parse_errors"].append({"file": rel, "error": f"Unexpected GLB error: {exc}"})
    return result


# =============================================================================
# Pure-Python Luau Lexer, Parser & Interpreter
# =============================================================================

_LUAU_KEYWORDS = {
    "and", "break", "do", "else", "elseif", "end", "false", "for",
    "function", "if", "in", "local", "nil", "not", "or", "repeat",
    "return", "then", "true", "until", "while", "continue",
}


class _LuauError(Exception):
    pass


class _ReturnSig(Exception):
    def __init__(self, vals):
        self.vals = vals


class _BreakSig(Exception):
    pass


class _ContinueSig(Exception):
    pass


class _Multi:
    __slots__ = ("vals",)
    def __init__(self, vals):
        self.vals = vals


class _LuaTable:
    """Lua table distinguishing boolean keys ([true]/[false]) from integer keys ([1]/[0])."""
    __slots__ = ("d",)
    def __init__(self):
        self.d = {}

    @staticmethod
    def _k(k):
        if isinstance(k, bool):
            return ("b", k)
        if isinstance(k, float) and k.is_integer() and math.isfinite(k):
            return int(k)
        return k

    def get(self, k):
        if k is None:
            return None
        return self.d.get(self._k(k))

    def set(self, k, v):
        if k is None:
            return
        kk = self._k(k)
        if v is None:
            self.d.pop(kk, None)
        else:
            self.d[kk] = v

    def raw_items(self):
        for k, v in self.d.items():
            if isinstance(k, tuple) and len(k) == 2 and k[0] == "b":
                yield k[1], v
            else:
                yield k, v

    def length(self):
        i = 1
        while i in self.d:
            i += 1
        return i - 1

    def __repr__(self):
        return f"LuaTable({self.d!r})"


class _LuaFunc:
    __slots__ = ("params", "has_vararg", "body", "env")
    def __init__(self, params, has_vararg, body, env):
        self.params = params
        self.has_vararg = has_vararg
        self.body = body
        self.env = env


class _Env:
    __slots__ = ("vars", "parent")
    def __init__(self, parent=None):
        self.vars = {}
        self.parent = parent

    def get(self, name):
        e = self
        while e is not None:
            if name in e.vars:
                return e.vars[name]
            e = e.parent
        return None

    def set(self, name, val):
        e = self
        while e is not None:
            if name in e.vars:
                e.vars[name] = val
                return
            e = e.parent
        # Set on root global env
        root = self
        while root.parent is not None:
            root = root.parent
        root.vars[name] = val

    def define(self, name, val):
        self.vars[name] = val


def _match_long_bracket(src, i):
    """If src[i:] starts a long bracket [=[, return (eq_count, content_start) else None."""
    n = len(src)
    if i >= n or src[i] != "[":
        return None
    j = i + 1
    while j < n and src[j] == "=":
        j += 1
    if j < n and src[j] == "[":
        return (j - i - 1, j + 1)
    return None


def _read_long_bracket_body(src, start, eq_count):
    close = "]" + ("=" * eq_count) + "]"
    pos = src.find(close, start)
    if pos == -1:
        raise _LuauError("Unterminated long bracket string/comment")
    body = src[start:pos]
    if body.startswith("\n"):
        body = body[1:]
    elif body.startswith("\r\n"):
        body = body[2:]
    return body, pos + len(close)


def _tokenize_luau(src):
    toks = []
    i = 0
    n = len(src)
    line = 1
    while i < n:
        c = src[i]
        if c in " \t\r":
            i += 1
            continue
        if c == "\n":
            line += 1
            i += 1
            continue
        # Comments
        if c == "-" and i + 1 < n and src[i + 1] == "-":
            lb = _match_long_bracket(src, i + 2)
            if lb is not None:
                eq_c, cstart = lb
                body, end = _read_long_bracket_body(src, cstart, eq_c)
                line += body.count("\n")
                i = end
            else:
                nl = src.find("\n", i + 2)
                i = n if nl == -1 else nl
            continue
        # Long bracket string
        if c == "[":
            lb = _match_long_bracket(src, i)
            if lb is not None:
                eq_c, cstart = lb
                body, end = _read_long_bracket_body(src, cstart, eq_c)
                line += body.count("\n")
                toks.append(("STR", body, line))
                i = end
                continue
        # Quoted string
        if c == '"' or c == "'":
            q = c
            i += 1
            buf = []
            while i < n and src[i] != q:
                ch = src[i]
                if ch == "\\":
                    i += 1
                    if i >= n:
                        raise _LuauError(f"Unterminated escape at line {line}")
                    esc = src[i]
                    if esc == "n": buf.append("\n")
                    elif esc == "t": buf.append("\t")
                    elif esc == "r": buf.append("\r")
                    elif esc == "0": buf.append("\0")
                    elif esc == "\\": buf.append("\\")
                    elif esc == '"': buf.append('"')
                    elif esc == "'": buf.append("'")
                    elif esc == "\n":
                        line += 1
                        buf.append("\n")
                    else:
                        buf.append(esc)
                else:
                    if ch == "\n":
                        line += 1
                    buf.append(ch)
                i += 1
            if i >= n:
                raise _LuauError(f"Unterminated string at line {line}")
            i += 1
            toks.append(("STR", "".join(buf), line))
            continue
        # Number
        if c.isdigit() or (c == "." and i + 1 < n and src[i + 1].isdigit()):
            j = i
            if c == "0" and i + 1 < n and src[i + 1] in "xX":
                j += 2
                while j < n and (src[j].isdigit() or src[j] in "abcdefABCDEF_"):
                    j += 1
                num = float(int(src[i:j].replace("_", ""), 16))
            else:
                while j < n and (src[j].isdigit() or src[j] == "_"):
                    j += 1
                if j < n and src[j] == "." and not (j + 1 < n and src[j + 1] == "."):
                    j += 1
                    while j < n and (src[j].isdigit() or src[j] == "_"):
                        j += 1
                if j < n and src[j] in "eE":
                    j += 1
                    if j < n and src[j] in "+-":
                        j += 1
                    while j < n and (src[j].isdigit() or src[j] == "_"):
                        j += 1
                num = float(src[i:j].replace("_", ""))
            toks.append(("NUM", num, line))
            i = j
            continue
        # Identifier / Keyword
        if c.isalpha() or c == "_":
            j = i + 1
            while j < n and (src[j].isalnum() or src[j] == "_"):
                j += 1
            word = src[i:j]
            toks.append(("KW" if word in _LUAU_KEYWORDS else "ID", word, line))
            i = j
            continue
        # 3-char & 2-char operators
        three = src[i:i + 3]
        if three in ("...", "..=", "//="):
            toks.append(("OP", three, line))
            i += 3
            continue
        two = src[i:i + 2]
        if two in ("==", "~=", "<=", ">=", "..", "//", "::", "->", "+=", "-=", "*=", "/=", "%=", "^="):
            toks.append(("OP", two, line))
            i += 2
            continue
        toks.append(("OP", c, line))
        i += 1
    toks.append(("EOF", "", line))
    return toks


class _LuauParser:
    def __init__(self, toks):
        self.toks = toks
        self.p = 0

    def peek(self, off=0):
        idx = self.p + off
        if idx >= len(self.toks):
            return self.toks[-1]
        return self.toks[idx]

    def next(self):
        t = self.toks[self.p]
        if self.p < len(self.toks) - 1:
            self.p += 1
        return t

    def match_op(self, val):
        t = self.peek()
        if t[0] == "OP" and t[1] == val:
            self.next()
            return True
        return False

    def match_kw(self, val):
        t = self.peek()
        if t[0] == "KW" and t[1] == val:
            self.next()
            return True
        return False

    def expect_op(self, val):
        t = self.next()
        if t[0] != "OP" or t[1] != val:
            raise _LuauError(f"Expected '{val}' got {t[1]!r} at line {t[2]}")

    def expect_kw(self, val):
        t = self.next()
        if t[0] != "KW" or t[1] != val:
            raise _LuauError(f"Expected '{val}' got {t[1]!r} at line {t[2]}")

    def _skip_balanced(self, open_c, close_c):
        self.expect_op(open_c)
        depth = 1
        while depth > 0 and self.peek()[0] != "EOF":
            t = self.next()
            if t[0] == "OP" and t[1] == open_c:
                depth += 1
            elif t[0] == "OP" and t[1] == close_c:
                depth -= 1

    def _skip_type(self):
        """Skip a Luau type expression (unions, intersections, tables, generics, funcs, optional)."""
        while True:
            self._skip_simple_type()
            if self.match_op("?"):
                pass
            if self.match_op("|") or self.match_op("&"):
                continue
            break

    def _skip_simple_type(self):
        t = self.peek()
        if t[0] == "OP" and t[1] == "{":
            self._skip_balanced("{", "}")
        elif t[0] == "OP" and t[1] == "(":
            self._skip_balanced("(", ")")
            if self.match_op("->"):
                self._skip_type()
        elif t[0] == "OP" and t[1] == "<":
            self._skip_balanced("<", ">")
            if self.peek()[0] == "OP" and self.peek()[1] == "(":
                self._skip_balanced("(", ")")
                if self.match_op("->"):
                    self._skip_type()
        elif t[0] == "ID" and t[1] == "typeof":
            self.next()
            if self.peek()[0] == "OP" and self.peek()[1] == "(":
                self._skip_balanced("(", ")")
            while self.match_op("."):
                if self.peek()[0] == "ID":
                    self.next()
            if self.peek()[0] == "OP" and self.peek()[1] == "<":
                self._skip_balanced("<", ">")
        elif t[0] in ("ID", "STR") or (t[0] == "KW" and t[1] in ("nil", "true", "false")):
            self.next()
            while self.match_op("."):
                if self.peek()[0] == "ID":
                    self.next()
            if self.peek()[0] == "OP" and self.peek()[1] == "<":
                self._skip_balanced("<", ">")
        elif t[0] == "OP" and t[1] == "...":
            self.next()
            if self.peek()[0] in ("ID", "OP"):
                self._skip_simple_type()
        if self.match_op("?"):
            pass

    def _skip_type_alias(self):
        """Skip `type Name<T> = ...`."""
        if self.peek()[0] == "ID":
            self.next()
        if self.peek()[0] == "OP" and self.peek()[1] == "<":
            self._skip_balanced("<", ">")
        if self.match_op("="):
            self._skip_type()

    def parse(self):
        stmts = self.parse_block(stop_kws=set())
        return stmts

    def parse_block(self, stop_kws):
        stmts = []
        while True:
            t = self.peek()
            if t[0] == "EOF":
                break
            if t[0] == "KW" and t[1] in stop_kws:
                break
            if self.match_op(";"):
                continue
            stmts.append(self.parse_stmt())
            self.match_op(";")
        return stmts

    def parse_stmt(self):
        t = self.peek()
        # Luau type / export type declarations
        if t[0] == "ID" and t[1] == "export" and self.peek(1)[0] == "ID" and self.peek(1)[1] == "type":
            self.next(); self.next()
            self._skip_type_alias()
            return ("nop",)
        if t[0] == "ID" and t[1] == "type" and self.peek(1)[0] == "ID":
            # Distinguish `type Name = ...` from `type(x)` call
            p2 = self.peek(2)
            if p2[0] == "OP" and p2[1] in ("=", "<"):
                self.next()
                self._skip_type_alias()
                return ("nop",)

        if self.match_kw("return"):
            if self.peek()[0] == "EOF" or (self.peek()[0] == "KW" and self.peek()[1] in ("end", "else", "elseif", "until")) or self.peek()[1] == ";":
                return ("return", [])
            return ("return", self.parse_expr_list())

        if self.match_kw("break"):
            return ("break",)
        if self.match_kw("continue"):
            return ("continue",)
        if self.match_kw("do"):
            body = self.parse_block({"end"})
            self.expect_kw("end")
            return ("do", body)
        if self.match_kw("while"):
            cond = self.parse_expr()
            self.expect_kw("do")
            body = self.parse_block({"end"})
            self.expect_kw("end")
            return ("while", cond, body)
        if self.match_kw("repeat"):
            body = self.parse_block({"until"})
            self.expect_kw("until")
            cond = self.parse_expr()
            return ("repeat", body, cond)
        if self.match_kw("if"):
            branches = []
            cond = self.parse_expr()
            self.expect_kw("then")
            body = self.parse_block({"elseif", "else", "end"})
            branches.append((cond, body))
            while self.match_kw("elseif"):
                cond = self.parse_expr()
                self.expect_kw("then")
                body = self.parse_block({"elseif", "else", "end"})
                branches.append((cond, body))
            else_body = None
            if self.match_kw("else"):
                else_body = self.parse_block({"end"})
            self.expect_kw("end")
            return ("if", branches, else_body)
        if self.match_kw("for"):
            first = self.next()
            if first[0] != "ID":
                raise _LuauError(f"Expected identifier in for loop at line {first[2]}")
            if self.match_op(":"):
                self._skip_type()
            if self.match_op("="):
                start = self.parse_expr()
                self.expect_op(",")
                stop = self.parse_expr()
                step = self.parse_expr() if self.match_op(",") else None
                self.expect_kw("do")
                body = self.parse_block({"end"})
                self.expect_kw("end")
                return ("for_num", first[1], start, stop, step, body)
            names = [first[1]]
            while self.match_op(","):
                nt = self.next()
                names.append(nt[1])
                if self.match_op(":"):
                    self._skip_type()
            self.expect_kw("in")
            iters = self.parse_expr_list()
            self.expect_kw("do")
            body = self.parse_block({"end"})
            self.expect_kw("end")
            return ("for_in", names, iters, body)
        if self.match_kw("function"):
            name_tok = self.next()
            if name_tok[0] != "ID":
                raise _LuauError(f"Expected function name at line {name_tok[2]}")
            parts = [name_tok[1]]
            while self.match_op("."):
                parts.append(self.next()[1])
            is_method = False
            if self.match_op(":"):
                is_method = True
                parts.append(self.next()[1])
            func_node = self.parse_func_body(is_method=is_method)
            return ("func_def", parts, func_node)
        if self.match_kw("local"):
            if self.match_kw("function"):
                name_tok = self.next()
                func_node = self.parse_func_body()
                return ("local_func", name_tok[1], func_node)
            if (
                self.peek()[0] == "ID" and self.peek()[1] == "type"
                and self.peek(1)[0] == "ID"
                and self.peek(2)[0] == "OP" and self.peek(2)[1] in ("=", "<")
            ):
                self.next()
                self._skip_type_alias()
                return ("nop",)
            names = []
            while True:
                nt = self.next()
                if nt[0] != "ID":
                    raise _LuauError(f"Expected local var name at line {nt[2]}")
                names.append(nt[1])
                if self.match_op(":"):
                    self._skip_type()
                if not self.match_op(","):
                    break
            exprs = self.parse_expr_list() if self.match_op("=") else []
            return ("local", names, exprs)

        # Assignment or function call
        expr = self.parse_suffixed_expr()
        if self.peek()[0] == "OP" and self.peek()[1] in (",", "="):
            targets = [expr]
            while self.match_op(","):
                targets.append(self.parse_suffixed_expr())
            self.expect_op("=")
            vals = self.parse_expr_list()
            return ("assign", targets, vals)
        comp = self.peek()
        if comp[0] == "OP" and comp[1] in ("+=", "-=", "*=", "/=", "//=", "%=", "^=", "..="):
            op = self.next()[1][:-1]
            val = self.parse_expr()
            return ("assign", [expr], [("bin", op, expr, val)])
        return ("expr_stmt", expr)

    def parse_func_body(self, is_method=False):
        if self.peek()[0] == "OP" and self.peek()[1] == "<":
            self._skip_balanced("<", ">")
        self.expect_op("(")
        params = ["self"] if is_method else []
        has_vararg = False
        while not (self.peek()[0] == "OP" and self.peek()[1] == ")"):
            if self.match_op("..."):
                has_vararg = True
                if self.match_op(":"):
                    self._skip_type()
                break
            nt = self.next()
            params.append(nt[1])
            if self.match_op(":"):
                self._skip_type()
            if not self.match_op(","):
                break
        self.expect_op(")")
        if self.match_op(":"):
            self._skip_type()
        body = self.parse_block({"end"})
        self.expect_kw("end")
        return ("func", params, has_vararg, body)

    def parse_expr_list(self):
        out = [self.parse_expr()]
        while self.match_op(","):
            out.append(self.parse_expr())
        return out

    def parse_expr(self):
        return self.parse_or()

    def parse_or(self):
        left = self.parse_and()
        while self.match_kw("or"):
            left = ("bin", "or", left, self.parse_and())
        return left

    def parse_and(self):
        left = self.parse_cmp()
        while self.match_kw("and"):
            left = ("bin", "and", left, self.parse_cmp())
        return left

    def parse_cmp(self):
        left = self.parse_concat()
        while self.peek()[0] == "OP" and self.peek()[1] in ("<", ">", "<=", ">=", "~=", "=="):
            op = self.next()[1]
            left = ("bin", op, left, self.parse_concat())
        return left

    def parse_concat(self):
        left = self.parse_add()
        if self.match_op(".."):
            left = ("bin", "..", left, self.parse_concat())
        return left

    def parse_add(self):
        left = self.parse_mul()
        while self.peek()[0] == "OP" and self.peek()[1] in ("+", "-"):
            op = self.next()[1]
            left = ("bin", op, left, self.parse_mul())
        return left

    def parse_mul(self):
        left = self.parse_unary()
        while self.peek()[0] == "OP" and self.peek()[1] in ("*", "/", "//", "%"):
            op = self.next()[1]
            left = ("bin", op, left, self.parse_unary())
        return left

    def parse_unary(self):
        if self.match_op("-"):
            return ("un", "-", self.parse_unary())
        if self.match_kw("not"):
            return ("un", "not", self.parse_unary())
        if self.match_op("#"):
            return ("un", "#", self.parse_unary())
        return self.parse_pow()

    def parse_pow(self):
        base = self.parse_cast()
        if self.match_op("^"):
            return ("bin", "^", base, self.parse_unary())
        return base

    def parse_cast(self):
        expr = self.parse_simple_expr()
        while self.match_op("::"):
            self._skip_type()
        return expr

    def parse_simple_expr(self):
        t = self.peek()
        if t[0] == "NUM":
            self.next()
            return ("lit", t[1])
        if t[0] == "STR":
            self.next()
            return ("lit", t[1])
        if t[0] == "KW":
            if t[1] == "nil":
                self.next(); return ("lit", None)
            if t[1] == "true":
                self.next(); return ("lit", True)
            if t[1] == "false":
                self.next(); return ("lit", False)
            if t[1] == "function":
                self.next(); return self.parse_func_body()
            if t[1] == "if":
                self.next()
                branches = []
                cond = self.parse_expr()
                self.expect_kw("then")
                val = self.parse_expr()
                branches.append((cond, val))
                while self.match_kw("elseif"):
                    cond = self.parse_expr()
                    self.expect_kw("then")
                    val = self.parse_expr()
                    branches.append((cond, val))
                self.expect_kw("else")
                else_val = self.parse_expr()
                return ("if_expr", branches, else_val)
        if t[0] == "OP" and t[1] == "...":
            self.next()
            return ("vararg",)
        if t[0] == "OP" and t[1] == "{":
            return self.parse_table()
        return self.parse_suffixed_expr()

    def parse_table(self):
        self.expect_op("{")
        fields = []
        while not (self.peek()[0] == "OP" and self.peek()[1] == "}"):
            if self.match_op("["):
                k = self.parse_expr()
                self.expect_op("]")
                self.expect_op("=")
                v = self.parse_expr()
                fields.append((k, v))
            elif self.peek()[0] == "ID" and self.peek(1)[0] == "OP" and self.peek(1)[1] == "=":
                k = self.next()[1]
                self.next()  # =
                v = self.parse_expr()
                fields.append((("lit", k), v))
            else:
                v = self.parse_expr()
                fields.append((None, v))
            if not (self.match_op(",") or self.match_op(";")):
                break
        self.expect_op("}")
        return ("table", fields)

    def parse_suffixed_expr(self):
        t = self.peek()
        if t[0] == "OP" and t[1] == "(":
            self.next()
            expr = self.parse_expr()
            self.expect_op(")")
        elif t[0] == "ID":
            self.next()
            expr = ("var", t[1])
        else:
            raise _LuauError(f"Unexpected token {t[1]!r} at line {t[2]}")

        while True:
            nt = self.peek()
            if nt[0] == "OP" and nt[1] == ".":
                self.next()
                field = self.next()[1]
                expr = ("index", expr, ("lit", field))
            elif nt[0] == "OP" and nt[1] == "[":
                self.next()
                key = self.parse_expr()
                self.expect_op("]")
                expr = ("index", expr, key)
            elif nt[0] == "OP" and nt[1] == ":":
                self.next()
                mname = self.next()[1]
                args = self._parse_call_args()
                expr = ("method_call", expr, mname, args)
            elif nt[0] == "OP" and nt[1] in ("(", "{"):
                args = self._parse_call_args()
                expr = ("call", expr, args)
            elif nt[0] == "STR":
                self.next()
                expr = ("call", expr, [("lit", nt[1])])
            else:
                break
        return expr

    def _parse_call_args(self):
        t = self.peek()
        if t[0] == "OP" and t[1] == "(":
            self.next()
            if self.peek()[0] == "OP" and self.peek()[1] == ")":
                self.next()
                return []
            args = self.parse_expr_list()
            self.expect_op(")")
            return args
        if t[0] == "OP" and t[1] == "{":
            return [self.parse_table()]
        if t[0] == "STR":
            self.next()
            return [("lit", t[1])]
        raise _LuauError(f"Expected call arguments at line {t[2]}")


class _LuauInterp:
    def __init__(self, max_steps=500000):
        self.steps = 0
        self.max_steps = max_steps
        self.globals = _Env()
        self._init_builtins()

    def _tick(self):
        self.steps += 1
        if self.steps > self.max_steps:
            raise _LuauError("Execution step limit exceeded")

    @staticmethod
    def _first(v):
        if isinstance(v, _Multi):
            return v.vals[0] if v.vals else None
        return v

    @staticmethod
    def _to_list(vals):
        out = []
        n = len(vals)
        for i, v in enumerate(vals):
            if isinstance(v, _Multi):
                if i == n - 1:
                    out.extend(v.vals)
                else:
                    out.append(v.vals[0] if v.vals else None)
            else:
                out.append(v)
        return out

    @staticmethod
    def _truthy(v):
        return v is not None and v is not False

    @staticmethod
    def _safe_div(a, b):
        if b == 0:
            if a == 0 or math.isnan(a):
                return float("nan")
            return float("inf") if a > 0 else float("-inf")
        return a / b

    @staticmethod
    def _safe_pow(a, b):
        try:
            x = float(a)
            y = float(b)
        except (TypeError, ValueError, OverflowError):
            return float("nan")
        if math.isnan(x) or math.isnan(y):
            return float("nan")
        if x == 0.0 and y < 0.0:
            return float("inf")
        if x < 0.0 and math.isfinite(y) and y != math.floor(y):
            return float("nan")
        try:
            res = x ** y
        except ZeroDivisionError:
            return float("inf") if x >= 0.0 else float("-inf")
        except OverflowError:
            return float("inf") if (x >= 0.0 or (math.isfinite(y) and int(y) % 2 == 0)) else float("-inf")
        except ValueError:
            return float("nan")
        if isinstance(res, complex):
            return float("nan")
        return float(res)

    @staticmethod
    def _safe_idiv(a, b):
        try:
            a = float(a)
            b = float(b)
            if not math.isfinite(a) or not math.isfinite(b):
                return float("nan")
            if b == 0.0:
                return float("nan") if a == 0.0 else (float("inf") if a > 0.0 else float("-inf"))
            q = a / b
            if not math.isfinite(q):
                return float("nan")
            return float(math.floor(q))
        except (ValueError, OverflowError, ZeroDivisionError):
            return float("nan")

    def _init_builtins(self):
        g = self.globals

        def _ipairs(t):
            def _iter(tbl, i):
                ni = int(i) + 1
                v = tbl.get(ni) if isinstance(tbl, _LuaTable) else None
                if v is None:
                    return None
                return _Multi([float(ni), v])
            return _Multi([_iter, t, 0.0])

        def _pairs(t):
            items = list(t.raw_items()) if isinstance(t, _LuaTable) else []
            state = [0]
            def _iter(tbl, _k):
                idx = state[0]
                if idx >= len(items):
                    return None
                state[0] = idx + 1
                return _Multi([items[idx][0], items[idx][1]])
            return _Multi([_iter, t, None])

        tbl_lib = _LuaTable()
        def _t_insert(t, *args):
            if not isinstance(t, _LuaTable) or not args:
                return None
            n = t.length()
            if len(args) == 1:
                t.set(n + 1, args[0])
            else:
                pos = int(args[0])
                val = args[1]
                for k in range(n, pos - 1, -1):
                    t.set(k + 1, t.get(k))
                t.set(pos, val)
            return None

        def _t_remove(t, pos=None):
            if not isinstance(t, _LuaTable):
                return None
            n = t.length()
            if n == 0:
                return None
            p = n if pos is None else int(pos)
            val = t.get(p)
            for k in range(p, n):
                t.set(k, t.get(k + 1))
            t.set(n, None)
            return val

        def _t_concat(t, sep="", i=1, j=None):
            if not isinstance(t, _LuaTable):
                return ""
            end = t.length() if j is None else int(j)
            return str(sep).join(str(t.get(k)) for k in range(int(i), end + 1))

        def _t_clone(t):
            nt = _LuaTable()
            if isinstance(t, _LuaTable):
                nt.d = dict(t.d)
            return nt

        tbl_lib.set("insert", _t_insert)
        tbl_lib.set("remove", _t_remove)
        tbl_lib.set("concat", _t_concat)
        tbl_lib.set("clone", _t_clone)
        tbl_lib.set("unpack", lambda t, i=1, j=None: _Multi([
            t.get(k) for k in range(int(i), (t.length() if j is None else int(j)) + 1)
        ]) if isinstance(t, _LuaTable) else None)

        str_lib = _LuaTable()
        def _s_find(s, pat, init=1, plain=False):
            ss = str(s)
            pp = str(pat)
            st = max(0, int(init) - 1) if init is not None else 0
            idx = ss.find(pp, st)
            if idx == -1:
                return None
            return _Multi([float(idx + 1), float(idx + len(pp))])

        str_lib.set("find", _s_find)
        str_lib.set("sub", lambda s, i, j=None: str(s)[(int(i) - 1 if int(i) > 0 else int(i)):(None if j is None else (int(j) if int(j) >= 0 else len(str(s)) + int(j) + 1))])
        str_lib.set("len", lambda s: float(len(str(s))))
        str_lib.set("lower", lambda s: str(s).lower())
        str_lib.set("upper", lambda s: str(s).upper())
        str_lib.set("format", lambda fmt, *a: str(fmt) % tuple(a))

        math_lib = _LuaTable()
        def _safe_float(v):
            try:
                return float(v)
            except (TypeError, ValueError, OverflowError):
                return float("nan")
        def _safe_sqrt(x):
            x = _safe_float(x)
            if x < 0.0 or math.isnan(x):
                return float("nan")
            try:
                return math.sqrt(x)
            except (ValueError, OverflowError):
                return float("nan")
        def _safe_log(x, base=None):
            x = _safe_float(x)
            if x < 0.0 or math.isnan(x):
                return float("nan")
            if x == 0.0:
                if base is None:
                    return float("-inf")
                b = _safe_float(base)
                if math.isnan(b) or b <= 0.0 or b == 1.0:
                    return float("nan")
                return float("-inf") if b > 1.0 else float("inf")
            if base is None:
                try:
                    return math.log(x)
                except (ValueError, ZeroDivisionError, OverflowError):
                    return float("nan")
            b = _safe_float(base)
            if math.isnan(b) or b <= 0.0:
                return float("nan")
            if b == 1.0:
                if x == 1.0:
                    return float("nan")
                return float("inf") if x > 1.0 else float("-inf")
            try:
                return math.log(x, b)
            except (ValueError, ZeroDivisionError, OverflowError):
                return float("nan")
        def _safe_log10(x):
            x = _safe_float(x)
            if x < 0.0 or math.isnan(x):
                return float("nan")
            if x == 0.0:
                return float("-inf")
            try:
                return math.log10(x)
            except (ValueError, OverflowError):
                return float("nan")
        def _safe_asin(x):
            x = _safe_float(x)
            if math.isnan(x) or abs(x) > 1.0:
                return float("nan")
            try:
                return math.asin(x)
            except (ValueError, OverflowError):
                return float("nan")
        def _safe_acos(x):
            x = _safe_float(x)
            if math.isnan(x) or abs(x) > 1.0:
                return float("nan")
            try:
                return math.acos(x)
            except (ValueError, OverflowError):
                return float("nan")
        def _safe_exp(x):
            x = _safe_float(x)
            if math.isnan(x):
                return float("nan")
            if x >= 709.78:
                return float("inf")
            try:
                return math.exp(x)
            except OverflowError:
                return float("inf")
            except ValueError:
                return float("nan")
        def _safe_fmod(x, y):
            a = _safe_float(x)
            b = _safe_float(y)
            if math.isnan(a) or math.isnan(b) or b == 0.0 or math.isinf(a):
                return float("nan")
            try:
                return math.fmod(a, b)
            except (ValueError, ZeroDivisionError):
                return float("nan")

        math_lib.set("abs", lambda x: abs(_safe_float(x)))
        math_lib.set("sqrt", _safe_sqrt)
        math_lib.set("log", _safe_log)
        math_lib.set("log10", _safe_log10)
        math_lib.set("asin", _safe_asin)
        math_lib.set("acos", _safe_acos)
        math_lib.set("atan", lambda x: math.atan(_safe_float(x)))
        math_lib.set("atan2", lambda y, x: math.atan2(_safe_float(y), _safe_float(x)))
        math_lib.set("sin", lambda x: (lambda v: math.sin(v) if math.isfinite(v) else float("nan"))(_safe_float(x)))
        math_lib.set("cos", lambda x: (lambda v: math.cos(v) if math.isfinite(v) else float("nan"))(_safe_float(x)))
        math_lib.set("tan", lambda x: (lambda v: math.tan(v) if math.isfinite(v) else float("nan"))(_safe_float(x)))
        math_lib.set("deg", lambda x: math.degrees(_safe_float(x)))
        math_lib.set("rad", lambda x: math.radians(_safe_float(x)))
        math_lib.set("floor", lambda x: float(math.floor(_safe_float(x))) if math.isfinite(_safe_float(x)) else _safe_float(x))
        math_lib.set("ceil", lambda x: float(math.ceil(_safe_float(x))) if math.isfinite(_safe_float(x)) else _safe_float(x))
        math_lib.set("exp", _safe_exp)
        math_lib.set("fmod", _safe_fmod)
        math_lib.set("min", lambda *a: min(_safe_float(x) for x in a))
        math_lib.set("max", lambda *a: max(_safe_float(x) for x in a))
        math_lib.set("pow", self._safe_pow)
        math_lib.set("clamp", lambda x, lo, hi: max(_safe_float(lo), min(_safe_float(hi), _safe_float(x))))
        math_lib.set("pi", math.pi)
        math_lib.set("huge", float("inf"))

        def _type(v):
            if v is None: return "nil"
            if isinstance(v, bool): return "boolean"
            if isinstance(v, (int, float)): return "number"
            if isinstance(v, str): return "string"
            if isinstance(v, _LuaTable): return "table"
            if isinstance(v, _LuaFunc) or callable(v): return "function"
            return "userdata"

        def _tonumber(v):
            try:
                return float(v)
            except (ValueError, TypeError):
                return None

        g.define("ipairs", _ipairs)
        g.define("pairs", _pairs)
        g.define("table", tbl_lib)
        g.define("string", str_lib)
        g.define("math", math_lib)
        g.define("type", _type)
        g.define("typeof", _type)
        g.define("tostring", lambda v: "nil" if v is None else ("true" if v is True else ("false" if v is False else str(v))))
        g.define("tonumber", _tonumber)
        g.define("print", lambda *a: None)
        g.define("assert", lambda c, msg="assertion failed": c if self._truthy(c) else (_ for _ in ()).throw(_LuauError(str(msg))))
        g.define("error", lambda msg="error": (_ for _ in ()).throw(_LuauError(str(msg))))
        g.define("unpack", tbl_lib.get("unpack"))
        g.define("select", lambda idx, *a: float(len(a)) if idx == "#" else _Multi(list(a[int(idx) - 1:])))
        g.define("setmetatable", lambda t, _m: t)
        g.define("getmetatable", lambda _t: None)
        g.define("rawget", lambda t, k: t.get(k) if isinstance(t, _LuaTable) else None)
        g.define("rawset", lambda t, k, v: t.set(k, v) if isinstance(t, _LuaTable) else None)

    def run(self, stmts):
        try:
            self._exec_block(stmts, self.globals)
        except _ReturnSig as r:
            return r.vals[0] if r.vals else None
        return None

    def _call(self, fn, raw_args):
        self._tick()
        args = self._to_list(raw_args)
        if isinstance(fn, _LuaFunc):
            fenv = _Env(fn.env)
            for idx, p in enumerate(fn.params):
                fenv.define(p, args[idx] if idx < len(args) else None)
            if fn.has_vararg:
                fenv.define("...", _Multi(args[len(fn.params):]))
            try:
                self._exec_block(fn.body, fenv)
            except _ReturnSig as r:
                return _Multi(r.vals) if len(r.vals) != 1 else r.vals[0]
            return None
        if callable(fn):
            return fn(*args)
        raise _LuauError(f"Attempt to call non-function value: {fn!r}")

    def _exec_block(self, stmts, env):
        for st in stmts:
            self._tick()
            kind = st[0]
            if kind == "nop":
                continue
            elif kind == "local":
                _, names, exprs = st
                vals = self._to_list([self._eval(e, env) for e in exprs])
                for i, nm in enumerate(names):
                    env.define(nm, vals[i] if i < len(vals) else None)
            elif kind == "local_func":
                _, nm, fnode = st
                env.define(nm, _LuaFunc(fnode[1], fnode[2], fnode[3], env))
            elif kind == "func_def":
                _, parts, fnode = st
                fn = _LuaFunc(fnode[1], fnode[2], fnode[3], env)
                if len(parts) == 1:
                    env.set(parts[0], fn)
                else:
                    obj = env.get(parts[0])
                    for p in parts[1:-1]:
                        if isinstance(obj, _LuaTable):
                            obj = obj.get(p)
                    if isinstance(obj, _LuaTable):
                        obj.set(parts[-1], fn)
            elif kind == "assign":
                _, targets, exprs = st
                vals = self._to_list([self._eval(e, env) for e in exprs])
                for i, tgt in enumerate(targets):
                    v = vals[i] if i < len(vals) else None
                    if tgt[0] == "var":
                        env.set(tgt[1], v)
                    elif tgt[0] == "index":
                        tbl = self._first(self._eval(tgt[1], env))
                        k = self._first(self._eval(tgt[2], env))
                        if isinstance(tbl, _LuaTable):
                            tbl.set(k, v)
            elif kind == "expr_stmt":
                self._eval(st[1], env)
            elif kind == "return":
                vals = self._to_list([self._eval(e, env) for e in st[1]])
                raise _ReturnSig(vals)
            elif kind == "break":
                raise _BreakSig()
            elif kind == "continue":
                raise _ContinueSig()
            elif kind == "do":
                self._exec_block(st[1], _Env(env))
            elif kind == "if":
                _, branches, else_body = st
                matched = False
                for cond, body in branches:
                    if self._truthy(self._first(self._eval(cond, env))):
                        self._exec_block(body, _Env(env))
                        matched = True
                        break
                if not matched and else_body is not None:
                    self._exec_block(else_body, _Env(env))
            elif kind == "while":
                _, cond, body = st
                while self._truthy(self._first(self._eval(cond, env))):
                    self._tick()
                    try:
                        self._exec_block(body, _Env(env))
                    except _ContinueSig:
                        continue
                    except _BreakSig:
                        break
            elif kind == "repeat":
                _, body, cond = st
                while True:
                    self._tick()
                    benv = _Env(env)
                    try:
                        self._exec_block(body, benv)
                    except _ContinueSig:
                        pass
                    except _BreakSig:
                        break
                    if self._truthy(self._first(self._eval(cond, benv))):
                        break
            elif kind == "for_num":
                _, nm, start_e, stop_e, step_e, body = st
                i = float(self._first(self._eval(start_e, env)))
                stop = float(self._first(self._eval(stop_e, env)))
                step = 1.0 if step_e is None else float(self._first(self._eval(step_e, env)))
                if step == 0.0:
                    raise _LuauError("for loop step is zero")
                while (i <= stop) if step > 0 else (i >= stop):
                    self._tick()
                    benv = _Env(env)
                    benv.define(nm, i)
                    try:
                        self._exec_block(body, benv)
                    except _ContinueSig:
                        pass
                    except _BreakSig:
                        break
                    i += step
            elif kind == "for_in":
                _, names, iter_es, body = st
                iv = self._to_list([self._eval(e, env) for e in iter_es])
                fn = iv[0] if len(iv) > 0 else None
                state = iv[1] if len(iv) > 1 else None
                ctrl = iv[2] if len(iv) > 2 else None
                while True:
                    self._tick()
                    res = self._call(fn, [state, ctrl])
                    rlist = res.vals if isinstance(res, _Multi) else [res]
                    if not rlist or rlist[0] is None:
                        break
                    ctrl = rlist[0]
                    benv = _Env(env)
                    for idx, nm in enumerate(names):
                        benv.define(nm, rlist[idx] if idx < len(rlist) else None)
                    try:
                        self._exec_block(body, benv)
                    except _ContinueSig:
                        continue
                    except _BreakSig:
                        break

    def _eval(self, node, env):
        self._tick()
        kind = node[0]
        if kind == "lit":
            return node[1]
        if kind == "var":
            return env.get(node[1])
        if kind == "vararg":
            return env.get("...")
        if kind == "func":
            return _LuaFunc(node[1], node[2], node[3], env)
        if kind == "if_expr":
            _, branches, else_val = node
            for cond, val in branches:
                if self._truthy(self._first(self._eval(cond, env))):
                    return self._eval(val, env)
            return self._eval(else_val, env)
        if kind == "table":
            t = _LuaTable()
            arr_i = 1
            fields = node[1]
            nf = len(fields)
            for idx, (ke, ve) in enumerate(fields):
                if ke is None:
                    v = self._eval(ve, env)
                    if idx == nf - 1 and isinstance(v, _Multi):
                        for item in v.vals:
                            t.set(arr_i, item)
                            arr_i += 1
                    else:
                        t.set(arr_i, self._first(v))
                        arr_i += 1
                else:
                    k = self._first(self._eval(ke, env))
                    v = self._first(self._eval(ve, env))
                    t.set(k, v)
            return t
        if kind == "index":
            tbl = self._first(self._eval(node[1], env))
            k = self._first(self._eval(node[2], env))
            if isinstance(tbl, _LuaTable):
                return tbl.get(k)
            if isinstance(tbl, str):
                slib = self.globals.get("string")
                return slib.get(k)
            return None
        if kind == "call":
            fn = self._first(self._eval(node[1], env))
            args = [self._eval(a, env) for a in node[2]]
            return self._call(fn, args)
        if kind == "method_call":
            obj = self._first(self._eval(node[1], env))
            mname = node[2]
            if isinstance(obj, _LuaTable):
                fn = obj.get(mname)
            elif isinstance(obj, str):
                fn = self.globals.get("string").get(mname)
            else:
                fn = None
            args = [obj] + [self._eval(a, env) for a in node[3]]
            return self._call(fn, args)
        if kind == "un":
            op = node[1]
            v = self._first(self._eval(node[2], env))
            if op == "-":
                return -float(v)
            if op == "not":
                return not self._truthy(v)
            if op == "#":
                if isinstance(v, _LuaTable):
                    return float(v.length())
                if isinstance(v, str):
                    return float(len(v))
                return 0.0
        if kind == "bin":
            op = node[1]
            if op == "and":
                lv = self._first(self._eval(node[2], env))
                return lv if not self._truthy(lv) else self._eval(node[3], env)
            if op == "or":
                lv = self._first(self._eval(node[2], env))
                return lv if self._truthy(lv) else self._eval(node[3], env)
            lv = self._first(self._eval(node[2], env))
            rv = self._first(self._eval(node[3], env))
            if op == "+": return float(lv) + float(rv)
            if op == "-": return float(lv) - float(rv)
            if op == "*": return float(lv) * float(rv)
            if op == "/": return self._safe_div(float(lv), float(rv))
            if op == "//": return self._safe_idiv(float(lv), float(rv))
            if op == "%":
                try:
                    a = float(lv)
                    b = float(rv)
                    if b == 0.0 or not math.isfinite(a) or not math.isfinite(b):
                        return float("nan")
                    q = a / b
                    if not math.isfinite(q):
                        return float("nan")
                    return a - math.floor(q) * b
                except (ValueError, OverflowError, ZeroDivisionError):
                    return float("nan")
            if op == "^": return self._safe_pow(lv, rv)
            if op == "..": return str(lv) + str(rv)
            if op == "==":
                if type(lv) is bool or type(rv) is bool:
                    return lv is rv
                return lv == rv
            if op == "~=":
                if type(lv) is bool or type(rv) is bool:
                    return lv is not rv
                return lv != rv
            if op == "<": return lv < rv
            if op == ">": return lv > rv
            if op == "<=": return lv <= rv
            if op == ">=": return lv >= rv
        raise _LuauError(f"Unknown AST node: {kind}")


# =============================================================================
# Luau Block Pack Auditor
# =============================================================================

def _euler_deg_mat(rx, ry, rz):
    """Build 3x3 rotation matrix from Euler angles (degrees) XYZ."""
    ax, ay, az = math.radians(rx), math.radians(ry), math.radians(rz)
    cx, sx = math.cos(ax), math.sin(ax)
    cy, sy = math.cos(ay), math.sin(ay)
    cz, sz = math.cos(az), math.sin(az)
    # R = Rz * Ry * Rx
    return (
        cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx,
        sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx,
        -sy,     cy * sx,                cy * cx,
    )


def _rot_vec(m, x, y, z):
    return (
        m[0] * x + m[1] * y + m[2] * z,
        m[3] * x + m[4] * y + m[5] * z,
        m[6] * x + m[7] * y + m[8] * z,
    )


def _extract_vec3(t, default=None):
    if isinstance(t, _LuaTable):
        x, y, z = t.get(1), t.get(2), t.get(3)
        if x is not None and y is not None and z is not None:
            try:
                return (float(x), float(y), float(z))
            except (TypeError, ValueError):
                return None
    return default


def _block_faces(px, py, pz, sx, sy, sz, rx, ry, rz):
    """Return 6 oriented faces: each is (center, normal, u_axis, v_axis, [4 corners])."""
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    m = _euler_deg_mat(rx, ry, rz)
    ux, uy, uz = _rot_vec(m, 1.0, 0.0, 0.0)
    vx, vy, vz = _rot_vec(m, 0.0, 1.0, 0.0)
    wx, wy, wz = _rot_vec(m, 0.0, 0.0, 1.0)
    axes = (
        ((ux, uy, uz), hx, (vx, vy, vz), hy, (wx, wy, wz), hz),
        ((vx, vy, vz), hy, (ux, uy, uz), hx, (wx, wy, wz), hz),
        ((wx, wy, wz), hz, (ux, uy, uz), hx, (vx, vy, vz), hy),
    )
    faces = []
    for n, hn, a, ha, b, hb in axes:
        for sign in (1.0, -1.0):
            nx, ny, nz = n[0] * sign, n[1] * sign, n[2] * sign
            fcx = px + nx * hn
            fcy = py + ny * hn
            fcz = pz + nz * hn
            ax, ay, az = a[0] * ha, a[1] * ha, a[2] * ha
            bx, by, bz = b[0] * hb, b[1] * hb, b[2] * hb
            corners = (
                (fcx - ax - bx, fcy - ay - by, fcz - az - bz),
                (fcx + ax - bx, fcy + ay - by, fcz + az - bz),
                (fcx + ax + bx, fcy + ay + by, fcz + az + bz),
                (fcx - ax + bx, fcy - ay + by, fcz - az + bz),
            )
            faces.append(((fcx, fcy, fcz), (nx, ny, nz), a, b, corners))
    return faces


def _iter_presets(ret_val):
    """Yield (preset_id, preset_table) from array-keyed or dict-keyed table."""
    if not isinstance(ret_val, _LuaTable):
        return
    for k, v in ret_val.raw_items():
        if isinstance(v, _LuaTable):
            parts = v.get("parts")
            if isinstance(parts, _LuaTable):
                pid = v.get("id")
                yield (str(pid) if pid is not None else str(k)), v


def audit_blocks_dir(blocks_dir, eps):
    result = {
        "scanned": True,
        "dir": blocks_dir,
        "files": 0,
        "presets": 0,
        "parts": 0,
        "zfight_count": 0,
        "oob_bounds_count": 0,
        "non_positive_size_count": 0,
        "nan_inf_count": 0,
        "parse_error_count": 0,
        "zfights": [],
        "oob_bounds": [],
        "non_positive_sizes": [],
        "nan_infs": [],
        "parse_errors": [],
    }
    if not os.path.isdir(blocks_dir):
        result["parse_error_count"] += 1
        result["parse_errors"].append({"file": blocks_dir, "error": "Blocks directory missing or not a directory"})
        return result

    luau_files = []
    for root, _, files in os.walk(blocks_dir):
        for fn in sorted(files):
            if fn.lower().endswith(".luau"):
                luau_files.append(os.path.join(root, fn))
    luau_files.sort()

    for path in luau_files:
        result["files"] += 1
        rel = os.path.relpath(path, blocks_dir)
        try:
            with open(path, "r", encoding="utf-8") as f:
                src = f.read()
        except OSError as e:
            result["parse_error_count"] += 1
            result["parse_errors"].append({"file": rel, "error": f"I/O error: {e}"})
            continue

        try:
            toks = _tokenize_luau(src)
            ast = _LuauParser(toks).parse()
            interp = _LuauInterp()
            ret = interp.run(ast)
        except Exception as e:
            result["parse_error_count"] += 1
            result["parse_errors"].append({"file": rel, "error": str(e)})
            continue

        for preset_id, preset_tbl in _iter_presets(ret):
            result["presets"] += 1
            parts_tbl = preset_tbl.get("parts")
            part_faces = []  # list of (part_idx, faces)
            for p_key, part in parts_tbl.raw_items():
                if not isinstance(part, _LuaTable):
                    continue
                result["parts"] += 1
                pos = _extract_vec3(part.get("p") or part.get("pos") or part.get("position"))
                raw_s = part.get("s")
                size_src = part.get("sz") or part.get("size") or (raw_s if isinstance(raw_s, _LuaTable) else None)
                size = _extract_vec3(size_src)
                rot = _extract_vec3(part.get("r") or part.get("rot") or part.get("rotation"), default=(0.0, 0.0, 0.0))
                shape = (
                    part.get("shape")
                    or part.get("type")
                    or part.get("class")
                    or part.get("className")
                    or part.get("kind")
                    or part.get("partType")
                    or part.get("primitive")
                    or part.get("form")
                    or (raw_s if isinstance(raw_s, str) else None)
                    or "Block"
                )

                if pos is None or size is None or rot is None:
                    result["parse_error_count"] += 1
                    result["parse_errors"].append({
                        "file": rel, "preset": preset_id, "part": p_key,
                        "error": "Missing or invalid part position/size/rotation",
                    })
                    continue

                px, py, pz = pos
                sx, sy, sz = size
                rx, ry, rz = rot

                # Non-finite check on position, size, and rotation
                if not all(math.isfinite(v) for v in (px, py, pz, sx, sy, sz, rx, ry, rz)):
                    result["nan_inf_count"] += 1
                    result["nan_infs"].append({
                        "file": rel, "preset": preset_id, "part": p_key,
                        "reason": "Non-finite value (nan/inf) in part position, size, or rotation",
                    })
                    continue

                # Independent out-of-bounds check
                if abs(px) > 40.0 or abs(pz) > 40.0 or py < -18.0 or py > 56.0:
                    result["oob_bounds_count"] += 1
                    result["oob_bounds"].append({
                        "file": rel, "preset": preset_id, "part": p_key,
                        "position": [px, py, pz],
                        "reason": "Part out of bounds (oob/bounds): |px|>40, |pz|>40, py<-18, or py>56",
                    })

                # Independent non-positive size check
                if sx <= 0.0 or sy <= 0.0 or sz <= 0.0:
                    result["non_positive_size_count"] += 1
                    result["non_positive_sizes"].append({
                        "file": rel, "preset": preset_id, "part": p_key,
                        "size": [sx, sy, sz],
                        "reason": "Part has non-positive size (non_positive/size): sx<=0, sy<=0, or sz<=0",
                    })
                    continue

                if str(shape).lower() == "block":
                    faces = _block_faces(px, py, pz, sx, sy, sz, rx, ry, rz)
                    part_faces.append((p_key, faces))

            # Check coplanar overlapping faces between DIFFERENT Block parts
            npf = len(part_faces)
            for i in range(npf):
                pk_a, faces_a = part_faces[i]
                for j in range(i + 1, npf):
                    pk_b, faces_b = part_faces[j]
                    for fc_a, n_a, u_a, v_a, cr_a in faces_a:
                        ax, ay, az = fc_a
                        nax, nay, naz = n_a
                        uax, uay, uaz = u_a
                        vax, vay, vaz = v_a
                        for fc_b, n_b, _u_b, _v_b, cr_b in faces_b:
                            dot_n = nax * n_b[0] + nay * n_b[1] + naz * n_b[2]
                            if dot_n < _COS_TOL:
                                continue
                            # Project both quads onto face A's (u, v) plane
                            p1 = [
                                ((c[0] - ax) * uax + (c[1] - ay) * uay + (c[2] - az) * uaz,
                                 (c[0] - ax) * vax + (c[1] - ay) * vay + (c[2] - az) * vaz)
                                for c in cr_a
                            ]
                            p2 = [
                                ((c[0] - ax) * uax + (c[1] - ay) * uay + (c[2] - az) * uaz,
                                 (c[0] - ax) * vax + (c[1] - ay) * vay + (c[2] - az) * vaz)
                                for c in cr_b
                            ]
                            ov = _clip_convex_2d(p1, p2)
                            if len(ov) < 3:
                                continue
                            area = _poly_area_2d(ov)
                            if area <= _BLOCK_OVERLAP_EPS:
                                continue
                            # Exact overlap-region plane separation along n_a (handles slight tilt crossings)
                            nbx, nby, nbz = n_b
                            d0 = (fc_b[0] - ax) * nbx + (fc_b[1] - ay) * nby + (fc_b[2] - az) * nbz
                            sep_tol = eps * 1.0001
                            has_pos = False
                            has_neg = False
                            min_abs_sep = float("inf")
                            for pu, pv in ov:
                                rx = pu * uax + pv * vax
                                ry = pu * uay + pv * vay
                                rz = pu * uaz + pv * vaz
                                s = (d0 - (rx * nbx + ry * nby + rz * nbz)) / dot_n
                                asep = abs(s)
                                if asep < min_abs_sep:
                                    min_abs_sep = asep
                                if s > 0.0:
                                    has_pos = True
                                elif s < 0.0:
                                    has_neg = True
                            if min_abs_sep <= sep_tol or (has_pos and has_neg):
                                result["zfight_count"] += 1
                                if len(result["zfights"]) < 200:
                                    result["zfights"].append({
                                        "file": rel,
                                        "preset": preset_id,
                                        "part_a": pk_a,
                                        "part_b": pk_b,
                                        "overlap_area": area,
                                    })

    return result


# =============================================================================
# CLI & Main Entrypoint
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="GLB 3D mesh & Luau block-pack auditor")
    parser.add_argument("--glb-dir", default=None, help="Directory containing .glb files")
    parser.add_argument("--blocks-dir", default=None, help="Directory containing .luau block packs")
    parser.add_argument("--eps", type=float, default=1e-3, help="Coplanarity epsilon (default: 1e-3)")
    parser.add_argument("--json", action="store_true", help="Output structured JSON")
    parser.add_argument("--strict", action="store_true", help="Exit 1 if any defect is found")
    parser.add_argument("--skip-glb", action="store_true", help="Skip GLB audit")
    parser.add_argument("--skip-blocks", action="store_true", help="Skip Luau block audit")
    args = parser.parse_args()

    if not math.isfinite(args.eps) or args.eps < 0.0:
        err_msg = f"Invalid --eps value: {args.eps} (must be finite and >= 0)"
        if args.json:
            payload = {
                "ok": False,
                "strict": args.strict,
                "eps": args.eps if math.isfinite(args.eps) else None,
                "error": err_msg,
                "defect_count": 1,
            }
            sys.stdout.write(json.dumps(payload, indent=2) + "\n")
        else:
            sys.stderr.write(err_msg + "\n")
        sys.exit(1)

    glb_res = {"scanned": False, "zfight_count": 0, "degenerate_count": 0, "nan_inf_count": 0, "cycle_count": 0, "parse_error_count": 0}
    blk_res = {"scanned": False, "zfight_count": 0, "oob_bounds_count": 0, "non_positive_size_count": 0, "nan_inf_count": 0, "parse_error_count": 0}

    if not args.skip_glb and args.glb_dir is not None:
        glb_res = audit_glb_dir(args.glb_dir, args.eps)
    if not args.skip_blocks and args.blocks_dir is not None:
        blk_res = audit_blocks_dir(args.blocks_dir, args.eps)

    defect_count = (
        glb_res["zfight_count"]
        + glb_res["degenerate_count"]
        + glb_res["nan_inf_count"]
        + glb_res["cycle_count"]
        + glb_res["parse_error_count"]
        + blk_res["zfight_count"]
        + blk_res["oob_bounds_count"]
        + blk_res["non_positive_size_count"]
        + blk_res["nan_inf_count"]
        + blk_res["parse_error_count"]
    )
    ok = defect_count == 0

    payload = {
        "ok": ok,
        "strict": args.strict,
        "eps": args.eps,
        "defect_count": defect_count,
        "glb": glb_res,
        "blocks": blk_res,
    }

    if args.json:
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
    else:
        print(f"Audit {'OK' if ok else 'FAILED'} (defects={defect_count}, eps={args.eps})")
        if glb_res["scanned"]:
            print(
                f"  GLB: files={glb_res['files']} scenes={glb_res['scenes']} tris={glb_res['triangles']} "
                f"zfight={glb_res['zfight_count']} degen={glb_res['degenerate_count']} "
                f"nan_inf={glb_res['nan_inf_count']} cycles={glb_res['cycle_count']} "
                f"errors={glb_res['parse_error_count']}"
            )
        if blk_res["scanned"]:
            print(
                f"  Blocks: files={blk_res['files']} presets={blk_res['presets']} parts={blk_res['parts']} "
                f"zfight={blk_res['zfight_count']} oob_bounds={blk_res['oob_bounds_count']} "
                f"non_positive_size={blk_res['non_positive_size_count']} "
                f"nan_inf={blk_res['nan_inf_count']} errors={blk_res['parse_error_count']}"
            )

    if args.strict and not ok:
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
