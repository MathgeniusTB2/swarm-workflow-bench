#!/usr/bin/env python3
"""Locked Deterministic Eval Harness v3 for `v3_blender_hub_world`.

100% pure Python 3 stdlib (includes pure-stdlib PNG reader — zero PIL dependency!).
Runs headless Blender on a multi-building 60m x 60m Mountain Tycoon Hub World,
exports `hub_world.glb` + 6 >=640x640 renders, and verifies:
  - Valid GLB 2.0 export & execution <= 240s (1.0 pt)
  - Zero NaN/Inf & zero degenerate tris (1.0 pt)
  - Zero coplanar Z-fighting across 35k..140k tris via spatial grid (1.5 pts)
  - Triangle budget (35k..140k), bounds & all 4 tall landmark zones populated (1.0 pt)
  - 12/12 exact floor upgrade pads walkable & clear headroom (1.5 pts)
  - Continuous 2.5D walkable nav-graph from Spawn (0, -6) to all 12 pads (1.5 pts)
  - Connected-component grounding [zero floating islands] (1.0 pt)
  - All 6 >=640x640 renders valid, non-blank, high contrast/edges, distinct (1.5 pts)
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from collections import deque
from pathlib import Path

REQUIRED_RENDERS = [
    "aerial_hero.png",
    "top_down_plan.png",
    "plaza_eye_level.png",
    "foundry_closeup.png",
    "vault_bridge_closeup.png",
    "profile_elev.png",
]

SPAWN_XY = (0.0, -6.0)

LANDMARK_ZONES = [
    ("Summit_Astrolabe", 0.0, 2.0, 8.0, 14.0),
    ("Bio_Foundry_NW", -16.0, 12.0, 9.0, 5.0),
    ("Obsidian_Armory_NE", 16.0, 12.0, 9.0, 5.0),
    ("Crystal_Vault_S", 0.0, -17.0, 9.0, 5.0),
]

BUTTON_ZONES = [
    ("Astro_Beam", -4.0, -0.5),
    ("Astro_Ascend", 4.0, -0.5),
    ("Astro_Relic", 0.0, 6.5),
    ("Bio_Vat", -19.5, 9.0),
    ("Bio_Pipe", -12.5, 9.0),
    ("Bio_Core", -16.0, 16.0),
    ("Armory_Cannon", 12.5, 9.0),
    ("Armory_Forge", 19.5, 9.0),
    ("Armory_Gate", 16.0, 16.0),
    ("Vault_Shard", -4.0, -14.5),
    ("Vault_Press", 4.0, -14.5),
    ("Vault_Crown", 0.0, -20.5),
]


# --- Pure-stdlib PNG decoder (zero PIL dependency!) ---
def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def _read_png_rgb_downsampled(path: Path, step: int = 8) -> tuple[int, int, list[tuple[int, int, int]]]:
    raw = path.read_bytes()
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Invalid PNG signature")
    off = 8
    w = h = bit_depth = color_type = 0
    idat = bytearray()
    while off + 8 <= len(raw):
        clen, ctype = struct.unpack_from(">I4s", raw, off)
        off += 8
        cdata = raw[off:off + clen]
        off += clen + 4
        if ctype == b"IHDR":
            w, h, bit_depth, color_type, comp, filt, interlace = struct.unpack(">IIBBBBB", cdata)
            if bit_depth != 8 or interlace != 0 or color_type not in (2, 6):
                raise ValueError(f"Unsupported PNG format depth={bit_depth} ct={color_type} interlace={interlace}")
        elif ctype == b"IDAT":
            idat.extend(cdata)
        elif ctype == b"IEND":
            break
    if w <= 0 or h <= 0 or not idat:
        raise ValueError("Incomplete PNG")
    bpp = 3 if color_type == 2 else 4
    stride = w * bpp
    decomp = zlib.decompress(bytes(idat))
    if len(decomp) < h * (stride + 1):
        raise ValueError("Truncated PNG scanlines")

    prev = bytearray(stride)
    samples: list[tuple[int, int, int]] = []
    pos = 0
    for y in range(h):
        ftype = decomp[pos]
        pos += 1
        row = bytearray(decomp[pos:pos + stride])
        pos += stride
        if ftype == 1:
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 255
        elif ftype == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 255
        elif ftype == 3:
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((a + prev[i]) >> 1)) & 255
        elif ftype == 4:
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + _paeth(a, b, c)) & 255
        if y % step == 0:
            for x in range(0, w, step):
                i = x * bpp
                samples.append((row[i], row[i + 1], row[i + 2]))
        prev = row
    return w, h, samples


def _check_renders(rdir: Path) -> tuple[float, dict]:
    details = {}
    sigs: list[list[float]] = []
    good = 0
    rich_bonus = 0.0
    for fn in REQUIRED_RENDERS:
        p = rdir / fn
        if not p.exists():
            details[fn] = {"ok": False, "reason": "missing"}
            continue
        try:
            w, h, px = _read_png_rgb_downsampled(p, step=8)
            if w < 640 or h < 640 or not px:
                details[fn] = {"ok": False, "w": w, "h": h, "reason": "too_small"}
                continue
            lums = [0.299 * r + 0.587 * g + 0.114 * b for r, g, b in px]
            mean_l = sum(lums) / len(lums)
            std_l = math.sqrt(sum((v - mean_l) ** 2 for v in lums) / len(lums))
            # Edge energy along sampled grid rows
            gw = (w + 7) // 8
            gh = (h + 7) // 8
            edges = []
            for yy in range(gh - 1):
                base = yy * gw
                for xx in range(gw - 1):
                    v0 = lums[base + xx]
                    edges.append(abs(v0 - lums[base + xx + 1]) + abs(v0 - lums[base + gw + xx]))
            mean_edge = sum(edges) / max(1, len(edges))
            ok = (std_l >= 14.0 and mean_edge >= 4.0)
            if ok:
                good += 1
                rich_bonus += min(1.0, std_l / 28.0) * 0.5 + min(1.0, mean_edge / 10.0) * 0.5
            # Coarse 16-bin luminance signature for distinctness
            step_s = max(1, len(lums) // 64)
            sigs.append(lums[::step_s][:64])
            details[fn] = {"ok": ok, "w": w, "h": h, "lum_std": round(std_l, 2), "edge": round(mean_edge, 2)}
        except Exception as exc:
            details[fn] = {"ok": False, "reason": str(exc)[:120]}

    # Pairwise view distinctness check
    dup_pairs = 0
    for i in range(len(sigs)):
        for j in range(i + 1, len(sigs)):
            n = min(len(sigs[i]), len(sigs[j]))
            if n > 0:
                mad = sum(abs(sigs[i][k] - sigs[j][k]) for k in range(n)) / n
                if mad < 4.5:
                    dup_pairs += 1
    distinct_mult = max(0.0, 1.0 - 0.25 * dup_pairs)
    pts = round(1.5 * ((0.7 * (good / len(REQUIRED_RENDERS)) + 0.3 * (rich_bonus / len(REQUIRED_RENDERS))) * distinct_mult), 4)
    return pts, {"good": f"{good}/{len(REQUIRED_RENDERS)}", "dup_pairs": dup_pairs, "files": details}


# --- GLB 2.0 Parser (Z-up conversion from glTF Y-up) ---
def _mat4_mul(a, b):
    out = [0.0] * 16
    for c in range(4):
        for r in range(4):
            out[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3]
    return out


def _trs_mat(node: dict):
    if "matrix" in node:
        return [float(x) for x in node["matrix"]]
    tx, ty, tz = node.get("translation", [0.0, 0.0, 0.0])
    qx, qy, qz, qw = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
    sx, sy, sz = node.get("scale", [1.0, 1.0, 1.0])
    ql = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw) or 1.0
    qx, qy, qz, qw = qx / ql, qy / ql, qz / ql, qw / ql
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    return [
        (1 - 2 * (yy + zz)) * sx, (2 * (xy + wz)) * sx, (2 * (xz - wy)) * sx, 0.0,
        (2 * (xy - wz)) * sy, (1 - 2 * (xx + zz)) * sy, (2 * (yz + wx)) * sy, 0.0,
        (2 * (xz + wy)) * sz, (2 * (yz - wx)) * sz, (1 - 2 * (xx + yy)) * sz, 0.0,
        tx, ty, tz, 1.0,
    ]


def _parse_glb_triangles(glb_path: Path) -> list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]]:
    raw = glb_path.read_bytes()
    if len(raw) < 20:
        raise ValueError("GLB too small")
    magic, ver, _ = struct.unpack_from("<III", raw, 0)
    if magic != 0x46546C67 or ver != 2:
        raise ValueError("Invalid GLB header")
    off = 12
    gltf = None
    bin_chunk = b""
    while off + 8 <= len(raw):
        clen, ctype = struct.unpack_from("<II", raw, off)
        off += 8
        cdata = raw[off:off + clen]
        off += clen
        if ctype == 0x4E4F534A:
            gltf = json.loads(cdata.decode("utf-8"))
        elif ctype == 0x004E4942:
            bin_chunk = cdata
    if not gltf:
        raise ValueError("Missing JSON chunk")

    bvs = gltf.get("bufferViews", [])
    accs = gltf.get("accessors", [])

    def read_acc(ai: int):
        acc = accs[ai]
        bv = bvs[acc["bufferView"]]
        base = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        count = acc["count"]
        ctype = acc["componentType"]
        atype = acc["type"]
        ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[atype]
        fmt_ch, csz = {5121: ("B", 1), 5123: ("H", 2), 5125: ("I", 4), 5126: ("f", 4)}[ctype]
        stride = bv.get("byteStride", ncomp * csz)
        st = struct.Struct(f"<{ncomp}{fmt_ch}")
        out = []
        for i in range(count):
            vals = st.unpack_from(bin_chunk, base + i * stride)
            out.append(vals[0] if ncomp == 1 else vals)
        return out

    nodes = gltf.get("nodes", [])
    meshes = gltf.get("meshes", [])
    scenes = gltf.get("scenes", [])
    roots = scenes[gltf.get("scene", 0)].get("nodes", []) if scenes else list(range(len(nodes)))
    ident = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    tris = []

    def walk(ni: int, pm, seen: set[int]):
        if ni in seen or ni >= len(nodes):
            return
        seen2 = seen | {ni}
        nd = nodes[ni]
        m = _mat4_mul(pm, _trs_mat(nd))
        if "mesh" in nd:
            m0, m1, m2, m4, m5, m6, m8, m9, m10, m12, m13, m14 = (
                m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10], m[12], m[13], m[14]
            )
            for prim in meshes[nd["mesh"]].get("primitives", []):
                if prim.get("mode", 4) != 4:
                    continue
                pos = read_acc(prim["attributes"]["POSITION"])
                wpos = []
                for x, y, z in pos:
                    wx = m0 * x + m4 * y + m8 * z + m12
                    wy = m1 * x + m5 * y + m9 * z + m13
                    wz = m2 * x + m6 * y + m10 * z + m14
                    wpos.append((wx, -wz, wy))  # glTF Y-up -> Blender Z-up
                idxs = read_acc(prim["indices"]) if "indices" in prim else list(range(len(wpos)))
                for k in range(0, len(idxs) - 2, 3):
                    tris.append((wpos[idxs[k]], wpos[idxs[k + 1]], wpos[idxs[k + 2]]))
        for ch in nd.get("children", []):
            walk(ch, m, seen2)

    for r in roots:
        walk(r, ident, set())
    return tris


def _tri2d_overlap_area(t1, t2) -> float:
    """Sutherland-Hodgman 2D convex triangle clip area."""
    def area(poly):
        a = 0.0
        n = len(poly)
        for i in range(n):
            x1, y1 = poly[i]
            x2, y2 = poly[(i + 1) % n]
            a += x1 * y2 - x2 * y1
        return abs(a) * 0.5

    def orient(t):
        (x0, y0), (x1, y1), (x2, y2) = t
        return [t[0], t[2], t[1]] if ((x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)) < 0 else list(t)

    poly = orient(t1)
    clip = orient(t2)
    for i in range(3):
        ax, ay = clip[i]
        bx, by = clip[(i + 1) % 3]
        ex, ey = bx - ax, by - ay
        inp = poly
        poly = []
        if not inp:
            return 0.0
        s = inp[-1]
        for e in inp:
            e_in = ex * (e[1] - ay) - ey * (e[0] - ax) >= -1e-9
            s_in = ex * (s[1] - ay) - ey * (s[0] - ax) >= -1e-9
            if e_in:
                if not s_in:
                    dx, dy = e[0] - s[0], e[1] - s[1]
                    den = ex * dy - ey * dx
                    if abs(den) > 1e-12:
                        t = (ex * (ay - s[1]) - ey * (ax - s[0])) / den
                        poly.append((s[0] + t * dx, s[1] + t * dy))
                poly.append(e)
            elif s_in:
                dx, dy = e[0] - s[0], e[1] - s[1]
                den = ex * dy - ey * dx
                if abs(den) > 1e-12:
                    t = (ex * (ay - s[1]) - ey * (ax - s[0])) / den
                    poly.append((s[0] + t * dx, s[1] + t * dy))
            s = e
    return area(poly) if len(poly) >= 3 else 0.0


def _point_in_tri_xy(px: float, py: float, a, b, c) -> tuple[bool, float]:
    ax, ay, az = a
    bx, by, bz = b
    cx, cy, cz = c
    v0x, v0y = cx - ax, cy - ay
    v1x, v1y = bx - ax, by - ay
    v2x, v2y = px - ax, py - ay
    den = v0x * v1y - v1x * v0y
    if abs(den) < 1e-10:
        return False, 0.0
    u = (v2x * v1y - v1x * v2y) / den
    v = (v0x * v2y - v2x * v0y) / den
    if u >= -1e-4 and v >= -1e-4 and (u + v) <= 1.0 + 1e-4:
        return True, az + u * (cz - az) + v * (bz - az)
    return False, 0.0


def _audit_world_geometry(tris) -> dict:
    nan_inf = 0
    degen = 0
    max_r = 0.0
    z_min, z_max = 1e9, -1e9
    valid_meta = []  # (a, b, c, nx, ny, nz, d, x0, x1, y0, y1, z0, z1)
    walkable_tris = []  # (a, b, c, x0, x1, y0, y1, z0, z1, nz)
    zone_max_z = {name: -1e9 for name, *_ in LANDMARK_ZONES}
    zone_tri_cnt = {name: 0 for name, *_ in LANDMARK_ZONES}

    for a, b, c in tris:
        if not all(math.isfinite(v) for p in (a, b, c) for v in p):
            nan_inf += 1
            continue
        ax, ay, az = a
        bx, by, bz = b
        cx, cy, cz = c
        e1x, e1y, e1z = bx - ax, by - ay, bz - az
        e2x, e2y, e2z = cx - ax, cy - ay, cz - az
        nx = e1y * e2z - e1z * e2y
        ny = e1z * e2x - e1x * e2z
        nz = e1x * e2y - e1y * e2x
        nl = math.sqrt(nx * nx + ny * ny + nz * nz)
        if nl < 1e-8:
            degen += 1
            continue
        nx /= nl; ny /= nl; nz /= nl
        x0, x1 = min(ax, bx, cx), max(ax, bx, cx)
        y0, y1 = min(ay, by, cy), max(ay, by, cy)
        z0, z1 = min(az, bz, cz), max(az, bz, cz)
        if z0 < z_min:
            z_min = z0
        if z1 > z_max:
            z_max = z1
        for px, py, _ in (a, b, c):
            r = math.hypot(px, py)
            if r > max_r:
                max_r = r
        mx, my = (ax + bx + cx) / 3.0, (ay + by + cy) / 3.0
        for zname, zx, zy, zr, _ in LANDMARK_ZONES:
            if (mx - zx) ** 2 + (my - zy) ** 2 <= zr * zr:
                zone_tri_cnt[zname] += 1
                if z1 > zone_max_z[zname]:
                    zone_max_z[zname] = z1
        # Canonicalize normal for Z-fight check
        cnx, cny, cnz = nx, ny, nz
        if (cnx < -1e-6) or (abs(cnx) <= 1e-6 and cny < -1e-6) or (abs(cnx) <= 1e-6 and abs(cny) <= 1e-6 and cnz < 0):
            cnx, cny, cnz = -cnx, -cny, -cnz
        d = cnx * ax + cny * ay + cnz * az
        valid_meta.append((a, b, c, cnx, cny, cnz, d, x0, x1, y0, y1, z0, z1))
        if abs(nz) >= 0.72:
            walkable_tris.append((a, b, c, x0, x1, y0, y1, z0, z1, abs(nz)))

    # 1. Fast spatial Z-fight audit (normal + d-bin + 2D grid cell)
    buckets: dict[tuple, list[int]] = {}
    zf_pairs = 0
    seen_zf: set[tuple[int, int]] = set()
    eps = 1e-3
    for idx, m in enumerate(valid_meta):
        _, _, _, nx, ny, nz, d, x0, x1, y0, y1, z0, z1 = m
        nk = (round(nx * 25), round(ny * 25), round(nz * 25))
        dk = int(math.floor(d / 0.005))
        # Project to 2D by dropping dominant normal axis
        anx, any_, anz = abs(nx), abs(ny), abs(nz)
        if anz >= anx and anz >= any_:
            u0, u1, v0, v1 = x0, x1, y0, y1
        elif anx >= any_:
            u0, u1, v0, v1 = y0, y1, z0, z1
        else:
            u0, u1, v0, v1 = x0, x1, z0, z1
        cell = 4.0
        cu0, cu1 = int(math.floor(u0 / cell)), int(math.floor(u1 / cell))
        cv0, cv1 = int(math.floor(v0 / cell)), int(math.floor(v1 / cell))
        if (cu1 - cu0 + 1) * (cv1 - cv0 + 1) > 16:
            keys = [(nk, dk, "L", 0)]
        else:
            keys = [(nk, dk, cu, cv) for cu in range(cu0, cu1 + 1) for cv in range(cv0, cv1 + 1)]
        for k in keys:
            buckets.setdefault(k, []).append(idx)

    for b_idxs in buckets.values():
        blen = len(b_idxs)
        if blen < 2 or blen > 1200:
            continue
        for ii in range(blen):
            i = b_idxs[ii]
            a1, b1, c1, nx1, ny1, nz1, d1, x10, x11, y10, y11, z10, z11 = valid_meta[i]
            for jj in range(ii + 1, blen):
                j = b_idxs[jj]
                if i == j:
                    continue
                pair = (i, j) if i < j else (j, i)
                if pair in seen_zf:
                    continue
                a2, b2, c2, nx2, ny2, nz2, d2, x20, x21, y20, y21, z20, z21 = valid_meta[j]
                if x11 < x20 - eps or x21 < x10 - eps or y11 < y20 - eps or y21 < y10 - eps or z11 < z20 - eps or z21 < z10 - eps:
                    continue
                if abs(nx1 * nx2 + ny1 * ny2 + nz1 * nz2) < 0.9995:
                    continue
                if max(abs(nx1 * p[0] + ny1 * p[1] + nz1 * p[2] - d1) for p in (a2, b2, c2)) > eps:
                    continue
                anx, any_, anz = abs(nx1), abs(ny1), abs(nz1)
                if anz >= anx and anz >= any_:
                    p1 = [(p[0], p[1]) for p in (a1, b1, c1)]
                    p2 = [(p[0], p[1]) for p in (a2, b2, c2)]
                elif anx >= any_:
                    p1 = [(p[1], p[2]) for p in (a1, b1, c1)]
                    p2 = [(p[1], p[2]) for p in (a2, b2, c2)]
                else:
                    p1 = [(p[0], p[2]) for p in (a1, b1, c1)]
                    p2 = [(p[0], p[2]) for p in (a2, b2, c2)]
                if _tri2d_overlap_area(p1, p2) > 1e-4:
                    seen_zf.add(pair)
                    zf_pairs += 1
                    if zf_pairs >= 50:
                        break
            if zf_pairs >= 50:
                break
        if zf_pairs >= 50:
            break

    # 2. 12 Upgrade Button Zones (solid flat deck + >=2.4m headroom)
    pad_heights: dict[str, float] = {}
    buttons_ok = 0
    for bname, bx, by in BUTTON_ZONES:
        hits_deck = []
        hits_all = []
        for a, b, c, x0, x1, y0, y1, z0, z1, anz in walkable_tris:
            if x0 - 0.05 <= bx <= x1 + 0.05 and y0 - 0.05 <= by <= y1 + 0.05:
                inside, hz = _point_in_tri_xy(bx, by, a, b, c)
                if inside:
                    hits_all.append(hz)
                    if anz >= 0.85:
                        hits_deck.append(hz)
        if not hits_deck:
            continue
        deck_z = max(hits_deck)
        # Check ALL triangles for overhead blockage within [deck_z + 0.35, deck_z + 2.4]
        blocked = False
        for m in valid_meta:
            a, b, c, *_, x0, x1, y0, y1, z0, z1 = m
            if x0 <= bx + 0.35 and x1 >= bx - 0.35 and y0 <= by + 0.35 and y1 >= by - 0.35 and z1 > deck_z + 0.35 and z0 < deck_z + 2.4:
                inside, hz = _point_in_tri_xy(bx, by, a, b, c)
                if inside and deck_z + 0.35 < hz < deck_z + 2.4:
                    blocked = True
                    break
        if not blocked:
            buttons_ok += 1
            pad_heights[bname] = deck_z

    # 3. 2.5D Walkable Nav-Graph (1.0m grid BFS from Spawn (0, -6) to all 12 pads)
    cell_z: dict[tuple[int, int], list[float]] = {}
    for a, b, c, x0, x1, y0, y1, z0, z1, _ in walkable_tris:
        gx0, gx1 = int(math.floor(x0)), int(math.floor(x1))
        gy0, gy1 = int(math.floor(y0)), int(math.floor(y1))
        for gx in range(max(-34, gx0), min(34, gx1) + 1):
            cx = gx + 0.5
            for gy in range(max(-34, gy0), min(34, gy1) + 1):
                cy = gy + 0.5
                inside, hz = _point_in_tri_xy(cx, cy, a, b, c)
                if inside:
                    cell_z.setdefault((gx, gy), []).append(hz)
    # Keep distinct walkable layers per (gx, gy) separated by >= 1.5m
    nav_nodes: dict[tuple[int, int], list[float]] = {}
    for k, zs in cell_z.items():
        zs.sort()
        layers = [zs[0]]
        for z in zs[1:]:
            if z - layers[-1] >= 1.5:
                layers.append(z)
            else:
                layers[-1] = z
        nav_nodes[k] = layers

    sx, sy = int(math.floor(SPAWN_XY[0])), int(math.floor(SPAWN_XY[1]))
    reached_cells: set[tuple[int, int, int]] = set()
    dq: deque[tuple[int, int, int]] = deque()
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            k = (sx + dx, sy + dy)
            if k in nav_nodes:
                for li in range(len(nav_nodes[k])):
                    st = (k[0], k[1], li)
                    if st not in reached_cells:
                        reached_cells.add(st)
                        dq.append(st)
    while dq:
        gx, gy, li = dq.popleft()
        z_cur = nav_nodes[(gx, gy)][li]
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)):
            nk = (gx + dx, gy + dy)
            if nk not in nav_nodes:
                continue
            for nli, nz in enumerate(nav_nodes[nk]):
                if -0.90 <= (nz - z_cur) <= 0.70:
                    nst = (nk[0], nk[1], nli)
                    if nst not in reached_cells:
                        reached_cells.add(nst)
                        dq.append(nst)
    nav_reached_pads = 0
    for bname, bx, by in BUTTON_ZONES:
        if bname not in pad_heights:
            continue
        pz = pad_heights[bname]
        px, py = int(math.floor(bx)), int(math.floor(by))
        found = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                k = (px + dx, py + dy)
                if k in nav_nodes:
                    for li, lz in enumerate(nav_nodes[k]):
                        if (k[0], k[1], li) in reached_cells and abs(lz - pz) <= 0.85:
                            found = True
                            break
                if found:
                    break
            if found:
                break
        if found:
            nav_reached_pads += 1

    # 4. Connected-Component Grounding (0.35m 3D voxel union-find; 0 floating islands >0.6m above base)
    voxels: dict[tuple[int, int, int], int] = {}
    parent: list[int] = []
    comp_min_z: list[float] = []
    comp_size: list[int] = []

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int):
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if comp_size[ra] < comp_size[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        comp_size[ra] += comp_size[rb]
        if comp_min_z[rb] < comp_min_z[ra]:
            comp_min_z[ra] = comp_min_z[rb]

    vs = 0.35
    for m in valid_meta:
        a, b, c, *_, z0, _ = m
        pts = (a, b, c, ((a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0))
        vids = []
        for px, py, pz in pts:
            vk = (int(math.floor(px / vs)), int(math.floor(py / vs)), int(math.floor(pz / vs)))
            if vk not in voxels:
                vid = len(parent)
                voxels[vk] = vid
                parent.append(vid)
                comp_min_z.append(pz)
                comp_size.append(1)
            else:
                vid = voxels[vk]
                if pz < comp_min_z[vid]:
                    comp_min_z[vid] = pz
            vids.append(vid)
        for v in vids[1:]:
            union(vids[0], v)

    # Link 26-neighbor occupied voxels
    for (vx, vy, vz), vid in list(voxels.items()):
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    nb = voxels.get((vx + dx, vy + dy, vz + dz))
                    if nb is not None:
                        union(vid, nb)

    # Count distinct floating islands (size >= 3 voxels, min_z > z_min + 0.8 and > 0.6m)
    roots_seen: set[int] = set()
    floating_islands = 0
    ground_thresh = max(0.6, z_min + 0.8)
    for vid in range(len(parent)):
        r = find(vid)
        if r in roots_seen:
            continue
        roots_seen.add(r)
        if comp_size[r] >= 3 and comp_min_z[r] > ground_thresh:
            floating_islands += 1

    zones_ok = sum(
        1 for zname, _, _, _, min_h in LANDMARK_ZONES
        if zone_tri_cnt[zname] >= 250 and zone_max_z[zname] >= min_h
    )

    return {
        "tri_count": len(tris),
        "nan_inf": nan_inf,
        "degenerate": degen,
        "zfight_pairs": zf_pairs,
        "max_radius": round(max_r, 3),
        "z_min": round(z_min, 3),
        "z_max": round(z_max, 3),
        "zones_ok": f"{zones_ok}/{len(LANDMARK_ZONES)}",
        "zones_ok_n": zones_ok,
        "buttons_ok": buttons_ok,
        "nav_reached_pads": nav_reached_pads,
        "floating_islands": floating_islands,
        "zone_heights": {k: round(v, 2) for k, v in zone_max_z.items()},
        "zone_tris": zone_tri_cnt,
    }


def run_eval(script_path: Path, keep_renders_dir: Path | None = None) -> dict:
    blender = shutil.which("blender")
    if not blender:
        return {"benchmark": "v3_blender_hub_world", "score": 0.0, "error": "blender not found in PATH"}

    td_obj = tempfile.TemporaryDirectory(prefix="eval_v3_hub_")
    try:
        root = Path(td_obj.name)
        out_glb = root / "hub_world.glb"
        rdir = Path(keep_renders_dir) if keep_renders_dir else (root / "renders")
        rdir.mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()
        proc = subprocess.run(
            [blender, "--background", "--python-exit-code", "1", "--python", str(script_path),
             "--", "--out-glb", str(out_glb), "--render-dir", str(rdir)],
            capture_output=True, text=True, timeout=240.0,
        )
        elapsed = round(time.perf_counter() - t0, 3)
        if proc.returncode != 0 or not out_glb.exists():
            return {
                "benchmark": "v3_blender_hub_world",
                "candidate": str(script_path),
                "score": 0.0,
                "elapsed_sec": elapsed,
                "error": f"Blender exited {proc.returncode}; glb={out_glb.exists()}; stderr={proc.stderr[-300:]}",
            }

        tris = _parse_glb_triangles(out_glb)
        geom = _audit_world_geometry(tris)
        s_ren, r_details = _check_renders(rdir)

        s_glb = 1.0
        s_clean = 1.0 if (geom["nan_inf"] == 0 and geom["degenerate"] == 0) else 0.0
        s_zf = 1.5 if geom["zfight_pairs"] == 0 else max(0.0, round(1.5 - 0.15 * geom["zfight_pairs"], 4))
        budget_ok = (35_000 <= geom["tri_count"] <= 140_000)
        bounds_ok = (geom["max_radius"] <= 32.5 and -4.5 <= geom["z_min"] <= 0.35 and 14.0 <= geom["z_max"] <= 34.0)
        s_scale = round(
            (0.35 if budget_ok else 0.0)
            + (0.25 if bounds_ok else 0.0)
            + 0.40 * (geom["zones_ok_n"] / len(LANDMARK_ZONES)),
            4,
        )
        s_btn = round(1.5 * (geom["buttons_ok"] / len(BUTTON_ZONES)), 4)
        s_nav = round(1.5 * (geom["nav_reached_pads"] / len(BUTTON_ZONES)), 4)
        s_ground = 1.0 if geom["floating_islands"] == 0 else max(0.0, round(1.0 - 0.25 * geom["floating_islands"], 4))
        score = round(s_glb + s_clean + s_zf + s_scale + s_btn + s_nav + s_ground + s_ren, 3)

        return {
            "benchmark": "v3_blender_hub_world",
            "candidate": str(script_path),
            "score": score,
            "elapsed_sec": elapsed,
            "glb_bytes": out_glb.stat().st_size,
            "budget_ok": budget_ok,
            "bounds_ok": bounds_ok,
            "geometry": geom,
            "renders": r_details,
            "breakdown": {
                "glb": s_glb, "clean": s_clean, "zfight": s_zf, "scale_zones": s_scale,
                "buttons": s_btn, "nav": s_nav, "grounding": s_ground, "renders": s_ren,
            },
            "render_dir": str(rdir) if keep_renders_dir else "(temp)",
        }
    finally:
        td_obj.cleanup()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate", type=Path)
    ap.add_argument("--keep-renders", type=Path, default=None)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    res = run_eval(args.candidate, args.keep_renders)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        g = res.get("geometry", {})
        print(
            f"[v3_blender_hub_world] score={res['score']}/10.0  tris={g.get('tri_count')}  "
            f"zf={g.get('zfight_pairs')}  zones={g.get('zones_ok')}  btns={g.get('buttons_ok')}/12  "
            f"nav={g.get('nav_reached_pads')}/12  float={g.get('floating_islands')}  "
            f"renders={res.get('renders',{}).get('good')}  t={res.get('elapsed_sec')}s"
        )
        if "error" in res:
            print("  ERROR:", res["error"])
    sys.exit(0 if res.get("score", 0.0) >= 9.5 else 1)


if __name__ == "__main__":
    main()
