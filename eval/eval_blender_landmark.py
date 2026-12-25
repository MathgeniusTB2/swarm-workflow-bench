#!/usr/bin/env python3
"""Locked Deterministic Eval Harness for `tycoon_blender_landmark`.

Executes a candidate Blender 3.4.1 Python script (`build_landmark.py`) headless:
  blender --background --python <candidate.py> -- --out-glb <path> --render-dir <dir>

Verifies the exported glTF 2.0 `.glb` + 4 standardized renders against the
`tools/mountain_swarm_r6/layout_spec.py` Summit Astrolabe contract:
  - Valid GLB 2.0 export & clean parse (1.0 pt)
  - Zero NaN/Inf vertices & zero degenerate tris (1.5 pts)
  - Zero coplanar Z-fighting triangle pairs (2.0 pts)
  - Triangle budget 800..20,000 & spatial bounds (radius<=5.4, z_min in [-0.6,0.05], z_max in [4.5,11.0]) (1.5 pts)
  - All 3 floor upgrade button zones have solid deck support near z=0 & clear headroom (2.0 pts)
  - All 4 required PNG renders exist, >=512x512, non-blank, distinct (2.0 pts)

Deterministic score is 0..10; Blind Vision Judge grades the 4 renders separately.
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
from pathlib import Path

REQUIRED_RENDERS = ["hero_3q.png", "top_down.png", "side_elev.png", "button_closeup.png"]
# Local offsets of Summit Astrolabe's 3 floor buttons relative to anchor (0.0, 11.5, 21.8)
BUTTON_ZONES = [
    ("Astro_Beam",   -3.0, -1.9),
    ("Astro_Ascend",  3.0, -1.9),
    ("Astro_Relic",   0.0,  3.7),
]


def _mat4_mul(a, b):
    out = [0.0] * 16
    for c in range(4):
        for r in range(4):
            out[c * 4 + r] = sum(a[k * 4 + r] * b[c * 4 + k] for k in range(4))
    return out


def _trs_mat(node: dict):
    if "matrix" in node:
        return [float(x) for x in node["matrix"]]
    tx, ty, tz = node.get("translation", [0.0, 0.0, 0.0])
    qx, qy, qz, qw = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
    sx, sy, sz = node.get("scale", [1.0, 1.0, 1.0])
    ql = math.sqrt(qx*qx + qy*qy + qz*qz + qw*qw) or 1.0
    qx, qy, qz, qw = qx/ql, qy/ql, qz/ql, qw/ql
    xx, yy, zz = qx*qx, qy*qy, qz*qz
    xy, xz, yz = qx*qy, qx*qz, qy*qz
    wx, wy, wz = qw*qx, qw*qy, qw*qz
    return [
        (1 - 2*(yy + zz)) * sx, (2*(xy + wz)) * sx,     (2*(xz - wy)) * sx,     0.0,
        (2*(xy - wz)) * sy,     (1 - 2*(xx + zz)) * sy, (2*(yz + wx)) * sy,     0.0,
        (2*(xz + wy)) * sz,     (2*(yz - wx)) * sz,     (1 - 2*(xx + yy)) * sz, 0.0,
        tx,                     ty,                     tz,                     1.0,
    ]


def _apply_m4(m, v):
    x, y, z = v
    return (
        m[0]*x + m[4]*y + m[8]*z + m[12],
        m[1]*x + m[5]*y + m[9]*z + m[13],
        m[2]*x + m[6]*y + m[10]*z + m[14],
    )


def _parse_glb_triangles(glb_path: Path):
    """Parse glTF 2.0 GLB into world-space triangles (converted to Blender Z-up: x, -z, y)."""
    raw = glb_path.read_bytes()
    if len(raw) < 20:
        raise ValueError("GLB too small")
    magic, ver, length = struct.unpack_from("<III", raw, 0)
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
        fmt = f"<{ncomp}{fmt_ch}"
        out = []
        for i in range(count):
            vals = struct.unpack_from(fmt, bin_chunk, base + i * stride)
            out.append(vals[0] if ncomp == 1 else vals)
        return out

    nodes = gltf.get("nodes", [])
    meshes = gltf.get("meshes", [])
    scenes = gltf.get("scenes", [])
    roots = scenes[gltf.get("scene", 0)].get("nodes", []) if scenes else list(range(len(nodes)))

    tris = []
    ident = [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]

    def walk(ni: int, parent_m, seen):
        if ni in seen or ni >= len(nodes):
            return
        seen = seen | {ni}
        nd = nodes[ni]
        m = _mat4_mul(parent_m, _trs_mat(nd))
        if "mesh" in nd:
            for prim in meshes[nd["mesh"]].get("primitives", []):
                if prim.get("mode", 4) != 4:
                    continue
                pos = read_acc(prim["attributes"]["POSITION"])
                idxs = read_acc(prim["indices"]) if "indices" in prim else list(range(len(pos)))
                wpos = []
                for v in pos:
                    gx, gy, gz = _apply_m4(m, v)
                    wpos.append((gx, -gz, gy))
                for k in range(0, len(idxs) - 2, 3):
                    tris.append((wpos[idxs[k]], wpos[idxs[k+1]], wpos[idxs[k+2]]))
        for ch in nd.get("children", []):
            walk(ch, m, seen)

    for r in roots:
        walk(r, ident, frozenset())
    return tris


def _tri_2d_overlap(p1, p2) -> float:
    def cross(o, a, b):
        return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])
    def area(poly):
        if len(poly) < 3:
            return 0.0
        s = 0.0
        for i in range(len(poly)):
            x1, y1 = poly[i]
            x2, y2 = poly[(i+1) % len(poly)]
            s += x1*y2 - x2*y1
        return abs(s) * 0.5
    if cross(p2[0], p2[1], p2[2]) < 0:
        p2 = [p2[0], p2[2], p2[1]]
    poly = list(p1)
    for i in range(3):
        a, b = p2[i], p2[(i+1) % 3]
        inp = poly
        poly = []
        if not inp:
            break
        s = inp[-1]
        for e in inp:
            e_in = cross(a, b, e) >= -1e-9
            s_in = cross(a, b, s) >= -1e-9
            if e_in:
                if not s_in:
                    denom = (a[0]-b[0])*(s[1]-e[1]) - (a[1]-b[1])*(s[0]-e[0])
                    if abs(denom) > 1e-12:
                        t = ((a[0]-s[0])*(s[1]-e[1]) - (a[1]-s[1])*(s[0]-e[0])) / denom
                        poly.append((a[0] + t*(b[0]-a[0]), a[1] + t*(b[1]-a[1])))
                poly.append(e)
            elif s_in:
                denom = (a[0]-b[0])*(s[1]-e[1]) - (a[1]-b[1])*(s[0]-e[0])
                if abs(denom) > 1e-12:
                    t = ((a[0]-s[0])*(s[1]-e[1]) - (a[1]-s[1])*(s[0]-e[0])) / denom
                    poly.append((a[0] + t*(b[0]-a[0]), a[1] + t*(b[1]-a[1])))
            s = e
    return area(poly)


def _audit_tris(tris, eps: float = 1e-3):
    nan_count = 0
    degen_count = 0
    valid = []
    min_x = min_y = min_z = float("inf")
    max_x = max_y = max_z = float("-inf")
    max_r = 0.0

    for a, b, c in tris:
        coords = a + b + c
        if not all(math.isfinite(v) for v in coords):
            nan_count += 1
            continue
        for vx, vy, vz in (a, b, c):
            min_x = min(min_x, vx); max_x = max(max_x, vx)
            min_y = min(min_y, vy); max_y = max(max_y, vy)
            min_z = min(min_z, vz); max_z = max(max_z, vz)
            max_r = max(max_r, math.hypot(vx, vy))
        ux, uy, uz = b[0]-a[0], b[1]-a[1], b[2]-a[2]
        vx, vy, vz = c[0]-a[0], c[1]-a[1], c[2]-a[2]
        nx = uy*vz - uz*vy
        ny = uz*vx - ux*vz
        nz = ux*vy - uy*vx
        nl = math.sqrt(nx*nx + ny*ny + nz*nz)
        if nl * 0.5 <= 1e-9:
            degen_count += 1
            continue
        nx, ny, nz = nx/nl, ny/nl, nz/nl
        if (nx < -1e-6) or (abs(nx) <= 1e-6 and ny < -1e-6) or (abs(nx) <= 1e-6 and abs(ny) <= 1e-6 and nz < 0):
            nx, ny, nz = -nx, -ny, -nz
        d = nx*a[0] + ny*a[1] + nz*a[2]
        bb = (min(a[0],b[0],c[0]), min(a[1],b[1],c[1]), min(a[2],b[2],c[2]),
              max(a[0],b[0],c[0]), max(a[1],b[1],c[1]), max(a[2],b[2],c[2]))
        valid.append((a, b, c, (nx, ny, nz), d, bb))

    zf_count = 0
    buckets: dict[tuple[int, int, int, int], list[int]] = {}
    for idx, (_, _, _, n, d, _) in enumerate(valid):
        key = (round(n[0] * 50), round(n[1] * 50), round(n[2] * 50), int(math.floor(d / (eps * 2.0))))
        for dd in (-1, 0, 1):
            buckets.setdefault((key[0], key[1], key[2], key[3] + dd), []).append(idx)

    seen_pairs = set()
    for idxs in buckets.values():
        if len(idxs) < 2:
            continue
        for i in range(len(idxs)):
            ia = idxs[i]
            a1, b1, c1, n1, d1, bb1 = valid[ia]
            for j in range(i + 1, len(idxs)):
                ib = idxs[j]
                pair = (ia, ib) if ia < ib else (ib, ia)
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                a2, b2, c2, n2, d2, bb2 = valid[ib]
                if bb1[3] < bb2[0] - eps or bb2[3] < bb1[0] - eps or bb1[4] < bb2[1] - eps or bb2[4] < bb1[1] - eps or bb1[5] < bb2[2] - eps or bb2[5] < bb1[2] - eps:
                    continue
                if abs(n1[0]*n2[0] + n1[1]*n2[1] + n1[2]*n2[2]) < 0.9995:
                    continue
                if max(abs(n1[0]*p[0] + n1[1]*p[1] + n1[2]*p[2] - d1) for p in (a2, b2, c2)) > eps:
                    continue
                ax, ay, az = abs(n1[0]), abs(n1[1]), abs(n1[2])
                if az >= ax and az >= ay:
                    p1 = [(a1[0], a1[1]), (b1[0], b1[1]), (c1[0], c1[1])]
                    p2 = [(a2[0], a2[1]), (b2[0], b2[1]), (c2[0], c2[1])]
                elif ay >= ax:
                    p1 = [(a1[0], a1[2]), (b1[0], b1[2]), (c1[0], c1[2])]
                    p2 = [(a2[0], a2[2]), (b2[0], b2[2]), (c2[0], c2[2])]
                else:
                    p1 = [(a1[1], a1[2]), (b1[1], b1[2]), (c1[1], c1[2])]
                    p2 = [(a2[1], a2[2]), (b2[1], b2[2]), (c2[1], c2[2])]
                if _tri_2d_overlap(p1, p2) > 1e-4:
                    zf_count += 1

    def _pt_in_tri_xy(px, py, a, b, c):
        d1 = (px - b[0])*(a[1] - b[1]) - (a[0] - b[0])*(py - b[1])
        d2 = (px - c[0])*(b[1] - c[1]) - (b[0] - c[0])*(py - c[1])
        d3 = (px - a[0])*(c[1] - a[1]) - (c[0] - a[0])*(py - a[1])
        has_neg = (d1 < -1e-6) or (d2 < -1e-6) or (d3 < -1e-6)
        has_pos = (d1 > 1e-6) or (d2 > 1e-6) or (d3 > 1e-6)
        return not (has_neg and has_pos)

    buttons_ok = 0
    button_details = {}
    for bname, bx, by in BUTTON_ZONES:
        has_deck = False
        blocked_headroom = False
        for a, b, c, n, _, bb in valid:
            if bb[0] - 0.1 <= bx <= bb[3] + 0.1 and bb[1] - 0.1 <= by <= bb[4] + 0.1:
                if _pt_in_tri_xy(bx, by, a, b, c):
                    avg_z = (a[2] + b[2] + c[2]) / 3.0
                    if abs(avg_z) <= 0.25 and abs(n[2]) >= 0.85:
                        has_deck = True
                    if 0.35 <= bb[2] <= 2.5 or 0.35 <= bb[5] <= 2.5:
                        blocked_headroom = True
        ok = has_deck and not blocked_headroom
        if ok:
            buttons_ok += 1
        button_details[bname] = {"has_deck": has_deck, "blocked_headroom": blocked_headroom, "ok": ok}

    return {
        "tri_count": len(tris),
        "nan_inf": nan_count,
        "degenerate": degen_count,
        "zfight_pairs": zf_count,
        "max_radius": round(max_r, 3) if valid else 0.0,
        "z_min": round(min_z, 3) if valid else 0.0,
        "z_max": round(max_z, 3) if valid else 0.0,
        "buttons_ok": buttons_ok,
        "button_details": button_details,
    }


def _check_renders(render_dir: Path) -> tuple[int, dict]:
    from PIL import Image
    import numpy as np
    details = {}
    hashes = set()
    ok_count = 0
    for fn in REQUIRED_RENDERS:
        p = render_dir / fn
        if not p.exists():
            details[fn] = {"exists": False}
            continue
        try:
            im = Image.open(p).convert("RGB")
            w, h = im.size
            arr = np.asarray(im, dtype=np.float32)
            std = float(arr.std())
            sig = tuple(np.round(arr[::32, ::32].mean(axis=(0, 1)), 1).tolist())
            distinct = sig not in hashes
            hashes.add(sig)
            ok = (w >= 512 and h >= 512 and std > 12.0 and distinct)
            if ok:
                ok_count += 1
            details[fn] = {"exists": True, "size": [w, h], "std": round(std, 2), "distinct": distinct, "ok": ok}
        except Exception as e:
            details[fn] = {"exists": True, "error": str(e)}
    return ok_count, details


def run_eval(script_path: Path, keep_renders_dir: Path | None = None) -> dict:
    blender = shutil.which("blender")
    if not blender:
        return {"benchmark": "tycoon_blender_landmark", "score": 0.0, "error": "blender not installed"}

    t0 = time.perf_counter()
    td_obj = tempfile.TemporaryDirectory(prefix="blender_landmark_")
    tmp = Path(td_obj.name)
    out_glb = tmp / "landmark.glb"
    rdir = keep_renders_dir if keep_renders_dir else (tmp / "renders")
    rdir.mkdir(parents=True, exist_ok=True)

    try:
        proc = subprocess.run(
            [blender, "--background", "--python-exit-code", "1", "--python", str(script_path),
             "--", "--out-glb", str(out_glb), "--render-dir", str(rdir)],
            capture_output=True, text=True, timeout=120.0,
        )
        elapsed = round(time.perf_counter() - t0, 3)
        if proc.returncode != 0 or not out_glb.exists():
            return {
                "benchmark": "tycoon_blender_landmark",
                "candidate": str(script_path),
                "score": 0.0,
                "elapsed_sec": elapsed,
                "error": f"Blender exited {proc.returncode}; glb_exists={out_glb.exists()}; stderr={proc.stderr[-300:]}",
            }

        tris = _parse_glb_triangles(out_glb)
        geom = _audit_tris(tris)
        r_ok, r_details = _check_renders(rdir)

        s_glb = 1.0
        s_clean = 1.5 if (geom["nan_inf"] == 0 and geom["degenerate"] == 0) else 0.0
        s_zf = 2.0 if geom["zfight_pairs"] == 0 else max(0.0, 2.0 - 0.25 * geom["zfight_pairs"])
        budget_ok = (800 <= geom["tri_count"] <= 20000)
        bounds_ok = (geom["max_radius"] <= 5.4 and -0.6 <= geom["z_min"] <= 0.05 and 4.5 <= geom["z_max"] <= 11.0)
        s_shape = (0.75 if budget_ok else 0.0) + (0.75 if bounds_ok else 0.0)
        s_btn = 2.0 * (geom["buttons_ok"] / 3.0)
        s_ren = 2.0 * (r_ok / 4.0)
        score = round(s_glb + s_clean + s_zf + s_shape + s_btn + s_ren, 3)

        return {
            "benchmark": "tycoon_blender_landmark",
            "candidate": str(script_path),
            "score": score,
            "elapsed_sec": elapsed,
            "glb_bytes": out_glb.stat().st_size,
            "geometry": geom,
            "budget_ok": budget_ok,
            "bounds_ok": bounds_ok,
            "renders_ok": f"{r_ok}/4",
            "renders": r_details,
            "render_dir": str(rdir) if keep_renders_dir else "(temp)",
        }
    finally:
        td_obj.cleanup()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate", type=Path)
    ap.add_argument("--keep-renders", type=Path, default=None, help="Directory to keep the 4 PNGs for Blind Vision Judge")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    res = run_eval(args.candidate, args.keep_renders)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        g = res.get("geometry", {})
        print(f"[tycoon_blender_landmark] score={res['score']}/10.0  tris={g.get('tri_count')}  zf={g.get('zfight_pairs')}  btns={g.get('buttons_ok')}/3  renders={res.get('renders_ok')}  time={res.get('elapsed_sec')}s")
        if "error" in res:
            print("  ERROR:", res["error"])
    sys.exit(0 if res.get("score", 0) >= 9.5 else 1)


if __name__ == "__main__":
    main()
