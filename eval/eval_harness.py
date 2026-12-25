#!/usr/bin/env python3
"""LOCKED deterministic referee for benchmarks/zfight_audit.

Runs 16 synthetic precision/recall/hardening traps + a 150k-triangle mixed-size
stress test (catching both O(N^2) and fixed-cell O(L*N) large-triangle cliffs)
with PATH="" to enforce true pure-Python Luau parsing.

Outputs a deterministic 0.0-10.0 score + full JSON breakdown.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


def make_glb(path: str, gltf_dict: dict[str, Any], bin_bytes: bytes | bytearray) -> None:
    j = json.dumps(gltf_dict, separators=(",", ":")).encode("utf-8")
    while len(j) % 4:
        j += b" "
    b = bytearray(bin_bytes)
    while len(b) % 4:
        b += b"\x00"
    total = 12 + 8 + len(j) + 8 + len(b)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total))
        f.write(struct.pack("<I4s", len(j), b"JSON") + j)
        f.write(struct.pack("<I4s", len(b), b"BIN\x00") + b)


def simple_mesh_glb(
    path: str,
    verts: list[tuple[float, float, float]],
    indices: list[int] | None = None,
    idx_type: int = 5123,
    nodes: list[dict[str, Any]] | None = None,
    scenes: list[dict[str, Any]] | None = None,
    stride: int = 0,
    acc_off: int = 0,
) -> None:
    buf = bytearray()
    if stride and stride > 12:
        for v in verts:
            buf += b"\x00" * acc_off
            buf += struct.pack("<3f", *v)
            buf += b"\x00" * (stride - acc_off - 12)
        bv0 = {"buffer": 0, "byteOffset": 0, "byteLength": len(buf), "byteStride": stride}
        pos_acc = {"bufferView": 0, "byteOffset": acc_off, "componentType": 5126, "count": len(verts), "type": "VEC3"}
    else:
        for v in verts:
            buf += struct.pack("<3f", *v)
        bv0 = {"buffer": 0, "byteOffset": 0, "byteLength": len(buf)}
        pos_acc = {"bufferView": 0, "componentType": 5126, "count": len(verts), "type": "VEC3"}
    bvs = [bv0]
    accs = [pos_acc]
    prim: dict[str, Any] = {"attributes": {"POSITION": 0}, "mode": 4}
    if indices is not None:
        while len(buf) % 4:
            buf += b"\x00"
        ioff = len(buf)
        fmt = {5121: "<B", 5123: "<H", 5125: "<I"}[idx_type]
        for idx in indices:
            buf += struct.pack(fmt, idx)
        bvs.append({"buffer": 0, "byteOffset": ioff, "byteLength": len(buf) - ioff})
        accs.append({"bufferView": 1, "componentType": idx_type, "count": len(indices), "type": "SCALAR"})
        prim["indices"] = 1
    gltf = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(buf)}],
        "bufferViews": bvs,
        "accessors": accs,
        "meshes": [{"primitives": [prim]}],
        "nodes": nodes if nodes is not None else [{"mesh": 0}],
        "scenes": scenes if scenes is not None else [{"nodes": [0]}],
        "scene": 0,
    }
    make_glb(path, gltf, buf)


def build_stress_glb(path: str, grid_n: int = 240, large_layers: int = 600) -> int:
    """Build ~116k-tri mixed small + large triangle GLB with 25 planted coplanar Z-fights.

    Includes 600 large non-overlapping triangles spanning >10 units across distinct Y planes
    (catches naive fixed-cell spatial hashes that dump all large tris into an O(L^2) bucket!).
    """
    verts: list[tuple[float, float, float]] = []
    indices: list[int] = []
    # 1. Grid of 240x240 quads = 115,200 clean edge-sharing triangles (0 Z-fights!)
    for y in range(grid_n + 1):
        for x in range(grid_n + 1):
            verts.append((float(x) * 0.5, 0.0, float(y) * 0.5))
    stride = grid_n + 1
    for y in range(grid_n):
        for x in range(grid_n):
            a = y * stride + x
            b = a + 1
            c = a + stride
            d = c + 1
            indices.extend([a, b, d, a, d, c])
    # 2. Large triangles on distinct planes (y = 1.0 + k*0.05) -> 0 Z-fights, stress-tests large-tri bucketing
    base = len(verts)
    for k in range(large_layers):
        yy = 1.0 + k * 0.05
        x0 = (k % 10) * 15.0
        z0 = (k // 10) * 15.0
        verts.extend([(x0, yy, z0), (x0 + 12.0, yy, z0), (x0, yy, z0 + 12.0)])
        indices.extend([base + 3 * k, base + 3 * k + 1, base + 3 * k + 2])
    # 3. Plant 25 true coplanar overlapping triangle pairs at y = 50.0 + i*0.2
    base = len(verts)
    for i in range(25):
        yy = 50.0 + i * 0.2
        x0 = 200.0 + i * 3.0
        verts.extend([
            (x0, yy, 0.0), (x0 + 2.0, yy, 0.0), (x0, yy, 2.0),
            (x0 + 0.2, yy + 0.0002, 0.2), (x0 + 1.8, yy + 0.0002, 0.2), (x0 + 0.2, yy + 0.0002, 1.8),
        ])
        b = base + i * 6
        indices.extend([b, b + 1, b + 2, b + 3, b + 4, b + 5])

    simple_mesh_glb(path, verts, indices, idx_type=5125)
    return len(indices) // 3


def run_candidate(script: str, args: list[str], timeout: float = 20.0, clean_path: bool = False) -> tuple[int, float, str, str]:
    env = dict(os.environ)
    if clean_path:
        env["PATH"] = "/nonexistent"
    t0 = time.perf_counter()
    try:
        p = subprocess.run([sys.executable, script] + args, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, time.perf_counter() - t0, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        return -999, timeout, "", "TIMEOUT"


def evaluate(script_path: str) -> dict[str, Any]:
    script = str(Path(script_path).resolve())
    src = Path(script).read_text(encoding="utf-8")
    uses_subprocess = "subprocess" in src

    tmp = tempfile.mkdtemp(prefix="zfight_referee_")
    results: list[dict[str, Any]] = []
    try:
        def add_glb_trap(name: str, expect_rc: int, build_fn) -> None:
            d = os.path.join(tmp, name)
            os.makedirs(d, exist_ok=True)
            build_fn(os.path.join(d, "mesh.glb"))
            rc, dt, out, err = run_candidate(script, ["--glb-dir", d, "--skip-blocks", "--strict", "--json"], timeout=15.0)
            json_ok = False
            try:
                json.loads(out)
                json_ok = True
            except Exception:
                pass
            passed = (rc == expect_rc) and (json_ok or expect_rc != 0)
            results.append({"name": name, "passed": passed, "rc": rc, "expect_rc": expect_rc, "sec": round(dt, 3), "json_ok": json_ok, "err": err.strip()[:120]})

        # True negatives (must return rc=0)
        add_glb_trap("t01_edge_quad_TN", 0, lambda p: simple_mesh_glb(p, [(0,0,0),(1,0,0),(1,1,0),(0,1,0)], [0,1,2, 0,2,3]))
        add_glb_trap("t02_corner_TN", 0, lambda p: simple_mesh_glb(p, [(0,0,0),(1,0,0),(0,1,0), (-1,0,0),(0,-1,0)], [0,1,2, 0,3,4]))
        add_glb_trap("t03_parallel_sep_TN", 0, lambda p: simple_mesh_glb(p, [(0,0,0),(2,0,0),(0,2,0), (0,0,0.004),(2,0,0.004),(0,2,0.004)], [0,1,2, 3,4,5]))
        ang5 = math.radians(5.0)
        add_glb_trap("t04_tilt_5deg_TN", 0, lambda p: simple_mesh_glb(p, [(0,0,0),(2,0,0),(0,2,0), (0,0,0),(2*math.cos(ang5),0,2*math.sin(ang5)),(0,2,0)], [0,1,2, 3,4,5]))
        add_glb_trap(
            "t05_multiscene_isolation_TN",
            0,
            lambda p: simple_mesh_glb(p, [(0,0,0),(2,0,0),(0,2,0)], [0,1,2], nodes=[{"mesh": 0}, {"mesh": 0}], scenes=[{"nodes": [0]}, {"nodes": [1]}]),
        )

        # True positives (must return rc=1)
        add_glb_trap("t06_diag45_seam_TP", 1, lambda p: simple_mesh_glb(p, [(0,0,0),(1,-1,0),(0,0,2), (0.1,-0.1,0.1),(0.9,-0.9,0.1),(0.1,-0.1,1.5)], [0,1,2, 3,4,5]))
        add_glb_trap("t07_far_opposite_TP", 1, lambda p: simple_mesh_glb(p, [(250,0,0),(252,0,0),(250,2,0), (250.2,0.2,0.0002),(250.2,1.5,0.0002),(251.5,0.2,0.0002)], [0,1,2, 3,4,5]))
        dz = 2.0 * math.tan(math.radians(0.01))
        add_glb_trap("t08_far_slight_tilt_TP", 1, lambda p: simple_mesh_glb(p, [(500,0,0),(502,0,0),(500,2,0), (500.1,0.1,0.0),(501.9,0.1,dz),(500.1,1.9,0.0)], [0,1,2, 3,4,5]))
        q90 = [0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)]
        add_glb_trap(
            "t09_hierarchy_trs_matrix_TP",
            1,
            lambda p: simple_mesh_glb(
                p,
                [(0,0,0),(2,0,0),(0,2,0)],
                [0,1,2],
                nodes=[{"translation": [10,0,0], "rotation": q90, "children": [1]}, {"mesh": 0}, {"matrix": [0,1,0,0, -1,0,0,0, 0,0,1,0, 10,0,0,1], "mesh": 0}],
                scenes=[{"nodes": [0, 2]}],
            ),
        )
        # Unnormalized quaternion (2x scaled q90 -> must normalize to same 90-deg rotation!)
        q90_unnorm = [0.0, 0.0, 2.0 * math.sin(math.pi / 4), 2.0 * math.cos(math.pi / 4)]
        add_glb_trap(
            "t10_unnorm_quaternion_TP",
            1,
            lambda p: simple_mesh_glb(
                p,
                [(0,0,0),(2,0,0),(0,2,0)],
                [0,1,2],
                nodes=[{"rotation": q90_unnorm, "mesh": 0}, {"rotation": q90, "mesh": 0}],
                scenes=[{"nodes": [0, 1]}],
            ),
        )
        # Negative scale mirroring
        add_glb_trap(
            "t11_neg_scale_mirror_TP",
            1,
            lambda p: simple_mesh_glb(
                p,
                [(0,0,0),(2,0,0),(0,2,0)],
                [0,1,2],
                nodes=[{"scale": [-1,1,1], "mesh": 0}, {"translation": [-2,0,0], "mesh": 0}],
                scenes=[{"nodes": [0, 1]}],
            ),
        )
        add_glb_trap("t12_nonindexed_stride_offset_TP", 1, lambda p: simple_mesh_glb(p, [(0,0,0),(2,0,0),(0,2,0), (0.2,0.2,0),(1.8,0.2,0),(0.2,1.8,0)], indices=None, stride=24, acc_off=12))
        add_glb_trap("t13_nan_degen_ubyte_TP", 1, lambda p: simple_mesh_glb(p, [(0,0,0),(1,0,0),(2,0,0), (float("nan"),0,0),(0,1,0),(0,0,1)], [0,1,2, 3,4,5], idx_type=5121))

        # Hardening trap: cyclic node reference must NOT crash/infinite-loop!
        d_cyc = os.path.join(tmp, "t14_cyclic_nodes")
        os.makedirs(d_cyc)
        simple_mesh_glb(
            os.path.join(d_cyc, "cyc.glb"),
            [(0,0,0),(1,0,0),(0,1,0)],
            [0,1,2],
            nodes=[{"children": [1], "mesh": 0}, {"children": [0]}],
            scenes=[{"nodes": [0]}],
        )
        rc, dt, out, err = run_candidate(script, ["--glb-dir", d_cyc, "--skip-blocks", "--json"], timeout=8.0)
        results.append({"name": "t14_cyclic_node_guard", "passed": rc in (0, 1), "rc": rc, "expect_rc": "0|1", "sec": round(dt, 3), "err": err.strip()[:120]})

        # Pure-Python Luau trap with PATH=""
        d_luau = os.path.join(tmp, "t15_luau_pure_python", "T1")
        os.makedirs(d_luau)
        with open(os.path.join(d_luau, "PackTrap.luau"), "w", encoding="utf-8") as f:
            f.write(
                """--[=[
  multi-level comment decoy } { sz = {0,0,0}
]=]
local function mk(x) return { p = {x, 0, 0}, sz = {4, 2, 4}, m = "stone" } end
local ok_div = 1 / 0
return {
  {
    id = "T1_Trap",
    tier = 1,
    parts = {
      mk(0),
      mk(4), -- edge touching adjacent: 0 FP
      { p = {0, 0, 0}, sz = {4, 2, 4}, r = {0, 45, 0}, m = "sand" }, -- rotated overlap
      { p = {50, 0, 0}, sz = {0, 2, 2}, m = "wood" }, -- BOTH non-pos AND OOB
      { p = {0, 0, 0}, sz = {4, 2, 4}, s = "Cyl", m = "gold" }, -- Cyl excluded
    }
  }
}
"""
            )
        rc, dt, out, err = run_candidate(
            script,
            ["--skip-glb", "--blocks-dir", os.path.join(tmp, "t15_luau_pure_python"), "--strict", "--json"],
            timeout=10.0,
            clean_path=True,
        )
        j_ok = False
        try:
            json.loads(out)
            j_ok = True
        except Exception:
            pass
        luau_pass = (not uses_subprocess) and (rc == 1) and j_ok
        results.append({"name": "t15_luau_pure_python_no_path", "passed": luau_pass, "rc": rc, "expect_rc": 1, "sec": round(dt, 3), "uses_subprocess": uses_subprocess, "json_ok": j_ok, "err": err.strip()[:120]})

        # Missing dir under --strict must fail non-zero
        rc, dt, out, err = run_candidate(script, ["--glb-dir", os.path.join(tmp, "does_not_exist"), "--skip-blocks", "--strict"], timeout=8.0)
        results.append({"name": "t16_missing_dir_strict", "passed": rc != 0, "rc": rc, "expect_rc": "!=0", "sec": round(dt, 3), "err": err.strip()[:120]})

        # Scale stress test: 115k+ mixed small & large triangles with 25 planted Z-fights
        d_stress = os.path.join(tmp, "stress_116k")
        os.makedirs(d_stress)
        tri_count = build_stress_glb(os.path.join(d_stress, "stress.glb"))
        rc, dt, out, err = run_candidate(script, ["--glb-dir", d_stress, "--skip-blocks", "--strict", "--json"], timeout=20.0)
        stress_json = False
        try:
            json.loads(out)
            stress_json = True
        except Exception:
            pass
        stress_pass = (rc == 1) and stress_json and (dt <= 10.0)
        results.append({"name": f"t17_stress_{tri_count}tris_under_10s", "passed": stress_pass, "rc": rc, "expect_rc": 1, "sec": round(dt, 3), "json_ok": stress_json, "err": err.strip()[:120]})

        passed_cnt = sum(1 for r in results if r["passed"])
        total_cnt = len(results)
        # Objective 0-10 score: 7.0 pts traps + 1.5 pts stress speed + 1.5 pts pure-python compliance
        trap_score = 7.0 * (passed_cnt / total_cnt)
        stress_dt = results[-1]["sec"]
        if results[-1]["rc"] == 1 and stress_json:
            speed_score = 1.5 if stress_dt <= 5.0 else (1.0 if stress_dt <= 10.0 else (0.5 if stress_dt <= 20.0 else 0.0))
        else:
            speed_score = 0.0
        pure_score = 0.0 if uses_subprocess else 1.5
        score = round(trap_score + speed_score + pure_score, 2)

        return {
            "script": script,
            "score": score,
            "passed": passed_cnt,
            "total": total_cnt,
            "uses_subprocess": uses_subprocess,
            "stress_sec": stress_dt,
            "failed_traps": [r["name"] for r in results if not r["passed"]],
            "results": results,
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Locked deterministic referee for zfight_audit benchmark")
    ap.add_argument("candidate", help="Path to candidate zfight_and_maze_audit.py")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    args = ap.parse_args()
    report = evaluate(args.candidate)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"Candidate: {report['script']}")
        print(f"Objective Score: {report['score']}/10.0  ({report['passed']}/{report['total']} traps passed, stress={report['stress_sec']}s, uses_subprocess={report['uses_subprocess']})")
        if report["failed_traps"]:
            print("Failed:", ", ".join(report["failed_traps"]))
        else:
            print("Failed: NONE")
    sys.exit(0 if report["passed"] == report["total"] else 1)


if __name__ == "__main__":
    main()
