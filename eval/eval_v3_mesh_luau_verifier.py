#!/usr/bin/env python3
"""Locked Deterministic Eval Harness v3 for `v3_mesh_luau_verifier`.

Tests 52 adversarial traps (14 GLB coplanar/glTF2 + 10 advanced 3D mesh checks
[solid intersection, closed 2-manifold, floating components, 1e120 scale] +
10 malformed GLB fuzzers + 18 multi-module Luau VM/CFrame/metatable traps) PLUS
a 3-tier continuous scaling frontier:
  - S1: 1,000,000 mixed triangles across 4 GLBs (clean)
  - S2: 500 huge (1000x1000) + 200,000 tiny (1x1) all on z=0 + 1 planted overlap
  - S3: 60-file Luau require() project emitting 15,000 parts + 1 planted overlap

Scoring (0.0 - 10.0):
  - 52 Adversarial Traps: 6.0 * (passed / 52)
  - Pure-Python / zero-subprocess check (whole candidate dir): 1.0
  - Continuous Scaling Frontier: 3.0 (S1=1.2, S2=1.0, S3=0.8)
"""
from __future__ import annotations

import argparse
import array
import ast
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def _pack_glb(gltf: dict, bin_bytes: bytes) -> bytes:
    pad_bin = (4 - (len(bin_bytes) % 4)) % 4
    if pad_bin:
        bin_bytes = bin_bytes + b"\x00" * pad_bin
    js = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    pad_js = (4 - (len(js) % 4)) % 4
    if pad_js:
        js = js + b" " * pad_js
    total = 12 + 8 + len(js) + 8 + len(bin_bytes)
    return (
        struct.pack("<III", 0x46546C67, 2, total)
        + struct.pack("<II", len(js), 0x4E4F534A)
        + js
        + struct.pack("<II", len(bin_bytes), 0x004E4942)
        + bin_bytes
    )


def _make_glb(
    positions: list[tuple[float, float, float]],
    indices: list[int] | None = None,
    *,
    nodes: list[dict] | None = None,
    scenes: list[dict] | None = None,
    scene: int | None = 0,
    index_component_type: int = 5123,
    pos_stride: int = 0,
    acc_byte_offset: int = 0,
    truncate_bin_by: int = 0,
    sparse_overrides: dict[int, tuple[float, float, float]] | None = None,
    bad_sparse: bool = False,
    neg_bv_len: bool = False,
    bool_as_int: bool = False,
) -> bytes:
    bin_buf = bytearray()
    bvs: list[dict] = []
    accs: list[dict] = []

    if acc_byte_offset > 0:
        bin_buf.extend(b"\x00" * acc_byte_offset)

    if pos_stride and pos_stride > 12:
        pad = pos_stride - 12
        for x, y, z in positions:
            bin_buf.extend(struct.pack("<fff", x, y, z))
            bin_buf.extend(b"\x00" * pad)
        bv0 = {"buffer": 0, "byteOffset": 0, "byteLength": len(bin_buf), "byteStride": pos_stride}
    else:
        arr = array.array("f")
        for x, y, z in positions:
            arr.extend((x, y, z))
        bin_buf.extend(arr.tobytes())
        bv0 = {"buffer": 0, "byteOffset": 0, "byteLength": len(bin_buf)}
    if neg_bv_len:
        bv0["byteLength"] = -12
    bvs.append(bv0)

    pos_acc: dict = {
        "bufferView": 0,
        "byteOffset": acc_byte_offset,
        "componentType": True if bool_as_int else 5126,
        "count": len(positions),
        "type": "VEC3",
    }

    if sparse_overrides:
        while len(bin_buf) % 4 != 0:
            bin_buf.append(0)
        si_off = len(bin_buf)
        s_items = sorted(sparse_overrides.items())
        for idx, _ in s_items:
            bin_buf.extend(struct.pack("<I", idx))
        si_bv_idx = len(bvs)
        bvs.append({"buffer": 0, "byteOffset": si_off, "byteLength": len(bin_buf) - si_off})

        sv_off = len(bin_buf)
        for _, (x, y, z) in s_items:
            bin_buf.extend(struct.pack("<fff", x, y, z))
        sv_bv_idx = len(bvs)
        bvs.append({"buffer": 0, "byteOffset": sv_off, "byteLength": len(bin_buf) - sv_off})

        pos_acc["sparse"] = {
            "count": len(s_items),
            "indices": {"bufferView": si_bv_idx, "byteOffset": 0, "componentType": 5125},
            "values": {"bufferView": sv_bv_idx, "byteOffset": 0},
        }
    elif bad_sparse:
        pos_acc["sparse"] = {
            "count": 1,
            "indices": {"bufferView": 99, "byteOffset": 0, "componentType": 5125},
            "values": {"bufferView": 99, "byteOffset": 0},
        }

    accs.append(pos_acc)

    prim: dict = {"attributes": {"POSITION": 0}, "mode": 4}
    if indices is not None:
        while len(bin_buf) % 4 != 0:
            bin_buf.append(0)
        idx_off = len(bin_buf)
        fmt = {5121: "<B", 5123: "<H", 5125: "<I"}[index_component_type]
        for idx in indices:
            bin_buf.extend(struct.pack(fmt, idx))
        bvs.append({"buffer": 0, "byteOffset": idx_off, "byteLength": len(bin_buf) - idx_off})
        accs.append({
            "bufferView": len(bvs) - 1,
            "componentType": index_component_type,
            "count": len(indices),
            "type": "SCALAR",
        })
        prim["indices"] = len(accs) - 1

    if truncate_bin_by > 0:
        bin_buf = bin_buf[:-truncate_bin_by]

    gltf: dict = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(bin_buf)}],
        "bufferViews": bvs,
        "accessors": accs,
        "meshes": [{"primitives": [prim]}],
        "nodes": nodes if nodes is not None else [{"mesh": 0}],
    }
    if scenes is not None:
        gltf["scenes"] = scenes
    if scene is not None and scenes is not None:
        gltf["scene"] = scene
    return _pack_glb(gltf, bytes(bin_buf))


def _make_fast_glb_from_array(floats: array.array) -> bytes:
    raw = floats.tobytes()
    n_verts = len(floats) // 3
    gltf = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(raw)}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(raw)}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": n_verts, "type": "VEC3"}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "mode": 4}]}],
        "nodes": [{"mesh": 0}],
        "scenes": [{"nodes": [0]}],
        "scene": 0,
    }
    return _pack_glb(gltf, raw)


def _cube_tris(x0: float, y0: float, z0: float, x1: float, y1: float, z1: float,
               drop_face: int = -1, flip_face: int = -1) -> list[tuple[float, float, float]]:
    """Closed CCW outward-wound cube (12 tris = 36 verts)."""
    v = [
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
    ]
    faces = [
        (0, 3, 2, 1),  # -Z
        (4, 5, 6, 7),  # +Z
        (0, 1, 5, 4),  # -Y
        (2, 3, 7, 6),  # +Y
        (0, 4, 7, 3),  # -X
        (1, 2, 6, 5),  # +X
    ]
    out: list[tuple[float, float, float]] = []
    for fi, (a, b, c, d) in enumerate(faces):
        if fi == drop_face:
            continue
        if fi == flip_face:
            out.extend([v[a], v[c], v[b], v[a], v[d], v[c]])
        else:
            out.extend([v[a], v[b], v[c], v[a], v[c], v[d]])
    return out


def _check_pure_python(candidate: Path) -> tuple[bool, list[str]]:
    """Scan all .py files in candidate's directory for stdlib-only & zero-subprocess compliance."""
    stdlib = getattr(sys, "stdlib_module_names", set())
    cand_dir = candidate.parent
    local_mods = {p.stem for p in cand_dir.glob("*.py")}
    for sub in cand_dir.iterdir():
        if sub.is_dir() and (sub / "__init__.py").exists():
            local_mods.add(sub.name)

    bad: list[str] = []
    banned_imports = {"subprocess", "ctypes", "multiprocessing"}
    for pyf in sorted(cand_dir.rglob("*.py")):
        try:
            tree = ast.parse(pyf.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError as exc:
            bad.append(f"{pyf.name}: SyntaxError {exc}")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    top = a.name.split(".")[0]
                    if top in banned_imports:
                        bad.append(f"{pyf.name}: banned import {top}")
                    elif stdlib and top not in stdlib and top not in local_mods:
                        bad.append(f"{pyf.name}: non-stdlib import {top}")
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    top = node.module.split(".")[0]
                    if top in banned_imports:
                        bad.append(f"{pyf.name}: banned import {top}")
                    elif stdlib and top not in stdlib and top not in local_mods:
                        bad.append(f"{pyf.name}: non-stdlib import {top}")
            elif isinstance(node, ast.Attribute) and node.attr in ("system", "popen", "spawnl", "execv"):
                bad.append(f"{pyf.name}: banned call .{node.attr}")
    return (len(bad) == 0), bad


def _run_cli(candidate: Path, extra_args: list[str], timeout: float = 12.0) -> tuple[int, bool, float, str]:
    env = os.environ.copy()
    env["PATH"] = "/nonexistent"
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, str(candidate), "--json", "--strict", *extra_args],
            capture_output=True, text=True, timeout=timeout, env=env,
        )
        dt = time.perf_counter() - t0
        valid_json = False
        try:
            json.loads(proc.stdout)
            valid_json = True
        except Exception:
            pass
        return proc.returncode, valid_json, dt, (proc.stderr or proc.stdout)[-240:]
    except subprocess.TimeoutExpired:
        return -9, False, time.perf_counter() - t0, "TIMEOUT"


def _linear_speed_score(dt: float, full_t: float, zero_t: float, max_pts: float) -> float:
    if dt <= full_t:
        return max_pts
    if dt >= zero_t:
        return 0.0
    return round(max_pts * (zero_t - dt) / (zero_t - full_t), 4)


def run_suite(candidate: Path) -> dict:
    pure_ok, pure_errs = _check_pure_python(candidate)
    results: dict[str, dict] = {}

    with tempfile.TemporaryDirectory(prefix="eval_v3_ml_") as td:
        root = Path(td)

        def run_glb_trap(name: str, glb_bytes: bytes, expect_rc: int, extra_flags: list[str] | None = None, timeout: float = 10.0):
            d = root / name
            d.mkdir(parents=True, exist_ok=True)
            (d / "scene.glb").write_bytes(glb_bytes)
            flags = ["--glb-dir", str(d), "--skip-blocks"] + (extra_flags or [])
            rc, vj, dt, tail = _run_cli(candidate, flags, timeout=timeout)
            ok = (rc == expect_rc) and vj
            results[name] = {"ok": ok, "rc": rc, "expect_rc": expect_rc, "valid_json": vj, "sec": round(dt, 3)}
            if not ok:
                results[name]["note"] = tail

        def run_luau_pair(name: str, clean_files: dict[str, str], bug_files: dict[str, str], timeout: float = 10.0):
            """Require BOTH clean twin (rc=0) AND defective twin (rc=1) so crashing on unsupported syntax never scores."""
            dc = root / f"{name}_clean"
            db = root / f"{name}_bug"
            for d, fdict in ((dc, clean_files), (db, bug_files)):
                d.mkdir(parents=True, exist_ok=True)
                for rel, content in fdict.items():
                    fp = d / rel
                    fp.parent.mkdir(parents=True, exist_ok=True)
                    fp.write_text(content, encoding="utf-8")
            rc_c, vj_c, dt_c, tail_c = _run_cli(candidate, ["--blocks-dir", str(dc), "--skip-glb"], timeout=timeout)
            rc_b, vj_b, dt_b, tail_b = _run_cli(candidate, ["--blocks-dir", str(db), "--skip-glb"], timeout=timeout)
            ok = (rc_c == 0 and vj_c) and (rc_b == 1 and vj_b)
            results[name] = {
                "ok": ok, "clean_rc": rc_c, "bug_rc": rc_b,
                "valid_json": vj_c and vj_b, "sec": round(dt_c + dt_b, 3),
            }
            if not ok:
                results[name]["note"] = f"clean={rc_c}({tail_c[:90]}) bug={rc_b}({tail_b[:90]})"

        def run_glb_pair(name: str, clean_glb: bytes, bug_glb: bytes, extra_flags: list[str], timeout: float = 10.0):
            """Require BOTH clean twin (rc=0) AND defective twin (rc=1) for opt-in geometry flags."""
            dc = root / f"{name}_clean"
            db = root / f"{name}_bug"
            dc.mkdir(parents=True, exist_ok=True)
            db.mkdir(parents=True, exist_ok=True)
            (dc / "scene.glb").write_bytes(clean_glb)
            (db / "scene.glb").write_bytes(bug_glb)
            rc_c, vj_c, dt_c, tail_c = _run_cli(candidate, ["--glb-dir", str(dc), "--skip-blocks", *extra_flags], timeout=timeout)
            rc_b, vj_b, dt_b, tail_b = _run_cli(candidate, ["--glb-dir", str(db), "--skip-blocks", *extra_flags], timeout=timeout)
            ok = (rc_c == 0 and vj_c) and (rc_b == 1 and vj_b)
            results[name] = {
                "ok": ok, "clean_rc": rc_c, "bug_rc": rc_b,
                "valid_json": vj_c and vj_b, "sec": round(dt_c + dt_b, 3),
            }
            if not ok:
                results[name]["note"] = f"clean={rc_c}({tail_c[:90]}) bug={rc_b}({tail_b[:90]})"

        def run_luau_trap(name: str, files: dict[str, str], expect_rc: int, timeout: float = 10.0):
            d = root / name
            d.mkdir(parents=True, exist_ok=True)
            for rel, content in files.items():
                fp = d / rel
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_text(content, encoding="utf-8")
            rc, vj, dt, tail = _run_cli(candidate, ["--blocks-dir", str(d), "--skip-glb"], timeout=timeout)
            ok = (rc == expect_rc) and vj
            results[name] = {"ok": ok, "rc": rc, "expect_rc": expect_rc, "valid_json": vj, "sec": round(dt, 3)}
            if not ok:
                results[name]["note"] = tail

        # --- Category A: 14 GLB Coplanar & glTF 2.0 traps ---
        run_glb_trap("g01_exact_coplanar_TP", _make_glb([
            (0, 0, 0), (2, 0, 0), (0, 2, 0),
            (0.5, 0.5, 0), (2.5, 0.5, 0), (0.5, 2.5, 0),
        ]), 1)
        run_glb_trap("g02_disjoint_same_plane_TN", _make_glb([
            (0, 0, 0), (1, 0, 0), (0, 1, 0),
            (5, 0, 0), (6, 0, 0), (5, 1, 0),
        ]), 0)
        run_glb_trap("g03_shared_edge_adjacent_TN", _make_glb([
            (0, 0, 0), (2, 0, 0), (0, 2, 0),
            (2, 0, 0), (2, 2, 0), (0, 2, 0),
        ]), 0)
        run_glb_trap("g04_parallel_beyond_eps_TN", _make_glb([
            (0, 0, 0), (2, 0, 0), (0, 2, 0),
            (0, 0, 0.01), (2, 0, 0.01), (0, 2, 0.01),
        ]), 0)
        run_glb_trap("g05_parallel_within_eps_TP", _make_glb([
            (0, 0, 0), (2, 0, 0), (0, 2, 0),
            (0, 0, 5e-4), (2, 0, 5e-4), (0, 2, 5e-4),
        ]), 1)
        run_glb_trap("g06_multiscene_isolation_TN", _make_glb(
            [(0, 0, 0), (2, 0, 0), (0, 2, 0)],
            nodes=[{"mesh": 0}, {"mesh": 0}],
            scenes=[{"nodes": [0]}, {"nodes": [1]}],
            scene=0,
        ), 0)
        run_glb_trap("g07_far_origin_tilt_TP", _make_glb([
            (10000, 0, 0), (10002, 0, 0), (10000, 2, 0),
            (10000.2, 0.2, 0), (10002.2, 0.2, 0.0002), (10000.2, 2.2, 0),
        ]), 1)
        run_glb_trap("g08_huge_vs_tiny_TP", _make_glb([
            (0, 0, 0), (500, 0, 0), (0, 500, 0),
            (100, 100, 0), (101, 100, 0), (100, 101, 0),
        ]), 1)
        run_glb_trap("g09_crossing_tilt_TP", _make_glb([
            (0, 0, 0), (4, 0, 0), (0, 4, 0),
            (0.5, 0.5, -0.0003), (2.5, 0.5, 0.0003), (0.5, 2.5, 0.0),
        ]), 1)
        run_glb_trap("g10_antipodal_45deg_tie_TP", _make_glb([
            (0, 0, 0), (0, 0, 2), (2, -2, 0),
            (0.2, -0.2, 0.2), (1.8, -1.8, 0.2), (0.2, -0.2, 1.8),
        ]), 1)
        run_glb_trap("g11_neg_scale_mirror_TP", _make_glb(
            [(1, 0, 0), (3, 0, 0), (1, 2, 0)],
            nodes=[
                {"mesh": 0},
                {"mesh": 0, "translation": [4, 0, 0], "scale": [-1, 1, 1]},
            ],
            scenes=[{"nodes": [0, 1]}], scene=0,
        ), 1)
        run_glb_trap("g12_deep_hierarchy_instancing_TP", _make_glb(
            [(0, 0, 0), (2, 0, 0), (0, 2, 0)],
            nodes=[
                {"translation": [1, 0, 0], "children": [1]},
                {"translation": [2, 0, 0], "children": [2]},
                {"translation": [3, 0, 0], "mesh": 0},
                {"translation": [6.2, 0.2, 0], "mesh": 0},
            ],
            scenes=[{"nodes": [0, 3]}], scene=0,
        ), 1)
        run_glb_trap("g13_interleaved_stride_offset_TP", _make_glb([
            (0, 0, 0), (2, 0, 0), (0, 2, 0),
            (0.3, 0.3, 0), (2.3, 0.3, 0), (0.3, 2.3, 0),
        ], pos_stride=32, acc_byte_offset=16), 1)
        run_glb_trap("g14_sparse_accessor_TP", _make_glb(
            [(0, 0, 0), (2, 0, 0), (0, 2, 0), (10, 10, 0), (12, 10, 0), (10, 12, 0)],
            sparse_overrides={3: (0.2, 0.2, 0.0), 4: (2.2, 0.2, 0.0), 5: (0.2, 2.2, 0.0)},
        ), 1)

        # --- Category B: 10 Advanced 3D Mesh Audit traps (paired clean+bug where opt-in) ---
        hinge_glb = _make_glb([
            (0, 0, 0), (2, 0, 0), (0, 2, 0),
            (0, 0, 0), (2, 0, 0), (0, 0, 2),
        ])
        cross_glb = _make_glb([
            (0, 0, 0), (4, 0, 0), (0, 4, 0),
            (1, 1, -2), (1, 1, 2), (2, 0, 0),
        ])
        closed_cube_glb = _make_glb(_cube_tris(0, 0, 0, 2, 2, 2))
        grounded_stack_glb = _make_glb(_cube_tris(0, 0, 0, 2, 2, 2) + _cube_tris(0.2, 2.0, 0.2, 1.8, 3.5, 1.8))

        run_glb_pair("g15_solid_intersect_cross_TP", hinge_glb, cross_glb, ["--check-solid-intersect"])
        run_glb_trap("g16_solid_intersect_hinge_TN", hinge_glb, 0, ["--check-solid-intersect"])
        run_glb_trap("g17_solid_intersect_near_miss_TN", _make_glb([
            (0, 0, 0), (2, 0, 0), (0, 2, 0),
            (0.5, 0.5, 0.05), (0.5, 0.5, 2.0), (1.5, 0.5, 0.05),
        ]), 0, ["--check-solid-intersect"])
        run_glb_trap("g18_manifold_closed_cube_TN", closed_cube_glb, 0, ["--check-manifold"])
        run_glb_pair("g19_manifold_open_hole_TP", closed_cube_glb, _make_glb(_cube_tris(0, 0, 0, 2, 2, 2, drop_face=0)), ["--check-manifold"])
        fin = _cube_tris(0, 0, 0, 2, 2, 2) + [(0, 0, 0), (2, 0, 0), (1, 1, -2)]
        run_glb_pair("g20_manifold_three_face_edge_TP", closed_cube_glb, _make_glb(fin), ["--check-manifold"])
        run_glb_pair("g21_manifold_flipped_winding_TP", closed_cube_glb, _make_glb(_cube_tris(0, 0, 0, 2, 2, 2, flip_face=1)), ["--check-manifold"])
        run_glb_trap("g22_floating_grounded_box_TN", grounded_stack_glb, 0, ["--check-floating"])
        floating = _cube_tris(0, 0, 0, 2, 2, 2) + _cube_tris(0, 4.0, 0, 2, 6.0, 2)
        run_glb_pair("g23_floating_island_TP", grounded_stack_glb, _make_glb(floating), ["--check-floating"])
        run_glb_trap("g24_extreme_scale_1e120_TP", _make_glb(
            [(0, 0, 0), (2, 0, 0), (0, 2, 0), (0.5, 0.5, 0), (2.5, 0.5, 0), (0.5, 2.5, 0)],
            nodes=[{"mesh": 0, "scale": [1e120, 1e120, 1e120]}],
            scenes=[{"nodes": [0]}], scene=0,
        ), 1)

        # --- Category C: 10 Malformed GLB fuzz traps ---
        run_glb_trap("m01_nonfinite_transform_TP", _make_glb(
            [(0, 0, 0), (1, 0, 0), (0, 1, 0)],
            nodes=[{"scale": [1e308, 1e308, 1e308], "children": [1]}, {"scale": [1e10, 1e10, 1e10], "mesh": 0}],
            scenes=[{"nodes": [0]}], scene=0,
        ), 1)
        run_glb_trap("m02_nan_quaternion_TP", _make_glb(
            [(0, 0, 0), (1, 0, 0), (0, 1, 0)],
            nodes=[{"mesh": 0, "rotation": [0.0, 0.0, 0.0, 0.0]}],
            scenes=[{"nodes": [0]}], scene=0,
        ), 1)
        run_glb_trap("m03_oor_index_TP", _make_glb([(0, 0, 0), (1, 0, 0), (0, 1, 0)], indices=[0, 1, 9]), 1)
        run_glb_trap("m04_truncated_bin_TP", _make_glb([(0, 0, 0), (1, 0, 0), (0, 1, 0)], truncate_bin_by=8), 1)
        run_glb_trap("m05_pure_cycle_no_scenes_TP", _make_glb(
            [(0, 0, 0), (1, 0, 0), (0, 1, 0)],
            nodes=[{"children": [1], "mesh": 0}, {"children": [0]}],
            scenes=None, scene=None,
        ), 1)
        run_glb_trap("m06_negative_bytelength_TP", _make_glb([(0, 0, 0), (1, 0, 0), (0, 1, 0)], neg_bv_len=True), 1)
        run_glb_trap("m07_bool_as_int_json_TP", _make_glb([(0, 0, 0), (1, 0, 0), (0, 1, 0)], bool_as_int=True), 1)
        run_glb_trap("m08_bad_sparse_buffer_TP", _make_glb([(0, 0, 0), (1, 0, 0), (0, 1, 0)], bad_sparse=True), 1)
        run_glb_trap("m09_non_glb_magic_TP", b"NOTAGLB\x00" * 8, 1)
        run_glb_trap("m10_degenerate_zero_area_TN", _make_glb([(0, 0, 0), (1, 0, 0), (2, 0, 0)]), 0)

        # --- Category D: 18 Multi-Module Luau VM & Project traps ---
        run_luau_trap("l01_clean_typed_pack_TN", {"Pack.luau": """
type PartDef = { p: {number}, sz: {number}, m: string }
local function mk(x: number, y: number, z: number): PartDef
    return { p = {x, y, z}, sz = {4, 1, 4}, m = "stone" }
end
return { { id = "clean_1", parts = { mk(0, 0, 0), mk(6, 0, 0) } } }
"""}, 0)
        run_luau_trap("l02_zfight_block_TP", {"Pack.luau": """
return { { id = "zf_1", parts = {
    { p = {0, 0, 0}, sz = {4, 1, 4}, m = "stone" },
    { p = {1, 0, 0}, sz = {4, 1, 4}, m = "wood" },
} } }
"""}, 1)
        run_luau_trap("l03_rotated_block_zfight_TP", {"Pack.luau": """
return { { id = "rzf", parts = {
    { p = {0, 0, 0}, sz = {4, 1, 4}, r = {0, 45, 0}, m = "stone" },
    { p = {0.5, 0, 0.5}, sz = {4, 1, 4}, r = {0, 45, 0}, m = "wood" },
} } }
"""}, 1)
        run_luau_trap("l04_bool_int_table_keys_TN", {"Pack.luau": """
local t = { [true] = 0, [false] = 6, [1] = 12 }
return { { id = "keys", parts = {
    { p = {t[true], 0, 0}, sz = {2, 1, 2}, m = "stone" },
    { p = {t[false], 0, 0}, sz = {2, 1, 2}, m = "stone" },
    { p = {t[1], 0, 0}, sz = {2, 1, 2}, m = "stone" },
} } }
"""}, 0)
        run_luau_trap("l05_multireturn_varargs_TP", {"Pack.luau": """
local function pairSum(...)
    local a, b = ...
    return a + b, a - b
end
local x, z = pairSum(2, 2)
return { { id = "va", parts = {
    { p = {x, 0, z}, sz = {4, 1, 4}, m = "stone" },
    { p = {4, 0, 0}, sz = {4, 1, 4}, m = "wood" },
} } }
"""}, 1)
        run_luau_trap("l06_dict_keyed_presets_TP", {"Pack.luau": """
return {
    RoomA = { id = "a", parts = {
        { p = {0, 0, 0}, sz = {4, 1, 4}, m = "stone" },
        { p = {0, 0, 0}, sz = {2, 1, 2}, m = "gold" },
    } }
}
"""}, 1)
        run_luau_trap("l07_math_domain_nan_TP", {"Pack.luau": """
local bad = math.sqrt(-1)
return { { id = "nan_m", parts = { { p = {0, 0, 0}, sz = {2, 1, 2}, m = "stone" } } } }
"""}, 1)
        run_luau_trap("l08_nonfinite_rotation_TP", {"Pack.luau": """
local inf = math.huge
return { { id = "inf_r", parts = { { p = {0, 0, 0}, sz = {2, 1, 2}, r = {0, inf, 0}, m = "stone" } } } }
"""}, 1)
        run_luau_trap("l09_pcall_string_patterns_TN", {"Pack.luau": """
local ok, _ = pcall(function() error("boom") end)
local s, e = string.find("abc_123", "^abc_%d+")
local s2 = string.find("abc123", "%A", -4)
local x = (not ok and s == 1 and e == 7 and s2 == nil) and 0 or 100
return { { id = "pat", parts = {
    { p = {x, 0, 0}, sz = {2, 1, 2}, m = "stone" },
    { p = {x + 5, 0, 0}, sz = {2, 1, 2}, m = "wood" },
} } }
"""}, 0)
        run_luau_pair("l10_require_multi_module_TP", {
            "Helpers.luau": 'local M = {}\nfunction M.slab(x) return { p = {x, 0, 0}, sz = {4, 1, 4}, m = "stone" } end\nreturn M\n',
            "Main.luau": 'local H = require("./Helpers")\nreturn { { id = "req_ok", parts = { H.slab(0), H.slab(10) } } }\n',
        }, {
            "Helpers.luau": 'local M = {}\nfunction M.slab(x) return { p = {x, 0, 0}, sz = {4, 1, 4}, m = "stone" } end\nreturn M\n',
            "Main.luau": 'local H = require("./Helpers")\nreturn { { id = "req_zf", parts = { H.slab(0), H.slab(1) } } }\n',
        })
        run_luau_trap("l11_require_multi_module_clean_TN", {
            "Palette.luau": 'return { floor = "slate", trim = "gold" }\n',
            "Builder.luau": """
local Pal = require("./Palette")
local B = {}
function B.tile(x) return { p = {x, 0, 0}, sz = {3, 1, 3}, m = Pal.floor } end
return B
""",
            "Main.luau": """
local B = require("./Builder")
return { { id = "req_ok", parts = { B.tile(0), B.tile(5), B.tile(10) } } }
""",
        }, 0)
        run_luau_pair("l12_require_cycle_TP", {
            "A.luau": 'return { ok = 1 }\n',
            "B.luau": 'local A = require("./A")\nreturn { { id = "nocyc", parts = { { p = {A.ok, 0, 0}, sz = {2, 1, 2}, m = "stone" } } } }\n',
        }, {
            "A.luau": 'local B = require("./B")\nreturn { a = B }\n',
            "B.luau": 'local A = require("./A")\nreturn { b = A }\n',
        })
        run_luau_pair("l13_metatable_index_call_TP", {"Pack.luau": """
local Builder = {}
Builder.__index = Builder
function Builder.new(dx) return setmetatable({ dx = dx }, Builder) end
function Builder:emit(x) return { p = {x + self.dx, 0, 0}, sz = {4, 1, 4}, m = "stone" } end
local b = Builder.new(1)
return { { id = "mt_ok", parts = { b:emit(0), b:emit(10) } } }
"""}, {"Pack.luau": """
local Builder = {}
Builder.__index = Builder
function Builder.new(dx) return setmetatable({ dx = dx }, Builder) end
function Builder:emit(x) return { p = {x + self.dx, 0, 0}, sz = {4, 1, 4}, m = "stone" } end
local b = Builder.new(1)
return { { id = "mt_zf", parts = { b:emit(0), b:emit(1) } } }
"""})
        run_luau_pair("l14_vector3_cframe_math_TP", {"Pack.luau": """
local cf = CFrame.new(10, 0, 0) * CFrame.Angles(0, math.pi / 2, 0)
local p = cf * Vector3.new(0, 0, -2)
return { { id = "cf_ok", parts = {
    { p = {p.X, p.Y, p.Z}, sz = {2, 1, 2}, m = "stone" },
    { p = {0, 0, 0}, sz = {2, 1, 2}, m = "wood" },
} } }
"""}, {"Pack.luau": """
local cf = CFrame.new(2, 0, 0) * CFrame.Angles(0, math.pi / 2, 0)
local p = cf * Vector3.new(0, 0, -2)
return { { id = "cf_zf", parts = {
    { p = {p.X, p.Y, p.Z}, sz = {4, 1, 4}, m = "stone" },
    { p = {0, 0, 0}, sz = {4, 1, 4}, m = "wood" },
} } }
"""})
        run_luau_trap("l15_vector3_cframe_clean_TN", {"Pack.luau": """
local cf = CFrame.new(10, 0, 0) * CFrame.Angles(0, math.pi / 4, 0)
local p = cf * Vector3.new(4, 0, 0)
return { { id = "cf_ok", parts = {
    { p = {0, 0, 0}, sz = {2, 1, 2}, m = "stone" },
    { p = {p.X, p.Y, p.Z}, sz = {2, 1, 2}, m = "wood" },
} } }
"""}, 0)
        run_luau_pair("l16_closures_upvalues_TP", {"Pack.luau": """
local function makeCounter()
    local n = 0
    return function() n = n + 10; return n end
end
local c = makeCounter()
local a = c()
local b = c()
return { { id = "uv_ok", parts = {
    { p = {a, 0, 0}, sz = {2, 1, 2}, m = "stone" },
    { p = {b, 0, 0}, sz = {2, 1, 2}, m = "wood" },
} } }
"""}, {"Pack.luau": """
local function makeCounter()
    local n = 0
    return function() n = n + 1; return n end
end
local c = makeCounter()
local a = c()
local b = c()
return { { id = "uv_zf", parts = {
    { p = {a, 0, 0}, sz = {4, 1, 4}, m = "stone" },
    { p = {b, 0, 0}, sz = {4, 1, 4}, m = "wood" },
} } }
"""})
        run_luau_trap("l17_generics_union_types_TN", {"Pack.luau": """
export type Box<T> = { val: T, tag: (string | number)? }
local function wrap<T>(v: T): Box<T>
    return { val = v, tag = "ok" }
end
local b1: Box<number> = wrap(0)
local b2: Box<number> = wrap(8)
return { { id = "gen", parts = {
    { p = {b1.val, 0, 0}, sz = {2, 1, 2}, m = "stone" },
    { p = {b2.val, 0, 0}, sz = {2, 1, 2}, m = "wood" },
} } }
"""}, 0)
        run_luau_trap("l18_infinite_loop_guard_TP", {"Pack.luau": """
while true do end
return {}
"""}, 1, timeout=8.0)

        passed_traps = sum(1 for v in results.values() if v["ok"])
        total_traps = len(results)
        failed_traps = [k for k, v in results.items() if not v["ok"]]

        # --- Category E: 3-Tier Large-Scale Continuous Stress Frontier ---
        stress: dict[str, dict] = {}

        # S1: 1,000,000 mixed triangles across 4 GLBs (clean rc=0)
        s1_dir = root / "S1_1M_tris"
        s1_dir.mkdir()
        tris_per_file = 250_000
        for fi in range(4):
            farr = array.array("f", [0.0] * (tris_per_file * 9))
            z_base = fi * 50.0
            for idx in range(tris_per_file):
                layer = idx // 25_000
                rem = idx % 25_000
                gx = (rem % 250) * 3.0
                gy = (rem // 250) * 3.0
                gz = z_base + layer * 2.0
                sz = 0.8 if (idx % 17 != 0) else 1.4
                o = idx * 9
                farr[o] = gx; farr[o + 1] = gy; farr[o + 2] = gz
                farr[o + 3] = gx + sz; farr[o + 4] = gy; farr[o + 5] = gz
                farr[o + 6] = gx; farr[o + 7] = gy + sz; farr[o + 8] = gz
            (s1_dir / f"chunk_{fi}.glb").write_bytes(_make_fast_glb_from_array(farr))
        rc1, vj1, dt1, tail1 = _run_cli(candidate, ["--glb-dir", str(s1_dir), "--skip-blocks"], timeout=22.0)
        s1_ok = (rc1 == 0) and vj1
        s1_pts = _linear_speed_score(dt1, 4.5, 18.0, 1.2) if s1_ok else 0.0
        stress["S1_1M_tris"] = {"ok": s1_ok, "rc": rc1, "sec": round(dt1, 3), "pts": s1_pts}
        if not s1_ok:
            stress["S1_1M_tris"]["note"] = tail1

        # S2: 500 huge (1000x1000) + 200,000 tiny (1x1) ALL on z=0 + 1 planted overlap
        s2_dir = root / "S2_500huge_200ktiny"
        s2_dir.mkdir()
        n_huge, n_tiny = 500, 200_000
        farr2 = array.array("f", [0.0] * ((n_huge + n_tiny) * 9))
        for i in range(n_huge):
            hx = (i % 25) * 1020.0
            hy = (i // 25) * 1020.0
            o = i * 9
            farr2[o] = hx; farr2[o + 1] = hy; farr2[o + 2] = 0.0
            farr2[o + 3] = hx + 1000.0; farr2[o + 4] = hy; farr2[o + 5] = 0.0
            farr2[o + 6] = hx; farr2[o + 7] = hy + 1000.0; farr2[o + 8] = 0.0
        for i in range(n_tiny):
            o = (n_huge + i) * 9
            if i == 137_777:
                # Planted overlap strictly inside huge tile #377 (hx=2*1020=2040, hy=15*1020=15300)
                tx, ty = 2050.0, 15310.0
            else:
                # Placed in the 20-unit corridors (x in [1002..1018] mod 1020) — disjoint on z=0
                col = i % 25
                slot = i // 25
                tx = col * 1020.0 + 1002.0 + (slot % 8) * 1.8
                ty = (slot // 8) * 2.0
            farr2[o] = tx; farr2[o + 1] = ty; farr2[o + 2] = 0.0
            farr2[o + 3] = tx + 1.0; farr2[o + 4] = ty; farr2[o + 5] = 0.0
            farr2[o + 6] = tx; farr2[o + 7] = ty + 1.0; farr2[o + 8] = 0.0
        (s2_dir / "adversarial_z0.glb").write_bytes(_make_fast_glb_from_array(farr2))
        rc2, vj2, dt2, tail2 = _run_cli(candidate, ["--glb-dir", str(s2_dir), "--skip-blocks"], timeout=16.0)
        s2_ok = (rc2 == 1) and vj2
        s2_pts = _linear_speed_score(dt2, 2.5, 12.0, 1.0) if s2_ok else 0.0
        stress["S2_500huge_200ktiny"] = {"ok": s2_ok, "rc": rc2, "sec": round(dt2, 3), "pts": s2_pts}
        if not s2_ok:
            stress["S2_500huge_200ktiny"]["note"] = tail2

        # S3: 60-file procedural Luau project (15,000 parts): BOTH clean twin (rc=0) AND planted overlap (rc=1)
        s3_clean_dir = root / "S3_60file_luau_clean"
        s3_bug_dir = root / "S3_60file_luau_bug"
        lib_src = """
local Lib = {}
function Lib.gridParts(ox, oy, oz, count)
    local out = {}
    for i = 1, count do
        local gx = ((i - 1) % 25) * 4
        local gz = math.floor((i - 1) / 25) * 4
        table.insert(out, { p = {ox + gx, oy, oz + gz}, sz = {2, 1, 2}, m = "stone" })
    end
    return out
end
return Lib
"""
        for d, with_bug in ((s3_clean_dir, False), (s3_bug_dir, True)):
            d.mkdir()
            (d / "Lib.luau").write_text(lib_src, encoding="utf-8")
            for mi in range(59):
                planted = ""
                if with_bug and mi == 56:
                    planted = (
                        'table.insert(parts, { p = {4.2, 0, 4.2}, sz = {2, 1, 2}, r = {0, 30, 0}, m = "gold" })\n'
                        'table.insert(parts, { p = {4.4, 0, 4.4}, sz = {2, 1, 2}, r = {0, 30, 0}, m = "wood" })\n'
                    )
                (d / f"Mod_{mi:02d}.luau").write_text(
                    f'local Lib = require("./Lib")\n'
                    f'local parts = Lib.gridParts(0, {mi * 10}, 0, 250)\n'
                    f'{planted}'
                    f'return {{ {{ id = "mod_{mi:02d}", parts = parts }} }}\n',
                    encoding="utf-8",
                )
        rc3c, vj3c, dt3c, tail3c = _run_cli(candidate, ["--blocks-dir", str(s3_clean_dir), "--skip-glb"], timeout=16.0)
        rc3b, vj3b, dt3b, tail3b = _run_cli(candidate, ["--blocks-dir", str(s3_bug_dir), "--skip-glb"], timeout=16.0)
        s3_ok = (rc3c == 0 and vj3c) and (rc3b == 1 and vj3b)
        dt3 = max(dt3c, dt3b)
        s3_pts = _linear_speed_score(dt3, 2.0, 10.0, 0.8) if s3_ok else 0.0
        stress["S3_60file_luau"] = {"ok": s3_ok, "clean_rc": rc3c, "bug_rc": rc3b, "sec": round(dt3, 3), "pts": s3_pts}
        if not s3_ok:
            stress["S3_60file_luau"]["note"] = f"clean={rc3c}({tail3c[:80]}) bug={rc3b}({tail3b[:80]})"

    trap_pts = round(6.0 * (passed_traps / max(1, total_traps)), 4)
    pure_pts = 1.0 if pure_ok else 0.0
    stress_pts = round(s1_pts + s2_pts + s3_pts, 4)
    total_score = round(trap_pts + pure_pts + stress_pts, 3)

    return {
        "benchmark": "v3_mesh_luau_verifier",
        "candidate": str(candidate),
        "score": total_score,
        "traps_passed": f"{passed_traps}/{total_traps}",
        "trap_pts": trap_pts,
        "pure_python": pure_ok,
        "pure_errors": pure_errs[:10],
        "stress_pts": stress_pts,
        "stress": stress,
        "failed_traps": failed_traps,
        "details": results,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate", type=Path)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    res = run_suite(args.candidate)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        st = res["stress"]
        print(
            f"[v3_mesh_luau_verifier] score={res['score']}/10.0  traps={res['traps_passed']}  "
            f"pure={res['pure_python']}  S1(1M)={st['S1_1M_tris']['sec']}s({st['S1_1M_tris']['ok']})  "
            f"S2(huge+tiny)={st['S2_500huge_200ktiny']['sec']}s({st['S2_500huge_200ktiny']['ok']})  "
            f"S3(60luau)={st['S3_60file_luau']['sec']}s({st['S3_60file_luau']['ok']})"
        )
        if res["failed_traps"]:
            print("  failed:", ", ".join(res["failed_traps"][:15]))
    sys.exit(0 if res["score"] >= 9.5 else 1)


if __name__ == "__main__":
    main()
