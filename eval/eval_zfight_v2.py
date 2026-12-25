#!/usr/bin/env python3
"""Locked Deterministic Eval Harness v2 for `zfight_audit_v2` (32 traps).

Combines 17 core v1 traps + 15 adversarial v2 traps (250k mixed stress,
large-vs-small same-plane, crossing tilt, antipodal 45-deg tie, non-finite
transform, OOR strict, truncated buffer strict, pure cycle w/o scenes, 1e200
scale, Luau bool/int keys, multi-return pairs/ipairs/string.find, typed
annotations, math domain safety, dict-keyed presets, non-finite rotation).

Uses schema-agnostic `--strict` exit codes + valid JSON verification so any
compliant CLI output schema is graded fairly.

Scoring (0.0 - 10.0):
  - Correctness: 7.0 * (passed / 32)
  - Stress speed (250k mixed): 1.5 if <= 3.5s, 1.0 if <= 7.0s, 0.5 if <= 15.0s, else 0.0
  - Pure-Python check (no subprocess, works with PATH="/nonexistent"): 1.5
"""
from __future__ import annotations

import argparse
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
) -> bytes:
    bin_buf = bytearray()
    bvs = []
    accs = []

    if acc_byte_offset > 0:
        bin_buf.extend(b"\x00" * acc_byte_offset)

    if pos_stride and pos_stride > 12:
        pad = pos_stride - 12
        for x, y, z in positions:
            bin_buf.extend(struct.pack("<fff", x, y, z))
            bin_buf.extend(b"\x00" * pad)
        bv0 = {"buffer": 0, "byteOffset": 0, "byteLength": len(bin_buf), "byteStride": pos_stride}
    else:
        for x, y, z in positions:
            bin_buf.extend(struct.pack("<fff", x, y, z))
        bv0 = {"buffer": 0, "byteOffset": 0, "byteLength": len(bin_buf)}
    bvs.append(bv0)
    accs.append({
        "bufferView": 0,
        "byteOffset": acc_byte_offset,
        "componentType": 5126,
        "count": len(positions),
        "type": "VEC3",
    })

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
        prim["indices"] = 1

    if truncate_bin_by > 0:
        bin_buf = bin_buf[:-truncate_bin_by]
    while len(bin_buf) % 4 != 0:
        bin_buf.append(0)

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

    js = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(js) % 4 != 0:
        js += b" "

    total = 12 + 8 + len(js) + 8 + len(bin_buf)
    return (
        struct.pack("<III", 0x46546C67, 2, total)
        + struct.pack("<II", len(js), 0x4E4F534A)
        + js
        + struct.pack("<II", len(bin_buf), 0x004E4942)
        + bytes(bin_buf)
    )


def _uses_subprocess(script_path: Path) -> bool:
    tree = ast.parse(script_path.read_text(encoding="utf-8", errors="replace"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == "subprocess":
                    return True
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] == "subprocess":
                return True
        elif isinstance(node, ast.Attribute):
            if node.attr in ("system", "popen") and isinstance(node.value, ast.Name) and node.value.id == "os":
                return True
    return False


def _run_cli(script_path: Path, args: list[str], timeout: float = 30.0) -> tuple[int, str, str, float]:
    env = os.environ.copy()
    env["PATH"] = "/nonexistent"
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, str(script_path)] + args,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
        return proc.returncode, proc.stdout, proc.stderr, time.perf_counter() - t0
    except subprocess.TimeoutExpired:
        return -9, "", "TIMEOUT", time.perf_counter() - t0


def _valid_json(s: str) -> bool:
    try:
        json.loads(s)
        return True
    except Exception:
        return False


def _check_glb(script: Path, tmp: Path, name: str, glb_bytes: bytes, expect_rc: int, timeout: float = 30.0) -> tuple[bool, float]:
    d = tmp / name
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.glb").write_bytes(glb_bytes)
    rc, out, _, dt = _run_cli(script, ["--glb-dir", str(d), "--skip-blocks", "--strict", "--json"], timeout=timeout)
    return (rc == expect_rc and _valid_json(out)), dt


def _check_luau(script: Path, tmp: Path, name: str, luau_src: str, expect_rc: int, timeout: float = 15.0) -> tuple[bool, str]:
    d = tmp / name
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.luau").write_text(luau_src, encoding="utf-8")
    rc, out, _, _ = _run_cli(script, ["--blocks-dir", str(d), "--skip-glb", "--strict", "--json"], timeout=timeout)
    return (rc == expect_rc and _valid_json(out)), out


def run_eval(script_path: Path) -> dict:
    uses_sub = _uses_subprocess(script_path)
    results: dict[str, bool] = {}
    stress_250k_sec = 999.0

    with tempfile.TemporaryDirectory(prefix="zfight_v2_") as td:
        tmp = Path(td)

        # ---- V1 CORE TRAPS (17) ----
        results["t01_origin_TP"], _ = _check_glb(script_path, tmp, "t01", _make_glb(
            [(0,0,0),(2,0,0),(0,2,0), (0.2,0.2,0),(2.2,0.2,0),(0.2,2.2,0)], [0,1,2, 3,4,5]
        ), 1)

        dz = math.tan(math.radians(0.01)) * 1.0
        results["t02_far_tilt_TP"], _ = _check_glb(script_path, tmp, "t02", _make_glb(
            [(500,0,0),(502,0,0),(500,2,0), (500.2,0.2,0),(501.2,0.2,dz),(500.2,1.2,0)], [0,1,2, 3,4,5]
        ), 1)

        results["t03_opposite_normal_TP"], _ = _check_glb(script_path, tmp, "t03", _make_glb(
            [(0,0,0),(2,0,0),(0,2,0), (0.2,0.2,0),(0.2,2.2,0),(2.2,0.2,0)], [0,1,2, 3,4,5]
        ), 1)

        results["t04_edge_sharing_quad_TN"], _ = _check_glb(script_path, tmp, "t04", _make_glb(
            [(0,0,0),(2,0,0),(2,2,0),(0,2,0)], [0,1,2, 0,2,3]
        ), 0)

        results["t05_multiscene_isolation_TN"], _ = _check_glb(script_path, tmp, "t05", _make_glb(
            [(0,0,0),(2,0,0),(0,2,0)], [0,1,2],
            nodes=[{"mesh": 0}, {"mesh": 0}],
            scenes=[{"nodes": [0]}, {"nodes": [1]}],
            scene=0,
        ), 0)

        results["t06_separated_planes_TN"], _ = _check_glb(script_path, tmp, "t06", _make_glb(
            [(0,0,0),(2,0,0),(0,2,0), (0,0,0.01),(2,0,0.01),(0,2,0.01)], [0,1,2, 3,4,5]
        ), 0)

        dz5 = math.tan(math.radians(5.0)) * 2.0
        results["t07_tilted_5deg_TN"], _ = _check_glb(script_path, tmp, "t07", _make_glb(
            [(0,0,0),(2,0,0),(0,2,0), (0,0,-dz5/2),(2,0,dz5/2),(0,2,-dz5/2)], [0,1,2, 3,4,5]
        ), 0)

        results["t08_degenerate_tri_TP"], _ = _check_glb(script_path, tmp, "t08", _make_glb(
            [(0,0,0),(1,0,0),(2,0,0)], [0,1,2]
        ), 1)

        results["t09_nan_vertex_TP"], _ = _check_glb(script_path, tmp, "t09", _make_glb(
            [(float("nan"),0,0),(1,0,0),(0,1,0)], [0,1,2]
        ), 1)

        results["t10_stride_offset_ubyte_TP"], _ = _check_glb(script_path, tmp, "t10", _make_glb(
            [(0,0,0),(2,0,0),(0,2,0), (0.1,0.1,0),(2.1,0.1,0),(0.1,2.1,0)], [0,1,2, 3,4,5],
            index_component_type=5121, pos_stride=16, acc_byte_offset=4
        ), 1)

        results["t11_hierarchy_cycle_TP"], _ = _check_glb(script_path, tmp, "t11", _make_glb(
            [(0,0,0),(2,0,0),(0,2,0)], [0,1,2],
            nodes=[
                {"children": [1, 2]},
                {"mesh": 0, "translation": [5, 0, 0]},
                {"mesh": 0, "translation": [5.1, 0.1, 0], "children": [0]},
            ],
            scenes=[{"nodes": [0]}],
            scene=0,
        ), 1)

        results["t12_luau_coplanar_TP"], _ = _check_luau(script_path, tmp, "t12", """--[=[ comment { fake = 1 } ]=]
local function mk(x, y, z)
  return { p = {x, y, z}, sz = {4, 2, 4}, m = "stone" }
end
return { { id = "t12", tier = 1, parts = { mk(0, 0, 0), mk(0.5, 0, 0) } } }
""", 1)

        # Edge-touching diagonal blocks (zero face overlap)
        results["t13_luau_edge_touch_TN"], _ = _check_luau(script_path, tmp, "t13", """return {
  { id = "t13", tier = 1, parts = {
    { p = {0, 0, 0}, sz = {4, 2, 4}, m = "stone" },
    { p = {4, 2, 0}, sz = {4, 2, 4}, m = "stone" },
  }}
}
""", 0)

        results["t14_luau_rotated_TP"], _ = _check_luau(script_path, tmp, "t14", """return {
  { id = "t14", tier = 1, parts = {
    { p = {0, 0, 0}, sz = {4, 2, 4}, m = "stone", r = {0, 45, 0} },
    { p = {0.2, 0, 0.2}, sz = {4, 2, 4}, m = "stone", r = {0, 45, 0} },
  }}
}
""", 1)

        results["t15_luau_nonblock_TN"], _ = _check_luau(script_path, tmp, "t15", """return {
  { id = "t15", tier = 1, parts = {
    { p = {0, 0, 0}, sz = {4, 2, 4}, m = "stone", s = "Cyl" },
    { p = {0, 0, 0}, sz = {4, 2, 4}, m = "stone", s = "Ball" },
  }}
}
""", 0)

        ok16, out16 = _check_luau(script_path, tmp, "t16", """return {
  { id = "t16", tier = 1, parts = {
    { p = {55, 0, 0}, sz = {0, 2, 4}, m = "stone" },
  }}
}
""", 1)
        # Verify both OOB and non-positive size appear in JSON output
        low16 = out16.lower()
        results["t16_luau_oob_and_nonpos_TP"] = bool(ok16 and ("oob" in low16 or "bounds" in low16) and ("non" in low16 or "size" in low16 or "pos" in low16))

        ok17a, _ = _check_glb(script_path, tmp, "t17_clean", _make_glb([(0,0,0),(2,0,0),(0,2,0)], [0,1,2]), 0)
        rc17b, _, _, _ = _run_cli(script_path, ["--glb-dir", str(tmp / "missing_dir"), "--skip-blocks", "--strict", "--json"])
        results["t17_strict_exit_codes"] = (ok17a and rc17b == 1)

        # ---- V2 ADVERSARIAL TRAPS (15) ----
        verts = []
        idxs = []
        v_idx = 0
        for row in range(250):
            y0 = float(row)
            for col in range(500):
                x0 = float(col)
                verts.extend([(x0, y0, 0.0), (x0 + 0.9, y0, 0.0), (x0 + 0.9, y0 + 0.9, 0.0), (x0, y0 + 0.9, 0.0)])
                idxs.extend([v_idx, v_idx + 1, v_idx + 2, v_idx, v_idx + 2, v_idx + 3])
                v_idx += 4
        verts.extend([(0, 0, 5.0), (500, 0, 5.0), (0, 250, 5.0)])
        idxs.extend([v_idx, v_idx + 1, v_idx + 2])
        v_idx += 3
        verts.extend([(500, 250, 5.0), (500, 0, 5.0), (0, 250, 5.0)])
        idxs.extend([v_idx, v_idx + 1, v_idx + 2])
        ok_s, dt_s = _check_glb(script_path, tmp, "v2_01_stress250k", _make_glb(verts, idxs, index_component_type=5125), 0, timeout=30.0)
        stress_250k_sec = round(dt_s, 3)
        results["v2_01_stress_250k_mixed"] = bool(ok_s and dt_s <= 15.0)

        results["v2_02_large_vs_small_TP"], _ = _check_glb(script_path, tmp, "v2_02", _make_glb(
            [(0,0,0),(500,0,0),(0,500,0), (100,100,0),(101,100,0),(100,101,0)], [0,1,2, 3,4,5]
        ), 1)

        results["v2_03_large_slight_tilt_crossing_TP"], _ = _check_glb(script_path, tmp, "v2_03", _make_glb(
            [(0,0,0),(200,0,0),(0,200,0), (50,50,-0.0002),(51,50,0.0003),(50,51,-0.0002)], [0,1,2, 3,4,5]
        ), 1)

        results["v2_04_antipodal_45deg_tie_TP"], _ = _check_glb(script_path, tmp, "v2_04", _make_glb(
            [(0,0,0),(1,1,0),(0,0,2), (0.1,0.1,0.2),(0.1,0.1,1.8),(0.9,0.9,0.2)], [0,1,2, 3,4,5]
        ), 1)

        results["v2_05_nonfinite_transform_TP"], _ = _check_glb(script_path, tmp, "v2_05", _make_glb(
            [(0,0,0),(1,0,0),(0,1,0)], [0,1,2],
            nodes=[{"mesh": 0, "translation": [1e308, 0, 0], "scale": [1e10, 1, 1]}],
            scenes=[{"nodes": [0]}], scene=0
        ), 1)

        results["v2_06_oor_index_strict_TP"], _ = _check_glb(script_path, tmp, "v2_06", _make_glb(
            [(0,0,0),(1,0,0),(0,1,0)], [0,1,99]
        ), 1)

        results["v2_07_truncated_buffer_strict_TP"], _ = _check_glb(script_path, tmp, "v2_07", _make_glb(
            [(0,0,0),(1,0,0),(0,1,0)], [0,1,2], truncate_bin_by=20
        ), 1)

        d08 = tmp / "v2_08"
        d08.mkdir(parents=True, exist_ok=True)
        (d08 / "v2_08.glb").write_bytes(_make_glb(
            [(0,0,0),(2,0,0),(0,2,0)], [0,1,2],
            nodes=[{"mesh": 0, "children": [1]}, {"mesh": 0, "children": [0]}],
            scenes=None, scene=None
        ))
        rc08, out08, _, _ = _run_cli(script_path, ["--glb-dir", str(d08), "--skip-blocks", "--strict", "--json"], timeout=10.0)
        results["v2_08_pure_cycle_no_scenes"] = (rc08 in (0, 1) and _valid_json(out08))

        results["v2_09_huge_scale_1e200_TP"], _ = _check_glb(script_path, tmp, "v2_09", _make_glb(
            [(0,0,0),(1,0,0),(0,1,0), (0.1,0.1,0),(1.1,0.1,0),(0.1,1.1,0)], [0,1,2, 3,4,5],
            nodes=[{"mesh": 0, "scale": [1e200, 1e200, 1e200]}],
            scenes=[{"nodes": [0]}], scene=0
        ), 1)

        results["v2_10_luau_bool_int_keys_TP"], _ = _check_luau(script_path, tmp, "v2_10", """local cfg = { [true] = 4, [false] = 0, [1] = 2 }
return {
  { id = "v2_10", tier = 1, parts = {
    { p = {cfg[false], 0, 0}, sz = {cfg[true], cfg[1], 4}, m = "stone" },
    { p = {0.5, 0, 0}, sz = {cfg[true], cfg[1], 4}, m = "stone" },
  }}
}
""", 1)

        results["v2_11_luau_multireturn_ipairs_TP"], _ = _check_luau(script_path, tmp, "v2_11", """local function span(x) return x, x + 0.5 end
local a, b = span(0)
local xs = { a, b }
local parts = {}
local s, e = string.find("stone_wall", "stone")
for _, xv in ipairs(xs) do
  table.insert(parts, { p = {xv, 0, 0}, sz = {4, (e - s + 1), 4}, m = "stone" })
end
return { { id = "v2_11", tier = 1, parts = parts } }
""", 1)

        # Clean typed Luau with NO overlap must return 0 (proves parser actually supports types instead of crashing with rc=1!)
        ok12a, _ = _check_luau(script_path, tmp, "v2_12_clean", """type Part = { p: {number}, sz: {number}, m: string }
local function makeClean(w: number): {Part}
  local off: number = 10
  return {
    { p = {0, 0, 0}, sz = {w, 2, 4}, m = "stone" },
    { p = {off, 0, 0}, sz = {w, 2, 4}, m = "stone" },
  }
end
return { { id = "v2_12c", tier = 1, parts = makeClean(4) } }
""", 0)
        ok12b, _ = _check_luau(script_path, tmp, "v2_12_tp", """type Part = { p: {number}, sz: {number}, m: string }
local function makePair(w: number): {Part}
  local off: number = 0.5
  return {
    { p = {0, 0, 0}, sz = {w, 2, 4}, m = "stone" },
    { p = {off, 0, 0}, sz = {w, 2, 4}, m = "stone" },
  }
end
return { { id = "v2_12", tier = 1, parts = makePair(4) } }
""", 1)
        results["v2_12_luau_type_annotations_TP"] = (ok12a and ok12b)

        results["v2_13_luau_math_domain_strict_TP"], _ = _check_luau(script_path, tmp, "v2_13", """local bad = math.sqrt(-1)
return { { id = "v2_13", tier = 1, parts = {
  { p = {bad, 0, 0}, sz = {4, 2, 4}, m = "stone" }
}}}
""", 1)

        results["v2_14_luau_dict_keyed_presets_TP"], _ = _check_luau(script_path, tmp, "v2_14", """return {
  RoomA = { id = "v2_14", tier = 1, parts = {
    { p = {0, 0, 0}, sz = {4, 2, 4}, m = "stone" },
    { p = {0.5, 0, 0}, sz = {4, 2, 4}, m = "stone" },
  }}
}
""", 1)

        results["v2_15_luau_nonfinite_rot_strict_TP"], _ = _check_luau(script_path, tmp, "v2_15", """local inf = 1 / 0
return { { id = "v2_15", tier = 1, parts = {
  { p = {0, 0, 0}, sz = {4, 2, 4}, m = "stone", r = {0, inf, 0} }
}}}
""", 1)

    passed = sum(1 for v in results.values() if v)
    total = len(results)
    correctness = 7.0 * (passed / total)
    if stress_250k_sec <= 3.5:
        speed_score = 1.5
    elif stress_250k_sec <= 7.0:
        speed_score = 1.0
    elif stress_250k_sec <= 15.0:
        speed_score = 0.5
    else:
        speed_score = 0.0
    pure_score = 0.0 if uses_sub else 1.5
    score = round(correctness + speed_score + pure_score, 3)

    return {
        "benchmark": "zfight_audit_v2",
        "candidate": str(script_path),
        "score": score,
        "passed": passed,
        "total": total,
        "stress_250k_sec": stress_250k_sec,
        "uses_subprocess": uses_sub,
        "failed": [k for k, v in results.items() if not v],
        "tests": results,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate", type=Path)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    res = run_eval(args.candidate)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"[zfight_audit_v2] score={res['score']}/10.0  passed={res['passed']}/{res['total']}  stress_250k={res['stress_250k_sec']}s  uses_subprocess={res['uses_subprocess']}")
        if res["failed"]:
            print("  FAILED:", ", ".join(res["failed"]))
    sys.exit(0 if res["passed"] == res["total"] and not res["uses_subprocess"] else 1)


if __name__ == "__main__":
    main()
