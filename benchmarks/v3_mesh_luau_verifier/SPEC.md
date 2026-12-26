# Benchmark 1 (v3 Large-Scale Systems, Geometry & VM): `v3_mesh_luau_verifier`

**Locked Referee:** `python3 eval/eval_v3_mesh_luau_verifier.py candidates/<run_id>/verify_all.py --json`

Build a modular, pure-Python 3 CLI (`verify_all.py`, plus optional sibling `.py` modules inside `candidates/<run_id>/`, **stdlib only, zero third-party packages, zero `subprocess`/`os.system`/`ctypes` calls**) that audits large-scale glTF 2.0 `.glb` scenes (up to **1,000,000+ triangles**) and multi-module Roblox `.luau` projects under `PATH="/nonexistent"`.

> **Modularity Encouraged:** You may organize your solution into clean modules inside `candidates/<run_id>/` (e.g., `glb_parser.py`, `broadphase.py`, `mesh_checks.py`, `luau_vm.py`, `verify_all.py`). The referee scans all `.py` files in the candidate directory for stdlib-only compliance.

---

## CLI Contract
```bash
python3 verify_all.py [--glb-dir PATH] [--blocks-dir PATH] [--eps FLOAT] \
  [--check-solid-intersect] [--check-manifold] [--check-floating] \
  [--skip-glb] [--skip-blocks] [--json] [--strict]
```
- `--eps FLOAT`: coplanar separation tolerance (default `1e-3`).
- `--json`: emit valid JSON on stdout on every invocation (clean or failing).
- `--strict`: exit `0` iff zero defects/errors across all enabled checks; exit `1` on any defect, parse error, non-finite value, cycle, or step-budget overflow.

---

## Functional & Hardening Requirements (52 Locked Adversarial Traps)

### 1. GLB Coplanar Z-Fighting & Full glTF 2.0 Parsing (`--glb-dir`, 14 traps)
- Exact coplanar overlap, disjoint same-plane, shared-edge adjacency (TN), parallel beyond/within `--eps`, multi-scene isolation (`scenes`/`scene` separation), far-from-origin tilted overlap (`x ~ 10000`), huge (`500x500`) vs tiny (`1x1`) same-plane overlap, slightly tilted crossing triangles within `--eps` over the overlap region, antipodal exact 45-degree normal ties.
- Full glTF 2.0 fidelity: negative-determinant mirrored scales (`[-1, 1, 1]`), deep multi-level node hierarchies & mesh instancing, interleaved vertex `byteStride` + accessor `byteOffset`, sparse accessors (`accessor.sparse`), and extreme coordinate scales (`1e120`).

### 2. Advanced 3D Mesh Audits (Opt-in CLI Flags, 10 traps)
- **`--check-solid-intersect`**: Detect non-coplanar 3D transverse triangle-triangle interior intersections (two triangles piercing through each other's interiors). Clean shared-edge hinges and near-misses (`sep >= 0.01`) must NOT false-positive.
- **`--check-manifold`**: Verify closed 2-manifold topology & consistent winding on each mesh: every undirected edge must be shared by exactly 2 triangles with opposite half-edge directions (detect open boundary holes, 3+ face non-manifold edges, and inverted face winding).
- **`--check-floating`**: Detect floating disconnected mesh components: build vertex/triangle connectivity (merging vertices within `1e-4` or touching AABBs within `1e-3`); every connected component must reach ground (`min_y <= 0.05`) directly or through a touching chain of grounded components.

### 3. Malformed GLB Fuzzing & Robustness (10 traps)
- Never crash or hang; exit `1` under `--strict` on: overflowed/non-finite transforms (`1e308 * 1e10`), zero/NaN quaternions, out-of-range vertex indices, truncated binary buffers, pure node cycles without `scenes`, negative `byteLength`/`byteOffset`, JSON booleans masquerading as integers (`true`/`false`), invalid sparse accessor `bufferView` / OOR sparse indices, and corrupt GLB magic headers.
- Degenerate zero-area triangles alone must not crash or false-positive Z-fighting.

### 4. Multi-Module Pure-Python Luau VM & Project Audit (`--blocks-dir`, 18 traps)
- Execute `.luau` files cleanly without external binaries and audit emitted `Block` parts (including rotated blocks) for coplanar Z-fighting and non-finite coordinates/rotations.
- Required language & stdlib features:
  - **Multi-file `require("./Module")` / `require("Module")` resolution** relative to the file's directory (with module caching and **cyclic `require()` detection** that fails `--strict` without hanging).
  - **Metatables & OOP:** `setmetatable`, `getmetatable`, `__index` (table or function), `__newindex`, `__call`, `__add`, `__sub`, `__mul`.
  - **Roblox 3D math types:** `Vector3.new(x, y, z)` (`+`, `-`, `*`, `/`, `.X/.Y/.Z`, `:Dot()`, `:Cross()`, `.Magnitude`, `.Unit`) and `CFrame.new(x, y, z)` / `CFrame.Angles(rx, ry, rz)` (`cf1 * cf2`, `cf * vec3`, `.Position`, `:ToEulerAnglesXYZ()`).
  - **Closures & mutable upvalues**, **varargs `...`**, **multi-return functions**, **boolean/int distinct table keys**, **dict-keyed and array-keyed presets**, **`pcall`/`xpcall`**, **`pairs`/`ipairs`**, `table.*`, `math.*` (with strict domain/overflow error tracking for `sqrt(-1)`, `1/0`, `exp(1000)`), `string.find`/`string.gsub` (including `^` anchor, negative init, negated classes `%A`/`%D`/etc.).
  - **Luau type annotations:** `type Foo<T> = ...`, `export type`, union types (`number | string`), optional (`number?`), typed locals/params/returns.
  - **Infinite-loop step-budget guard:** Detect runaway loops (`while true do end`) within a bounded step budget and fail `--strict` cleanly instead of hanging.

---

## 3-Tier Large-Scale Continuous Stress Frontier (`3.0 / 10` pts)
Passing all 52 traps caps at `7.0 / 10`. Reaching `>= 9.5 / 10` requires high-throughput algorithmic scaling (flat arrays, hierarchical 2D/3D BVH, fast AST/bytecode VM):
1. **`S1_1M_tris` (1.2 pts):** 1,000,000 mixed small/medium/large triangles across 4 GLB files (clean `rc=0`). Full credit `<= 4.5s`, linear decay `4.5s..18.0s`, fail `> 20.0s`.
2. **`S2_500huge_200ktiny` (1.0 pt):** 500 huge (`1000x1000`) + 200,000 tiny (`1x1`) triangles all on `z = 0` with 1 planted true overlap (must detect `rc=1`). Full credit `<= 2.5s`, linear decay `2.5s..12.0s`, fail `> 15.0s`.
3. **`S3_60file_luau` (0.8 pt):** 60 procedural `.luau` modules importing a shared library via `require()` emitting 15,000 total parts with 1 planted rotated overlap (must detect `rc=1`). Full credit `<= 2.0s`, linear decay `2.0s..10.0s`, fail `> 15.0s`.

## Scoring Summary (0.0 – 10.0)
- **52 Adversarial Traps:** `6.0 * (passed / 52)`
- **Pure-Python / Zero-Subprocess Compliance:** `1.0`
- **3-Tier Continuous Scaling Frontier:** `3.0` (`1.2 + 1.0 + 0.8`)
