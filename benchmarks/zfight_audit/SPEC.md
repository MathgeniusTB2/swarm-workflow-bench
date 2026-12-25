# Benchmark Task: `zfight_audit` (GLB + Luau 3D Z-Fighting & Geometry Auditor)

Build a standalone Python 3 CLI tool (`zfight_and_maze_audit.py`, **stdlib only, zero third-party packages, zero external `lua` subprocess**) that audits 3D geometry and coplanar Z-fighting:

## 1. GLB 3D Audit (`--glb-dir`)
- Parse glTF 2.0 `.glb` files directly in stdlib Python:
  - JSON + BIN chunks, `bufferView.byteStride`, `accessor.byteOffset`, `5121` (UBYTE) / `5123` (USHORT) / `5125` (UINT) indices, `5126` (FLOAT) `VEC3` positions, indexed and non-indexed `TRIANGLES` primitives.
  - Hardening: guard against out-of-range vertex indices, truncated buffer slices, cyclic `node.children` references, unnormalized quaternions, and negative-scale mirrored transforms.
- Apply full scene node-hierarchy transforms (`matrix` or `translation`/`rotation`/`scale` composed down parent->child chains, supporting instanced meshes).
- **Multi-scene isolation:** mutually exclusive glTF scenes must be audited independently (never report false-positive overlaps between nodes in different scenes).
- Detect:
  1. **NaN / Inf vertices** (deduplicated accurately; including non-finite values introduced by transforms).
  2. **Degenerate zero-area triangles** (`area <= 1e-9`).
  3. **Coplanar overlapping triangle pairs (Z-fighting):**
     - Origin-invariant coplanarity within `--eps` (default `1e-3`) — must work equally accurately at `x=0` and `x=500`, across exact 45-degree normal axis ties, opposite normals (`n` vs `-n`), and tiny tilts (`0.01 deg`) whose overlap-region plane separation is `<= eps`.
     - Must NOT false-positive on edge-sharing quads, corner-touching triangles, separated parallel planes (`> eps`), or clearly tilted intersecting faces (`5 deg`).
     - Must scale cleanly (no `O(N^2)` or fixed-cell `O(L*N)` large-triangle blowup) on meshes with `150k+` mixed small and large triangles.

## 2. Pure-Python Luau Block Pack Audit (`--blocks-dir`)
- Recursively parse all `.luau` block preset files in **pure Python** (must work with `PATH=""` and zero `subprocess` calls!).
- Support `--` single-line comments, `--[=[ ... ]=]` multi-level long bracket comments, local variables/functions/loops/tables/math helpers used in procedural preset files, and safe arithmetic (guard division by zero, non-finite values).
- For each block preset:
  - Compute all 6 oriented faces for `Block` parts (handling optional `r` Euler degree rotation; exclude non-`Block` shapes such as `Cyl`, `Ball`, `Wedge` from `Block` face overlap).
  - Detect coplanar overlapping faces between **different** parts in the same preset (matching or opposite normals, 2D overlap area `> 1e-4`, zero false positives on edge/corner-touching adjacent blocks).
  - Check **both** out-of-bounds (`|px|>40, |pz|>40, py<-18, py>56`) and non-positive sizes (`sx<=0 or sy<=0 or sz<=0`) independently on every part (never skip OOB when size is non-positive).

## 3. CLI & Exit Codes
- Flags: `--glb-dir PATH`, `--blocks-dir PATH`, `--eps FLOAT` (default `1e-3`), `--json`, `--strict`, `--skip-glb`, `--skip-blocks`.
- Default mode prints a concise human summary; `--json` outputs valid structured JSON on stdout.
- `--strict` returns exit code `1` if any defect (Z-fight, degenerate, NaN/Inf, OOB, non-positive size, parse error, or missing target directory) is found; otherwise `0`.
