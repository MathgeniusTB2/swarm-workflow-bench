# Benchmark 1 (Code): `zfight_audit_v2` (32-Trap GLB + Luau Geometry & Systems Auditor)

**Locked Referee:** `python3 eval/eval_zfight_v2.py candidates/<run_id>/zfight_and_maze_audit.py --json`

Build a standalone Python 3 CLI (`zfight_and_maze_audit.py`, **stdlib only, zero third-party packages, zero `subprocess`/`os.system` calls**) that audits glTF 2.0 `.glb` meshes and procedural Roblox `.luau` block packs under `PATH="/nonexistent"`.

## Requirements
All requirements from `benchmarks/zfight_audit/SPEC.md` PLUS the 15 adversarial hardening requirements verified by `eval/eval_zfight_v2.py`:

1. **GLB Scaling & Precision Hardening (`--glb-dir`)**
   - Scale cleanly to **250,000+ mixed small and large triangles** in `<= 3.5s` for full speed credit (zero `O(N^2)` or fixed-cell large-triangle blowup; use 2D AABB BVH / hierarchical broadphase).
   - Accurately detect coplanar Z-fighting between **huge triangles (`500x500`) and tiny triangles (`1x1`)** on the same plane, AND **slightly tilted crossing triangles** whose overlap-region plane separation is `<= eps`.
   - Handle **antipodal exact 45-degree normal axis ties** without bucket-boundary misses.
   - Guard against **non-finite transforms** (`1e308 * 1e10`), **huge scales (`1e200`)**, **out-of-range vertex indices**, **truncated binary buffers**, and **pure node cycles with no `scenes` array** (must terminate cleanly without hanging and exit `1` in `--strict` mode on malformed/non-finite inputs).

2. **Pure-Python Luau Evaluator Hardening (`--blocks-dir`)**
   - Support **boolean & integer table keys** (`[true]`, `[false]`, `[1]`).
   - Support **multi-return functions**, `ipairs`/`pairs`, `table.insert`, and `string.find`.
   - Support **Luau type annotations** (`type Part = ...`, `local x: number = ...`, function param/return types) without failing on clean typed files.
   - Handle **dict-keyed preset tables** (`return { RoomA = { id = ..., parts = ... } }`) as well as array-keyed preset lists.
   - Safe math domain handling (`math.sqrt(-1)`, `1/0`) and **non-finite rotations** (`r = {0, inf, 0}`) must never crash and must fail `--strict` cleanly.

3. **CLI & Exit Codes**
   - Flags: `--glb-dir PATH`, `--blocks-dir PATH`, `--eps FLOAT` (default `1e-3`), `--json`, `--strict`, `--skip-glb`, `--skip-blocks`.
   - Must emit valid JSON on stdout whenever `--json` is passed, with exit code `0` on clean inputs and `1` on any defect/error under `--strict`.
