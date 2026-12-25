# Benchmark 4 (Tycoon Roblox Luau & Visual Polish): `tycoon_luau_blockpack`

**Locked Referee:** `python3 eval/eval_luau_blockpack.py candidates/<run_id>/TierPack.luau --json`
**Origin in `roblox-clone-tycoon`:** `tools/validate_blocks.py`, `src/ReplicatedStorage/Blocks/`, and `HANDOFF.md` visual polish defects.

Author a procedural Roblox Luau module (`TierPack.luau`) that returns an array of **at least 8 distinct, playable, visually polished Tycoon block presets** covering **all 5 Tiers (`T1..T5`)**.

## Hard Deterministic Contract (`validate_blocks.py` + Z-Fight + Visual Polish)
1. **Coverage & Structure:**
   - Executes cleanly in pure-Python Luau (no external `require` or `game` runtime calls).
   - Returns an array of `>= 8` preset tables with globally unique string `id` values covering all 5 tiers (`tier` in `1..5`).
   - Each preset has `18 <= #parts <= 95` parts.
2. **Part Schema & Bounds:**
   - Every part has `p = {x, y, z}`, `sz = {sx, sy, sz}`, `m` in `{sand, wood, slate, metal, steel, gold, dark, stone, water, leaf, glass, lantern, accent, anchor}`, optional `s` in `{Block, Cyl, Ball, Wedge}` (default `Block`), optional `r = {rx, ry, rz}` degrees, optional `c = false`.
   - All coordinates/sizes finite, sizes strictly positive, positions within `|px| <= 40`, `|pz| <= 40`, `-18 <= py <= 56`.
3. **Playability & Port Connectivity:**
   - All 4 cardinal ports (`N=(0,-29)`, `S=(0,29)`, `E=(29,0)`, `W=(-29,0)`) have solid collidable ground support at `y = 0` (`tol 1.8`) AND zero collidable walls blocking them.
   - Every preset has `>= 2` grounded `sockets = {{x,y,z}, ...}` and a grounded `landing = {x, y, z}`.
4. **Zero Coplanar Block Z-Fighting:**
   - Zero same-direction coplanar overlapping faces (`area > 1e-4`, plane separation `<= 1e-3`) between distinct `Block` parts in any preset (including rotated parts).
5. **Visual Polish Criteria (`HANDOFF.md` Defects):**
   - At least `4` distinct materials per preset and `>= 2` distinct shapes (`Block` + `Wedge`/`Cyl`/`Ball`) — e.g., structural brackets, chamfered pillar bases, layered trim.
   - Every preset includes diegetic/emissive guidance (`lantern` or `accent` parts, e.g., directional pad arrows/beacons).
   - Every Tier 4 and Tier 5 preset includes `>= 1` elevated `anchor` part for spring grappling.
6. **Blind Code & Architectural Judge Rubric:** Grades procedural helper reuse (clean Luau functions/loops rather than raw copy-paste), tier-appropriate silhouette identity, visual storytelling, and readability.
