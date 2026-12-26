# Benchmark 4 (v3 Large-Scale Multi-Module Roblox Luau Suite): `v3_luau_tycoon_suite`

**Locked Referee:** `python3 eval/eval_v3_luau_tycoon_suite.py candidates/<run_id>/suite/init.luau --json`

Author a **multi-module procedural Roblox Luau Architectural & Gameplay Suite** (`candidates/<run_id>/suite/init.luau` importing **at least 4 sibling `.luau` modules** via `require("./...")`) that generates:
- **`>= 30` distinct, structurally grounded, playable, visually rich Room Presets** (`>= 6` per Tier `T1..T5`, covering `>= 3` distinct `theme` strings per tier, `50 <= #parts <= 220` parts per room = **2,000–5,500 parts total**), AND
- **`>= 5` Hero Hub Setpieces** (suggested canonical names: `SpawnGate`, `UpgradePlaza`, `LaunchTower`, `CrystalRefinery`, `SkyObservatory` — any 5 unique string IDs are accepted; `theme` on setpieces is optional/informational and not strictly enforced by the evaluator; each `60 <= #parts <= 240` parts).

---

## Module & Return Contract
Entrypoint `suite/init.luau` executes in the referee's pure-Python multi-module Luau VM (`require("./ModuleName")` and `./Subdir/Mod` with strict suite-root confinement, multi-line `export type` / `type` declarations & generics, `repeat ... until`, `continue`, compound assignments `+= -= *= /= ..= //= %= ^=`, `setmetatable`/`getmetatable`/`__index`, `rawget`/`rawset`, `error`/`assert`/`pcall`/`xpcall`, `Vector3`, `CFrame`, `math.*`, `table.*`, `string.*`, `pairs`/`ipairs`, multi-return values, closures) and returns:
```lua
return {
    rooms = {
        {
            id = "T1_Harbor_PierWalk",
            tier = 1,
            theme = "harbor",
            landing = {0, 0.5, 0},
            sockets = { {-14, 0.5, -14}, {14, 0.5, 14}, {0, 0.5, 12} },
            parts = {
                { p = {0, -0.5, 0}, sz = {20, 1, 20}, m = "slate", s = "Block" },
                ...
            },
        },
        ...
    },
    setpieces = {
        { id = "SpawnGate", theme = "harbor", parts = { ... } },
        ...
    },
}
```
- Valid materials `m`: `sand, wood, slate, metal, steel, gold, dark, stone, water, leaf, glass, lantern, accent, anchor`.
- Valid shapes `s`: `Block, Cyl, Ball, Wedge` (default `Block`). Optional `r = {rx, ry, rz}` degrees (**`XYZ` Euler order**, matching `CFrame.Angles` / `FromEulerAnglesXYZ`), optional `c = false`.
- Bounds & schema sanity: rooms `|px| <= 40, |pz| <= 40, -18 <= py <= 56`; setpieces `|px| <= 45, |pz| <= 45, -10 <= py <= 64`; every part must satisfy `0 < sx, sy, sz <= 200.0` studs (`max(sx, sy, sz) <= 200.0`), and boolean values are rejected for `tier` (must be integer `1..5`), `landing`/`sockets` coordinates (must be finite numbers), and all part numeric fields (`p`, `sz`, `r`).
- **Substantive part definition (anti-spam):** A part is substantive iff `m ~= "anchor"`, `sx * sy * sz >= 0.02` cubic studs, AND `max(sx, sy, sz) >= 0.3` studs. Within each build, substantive parts are deduplicated by coarse quantized pose: collidable solids use `(s, m, round(p*2)/2, round(sz,1), round(r/5)*5)` (`0.5`-stud position grid, `0.1`-stud size grid, `5°` rotation grid), while **non-collidable parts** (`c == false` or `m in {water, leaf, glass, lantern, accent}`) **omit rotation `(rx, ry, rz)`** so rotating copies in place collapse to `1` part. This dedup applies to per-build substantive minimums (`>= 50` rooms, `>= 60` setpieces), `total_substantive_parts` / `parts_per_loc`, and emissive (`lantern`/`accent`) counts, collapsing exact-pose and `0.01–0.2`-stud jittered stacking spam. Tiny non-collidable decor (`c == false` or `m in {water, leaf, glass, lantern, accent}` with `max(sx, sy, sz) <= 1.0` studs **or** `sx * sy * sz < 0.25` cubic studs) uses a coarser **`1.5`-stud** position bucket and is capped at **`10`** unique parts per build. Furthermore, **all** unique non-collidable substantive parts combined (tiny + non-tiny) are capped at **`MAX_NC_SUBSTANTIVE_PER_BUILD = 15`** per build when counted toward substantive totals.
- **VM support notes:** Supports underscore numeric digit separators (`1_000_000`, `0xFF_00`, `3.14_15`, `1e1_0`), parenthesized multi-return tuple adjustment (`(expr)` -> first value), custom iterator functions in generic `for k, v in fn, s, var do`, single-evaluation compound assignments, metatable-preserving `table.clone`, `string.format("%q", ...)` (and Lua `"true"`/`"false"`/`"nil"` formatting in `%s` and `..`/`..=`), statement-level `(export )?type` stripping (including postfix optional `?` aliases) after complete statements, and empty `{}` tables for `rooms` / `setpieces`.

---

## Hard + Continuous Requirements (`0.0 – 10.0`)

### 1. Multi-Module Architecture & Coverage (`1.5 pts`)
- At least `4` distinct **substantive** sibling `.luau` files (`>= 8` non-comment LOC each, stripping both `--` line and `--[[ ... ]]` block comments) loaded via `require("./...")` from `suite/init.luau` (`>= 5` total substantive loaded `.luau` modules). Empty/stub sibling modules do not count.
- `>= 30` rooms with globally unique `id`, `>= 6` rooms per Tier `1..5`, `>= 3` distinct `theme` strings per Tier, `50..220` valid in-bounds parts/room (`>= 50` non-`anchor` substantive parts and `>= 15` collidable non-`anchor` parts per room).
- `>= 5` **unique** hero setpieces with unique `id`, `60..240` valid in-bounds parts/setpiece (`>= 60` non-`anchor` substantive parts and `>= 20` collidable non-`anchor` parts per setpiece), pairwise 3D voxel IoU `< 0.75`.
- Exact formula: `0.3 * (1.0 if loaded_modules >= 5 else loaded_modules / 5.0) + 0.5 * cov_tier + 0.4 * cov_theme + 0.3 * min(1.0, unique_setpieces / 5.0)`, where `cov_tier = mean(min(1.0, tier_count[t] / 6.0))` and `cov_theme = mean(min(1.0, theme_count[t] / 3.0))` across `T1..T5`.

### 2. Zero Coplanar Z-Fighting & Coincident Overlap (`1.5 pts`)
- Zero same-direction coplanar overlapping faces (`eps = 1e-3`, `area > 1e-4`) between distinct `Block` parts (all materials, including rotated blocks) and collidable non-`anchor` `Wedge` parts across all 30+ rooms and 5+ setpieces.
- Zero stacked coincident same-pose pairs (`center_dist <= 0.05` and `max_size_diff <= 0.05`) between distinct collidable non-`anchor` `Cyl`–`Cyl` or `Ball`–`Ball` parts.
- Exact formula: `1.5 * (zf_clean / total_builds)`.

### 3. Zero 3D Solid Overlap & Grounded Support Graph (`1.5 pts`)
- **Zero illegal 3D solid interpenetration (`0.75 pt`):** No two collidable (`c ~= false`, non-decorative, `m ~= "anchor"`) parts (`Block`, `Cyl`, `Ball`, `Wedge`) overlap in interior volume by `> 0.08` studs — checked with sphere–sphere distance for `Ball`–`Ball`, exact sphere–OBB distance for `Ball`–other, and exact 15-axis 3D SAT/OBB (using `XYZ` Euler order) for `Block`/`Cyl`/`Wedge` pairs (flush contact `<= 0.08` studs is allowed).
- **Grounded Support Graph (`0.75 pt`):** Every collidable non-`anchor` part in every room and setpiece must trace a contact chain (`tol = 0.20` studs; exact 3D SAT/OBB for rotated parts, AABB otherwise) down to grounded foundation (`min_y <= 0.6`). Non-collidable decorative materials (`water`, `leaf`, `glass`, `lantern`, `accent`), `anchor` parts, and **hairline connectors** (collidable parts whose middle sorted dimension `sorted(sz)[1] < 0.10` studs, e.g. `0.01x12x0.01` wires) do not propagate grounding support. Zero floating platforms, floating beams, or floating walls!
- Exact formula: `0.75 * (ov_clean / total_builds) + 0.75 * (ground_clean / total_builds)`.

### 4. Port Connectivity, Player Capsule Clearance & Tier Gating (`1.5 pts`)
- All 4 cardinal ports (`N=(0,-29)`, `S=(0,29)`, `E=(29,0)`, `W=(-29,0)`) have solid collidable deck support near `y = 0` (`tol 1.8`) AND clear **player capsule doorway volume (`2.5 x 5.5 x 2.5` studs, `y in [0.4, 5.9]`)** with zero collidable obstructions (axis-aligned or rotated blockers via SAT/OBB).
- Every room has `>= 3` grounded `sockets` and a grounded `landing` (checked with SAT/OBB for rotated collidable parts, `tol = 2.2` vertical / `0.5` horizontal; `bool` and non-finite coordinates are rejected).
- Every T3+ room reaches vertical platform elevation `>= 8.0` studs; every T4 and T5 room includes `>= 2` distinct-position elevated `anchor` parts (`y >= 12.0` studs, deduplicated by `0.1`-stud rounded position) for grapple chains.
- Exact formula: `1.5 * (play_clean / valid_rooms) * min(1.0, valid_rooms / 30.0)`.

### 5. Continuous Silhouette Uniqueness — 3D Voxel IoU Anti-Copy-Paste (`2.0 pts`)
- Referee voxelizes every room's collidable non-`anchor` geometry (`m ~= "anchor"`) on a `4`-stud 3D grid in **three** spaces: (1) world space, (2) translation-normalized (centroid-relative, subtracting `(cx, min_y, cz)`) space, and (3) **upper centroid-relative space** (`upper_centered_occ`, excluding flat base ground slabs with `sy <= 2.5 and max(sx, sz) >= 16.0 and abs(py) <= 2.5` before re-centering). Pairwise IoU is **`max(world_iou, centered_iou, upper_centered_iou)`** (only including `upper_centered_iou` when both builds have non-empty upper geometry) across all `valid_rooms * (valid_rooms - 1) / 2` room pairs (same metric for setpieces, catching cluster-shifted copy-paste on shared floor slabs).
- Full `2.0 pts` requires **`max_pairwise_iou <= 0.55`** AND **`mean_pairwise_iou <= 0.25`** (destroys copy-pasted, translation-shifted, jittered, or recolored room templates!).
- Exact formula (requires `valid_rooms >= 10`, else `0.0`):
  - `s_max_iou = 1.0` if `max_iou <= 0.55` else `max(0.0, (0.90 - max_iou) / 0.35)`
  - `s_mean_iou = 1.0` if `mean_iou <= 0.25` else `max(0.0, (0.60 - mean_iou) / 0.35)`
  - `uniqueness_iou = (s_max_iou + s_mean_iou) * min(1.0, valid_rooms / 30.0)`

### 6. Continuous Architectural Richness & Procedural Modularity (`2.0 pts`)
- **Material, Shape & Lighting Richness (`0.8 pt`):**
  - `0.3 * min(1.0, mean_mats / 5.0) + 0.3 * min(1.0, shape_frac / 0.85) + 0.2 * em_frac`
  - Targets: mean `>= 5.0` distinct materials/room, `>= 85%` of rooms use `>= 3` distinct shapes (`Block` + `Wedge`/`Cyl`/`Ball`), and every room has `>= 4` deduplicated substantive diegetic emissive (`lantern`/`accent`) parts.
  - Both `mats` and `shapes` counts (for rooms and setpieces) are computed strictly over **substantive non-`anchor` parts** (`m ~= "anchor"` and substantive per definition above).
- **Hero Setpiece Quality (`0.6 pt`):** `0.6 * min(1.0, sp_quality / 5.0)` — each setpiece must be unique (`max(world_iou, centered_iou, upper_centered_iou) < 0.75` vs all earlier valid setpieces, with `anchor` excluded from voxelization), grounded, zero Z-fight, zero solid overlap, `>= 5` mats, `>= 3` shapes (substantive non-`anchor` parts only), `>= 4` deduplicated substantive emissive parts, height span `>= 18` studs (measured strictly over **collidable substantive non-`anchor` parts** AABB bottom-to-top Y bounds; `0.0` if empty).
- **Procedural Code Reuse Ratio (`0.6 pt`):** `0.6 * min(1.0, (total_substantive_parts / max(1, total_loc)) / 3.0)` when `total_substantive_parts >= 1500` (else `0.0`). Strips both `--` line comments and `--[[ ... ]]` block comments; excludes `anchor` parts and deduplicates stacked/jittered identical parts per build.

---

## Catastrophic Failure Integrity Caps (Score Capped at `4.5 / 10.0`)
If any of the following critical invariants fails catastrophically, the total score is capped at **`4.5 / 10.0`** (with exact reasons reported in `gate_failures`):
- **Modularity gate (`modularity_gate`):** `loaded_modules < 5` (requires `init.luau` + `>= 4` substantive sibling `.luau` modules with `>= 8` non-comment LOC each).
- **Setpiece gate (`setpiece_gate`):** `unique_setpieces < 4` (catches copy-pasted, shifted, or renamed duplicate setpieces).
- **Uniqueness gate (`uniqueness_gate`):** (when `>= 10` valid rooms) `max_pairwise_iou >= 0.90` OR `mean_pairwise_iou >= 0.60`.
- **Grounding gate (`grounding_gate`):** `< 90%` of builds (`rooms + setpieces`) pass the grounded support graph.
- **Solid overlap gate (`overlap_gate`):** `< 90%` of builds are free of illegal 3D solid overlap across all collidable non-`anchor` shapes (`Block`, `Cyl`, `Ball`, `Wedge`).
- **Z-fighting gate (`zfight_gate`):** `< 90%` of builds are free of coplanar `Block`/`Wedge` Z-fighting and stacked same-pose `Cyl`/`Ball` overlap.
- **Playability gate (`playability_gate`):** `< 90%` of valid rooms pass port ground, doorway capsule clearance, grounded landing/sockets, and tier verticality/anchor checks.
