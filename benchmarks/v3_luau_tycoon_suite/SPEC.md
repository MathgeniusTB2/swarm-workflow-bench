# Benchmark 4 (v3 Large-Scale Multi-Module Roblox Luau Suite): `v3_luau_tycoon_suite`

**Locked Referee:** `python3 eval/eval_v3_luau_tycoon_suite.py candidates/<run_id>/suite/init.luau --json`

Author a **multi-module procedural Roblox Luau Architectural & Gameplay Suite** (`candidates/<run_id>/suite/init.luau` importing **at least 4 sibling `.luau` modules** via `require("./...")`) that generates:
- **`>= 30` distinct, structurally grounded, playable, visually rich Room Presets** (`>= 6` per Tier `T1..T5`, covering `>= 3` distinct `theme` strings per tier, `50 <= #parts <= 220` parts per room = **2,000–5,500 parts total**), AND
- **`>= 5` Hero Hub Setpieces** (`SpawnGate`, `UpgradePlaza`, `LaunchTower`, `CrystalRefinery`, `SkyObservatory`, each `60 <= #parts <= 240` parts).

---

## Module & Return Contract
Entrypoint `suite/init.luau` executes in the referee's pure-Python multi-module Luau VM (`require("./ModuleName")`, `Vector3`, `CFrame`, `math.*`, `table.*`, `string.*`, `pairs`/`ipairs`, closures) and returns:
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
- Valid shapes `s`: `Block, Cyl, Ball, Wedge` (default `Block`). Optional `r = {rx, ry, rz}` degrees, optional `c = false`.
- Bounds: rooms `|px| <= 40, |pz| <= 40, -18 <= py <= 56`; setpieces `|px| <= 45, |pz| <= 45, -10 <= py <= 64`.

---

## Hard + Continuous Requirements (`0.0 – 10.0`)

### 1. Multi-Module Architecture & Coverage (`1.5 pts`)
- At least `4` distinct sibling `.luau` files loaded via `require("./...")` from `suite/init.luau`.
- `>= 30` rooms with globally unique `id`, `>= 6` rooms per Tier `1..5`, `>= 3` distinct `theme` strings per Tier, `50..220` valid in-bounds parts/room.
- `>= 5` hero setpieces with unique `id`, `60..240` valid in-bounds parts/setpiece.

### 2. Zero Coplanar Z-Fighting (`1.5 pts`)
- Zero same-direction coplanar overlapping faces (`eps = 1e-3`, `area > 1e-4`) between distinct `Block` parts (including rotated blocks) across all 30+ rooms and 5+ setpieces.

### 3. Zero 3D Solid Overlap & Grounded Support Graph (`1.5 pts`)
- **Zero illegal 3D solid interpenetration:** No two collidable (`c ~= false`, non-decorative) `Block` parts overlap in interior volume by `> 0.08` studs on all 3 axes (flush contact `<= 0.08` studs is allowed).
- **Grounded Support Graph:** Every collidable non-`anchor` part in every room and setpiece must trace an AABB contact chain (`tol = 0.20` studs) down to grounded foundation (`min_y <= 0.6`). Zero floating platforms, floating beams, or floating walls!

### 4. Port Connectivity, Player Capsule Clearance & Tier Gating (`1.5 pts`)
- All 4 cardinal ports (`N=(0,-29)`, `S=(0,29)`, `E=(29,0)`, `W=(-29,0)`) have solid collidable deck support near `y = 0` (`tol 1.8`) AND clear **player capsule doorway volume (`2.5 x 5.5 x 2.5` studs, `y in [0.4, 5.9]`)** with zero collidable obstructions.
- Every room has `>= 3` grounded `sockets` and a grounded `landing`.
- Every T3+ room reaches vertical platform elevation `>= 8.0` studs; every T4 and T5 room includes `>= 2` elevated `anchor` parts (`y >= 12.0` studs) for grapple chains.

### 5. Continuous Silhouette Uniqueness — 3D Voxel IoU Anti-Copy-Paste (`2.0 pts`)
- Referee voxelizes every room's collidable geometry on a `4`-stud 3D grid and computes pairwise 3D IoU across all `30 * 29 / 2 = 435` room pairs.
- Full `2.0 pts` requires **`max_pairwise_iou <= 0.55`** AND **`mean_pairwise_iou <= 0.25`** (destroys copy-pasted or recolored room templates!).

### 6. Continuous Architectural Richness & Procedural Modularity (`2.0 pts`)
- **Material, Shape & Lighting Richness (`0.8 pt`):** Mean `>= 5.0` distinct materials/room, `>= 85%` of rooms use `>= 3` distinct shapes (`Block` + `Wedge`/`Cyl`/`Ball`), and every room/setpiece has `>= 4` diegetic emissive (`lantern`/`accent`) parts.
- **Hero Setpiece Quality (`0.6 pt`):** All 5 setpieces grounded, zero Z-fight, `>= 5` mats, `>= 3` shapes, height span `>= 18` studs.
- **Procedural Code Reuse Ratio (`0.6 pt`):** `total_emitted_parts / non_comment_luau_LOC >= 3.0` (rewards genuine parametric generators/loops over verbose copy-pasted tables).
