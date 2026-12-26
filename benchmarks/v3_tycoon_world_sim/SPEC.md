# Benchmark 2 (v3 Large-Scale World Gen & 50 Hz Physics Sim): `v3_tycoon_world_sim`

**Locked Referee:** `python3 eval/eval_v3_tycoon_world_sim.py candidates/<run_id>/world_sim_builder.py --json`

Build a modular, pure-Python 3 CLI (`world_sim_builder.py`, plus optional sibling `.py` modules inside `candidates/<run_id>/`, **stdlib only**) that procedurally generates **all 5 Mega-Tower Tycoon Tiers (`T1..T5`)** across **25 seeds** (~2,200+ rooms total), complete with macro-branch topology, grounded 3D obstacle geometry (zero Z-fighting, zero 3D solid overlap, zero floating parts), and **strict forward + inverse upgrade-gate physics**.

---

## CLI Contract
```bash
python3 world_sim_builder.py --seed <int> --out <output.json>
```
- Must be **100% deterministic** for any `--seed` (same seed -> byte-identical JSON).
- Evaluated across **25 seeds** (full speed credit `<= 4.5s` total across all 25 seeds; hard timeout `25s`).

## Output JSON Schema
A JSON list of 5 tier objects (or `{"tiers": [...]}`), one for each `tier` in `1..5`:
```json
{
  "tier": 1, "W": 10, "H": 10,
  "grid": [[0, 0, -1, ...], ...],
  "rooms": [
    {
      "id": 0, "r0": 0, "c0": 0, "rw": 2, "rh": 3,
      "role": "main",
      "archetype": "pillar_arch_crossing",
      "door_in": [0, 0, "L"],
      "door_out": [2, 1, "R"],
      "parts": [
        {"p": [x, y, z], "sz": [sx, sy, sz], "kind": "floor"}
      ]
    }
  ]
}
```
- `CELL_M = 48.0 / 3.57` (`13.445378...` physics meters per cell).
- `role`: `"main"`, `"bonus"`, or `"gate"`.
- `kind`: `"floor" | "wall" | "platform" | "pillar" | "anchor" | "hazard" | "ramp"`.
- Coordinates `p = [cx, cy, cz]` (center) and `sz = [sx, sy, sz]` (full extents) in local room physics meters, strictly finite numbers (no `bool`/`NaN`/`Inf`), `sz > 0`, with bounding-box extents in `x in [-0.5, rw*CELL_M + 0.5]`, `z in [-0.5, rh*CELL_M + 0.5]`, `y in [-4.5, 48.5]` (allowing `0.5m` perimeter margin).
- All `tier`, `W`, `H`, `grid` cells, room `id`, `r0`, `c0`, `rw`, `rh`, and door `(r, c)` coordinates must be strict integers (booleans rejected). Duplicate `tier` IDs per seed and duplicate/negative room `id` values are rejected.

---

## Hard Requirements (Graded Across 25 Seeds)

### 1. Mega-Grid & Multi-Path Topology (`1.5 pts`)
| Tier | Grid | Room Count | Void Gap Fraction | Min Distinct `(rw, rh)` Sizes | Min Golden Path Rooms | Min Off-Path `bonus` Rooms |
|---:|---|---:|---|---:|---:|---:|
| T1 | `10x10` | `11..15` | `[0.18, 0.45]` | `>= 5` | `>= 6` | `>= 2` |
| T2 | `11x11` | `13..18` | `[0.20, 0.48]` | `>= 5` | `>= 7` | `>= 2` |
| T3 | `12x12` | `15..22` | `[0.22, 0.50]` | `>= 6` | `>= 8` | `>= 2` |
| T4 | `13x13` | `17..25` | `[0.22, 0.50]` | `>= 6` | `>= 9` | `>= 2` |
| T5 | `14x14` | `20..28` | `[0.22, 0.52]` | `>= 6` | `>= 10` | `>= 2` |

- `rw, rh in 1..4`, `rw * rh >= 2`; non-overlapping rooms matching `grid` 1:1 (`-1` = void; all cells strict integers `>= -1`).
- `role` must be in `{"main", "bonus", "gate"}`. At least `min_bonus` rooms with `role == "bonus"` must lie **off** the start-to-farthest shortest path(s) in the room graph (not `grid[0][0]` and not on any shortest path to a maximum-distance room).
- BFS from `(0, 0)` visits 100% of filled cells without crossing `-1` void gaps; longest shortest-path distance in room graph reaches the required golden path length.
- Every room has 2 distinct valid perimeter openings (`door_in`, `door_out`) where `[r, c, side]` has `side in {"L", "R", "U", "D"}`, `(r, c)` belongs to the room, and `side` lies on that room's corresponding outer edge, plus `>= 6` parts.

### 2. Zero Z-Fighting, Zero 3D Overlap & Grounded Support Graph (`2.5 pts`)
- **Zero same-direction coplanar Z-fighting** (`eps = 1e-3`, `min_area = 1e-3`, `du, dv > 1e-4`) between distinct parts. (Opposite-direction flush contact, such as platforms resting on pillars or adjacent tiles, is allowed.)
- **Zero 3D interior interpenetration:** No two solid structural parts overlap by `> 0.02m` on all 3 axes, and no `hazard` or `anchor` overlaps a solid structural part by `> 0.02m` on all 3 axes. Hazards must not overlap the player capsule AABB (`[door_x - 0.45, door_x + 0.45] x [walkable_top_y + 0.10, walkable_top_y + 1.80] x [door_z - 0.45, door_z + 0.45]`) at either `door_in` or `door_out` landing pads.
- **Grounded Support Graph (`1.0 pt`):** Every non-`anchor`, non-`hazard` solid part (`floor`, `wall`, `platform`, `pillar`, `ramp`) must be grounded (`min_y <= 0.10m`) OR physically supported (AABB touch within `0.06m`) via a connected support chain to a grounded solid part (e.g., pillars or wall brackets supporting elevated platforms). Zero floating platforms!

### 3. 50 Hz Forward + Inverse Upgrade-Gate Physics (`3.3 pts` total)
The referee simulates 50 Hz (`dt = 0.02s`, `g_rise = -19.62`, `g_fall = -36.0`, asymmetric ballistic arc clamped to `8..60` samples, capsule `r = 0.45m, h = 1.8m` with `0.10m` foot clearance `[y+0.10, y+1.80]`) obstacle-checked trajectories between walkable surfaces (`floor`, `platform`, `ramp`) from `door_in` landing to `door_out` landing (`+-1.8m` horizontal pad lookup):

| Kit | Tier | Max Horiz Gap | Max Vertical Gain | Grapple Requirement (when `gap_h > 16.0m` or `dy > 9.5m`) |
|---|---|---:|---:|---|
| `K1` (Jump) | T1 | `7.2m` | `4.2m` | None |
| `K2` (Dash) | T2 | `13.5m` | `5.0m` | None |
| `K3` (Leap) | T3 | `16.0m` | `9.5m` | None |
| `K4` (Grapple) | T4 | `23.0m` | `15.0m` | Unobstructed `anchor` (`>= 1.5m` above midpoint), `d_takeoff <= 22.0m` & `d_land <= 25.3m` (`1.15x`) |
| `K5` (Apex) | T5 | `32.0m` | `22.0m` | Unobstructed `anchor` (`>= 1.5m` above midpoint), `d_takeoff <= 32.0m` & `d_land <= 36.8m` (`1.15x`) |

- **Forward Reachability (`1.5 pts`):** `K_t` MUST reach `door_out` from `door_in` without colliding with `wall`/`pillar`/`hazard` obstacles on 100% of rooms (scaled by `min(1.0, gate_rate / 0.50)` so trivially ungated flat floors earn no forward-physics credit; geometry credit likewise scales by `min(1.0, 0.5 * (min(1.0, mean_vert / 2.0) + min(1.0, gate_rate / 0.50)))`).
- **Inverse Strict Upgrade-Gate Rate (`1.8 pts`, continuous frontier):** For every Tier `t in {2, 3, 4, 5}`, the referee ALSO runs `K_{t-1}` on the exact same room. Full `1.8 pts` requires **`>= 90%` of all T2..T5 rooms to pass `K_t` while strictly blocking `K_{t-1}`**! (Note for T5: to block `K4`, the gated gap must either exceed `K4`'s `23.0m` horiz / `15.0m` vertical reach OR require an anchor placed `22.5m..31.5m` from takeoff eye so `K4`'s `22.0m` tether cannot latch!)

### 4. Continuous Diversity, Verticality, Novelty & Speed (`2.7 pts`)
- **Archetype Entropy (`0.5 pt`):** `>= 10` distinct archetype names AND `>= 10` distinct geometric archetype clusters (`min` of both counts and `min` of both normalized Shannon entropies `>= 0.85`). Geometric archetype clusters are formed by greedily clustering room multisets (`Counter` of normalized quantized part tuples `(kind, round(px/room_w_m * 10), round(py / 1.5), round(pz/room_h_m * 10))`) sorted by `(-freq, sig)`, requiring **multiset Jaccard distance** `1 - sum(min(A[k], B[k])) / sum(max(A[k], B[k])) >= 0.30` from existing cluster representatives to open a new cluster (capped at `max_clusters = 30`; further signatures join their nearest cluster). Spoofed names or single-part shifts on otherwise identical layouts collapse into the same cluster and lose archetype credit.
- **Verticality & Detail (`0.7 pt`):** Mean **reachable** T2..T5 room vertical span (walkable surfaces reachable by `K_t` from `door_in`) `>= 7.0m` (`0.4 pt`) + mean meaningful parts per room `>= 12` (`0.3 pt`; structural/hazard parts require `sx, sz >= 0.2m, sy >= 0.1m, vol >= 0.02m^3`, anchors require `0.05m <= min/max <= 3.0m` and cap at 3 counted anchors per room).
- **Cross-Seed Novelty (`0.5 pt`):** Minimum of (a) mean pairwise T3 filled-grid Jaccard distance and (b) mean pairwise **normalized part-multiset Jaccard distance** (`1 - sum(min(A[k], B[k])) / sum(max(A[k], B[k]))` over per-seed `Counter`s of `(kind, round(px/room_w_m * 10), round(py / 1.5), round(pz/room_h_m * 10))`) across the first 10 sampled seeds `>= 0.45`.
- **Determinism + Pure Stdlib + 25-Seed Speed (`1.0 pt`):** Byte-identical determinism + stdlib-only (no non-stdlib imports or dynamic `__import__` / `importlib.import_module` / `importlib.__import__` calls outside `sys.stdlib_module_names` and local modules) (`0.4 pt`) + continuous speed (`0.6 pt` at `<= 4.5s`, linear decay `4.5s..15.0s`, hard timeout `25s` total / `6s` per seed).
