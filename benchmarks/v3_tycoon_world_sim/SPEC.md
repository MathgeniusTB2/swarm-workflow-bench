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
- Coordinates `p = [cx, cy, cz]` (center) and `sz = [sx, sy, sz]` (full extents) in local room physics meters: `x in [0, rw*CELL_M]`, `z in [0, rh*CELL_M]`, `y in [-4.0, 48.0]`.

---

## Hard Requirements (Graded Across 25 Seeds)

### 1. Mega-Grid & Multi-Path Topology (`1.5 pts`)
| Tier | Grid | Room Count | Void Gap Fraction | Min Distinct `(rw, rh)` Sizes | Min Golden Path Rooms | Min `bonus` Rooms |
|---:|---|---:|---|---:|---:|---:|
| T1 | `10x10` | `11..15` | `[0.18, 0.45]` | `>= 5` | `>= 6` | `>= 2` |
| T2 | `11x11` | `13..18` | `[0.20, 0.48]` | `>= 5` | `>= 7` | `>= 2` |
| T3 | `12x12` | `15..22` | `[0.22, 0.50]` | `>= 6` | `>= 8` | `>= 2` |
| T4 | `13x13` | `17..25` | `[0.22, 0.50]` | `>= 6` | `>= 9` | `>= 2` |
| T5 | `14x14` | `20..28` | `[0.22, 0.52]` | `>= 6` | `>= 10` | `>= 2` |

- `rw, rh in 1..4`, `rw * rh >= 2`; non-overlapping rooms matching `grid` 1:1 (`-1` = void).
- BFS from `(0, 0)` visits 100% of filled cells without crossing `-1` void gaps; longest shortest-path distance in room graph reaches the required golden path length.
- Every room has 2 distinct perimeter openings (`door_in`, `door_out`) and `>= 6` parts.

### 2. Zero Z-Fighting, Zero 3D Solid Overlap & Grounded Support Graph (`2.5 pts`)
- **Zero coplanar Z-fighting** (`eps = 1e-3`, `min_area = 1e-3`) between distinct parts.
- **Zero 3D solid interpenetration** (no two solid non-hazard parts overlap in interior volume by `> 0.02m` on all 3 axes; flush contact `<= 0.02m` is allowed).
- **Grounded Support Graph (`1.0 pt`):** Every non-`anchor`, non-`hazard` solid part (`floor`, `wall`, `platform`, `pillar`, `ramp`) must be grounded (`min_y <= 0.10m`) OR physically supported (AABB touch within `0.06m`) via a connected support chain to a grounded solid part (e.g., pillars or wall brackets supporting elevated platforms). Zero floating platforms!

### 3. 50 Hz Forward + Inverse Upgrade-Gate Physics (`3.3 pts` total)
The referee simulates 50 Hz (`dt = 0.02s`, `g_rise = -19.62`, `g_fall = -36.0`, capsule `r = 0.45m, h = 1.8m`) obstacle-checked trajectories between walkable surfaces (`floor`, `platform`, `ramp`) from `door_in` landing to `door_out` landing:

| Kit | Tier | Max Horiz Gap | Max Vertical Gain | Grapple Requirement |
|---|---|---:|---:|---|
| `K1` (Jump) | T1 | `7.2m` | `4.2m` | None |
| `K2` (Dash) | T2 | `13.5m` | `5.0m` | None |
| `K3` (Leap) | T3 | `16.0m` | `9.5m` | None |
| `K4` (Grapple) | T4 | `23.0m` | `15.0m` | Unobstructed `anchor` within `22.0m` of takeoff & `>= 1.5m` above midpoint |
| `K5` (Apex) | T5 | `32.0m` | `22.0m` | Unobstructed `anchor` within `32.0m` of takeoff & `>= 1.5m` above midpoint |

- **Forward Reachability (`1.5 pts`):** `K_t` MUST reach `door_out` from `door_in` without colliding with `wall`/`pillar`/`hazard` obstacles on 100% of rooms.
- **Inverse Strict Upgrade-Gate Rate (`1.8 pts`, continuous frontier):** For every Tier `t in {2, 3, 4, 5}`, the referee ALSO runs `K_{t-1}` on the exact same room. Full `1.8 pts` requires **`>= 90%` of T2..T5 rooms to strictly block `K_{t-1}`** while remaining passable by `K_t`! (Note for T5: to block `K4`, the gated gap must either exceed `K4`'s `23.0m` horiz / `15.0m` vertical reach OR require an anchor placed `22.5m..31.5m` from takeoff so `K4`'s `22.0m` tether cannot latch!)

### 4. Continuous Diversity, Verticality, Novelty & Speed (`2.7 pts`)
- **Archetype Entropy (`0.5 pt`):** `>= 10` distinct archetype names across the world with normalized Shannon entropy `>= 0.85`.
- **Verticality & Detail (`0.7 pt`):** Mean T2..T5 room vertical span `>= 7.0m` (`0.4 pt`) + mean parts per room `>= 12` (`0.3 pt`).
- **Cross-Seed Novelty (`0.5 pt`):** Mean pairwise filled-grid Jaccard distance across sampled seed pairs `>= 0.45`.
- **Determinism + Pure Stdlib + 25-Seed Speed (`1.0 pt`):** Byte-identical determinism + stdlib-only (`0.4 pt`) + continuous speed (`0.6 pt` at `<= 4.5s`, linear decay `4.5s..15.0s`).
