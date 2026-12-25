# Benchmark 2 (Tycoon Level Design & Physics): `tycoon_room_maze`

**Locked Referee:** `python3 eval/eval_room_maze.py candidates/<run_id>/room_maze_builder.py --json`
**Origin in `roblox-clone-tycoon`:** `tools/room_maze_gen.py`, `tools/upgrade_gate_levels.py`, and `src/ReplicatedStorage/Shared/MotionController.luau`.

Build a standalone Python 3 CLI (`room_maze_builder.py`, **stdlib only**) that procedurally generates **all 5 Tycoon Tiers (T1–T5)** of random-size rectangular room mazes with void gaps AND mechanic-integrated 3D room obstacle geometry in physics meters (`CELL_M = 48.0 / 3.57`).

## CLI Contract
```bash
python3 room_maze_builder.py --seed <int> --out <output.json>
```
Must be **100% deterministic** for a given `--seed` (same seed -> byte-identical JSON) and complete 10 seeds cleanly within `3.0s`.

## Output JSON Schema
A JSON list of 5 tier objects (or `{"tiers": [...]}`), one for each `tier` in `1..5`:
```json
{
  "tier": 1, "W": 6, "H": 6,
  "grid": [[0, 0, -1, ...], ...],
  "rooms": [
    {
      "id": 0, "r0": 0, "c0": 0, "rw": 2, "rh": 2,
      "archetype": "stepping_pool",
      "door_in": [0, 0, "L"],
      "door_out": [1, 1, "R"],
      "parts": [
        {"p": [x, y, z], "sz": [sx, sy, sz], "kind": "floor"}
      ]
    }
  ]
}
```

## Hard Invariants (Graded Across 10 Seeds)
1. **Grid & Topology:**
   - Exact grid sizes & bounds per tier:
     - T1: `6x6`, `5..7` rooms, gap fraction `[0.16, 0.48]`, `>=3` distinct `(rw, rh)` sizes
     - T2: `7x7`, `6..8` rooms, gap fraction `[0.20, 0.50]`, `>=4` distinct sizes
     - T3: `8x8`, `7..9` rooms, gap fraction `[0.22, 0.52]`, `>=4` distinct sizes
     - T4: `9x9`, `8..10` rooms, gap fraction `[0.22, 0.52]`, `>=4` distinct sizes
     - T5: `9x9`, `8..11` rooms, gap fraction `[0.22, 0.52]`, `>=4` distinct sizes
   - Every tier must have `>= 3` distinct room widths and `>= 3` distinct room heights (`rw, rh in 1..4`, `rw*rh >= 2`).
   - Non-overlapping rectangular rooms matching `grid` 1:1 (`-1` = void gap), exact 2 distinct perimeter openings (`door_in`, `door_out`) per room, and BFS from `(0, 0)` visits 100% of filled cells without crossing `-1` gaps.
2. **3D Obstacle Geometry & Zero Z-Fighting:**
   - Every room exports `>= 3` parts (`kind` in `floor | wall | platform | pillar | anchor | hazard`) in local room physics meters (`x in [0, rw*CELL_M]`, `z in [0, rh*CELL_M]`, `y in [-4, 24]`).
   - All sizes finite and strictly positive; **zero same-direction coplanar Z-fighting** between parts.
3. **Upgrade-Gate Physics Reachability (`MotionController.luau` Limits):**
   - Both `door_in` and `door_out` must have solid walkable (`floor`/`platform`) landing support.
   - A walkable platform chain must connect `door_in` to `door_out` within each tier's movement limits:
     - T1 (walk+jump): max horizontal gap `<= 7.5m`, max vertical step-up `<= 4.2m`
     - T2 (dash): `<= 13.0m` horiz, `<= 4.8m` up
     - T3 (leap): `<= 15.5m` horiz, `<= 8.5m` up
     - T4–T5 (grapple): `<= 22.0m` horiz, `<= 14.0m / 16.0m` up, AND every T4–T5 room must include `>= 1` `anchor` part.
4. **Blind Judge Design Rubric:** Beyond deterministic invariants, the blind judge grades gameplay variety across tier archetypes, non-trivial obstacle silhouettes (not flat empty slabs), and clean modular code.
