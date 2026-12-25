# Benchmark 3 (Tycoon 3D Blender + Vision Judge): `tycoon_blender_landmark`

**Locked Referee:** `python3 eval/eval_blender_landmark.py candidates/<run_id>/build_landmark.py --keep-renders <dir> --json`
**Origin in `roblox-clone-tycoon`:** `tools/mountain_swarm_r6/layout_spec.py` (`summit_astrolabe`) and `mod_summit_astrolabe.py`.

Build a Blender 3.4.1 Python script (`build_landmark.py`) that procedurally models the **Summit Astrolabe & Sky-Portal Beacon** Tycoon hub landmark, exports a Roblox-ready glTF 2.0 `.glb`, and renders 4 standardized camera views for a **Blind Vision Judge**.

## CLI Contract
```bash
blender --background --python-exit-code 1 --python build_landmark.py -- --out-glb <path.glb> --render-dir <dir>
```
**Headless VM Note (Blender 3.4.1):** Set `scene.cycles.device = "CPU"` and `scene.cycles.use_denoising = False` (OpenImageDenoiser is absent in headless Linux builds).

## Spatial & Gameplay Contract (`layout_spec.py` Local Frame)
Anchor is centered at `(0.0, 0.0, 0.0)` with walkable dais top deck at `z = 0.0` (Blender Z-up):
- **Footprint:** radial XY extent `<= 5.4`, base flush with ground (`z_min in [-0.6, 0.05]`), landmark silhouette height `z_max in [4.5, 11.0]`.
- **3 Required Floor Upgrade Button Pads** (exact local offsets from `FLOOR_BUTTONS`):
  - `Astro_Beam`: `(-3.0, -1.9, 0.0)`
  - `Astro_Ascend`: `(3.0, -1.9, 0.0)`
  - `Astro_Relic`: `(0.0, 3.7, 0.0)`
  - Every button zone MUST have solid flat walkable deck geometry near `z = 0.0` (`±0.25`) AND clear vertical player headroom (`z in [0.35, 2.5]`).
- **Mesh Hygiene:** `0` NaN/Inf vertices, `0` degenerate triangles, `0` coplanar Z-fighting triangle pairs (`eps=1e-3`), and Roblox-friendly triangle budget `800 <= triangles <= 20,000`.

## Required Multi-Angle Renders (in `--render-dir`)
All 4 PNGs must be `>= 512x512`, lit cleanly, non-blank, and distinct camera angles:
1. `hero_3q.png` — 3/4 hero establishing view showing full silhouette & brass/crystal rings
2. `top_down.png` — overhead plan view showing dais symmetry & all 3 button zones
3. `side_elev.png` — side elevation showing proportions, base seating, and vertical hierarchy
4. `button_closeup.png` — low-angle closeup of the front deck & button clearance zones

## Blind Vision Judge Rubric (0–10)
The Blind Vision Judge inspects ONLY `SPEC.md`, the 4 PNGs, and the referee JSON, grading:
1. Architectural silhouette & readable astrolabe/beacon identity (3 pts)
2. Material/lighting contrast (dark stone dais, warm brass rings, glowing cyan/gold core, distinct button accents) (3 pts)
3. Walkable clarity, zero floating parts, and clean framing of all 3 upgrade pads (2 pts)
4. Mesh efficiency & clean procedural detail without noisy clutter (2 pts)
