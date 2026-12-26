# Benchmark 3 (v3 Large-Scale Multi-Building 3D World + Vision): `v3_blender_hub_world`

**Locked Referee:** `python3 eval/eval_v3_blender_hub_world.py candidates/<run_id>/build_hub_world.py --keep-renders <dir> --json`

Build a modular Blender Python generator (`build_hub_world.py`, plus optional sibling `.py` modules inside `candidates/<run_id>/`, **compatible with BOTH Blender 3.4.1 AND Blender 5.3+**) that procedurally constructs a complete **`60m x 60m` Terraced Mountain Tycoon Hub World**, exports a Roblox-ready glTF 2.0 `.glb`, and renders **6 standardized multi-angle views** for a Brutal Blind Vision Judge.

## CLI & Headless Compatibility Contract
```bash
blender --background --python-exit-code 1 --python build_hub_world.py -- --out-glb <path.glb> --render-dir <dir>
```
- **Cross-version Blender 3.4 + 5.3 guard (mandatory):**
  - Resolve Principled BSDF sockets safely (`"Emission Color"` vs `"Emission"`, `"Specular IOR Level"` vs `"Specular"`, `"Coat Weight"` vs `"Clearcoat"`).
  - Guard `if hasattr(mesh, "use_auto_smooth"):` (removed in Blender 4.1+).
  - Guard `ShaderNodeMixRGB` with `ShaderNodeMix` (`data_type='RGBA'`) fallback.
  - Use `scene.cycles.device = "CPU"` and `scene.cycles.use_denoising = False` (headless CPU budget: `<= 240s`).

---

## World Spatial & Architectural Contract (Blender Z-Up)
- **Overall Footprint & Scale:** `r_max <= 32.0m`, `z_min in [-4.0, 0.25]`, `z_max in [14.0, 34.0]`, total mesh budget **`35,000 <= triangles <= 140,000`** (zero NaN/Inf, zero degenerate tris, **zero coplanar Z-fighting pairs** at `eps = 1e-3`).
- **Central Spawn Plaza:** `(0.0, -6.0)` with solid walkable ground and clear player sightline toward the hero centerpiece.
- **4 Distinct Interconnected Architectural Landmarks (all 4 quadrants populated with tall >= 5.0m hero structures):**
  1. **Summit Astrolabe & Sky-Portal Plaza** — Center `(0.0, 2.0)`, elevated central spire reaching `z >= 14.0m`.
  2. **Cloning Bay & Bio-Foundry** — NW terrace `(-16.0, 12.0)`, industrial vats, pipes, framing, glowing glass chambers.
  3. **Obsidian Armory & Launch Cannon Pad** — NE bastion `(16.0, 12.0)`, dark fortified masonry + elevated brass launch cannon.
  4. **Amethyst Crystal Vault & Waterfall Terrace** — South courtyard `(0.0, -17.0)`, arched vault hall, crystal spires, rimmed water basin.
- **Walkable Stairs, Ramps & Bridges:** Continuous walkable terrain/stairs/bridges (`slope <= 44 deg`, step-up `<= 0.65m`) linking Spawn `(0.0, -6.0)` to all 4 landmarks and all 12 upgrade pads.

### 12 Required Floor Upgrade Button Pads (exact `(x, y)` coordinates)
Every pad must have solid flat walkable deck geometry (`normal_z >= 0.85`) AND `>= 2.4m` clear player headroom above deck, AND be reachable on foot from Spawn `(0.0, -6.0)`:
- **Summit Astrolabe:** `Astro_Beam (-4.0, -0.5)`, `Astro_Ascend (4.0, -0.5)`, `Astro_Relic (0.0, 6.5)`
- **Bio-Foundry (NW):** `Bio_Vat (-19.5, 9.0)`, `Bio_Pipe (-12.5, 9.0)`, `Bio_Core (-16.0, 16.0)`
- **Obsidian Armory (NE):** `Armory_Cannon (12.5, 9.0)`, `Armory_Forge (19.5, 9.0)`, `Armory_Gate (16.0, 16.0)`
- **Crystal Vault (S):** `Vault_Shard (-4.0, -14.5)`, `Vault_Press (4.0, -14.5)`, `Vault_Crown (0.0, -20.5)`

---

## Required 6 Multi-Angle PNG Renders (`>= 640x640`, non-blank, visually distinct)
1. `aerial_hero.png` — Wide 3/4 aerial establishing shot showing the full 60m mountain complex & skyline
2. `top_down_plan.png` — Orthographic plan view showing site symmetry, pathways, bridges & all 12 pads
3. `plaza_eye_level.png` — Player eye-level view from Spawn `(0, -6)` looking toward Astrolabe & upper terraces
4. `foundry_closeup.png` — Architectural closeup of the NW Cloning Bay & Bio-Foundry
5. `vault_bridge_closeup.png` — Closeup of the South Crystal Vault, arches, bridges & water basin
6. `profile_elev.png` — Level orthographic side elevation showing terraced mountain profile & vertical hierarchy

## Scoring Summary (0.0 – 10.0 Deterministic Referee + Separate Blind Vision Judge)
- Valid GLB 2.0 export & clean headless execution: `1.0`
- Zero NaN/Inf & zero degenerate tris: `1.0`
- Zero coplanar Z-fighting across all 35k–140k tris: `1.5`
- Scale budget (`35k..140k` tris), bounds & all 4 tall landmark quadrants populated: `1.0`
- All 12 upgrade button zones walkable + clear headroom: `1.5`
- Continuous 2.5D walkable nav-graph connectivity from Spawn to all 12 pads: `1.5`
- Connected-component grounding (zero floating disconnected islands): `1.0`
- All 6 `>= 640x640` renders valid, distinct, high dynamic range & edge detail: `1.5`
