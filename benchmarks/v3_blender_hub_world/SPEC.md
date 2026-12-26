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
- **Overall Footprint & Scale:** `r_max <= 32.5m`, `z_min in [-4.5, 0.35]`, `z_max in [14.0, 34.0]`, total mesh budget **`35,000 <= triangles <= 140,000`** (zero NaN/Inf, zero degenerate tris, **zero coplanar Z-fighting pairs** at `eps = 1e-3`, `dot >= 0.9995`, `overlap_area > 1e-4`).
- **Central Spawn Plaza:** `(0.0, -6.0)` with solid walkable ground and clear player sightline toward the hero centerpiece.
- **4 Distinct Interconnected Architectural Landmarks (all 4 quadrants populated with `>= 250` tris within each zone radius and tall hero structures):**
  1. **Summit Astrolabe & Sky-Portal Plaza** — Center `(0.0, 2.0)`, radius `8.0m`, elevated central spire reaching `z >= 14.0m`.
  2. **Cloning Bay & Bio-Foundry** — NW terrace `(-16.0, 12.0)`, radius `9.0m`, height `z >= 5.0m`, industrial vats, pipes, framing, glowing glass chambers.
  3. **Obsidian Armory & Launch Cannon Pad** — NE bastion `(16.0, 12.0)`, radius `9.0m`, height `z >= 5.0m`, dark fortified masonry + elevated brass launch cannon.
  4. **Amethyst Crystal Vault & Waterfall Terrace** — South courtyard `(0.0, -17.0)`, radius `9.0m`, height `z >= 5.0m`, arched vault hall, crystal spires, rimmed water basin.
- **Walkable Stairs, Ramps & Bridges:** Continuous 2.5D walkable terrain/stairs/bridges (`1.0m` grid, `1.5m` layer merging, `slope <= 44 deg` / `abs(normal_z) >= 0.72`, step-up `<= 0.70m`, step-down `<= 0.90m`) linking the ground-level Spawn layer at `(0.0, -6.0)` to all 4 landmarks and all 12 upgrade pads.

### 12 Required Floor Upgrade Button Pads (exact `(x, y)` coordinates)
Every pad must have solid flat walkable deck geometry (upward-facing `+normal_z >= 0.85` recommended; referee checks `abs(normal_z) >= 0.85`) AND `>= 2.4m` clear player headroom above deck (`(deck_z + 0.35, deck_z + 2.4)` clear at pad center), AND be reachable on foot from Spawn `(0.0, -6.0)`:
- **Summit Astrolabe:** `Astro_Beam (-4.0, -0.5)`, `Astro_Ascend (4.0, -0.5)`, `Astro_Relic (0.0, 6.5)`
- **Bio-Foundry (NW):** `Bio_Vat (-19.5, 9.0)`, `Bio_Pipe (-12.5, 9.0)`, `Bio_Core (-16.0, 16.0)`
- **Obsidian Armory (NE):** `Armory_Cannon (12.5, 9.0)`, `Armory_Forge (19.5, 9.0)`, `Armory_Gate (16.0, 16.0)`
- **Crystal Vault (S):** `Vault_Shard (-4.0, -14.5)`, `Vault_Press (4.0, -14.5)`, `Vault_Crown (0.0, -20.5)`

---

## Required 6 Multi-Angle PNG Renders (`>= 640x640`, non-blank, visually distinct, 8-bit RGB/RGBA non-interlaced)
1. `aerial_hero.png` — Wide 3/4 aerial establishing shot showing the full 60m mountain complex & skyline
2. `top_down_plan.png` — Orthographic plan view showing site symmetry, pathways, bridges & all 12 pads
3. `plaza_eye_level.png` — Player eye-level view from Spawn `(0, -6)` looking toward Astrolabe & upper terraces
4. `foundry_closeup.png` — Architectural closeup of the NW Cloning Bay & Bio-Foundry
5. `vault_bridge_closeup.png` — Closeup of the South Crystal Vault, arches, bridges & water basin
6. `profile_elev.png` — Level orthographic side elevation showing terraced mountain profile & vertical hierarchy

## Scoring Summary (0.0 – 10.0 Deterministic Referee + Separate Blind Vision Judge)
- Valid GLB 2.0 export & clean headless execution (`<= 240s`): `1.0`
- Zero NaN/Inf & zero degenerate tris: `1.0`
- Zero coplanar Z-fighting across all 35k–140k tris (`-0.15` per pair, floored at `0.0`): `1.5`
- Scale budget (`35k..140k` tris: `0.35`), bounds (`0.25`) & all 4 tall landmark quadrants populated (`0.40`): `1.0`
- All 12 upgrade button zones walkable + clear headroom: `1.5`
- Continuous 2.5D walkable nav-graph connectivity from Spawn ground layer to all 12 pads: `1.5`
- Connected-component grounding (`0.35m` voxels, zero floating disconnected islands, `-0.25` per island): `1.0`
- All 6 `>= 640x640` renders valid (`lum_std >= 14.0`, `mean_edge >= 4.0`), distinct (`-0.25` per dup pair), high dynamic range & edge detail: `1.5`
- **Anti-stub structural gate:** `clean`, `zfight`, `buttons`, and `nav` are multiplied by `zone_gate * density_gate * (0.5 + 0.5 * s_ground)` (`1.0` for any compliant 4-zone, `>= 35k`-tri, zero-floating world; suppresses flat-plane, tiny-stub, and floating-world inflation).
- **Total:** `10.0` (pass threshold: `>= 9.5`)
