# Swarm Workflow Bench — Leaderboard

Tracks workflow architecture, judge harshness, rounds, deterministic referee scores (verified locally against locked `eval/eval_*.py`), and blind judge scores across all benchmarks.

## 1. `zfight_audit` (v1 17-trap — Saturated) & `zfight_audit_v2` (32-trap Adversarial)

| Run ID | Status | Workflow | Judge Harshness | Rounds | v1 (17) | v2 (32, Local) | 250k Stress (Local) | Blind Judge | Notes |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `v2_code_harsh` *(branch R5)* | Ready for R6 | Protocol v2 Hybrid | Harsh | 5 | — | **10.0 / 10** (32/32) | `3.155s` | 9.0 / 10 | Round-5 handoff on `gemini/bench-zfight-v2-harsh`; fastest 32/32 on local CPU |
| `opt_f_harsh_judge` (PR #3) | **Merged** | Plateau-Hybrid | Harsh (start-at-10) | 6* | **10.0 / 10** (17/17) | **9.5 / 10** (32/32; 10.0 cloud) | `4.348s` (`2.685s` cloud) | 10.0 / 10 | Best merged v1+v2; *reused R5 subagents on R6 (fixed by Protocol v2 R5 handoff) |
| `opt_e_hybrid` (PR #1) | **Merged** | Plateau-Hybrid | Medium | 3 | **10.0 / 10** (17/17) | **8.844 / 10** (29/32) | `3.943s` | 10.0 / 10 | Fails Luau type annotations, dict-keyed presets, non-finite rotation |
| `opt_g_speed_first` (PR #2) | **Merged** | Speed-First Hybrid | Medium | 5 | **10.0 / 10** (17/17) | **8.688 / 10** (26/32) | **`2.499s`** | 9.7 / 10 | Fastest 250k stress; fails OOR strict, `1e200` scale, Luau types/math/dict/rot |
| `baseline_opt_d` | **Merged** | Prompt-Evolution From-Scratch | Medium | 2 | **8.18 / 10** (15/17) | — | `11.39s` (v1 116k) | 8.4 / 10 (Neon) | Initial 5-way winner (beat E `8.2`, C `7.3`, A `6.1`, B `5.3`) |

### Controlled Judge-Harshness Experiment (Same Task, Gemini Helium Medium)
| Config | Judge | Mode | v1 Harness (17) | 116k Stress | Failed Traps |
|---|---|---|---:|---:|---|
| `h2_strict` | Strict Deductions | Plateau-Hybrid | **9.18 / 10** (15/17) | **`2.455s`** | `t05_multiscene`, `t16_missing_dir` |
| `h3_brutal_hybrid` | Brutal Red-Team | Plateau-Hybrid | **9.09 / 10** (16/17) | `5.313s` | `t05_multiscene` |
| `h3_brutal_scratch` | Brutal Red-Team | From-Scratch | **9.09 / 10** (16/17) | `7.291s` | `t05_multiscene` |
| `h1_lenient` | Lenient | Plateau-Hybrid | 7.26 / 10 (14/17) | `20.0s` (TIMEOUT) | `t05_multiscene`, `t08_far_tilt`, `t17_stress` |

## 2. `tycoon_room_maze` (Procedural Level Design & Physics Invariants)
| Run ID | Status | Workflow | Judge Harshness | Rounds | Harness Score (Local) | Blind Judge | Notes |
|---|---|---|---|---:|---:|---:|---|
| `room_maze_harsh` | **Merged** | Protocol v2 Hybrid | Harsh | — | **10.0 / 10** (`50/50` grid/geom/phys, `det=True`, `1.42s`) | **9.6 / 10** | Verified locally via `eval/eval_room_maze.py` |

## 3. `tycoon_blender_landmark` (3D Blender Landmark + Multi-Angle Vision Renders)
| Run ID | Status | Workflow | Judge Harshness | Rounds | Harness Score | Blind Vision Judge | Notes |
|---|---|---|---|---:|---:|---:|---|
| `blender_landmark_harsh` *(branch R5)* | In flight (`claimed`) | Protocol v2 Hybrid | Harsh Vision | 5 | **10.0 / 10** | 8.80 / 10 (best R3 `9.45/10`) | Active on `gemini/bench-blender-landmark-harsh` |

## 4. `tycoon_luau_blockpack` (Roblox Luau Procedural Architecture & Visual Polish)
| Run ID | Status | Workflow | Judge Harshness | Rounds | Harness Score (Local) | Blind Judge | Notes |
|---|---|---|---|---:|---:|---:|---|
| `luau_blockpack_harsh` | **Merged** | Protocol v2 Hybrid | Harsh | 3 | **10.0 / 10** (10 presets, T1-T5, `10/10` contract/gameplay/zf/polish) | **9.6 / 10** | Verified locally via `eval/eval_luau_blockpack.py` |
