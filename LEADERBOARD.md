# Swarm Workflow Bench — Leaderboard

Tracks workflow architecture, judge harshness, rounds, deterministic referee scores, and blind judge scores across all benchmarks.

## 1. `zfight_audit` (v1 17-trap — Saturated) & `zfight_audit_v2` (32-trap Adversarial)

| Run ID | Workflow | Judge Harshness | Rounds | v1 Harness (17) | v2 Harness (32) | 250k Stress | Notes |
|---|---|---|---:|---:|---:|---:|---|
| `opt_f_harsh_judge` (PR #3) | Plateau-Hybrid | Harsh (start-at-10) | 6* | **10.0 / 10** (17/17) | **10.0 / 10** (32/32) | `2.685s` | Best overall; *reused R5 subagents on R6 (fixed by Protocol v2 Round-5 handoff) |
| `opt_e_hybrid` (PR #1) | Plateau-Hybrid | Medium | 3 | **10.0 / 10** (17/17) | **9.344 / 10** (29/32) | `2.392s` | Fails Luau type annotations, dict-keyed presets, non-finite rotation |
| `opt_g_speed_first` (PR #2) | Speed-First Hybrid | Medium | 5 | **10.0 / 10** (17/17) | **8.688 / 10** (26/32) | `1.641s` | Fastest stress; fails OOR strict, `1e200` scale, Luau types/math/dict/rot |
| `baseline_opt_d` | Prompt-Evolution From-Scratch | Medium | 2 | **8.18 / 10** (15/17) | — | `11.39s` (v1) | Initial baseline; fails `t05_multiscene_isolation_TN` & stress >10s |

## 2. `tycoon_room_maze` (Procedural Level Design & Physics Invariants)
| Run ID | Workflow | Judge Harshness | Rounds | Harness Score | Blind Judge Score | Notes |
|---|---|---|---:|---:|---:|---|
| *(no runs yet)* | — | — | — | — | — | Run `python3 eval/eval_room_maze.py <candidate> --json` |

## 3. `tycoon_blender_landmark` (3D Blender Landmark + Multi-Angle Vision Renders)
| Run ID | Workflow | Judge Harshness | Rounds | Harness Score | Blind Vision Judge | Notes |
|---|---|---|---:|---:|---:|---|
| *(no runs yet)* | — | — | — | — | — | Run `python3 eval/eval_blender_landmark.py <candidate> --keep-renders <dir> --json` |

## 4. `tycoon_luau_blockpack` (Roblox Luau Procedural Architecture & Visual Polish)
| Run ID | Workflow | Judge Harshness | Rounds | Harness Score | Blind Code/Design Judge | Notes |
|---|---|---|---:|---:|---:|---|
| *(no runs yet)* | — | — | — | — | — | Run `python3 eval/eval_luau_blockpack.py <candidate> --json` |
