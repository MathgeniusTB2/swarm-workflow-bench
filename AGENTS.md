# Swarm Workflow Bench - Agent & Hill-Climb Guide (v2)

This repository is a multi-domain benchmark suite for **hill-climbing autonomous agent workflows, judge harshness, and candidate implementations** across both pure-code systems tasks and real tasks derived from `MathgeniusTB2/roblox-clone-tycoon`.

## Benchmarks & Locked Referees (NEVER Modify)
Every file under `eval/` and `benchmarks/` is a **locked deterministic referee**. Workers must **never** weaken, bypass, or edit them (server-side `allowed_paths` rejects out-of-slice pushes on claimed branches).

| Benchmark | Domain | Candidate Artifact | Locked Referee Command |
|---|---|---|---|
| `zfight_audit_v2` | Pure-Python Systems & 3D Geometry (Code) | `candidates/<run_id>/zfight_and_maze_audit.py` | `python3 eval/eval_zfight_v2.py <candidate> --json` |
| `tycoon_room_maze` | Procedural Level Design & Physics Invariants | `candidates/<run_id>/room_maze_builder.py` | `python3 eval/eval_room_maze.py <candidate> --json` |
| `tycoon_blender_landmark` | 3D Blender Landmark + Multi-Angle Vision Renders | `candidates/<run_id>/build_landmark.py` | `python3 eval/eval_blender_landmark.py <candidate> --keep-renders <dir> --json` |
| `tycoon_luau_blockpack` | Roblox Luau Procedural Architecture & Visual Polish | `candidates/<run_id>/TierPack.luau` | `python3 eval/eval_luau_blockpack.py <candidate> --json` |

## Clean Ownership Slices
- `candidates/<run_id>/` — candidate implementations (each parallel Task owns its own subfolder).
- `workflows/` — workflow and judge prompt templates being benchmarked.
- `LEADERBOARD.md` — integrator-only (do not edit in parallel worker PRs to avoid merge conflicts).

## Autonomous Worker Protocol v2 (One-Prompt Loop)
When invoked via MCP (`claim_next_task`, `push_files`, `update_task`):
1. Call `claim_next_task(repo="MathgeniusTB2/swarm-workflow-bench")`. If `claimed: false`, stop immediately with a 1-line status.
2. Stay a **thin delegator**: dispatch a **brand-new** Fresh Actor subagent and a **brand-new** Blind Harsh Judge subagent every round.
   - **NEVER reuse a prior Actor or Judge subagent** across rounds (reusing a prior judge contaminates blind evaluation).
   - **NEVER pass Actor narratives, diffs, or `ruled_out` lists to Judges** — pass only `benchmarks/<name>/SPEC.md`, candidate file(s)/renders, and raw locked referee JSON output.
3. Run the benchmark's locked deterministic referee every round as a hard default-FAIL gate.
4. Evolve the specification/prompt from concrete defects:
   - **Rebuild from scratch with the evolved spec** whenever a structural/scaling defect appears, a regression occurs, OR blind/harness scores plateau (`delta < 0.5`).
   - **Patch incrementally** only while scores climb meaningfully (`delta >= 0.5`) on localized defects.
5. **Hard Round-5 Handoff (10-Subagent Cap Guard):** Gemini Web caps a single conversation at 10 subagents (= 5 full Actor+Judge rounds). If `target_score` is not yet reached after Round 5, **STOP immediately** — push your best checkpoint to the branch, call `update_task(..., status="ready", judge_score=..., defects=[...], ruled_out_add=[...], summary="Round 5 cap handoff")`, and let a fresh parent Task resume from Round 6 with fresh subagent budget.
6. When `target_score` is met with 0 blocking defects, push final files via `push_files` and call `update_task(..., status="in_review", judge_score=..., evidence=..., summary=...)`.
