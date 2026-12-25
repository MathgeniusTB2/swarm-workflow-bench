# Swarm Workflow Bench

Multi-domain benchmark suite for hill-climbing autonomous agent workflows, blind judge harshness, and candidate implementations using **parallel Gemini Web Tasks** (via MCP) and a local coordinator.

## Benchmarks & Locked Referees

Every file under `eval/` and `benchmarks/` is a locked deterministic referee (workers cannot edit them).

| Benchmark | Domain | Candidate Artifact | Locked Referee Command |
|---|---|---|---|
| `zfight_audit` (v1) | Pure-Python GLB + Luau Z-Fight Audit (17 traps) | `candidates/<run_id>/zfight_and_maze_audit.py` | `python3 eval/eval_harness.py <candidate> --json` |
| `zfight_audit_v2` | Adversarial GLB + Luau Systems (32 traps + 250k stress) | `candidates/<run_id>/zfight_and_maze_audit.py` | `python3 eval/eval_zfight_v2.py <candidate> --json` |
| `tycoon_room_maze` | Procedural Room-Maze Level Design & Physics Invariants | `candidates/<run_id>/room_maze_builder.py` | `python3 eval/eval_room_maze.py <candidate> --json` |
| `tycoon_blender_landmark` | 3D Blender Landmark + 4-Angle Cycles Vision Renders | `candidates/<run_id>/build_landmark.py` | `python3 eval/eval_blender_landmark.py <candidate> --keep-renders <dir> --json` |
| `tycoon_luau_blockpack` | Roblox Luau Procedural Architecture & Visual Polish | `candidates/<run_id>/TierPack.luau` | `python3 eval/eval_luau_blockpack.py <candidate> --json` |

## One-Prompt Parallel Worker Loop

Launch manual Web Tasks or staggered Hourly Scheduled Tasks with the exact same 1-line prompt:

```text
@Roblox Clone Tycoon Gh Mcp Call claim_next_task(repo="MathgeniusTB2/swarm-workflow-bench"), follow its task.instructions and worker_protocol completely, and update the task status when done. If claim_next_task returns claimed=false, stop immediately with a 1-line status and do not edit anything.
```

## Concurrency & Platform Caps (13/15 Account-Wide Guard)

Gemini Web enforces **two** platform limits that Protocol v2 + the MCP queue enforce deterministically:

1. **Account-Wide 15 Concurrent Instance Limit (Swarm Capped at `13/15`):**
   - Every running parent Web Task = `1` instance; every running child subagent = `1` instance.
   - The MCP queue hard-caps total swarm instances at **`13`** across all repositories, always reserving **`2` slots** for interactive user chats.
   - Each task reserves `1 + subagent_budget` slots (default `subagent_budget = 1` -> strictly serial: **1 Actor -> wait -> 1 Blind Judge** = **2 instances/task**, supporting up to **6 parallel serial Tasks = `12/13`**).
   - Multi-module tasks (e.g., Blender fan-out with `subagent_budget = 3` -> `4` slots) automatically reduce remaining swarm slots, and `claim_next_task` returns `claimed: false` (`concurrency_cap_reached`) if claiming another task would exceed `13/15`.
2. **Per-Conversation 10-Subagent Cap (Hard Round-5 Handoff):**
   - Each Actor+Judge round uses 2 fresh subagents, so a parent chat runs **at most 5 rounds**.
   - Never attempt Round 6 in the same parent chat or reuse prior Actor/Judge subagents. After Round 5, push the best checkpoint and call `update_task(..., status="ready", defects=[...], ruled_out_add=[...])` so a fresh parent Task resumes cleanly from Round 6.

## Workflow Templates & Results
- Protocol v2 workflow: [workflows/hybrid_prompt_evolution.md](workflows/hybrid_prompt_evolution.md)
- Harsh blind judge template: [workflows/judge_harsh.md](workflows/judge_harsh.md)
- Worker rules & ownership slices: [AGENTS.md](AGENTS.md)
- Verified scores & harshness study: [LEADERBOARD.md](LEADERBOARD.md)
