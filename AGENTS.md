# Swarm Workflow Bench - Agent & Hill-Climb Guide

This repository is a self-contained benchmark for **hill-climbing autonomous agent workflows, judge harshness, and candidate implementations** (designed for parallel Gemini Web Tasks via MCP + Antigravity).

## Locked Referee (NEVER Modify)
- `eval/eval_harness.py` and `benchmarks/*/SPEC.md` are the **locked deterministic referee**.
- Workers must **never** weaken, bypass, or edit files under `eval/` or `benchmarks/` (server-side `allowed_paths` rejects out-of-slice pushes on claimed branches).
- Always run the locked referee locally in your sandbox before opening a PR:
  ```bash
  python3 eval/eval_harness.py candidates/<your_candidate>/zfight_and_maze_audit.py --json
  ```

## Clean Ownership Slices
- `candidates/<run_id>/` — candidate implementations (each parallel Task owns its own subfolder).
- `workflows/` — workflow and judge prompt templates being benchmarked.
- `LEADERBOARD.md` — integrator-only (do not edit in parallel worker PRs to avoid merge conflicts).

## Autonomous Worker Protocol (One-Prompt Loop)
When invoked via MCP (`claim_next_task`, `push_files`, `open_pull_request`, `update_task`):
1. Call `claim_next_task` (passing `repo="MathgeniusTB2/swarm-workflow-bench"` if not default). If `claimed: false`, stop immediately with a 1-line status.
2. Stay a **thin delegator**: dispatch fresh Actor subagents to build/improve and brand-new **Blind Judge** subagents to grade (never pass Actor narratives or `ruled_out` lists to Judges).
3. Run `python3 eval/eval_harness.py <candidate_path> --json` every round as a hard default-FAIL gate.
4. Evolve the specification/prompt from concrete defects:
   - **Rebuild from scratch with the evolved spec** whenever a structural/scaling defect appears or blind/harness scores plateau (`delta < 0.5`).
   - **Patch incrementally** while scores climb meaningfully on localized defects.
5. Push your best candidate to the auto-created `branch` via `push_files`, open a PR via `open_pull_request` containing the exact `eval_harness.py` JSON summary, and call `update_task(..., status="in_review", judge_score=..., evidence=..., pr_url=..., summary=...)`.
