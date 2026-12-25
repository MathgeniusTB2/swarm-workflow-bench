# Prompt-Evolution + Plateau-Hybrid Workflow Template (v2)

Use as the core worker protocol for hill-climbing benchmarks across all 4 benchmark domains:

1. **Thin Delegator + 13/15 Concurrency Cap (Upper Agent):** Never edit candidate files directly or bloat parent context. Track only round #, objective referee score, blind judge score, concrete defects, and `ruled_out` approaches. Strictly obey `max_concurrent_subagents` (default `1` serial child -> `2` total instances/task against the **`13/15` account-wide swarm cap**, reserving `2` slots for interactive user use).
2. **Fresh Actor (1 new subagent per round; wait for completion):** Implement or refine strictly inside `allowed_paths`, then run the benchmark's locked deterministic referee (`eval/eval_*.py --json`). Never spawn a Judge until the Actor has finished.
3. **Blind Harsh Judge (1 brand-new subagent per round — NEVER reuse):** Receives ONLY `benchmarks/<name>/SPEC.md`, candidate file(s) (plus multi-angle PNG renders for `tycoon_blender_landmark`), and raw referee JSON output. Never pass Actor explanations or `ruled_out` notes. Start at `10.0` and deduct strictly per spec gap, edge case, scaling flaw, or visual/architectural defect (see `workflows/judge_harsh.md`).
4. **Adaptive Mode Selection (Strict):**
   - **From-Scratch Rebuild with Evolved Spec:** MANDATORY whenever a structural/scaling defect appears, a score regresses, OR scores plateau (`delta < 0.5`).
   - **Targeted Incremental Patch:** allowed ONLY while scores climb meaningfully (`delta >= 0.5`) on localized defects.
5. **Hard Round-5 Handoff (Zero Cap Reuse):** Because each round uses 2 fresh subagents (Actor + Judge) and Gemini Web enforces a 10-subagent conversation cap, **never attempt Round 6 in the same parent chat**. After Round 5 (or on any task-limit error), push the best checkpoint and release/handoff via `update_task(..., status="ready", defects=[...], ruled_out_add=[...])` so a fresh parent Task continues cleanly with unbiased subagents.
