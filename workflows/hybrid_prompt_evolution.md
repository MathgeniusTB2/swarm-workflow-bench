# Prompt-Evolution + Plateau-Hybrid Workflow Template

Use as the core worker protocol for hill-climbing benchmarks:

1. **Thin Delegator (Upper Agent):** Never edit files or bloat context directly. Track only round #, objective harness score, blind judge score, concrete defects, and `ruled_out` approaches.
2. **Fresh Actor(s):** Implement or refine strictly inside `allowed_paths`, then run the locked deterministic referee (`eval/eval_harness.py`).
3. **Blind Fresh Judge:** Brand-new subagent every round; receives ONLY `benchmarks/*/SPEC.md`, candidate path, and raw referee output (NEVER actor narratives or `ruled_out` notes).
4. **Adaptive Mode Selection:**
   - **From-Scratch Rebuild with Evolved Spec:** trigger whenever a structural/scaling defect appears OR scores plateau (`delta < 0.5`).
   - **Targeted Incremental Patch:** use while scores climb meaningfully (`delta >= 0.5`) on localized defects.
5. **No arbitrary early round cap:** iterate until hitting `target_score` with 0 defects (or hand off remaining `defects` + `ruled_out` cleanly to a fresh parent Task before hitting platform subagent caps).
