# Benchmark Leaderboard (`zfight_audit`)

Tracks workflow architecture, judge harshness, rounds, deterministic referee score (`eval/eval_harness.py`, 17 traps incl. 116k-tri mixed small/large stress & `PATH=""` pure-Python check), and blind neutral judge scores.

| Run ID | Workflow | Judge Harshness | Model | Rounds | Harness Score | Blind Neon Score | Notes |
|---|---|---|---|---:|---:|---:|---|
| `baseline_opt_d` | Prompt-Evolution From-Scratch | Medium (Helium) | Gemini Helium (Medium) | 2 | **8.18 / 10** (15/17, 11.39s) | 8.4 / 10 | Winner of initial 5-way benchmark; fails `t05_multiscene_isolation_TN` & `t17_stress` >10s |
