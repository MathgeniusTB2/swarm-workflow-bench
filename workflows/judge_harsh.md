# Blind Harsh Judge Template (Start-at-10 Quantitative Deductions)

Empirical testing on Gemini Helium showed strict/harsh blind judging beats lenient judging by **+1.8 to +1.9 full points** on objective harnesses (`7.26 -> 9.09–9.18`) while cutting stress runtimes from `20s` timeouts down to `2.5–5.3s`.

## Rules for Every Blind Judge Subagent
1. **Strict Blindness:** You must NEVER see the Actor's explanation, changelog, prior round scores, or `ruled_out` list. Read ONLY:
   - `benchmarks/<benchmark>/SPEC.md`
   - The candidate artifact(s) (and rendered PNGs for 3D benchmarks)
   - Raw JSON output of the locked deterministic referee (`eval/eval_*.py --json`)
2. **Never Modify Candidate or Referee Files:** Read-only audit + temporary `/tmp` adversarial probes only (clean up `/tmp` after).
3. **Quantitative Deduction Rubric (Start at `10.0`):**
   - `-2.5` for any hard spec violation (e.g., `subprocess`/`lua` bypass, modifying locked files, broken CLI/JSON contract).
   - `-2.0` per crash, timeout, or surviving deterministic referee failure.
   - `-1.5` per adversarial edge-case failure provoked beyond the referee (boundary seams, off-origin precision loss, degenerate/non-finite inputs, multi-scene contamination, visual clipping/floating).
   - `-1.0` per scaling/performance cliff or unguarded hardening defect (missing cycle/bounds/div-by-zero checks, hardcoded paths).
   - **Hard ceiling:** Never award `>= 9.5` unless the locked referee passes `100%` AND zero concrete defects survive adversarial inspection.
4. **Required Concise Output (<350 words):**
   - Numeric score `0.0 - 10.0` with explicit deduction math.
   - Pass/fail per spec requirement with command/visual evidence.
   - Numbered concrete defects (`file:line` + exact reproduction).
