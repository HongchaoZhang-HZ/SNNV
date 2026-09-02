# Paper Clarity Audit

Date: 2026-09-02
Mode: read-only manuscript-to-code trace

## Verdict

Do not strengthen the abstract or conclusion before the quantizer replay. The
largest clarity problems are claim-to-evidence boundaries and theory-to-code
alignment, not sentence-level style.

## Theory and implementation conflicts

1. The early LIF equation permits repeated firing, while the later model and
   implementation use a `fired` mask.
   - Manuscript: `sections/problem.tex:35`, `sections/problem.tex:94`
   - Code: `experiments/ftf_mlp_benchmark.py:83`
2. The manuscript describes an explicit reset term, while the central
   implementation describes a no-reset first-fire relaxation.
   - Manuscript: `sections/verification.tex:41`
   - Code: `experiments/ftf_mlp_benchmark.py:616`, `:770`
3. At-most-once bounds and singleton pinning appear both as implemented and as
   future work.
   - Manuscript: `sections/verification.tex:192`,
     `sections/Experiments.tex:237`
   - Code: `experiments/ftf_mlp_benchmark.py:712`, `:864`
4. The text says LP variable and constraint counts are reported, but the main
   tables omit them.
   - Manuscript: `sections/verification.tex:301`,
     `sections/Experiments.tex:88`, `:177`
5. The conclusion claims an endpoint-checking comparison that is absent from
   the experiment section.
   - Manuscript: `sections/conclusion.tex:6`

## Revision order

1. Freeze first-fire state, reset, threshold equality, silence, and tie policy.
2. Align the proof derivation and implementation.
3. Replay and freeze the surviving claim set.
4. Separate matched-query comparisons from dataset-level summaries.
5. Order research questions as replayable outcomes, same-instance method
   comparison, then composition/split-order analysis.
6. Separate binary spike-pattern notation from relaxed spike variables and
   define the pattern-conditioned input region.
7. Add threats to validity for quantization, checkpoint quality, query
   selection, censoring, and hardware.
8. Update the abstract and conclusion last, then regenerate `% source:`
   bindings.

## Table and terminology constraints

- Do not put a single-query SMT result beside a multi-query median in a way that
  implies a speed comparison.
- Label the local SMT encodings as adapted.
- Define exact, certified, resolved, counterexample, and unknown separately.
- Reserve `NR` for a replayable concrete witness.
- Use “input coordinate” for an RGB channel coordinate rather than “pixel.”

No manuscript file was modified.
