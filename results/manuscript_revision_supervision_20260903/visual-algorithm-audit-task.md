# Task M2-T01: Figure and Algorithm 1 Revision Audit

## Plan link

- Plan: `/Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SNNV/results/manuscript_revision_supervision_20260903/plan-v1.md`
- Version: v1
- Plan node: M2
- Gate: M2 figure and Algorithm 1 acceptance gate

## Objective

Audit every figure included by the current manuscript and Algorithm 1, then produce detailed source-level revision proposals and one complete candidate Algorithm 1 block without editing manuscript or figure source.

## Canonical inputs

Read the staged context manifest first. Use the staged source-true baseline PDF, current figure sources, current manuscript files, reviewer packet, experiment evidence, and accepted M1 audit. The staged current files are canonical when they differ from the detached worktree.

## Allowed scope

- Read the four included figures, their TeX or plotting sources, captions, surrounding prose, Algorithm 1, formal definitions, the M1 audit, and staged evidence.
- Create or edit only `review_artifacts/figure_algorithm_revision_audit.md` and `review_artifacts/algorithm1_candidate.tex` in the isolated worktree.
- Both artifacts must be English.

## Forbidden changes

- Do not edit manuscript sections, bibliography, existing figure sources, generated figures, code, results, plan, staged context, or the M1 audit.
- Do not use image generation, invent data, alter the formal property, change theorem semantics, or broaden the supported SNN class.
- Do not push, merge, publish, launch experiments, or regenerate final manuscript assets.

## Figure audit requirements

For each included figure:

1. Identify the rendered page, inclusion site, source file, caption, and all body references.
2. State the precise scientific message and whether the figure is necessary.
3. Check every symbol, acronym, color, shade, arrow, axis, trace, node, and panel title for definition in the figure or caption.
4. Check consistency with the mathematical model, running example, code scope, and claim boundaries.
5. Check font size at final paper scale, grayscale and colorblind redundancy, visual hierarchy, and unused detail.
6. Give a keep, revise, merge, or remove verdict with priority.
7. Provide exact local source edits by file and line, revised annotation text, revised caption text, expected size change, and a regression check.

## Algorithm audit requirements

1. Map every pseudocode line to the relevant definition, equation, theorem, or implementation step.
2. Identify undefined inputs, overloaded symbols, ambiguous frontier/tree state, stopping-budget semantics, empty-cell handling, certificate aggregation, exact-witness requirements, and any theorem or implementation drift.
3. Distinguish correctness issues from presentation issues.
4. Provide exact local changes to the surrounding explanation and a complete replacement candidate in `review_artifacts/algorithm1_candidate.tex`.
5. The candidate must explicitly define the split order or depth-indexed set, partial latency assignment, active frontier, stopping budget, child construction, sound relaxed certificate, exact full-depth witness, and three return outcomes.
6. Preserve the current strict-margin property and deterministic finite-horizon F2F LIF scope.
7. Treat the staged independent algorithm-to-code audit and the three staged
   implementation files as mandatory evidence. In particular, resolve or mark
   blocking the differences between the paper's ordinary step hull and the
   code's first-fire hull, arbitrary generalized stars and implemented epsilon
   boxes, the promised NR witness and the currently persisted result, and
   coordinate-extrema versus joint full-depth margins.
8. The candidate algorithm must describe the method that can be proved and
   implemented after the listed repairs. Separately state which lines cannot be
   claimed by the current code until a replay or implementation change occurs.

## Acceptance criteria

- All four currently included figures are audited against the source-true current PDF.
- Every unclear or undefined visual annotation has an exact correction.
- Every figure recommendation is source-local and includes a caption/prose consistency check.
- Algorithm 1 has a line-by-line issue map and a complete candidate block consistent with the formal definitions and theorem.
- The candidate never turns a nonpositive relaxed or coordinate-extrema bound
  into a Not robust result without a concrete replayed witness.
- No current manuscript or figure source changes.

## Required validation

- `git diff --check`
- `git status --short`

## Time slice

- Budget class: medium.
- Work turns: 28, with the supervisor's 10-turn closeout reserve.

## Stop conditions

Stop and report an unresolved issue if a proposed figure or algorithm change would change the scientific method, property, theorem, or experiment result rather than its presentation.

## Report contract

Return one English JSON report conforming exactly to the staged `claude-report-schema.json`. The cumulative `changed_files` must list the M1 artifact plus both M2 artifacts. Record both validation commands and each acceptance criterion with evidence.
