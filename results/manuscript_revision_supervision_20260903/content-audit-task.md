# Task M1-T01: Current Manuscript Content Audit

## Plan link

- Plan: `/Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SNNV/results/manuscript_revision_supervision_20260903/plan-v1.md`
- Version: v1
- Plan node: M1
- Gate: M1 content audit acceptance gate

## Objective

Audit the current SNNV manuscript section by section and produce precise, minimal, evidence-bound revision proposals for definitions, notation, annotations, logical flow, claims, and experiment interpretation.

## Canonical inputs

Read the staged context manifest first. The staged current manuscript files are canonical when they differ from the detached worktree, because the user's checkout contains uncommitted revisions. Use the staged reviewer packet and evidence reports to evaluate claims. Do not treat Git HEAD as the current manuscript.

## Allowed scope

- Read all staged current manuscript source, bibliography, reviewer materials, experiment reports, and the repository's tracked source for cross-reference.
- Create or edit only `review_artifacts/content_revision_audit.md` in the isolated project worktree.
- The audit artifact must be English.

## Forbidden changes

- Do not edit any manuscript `.tex`, `.bib`, figure, algorithm, code, result, plan, or staged context file.
- Do not invent citations, numbers, results, assumptions, definitions, or reviewer statements.
- Do not propose a broader scientific scope than the current deterministic finite-horizon F2F LIF feedforward setting.
- Do not push, merge, publish, launch experiments, or rewrite whole sections.

## Required audit structure

1. State the manuscript's claim chain from problem definition through representation, verifier, soundness theorem, experiments, and conclusion.
2. Cover Abstract, Introduction, Related Work, Background and Problem Formulation, Intermediate Representations, Verification, Experiments, and Conclusion.
3. For every issue, record: severity, category, reviewer linkage, exact current quote, file and line, technical reason, minimal replacement text, evidence path, claim effect, and length effect.
4. Include dedicated registers for undefined or inconsistently defined notation, figure/algorithm annotations that the prose fails to define, formal statement versus algorithm mismatch, experiment semantics, and overclaims.
5. Distinguish mandatory correctness changes from optional clarity changes.
6. Keep replacement language concise, scientific, active, and free of marketing language.
7. End with a prioritized implementation order and unresolved decisions for Codex.

## Acceptance criteria

- Every current section is audited, not merely summarized.
- Every P0/P1 issue quotes exact current text and supplies a minimal replacement or explicit deletion.
- Every formal or numerical criticism cites staged manuscript or evidence paths.
- Overclaim findings distinguish unsupported universality from supported within-scope guarantees.
- Undefined notation and annotation findings name the first-use location and required definition.
- No manuscript source file changes.

## Required validation

- `git diff --check`
- `git status --short`

## Time slice

- Budget class: medium.
- Work turns: 28, with the supervisor's 10-turn closeout reserve.

## Stop conditions

Stop and report an unresolved issue when evidence is absent or contradictory. Do not resolve uncertainty by guessing or widening the task.

## Report contract

Return one English JSON report conforming exactly to the staged `claude-report-schema.json`. List the audit artifact as the only changed project file. Record both validation commands and each acceptance criterion with evidence.
