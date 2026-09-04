# SNNV Manuscript Revision Audit Plan v1

## Goal

Audit the current SNNV manuscript against its formal definitions, algorithms, figures, experiment evidence, and reviewer packet. Produce precise local revision proposals before any manuscript source is edited.

## Immutable scope

- Canonical manuscript: the current working-copy files staged as supervisor context, including uncommitted edits.
- Reviewer basis: the current ATVA review and rebuttal packet staged as supervisor context.
- Scientific scope: deterministic finite-horizon first-to-fire Leaky Integrate-and-Fire feedforward SNN verification and the retained experiment evidence.
- No push, merge, publication, experiment launch, citation invention, or direct edit to the user's checkout.
- Claude tasks use exact model `claude-opus-5`, effort `xhigh`, strict Codex review, and medium task budgets.

## G0 - Freeze and map evidence

- Objective: establish the current manuscript, reviewer packet, figure sources, algorithm, bibliography, and evidence files that later proposals may cite.
- Allowed scope: read-only repository and staged-context inspection.
- Acceptance gate: every analyzed claim names its current file and line; every proposed numeric or bibliographic change names an existing evidence source.
- Validation: current hashes, Git status, context manifest integrity, and bibliography-key lookup.
- Evidence: supervisor context manifest and this plan.
- Stop condition: canonical current files cannot be distinguished from Git HEAD, or required reviewer files are absent.
- Dependencies: none.

## M1 - Content, definition, annotation, and overclaim audit

- Objective: audit the paper section by section and write minimal sentence-level revision candidates.
- Allowed scope: all current manuscript source and reviewer/evidence context; write only `review_artifacts/content_revision_audit.md` in the isolated worktree.
- Acceptance gate: the audit covers abstract through conclusion; separates undefined notation, ambiguous annotation, unsupported implication, formal inconsistency, experimental overclaim, citation gap, and clarity issue; quotes exact current text; proposes minimal replacement text; preserves supported claims.
- Validation: `git diff --check` and `git status --short`.
- Evidence: `review_artifacts/content_revision_audit.md` and the task report.
- Stop condition: a numerical or formal claim cannot be tied to staged evidence; mark it unresolved rather than guessing.
- Dependencies: G0.

## M2 - Figure and Algorithm 1 audit

- Objective: audit every figure included by the current manuscript and Algorithm 1 for semantic alignment, label completeness, annotation definitions, visual hierarchy, and claim fidelity.
- Allowed scope: figure PDFs/source TeX, their captions and references, Algorithm 1, and the accepted M1 audit; write only `review_artifacts/figure_algorithm_revision_audit.md` and `review_artifacts/algorithm1_candidate.tex` in the isolated worktree.
- Acceptance gate: each figure receives a keep/change priority, exact source-level local edits, revised labels/caption candidate, and a no-overclaim check; Algorithm 1 receives a line-by-line issue map and a complete candidate pseudocode block that preserves theorem semantics.
- Validation: `git diff --check` and `git status --short`.
- Evidence: the two review artifacts and the task report.
- Stop condition: any proposed visual or algorithm change alters the formal method rather than its presentation; flag it for a new plan instead.
- Dependencies: M1 PASS.

## M3 - Independent Codex synthesis

- Objective: independently verify the two Claude audits and consolidate only supported local edits.
- Allowed scope: read-only manuscript/reviewer/evidence inspection and independent PDF visual checks.
- Acceptance gate: each retained proposal has current text or target location, minimal replacement, reason, evidence, tone, and length effect; bibliography keys exist; unsupported proposals are rejected.
- Validation: direct source inspection, reviewer-to-edit traceability, figure visual inspection, and baseline compilation.
- Evidence: `codex_revision_register.md`.
- Stop condition: unresolved scientific choices materially change the contribution or experiment interpretation; present them to the user instead of assuming.
- Dependencies: M1 PASS and M2 PASS.

## M4 - Approved implementation and redline PDF

- Objective: after explicit user approval, apply only the approved local edits, revise source-backed figures and Algorithm 1, compile, and generate a redline against the pre-edit current manuscript.
- Allowed scope: only user-approved files and exact replacements.
- Acceptance gate: clean compilation, unchanged text black, additions/replacements red, deletions omitted, visual PDF QA, and no unsupported numeric/citation claims.
- Validation: LaTeX build, log audit, diff check, reference check, and page-by-page figure inspection.
- Evidence: revised source, normal PDF, redline PDF, and final manifest.
- Stop condition: no user approval for the exact revision register.
- Dependencies: M3 and user approval.
