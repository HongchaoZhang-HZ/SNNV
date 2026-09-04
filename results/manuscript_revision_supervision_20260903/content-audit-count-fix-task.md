# Task M1-T01-F1: Correct the P1 Aggregate Count

## Plan link

- Plan: `/Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SNNV/results/manuscript_revision_supervision_20260903/plan-v1.md`
- Version: v1
- Plan node: M1
- Gate: M1 content audit acceptance gate

## Objective

Correct the aggregate P1 issue count in the existing content audit from 22 to
23, matching the 23 P1 headings and identifiers already present.

## Allowed scope

- Read `review_artifacts/content_revision_audit.md`.
- Edit only `review_artifacts/content_revision_audit.md`.

## Forbidden changes

- Do not change any issue wording, severity, replacement proposal, evidence,
  manuscript source, figure source, code, result, plan, or staged context.
- Do not add or remove issues.

## Acceptance criteria

- Every aggregate statement about the P1 count says 23.
- The P0 count remains 14.
- The issue entries and all manuscript files are unchanged.

## Required validation

- `git diff --check`
- `git status --short`

## Time slice

- Budget class: small.

## Report contract

Return one English JSON report conforming exactly to the staged report schema.
List `review_artifacts/content_revision_audit.md` as the only changed project
file and record both validation commands.
