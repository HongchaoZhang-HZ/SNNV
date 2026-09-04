# Task M1-T01-F2: Reconcile Optional Severity Roll-Ups

## Plan link

- Plan: `/Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SNNV/results/manuscript_revision_supervision_20260903/plan-v1.md`
- Version: v1
- Plan node: M1
- Gate: M1 content audit acceptance gate

## Objective

Make the optional severity roll-ups match the existing issue headings.

## Allowed scope

- Read and edit only `review_artifacts/content_revision_audit.md`.

## Required edit

- Add P09 and S05 to the P2 roll-up and state that P2 contains 13 issues.
- Remove S05 from the P3 roll-up. Retain A05, R04, and the unnumbered threshold
  notation cleanup as cosmetic items.

## Forbidden changes

- Do not change issue entries, headings, severities, replacements, evidence,
  manuscript sources, figures, code, results, plan, or staged context.

## Acceptance criteria

- Roll-ups match heading counts: P0=14, P1=23, P2=13, P3=2 numbered issues.
- No issue entry or manuscript file changes.

## Required validation

- `git diff --check`
- `git status --short`

## Time slice

- Budget class: small.

## Report contract

Return one English JSON report conforming to the staged schema and list the
audit artifact as the only changed project file.
