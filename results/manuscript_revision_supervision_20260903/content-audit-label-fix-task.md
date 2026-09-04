# Task M1-T01-F3: Correct One Severity Label

## Plan link

- Plan: `/Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SNNV/results/manuscript_revision_supervision_20260903/plan-v1.md`
- Version: v1
- Plan node: M1

## Objective

In the length-effect paragraph of `review_artifacts/content_revision_audit.md`,
replace “the P2 items E09 (+3 sentences) and V11 (+4 sentences)” with
“the optional item E09 (+3 sentences) and the expository item V11 (+4
sentences)”.

## Allowed scope

- Read and edit only `review_artifacts/content_revision_audit.md`.

## Forbidden changes

- Do not alter any other text or any manuscript, figure, code, result, plan, or
  context file.

## Acceptance criteria

- V11 is never labeled P2 outside its P1 heading and roll-up.
- Heading counts and issue entries remain unchanged.

## Required validation

- `git diff --check`
- `git status --short`

## Time slice

- Budget class: small.

## Report contract

Return one English JSON report conforming to the staged schema and list the
audit artifact as the only changed project file.
