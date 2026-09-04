# Codex strict review: M2-T01 correction

Verdict: PASS

The two requested corrections pass independent inspection.

- The 27 numbered figure headings independently recount to 7 P0, 13 P1, and
  7 P2. The per-figure counts are 8, 4, 6, and 9. The audit's roll-up and the
  correction report agree.
- The candidate algorithm now maintains an explicit unprocessed remainder `R`.
  A budget exit returns `R union F_{d+1}`; a witness-replay failure returns
  `{eta} union R union F_{d+1}`. In both cases, the returned mixed-depth
  frontier plus certified leaves is a disjoint cover after any processed prefix
  of the level.
- A cell leaves `R` only immediately before processing. Certified cells are not
  returned as unresolved, and children created earlier in the level are not
  lost.
- The now-unreachable trailing `Unknown` return was removed consistently.
- `git diff --check` passes. Git reports only supervisor metadata and the three
  review artifacts; no tracked manuscript, figure, bibliography,
  implementation, or result file changed.

The remaining A1-A5 method-level findings are an explicit scope escalation, not
a defect in the audit. The repository ignores Markdown files, so the supervisor
bundle's `file_mismatch` for the two Markdown artifacts is expected; direct
existence, line-count, and content inspection passed.
