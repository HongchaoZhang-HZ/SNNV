# Codex strict review: M1-T01-F1

Verdict: FIX

The P1 correction passes: 14 P0 and 23 P1 headings now match their roll-ups.
The correction exposed two pre-existing optional roll-up mismatches:

1. The P2 roll-up omits P09.
2. S05 has a P2 heading but is listed under P3.

Add P09 and S05 to the P2 list, remove S05 from the P3 list, and state that the
P2 list contains 13 issues. Preserve every issue entry and all manuscript files.

Independent reruns: `git diff --check` passes; `git status --short` shows only
the supervisor directory; heading counts are P0=14, P1=23, P2=13, P3=2.
The persistent review-bundle file mismatch is caused by the repository's
`*.md` ignore rule; the artifact exists and is non-empty.
