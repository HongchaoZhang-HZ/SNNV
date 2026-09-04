# Codex strict review: M2-T01

Verdict: FIX

## F1 — Budget return breaks the stated frontier invariant

`review_artifacts/algorithm1_candidate.tex:95-100` iterates over the unchanged set
`F_d`, may move already processed cells into `\mathcal C` or create children in
`F_{d+1}`, and then returns the whole original `F_d` if the time budget expires
on a later iteration. The returned set therefore includes cells already placed
in `\mathcal C` and omits children already created in `F_{d+1}`. It is neither
the unresolved frontier nor a disjoint cover of the input box, contrary to the
header invariant and the `\KwOut` contract.

Required correction: represent the unprocessed remainder of the current level
explicitly. On a budget exit, return exactly the union of that remainder and
the unresolved children already accumulated for the next level (or an
equivalent mixed-depth frontier), together with a stopping reason. Update the
reading note and audit description to match. Ensure a cell is removed from the
remainder only when it is about to be processed.

Regression: after any prefix of the level-order loop, the certified cells plus
the returned unresolved cells must form a disjoint cover of `\mathcal X`; no
processed certified cell may be returned as unresolved and no created child may
be lost.

## F2 — Figure-item counts are internally false

The artifact contains 27 numbered figure issues:

- Figure 1: 8 (3 P0, 3 P1, 2 P2)
- Figure 2: 4 (1 P0, 2 P1, 1 P2)
- Figure 3: 6 (1 P0, 3 P1, 2 P2)
- Figure 4: 9 (2 P0, 5 P1, 2 P2)
- Total: 27 (7 P0, 13 P1, 7 P2)

The report instead claims 33 (9 P0, 15 P1, 9 P2), calls F1-01 through F1-08
"nine items," and says all 33 items have exact edits. Correct every roll-up and
validation statement in the report and, if any count is stated in the audit,
there as well. Do not add artificial issues to reach the old totals.

## Scope

Modify only the two M2 deliverables and the task report. Do not edit manuscript,
figure, bibliography, implementation, result, plan, or M1 files.
