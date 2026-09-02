# EXP-PILOT-001 — Reviewer Artifact Index

Generated from the completed, independently verified EXP-PILOT-001 experiment.

- Source commit: `a3dad49d9501dbc3e23be8191c27d8d33c8dda4e`
- Evidence bundle (read-only, unmodified): [`../EXP-PILOT-001`](../EXP-PILOT-001)
- Hypothesis verdict: `NOT_FALSIFIED_BOUNDED`
- Independent verdict: `PASS`
- Scope: 10 frozen MNIST + 10 frozen Fashion-MNIST instances, `k=5`, `epsilon=0.05`

## Bounding statement

**35 of the 40 SMT rows timed out** at the 600 s internal bound. No scalability
conclusion, no dataset-wide SMT conclusion, and no general runtime conclusion
follows from this evidence. `C`, `NR`, `U`, `timeout`, and `error` are held
distinct throughout; no timeout or error is reported as `U`. All 45 jointly
resolved paired comparisons were `C`-versus-`C`, so `NR`, `U`, and error paths
are empirically untested.

## Files

| File | Contents |
|---|---|
| [`experiment-summary.md`](experiment-summary.md) | Scope, verdict, outcome distribution, paired agreement, runtime ratios, integrity and budget, and an explicit list of what the experiment does not establish. |
| [`reviewer-coverage-140A-D.md`](reviewer-coverage-140A-D.md) | Claim inventory separated into supported (9), partially supported (6), and unaddressed (6), plus the status of reviewer items 140A–140D. |
| [`reproduction-and-audit.md`](reproduction-and-audit.md) | Five reproduction steps from integrity replay to solver re-run, the blocked export stage, three audit findings, and a reviewer checklist. |
| [`verification-matrix.json`](verification-matrix.json) | Machine-readable map from each of the 21 claim IDs to its exact source paths, SHA-256 digests, and field-level locators. |
| [`artifact-index.md`](artifact-index.md) | This file. |

## Open item

The verbatim text of reviewer items **140A–140D is not committed** anywhere in
this repository at `a3dad49`. The identifiers appear only in the dispatch
objective at
`research/PRJ-SNNV/.de/manager/dispatch/snnv-review-experiment-lead.json:4`. A
per-item coverage mapping is therefore deferred, recorded as claim `UA-1`. No
rerun is needed to close it — only the four reviewer texts.

## Constraints honoured

No paper file, source evidence bundle file, existing code file, DE state file,
or Git history was created, edited, or deleted. Every artifact here is new and
confined to this directory.
