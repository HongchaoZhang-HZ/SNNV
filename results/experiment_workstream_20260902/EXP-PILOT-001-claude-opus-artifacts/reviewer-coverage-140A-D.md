# Reviewer Coverage — Items 140A–140D

Source commit: `a3dad49d9501dbc3e23be8191c27d8d33c8dda4e`
Evidence bundle: [`../EXP-PILOT-001`](../EXP-PILOT-001) (read-only)
Digests for every source cited here: [`verification-matrix.json`](verification-matrix.json)

## Status of the reviewer items themselves

The identifiers `140A`–`140D` occur exactly once in the repository, at every
commit in the current history:

`research/PRJ-SNNV/.de/manager/dispatch/snnv-review-experiment-lead.json:4`
(SHA-256 `4204e481332faa77d3c7c26b026a366cdc22ab4f8f434ea4feeb0ce217c5b7f4`)

> "Map reviewer 140A-140D to exact evidence gaps and the smallest sufficient
> reproducible experiment program; preserve C/NR/U/timeout/error distinctions
> and do not edit the paper."

The verbatim text of items 140A, 140B, 140C, and 140D is **not committed** to
this repository — not in `results/`, `research/`, `tasks/`, the DE state, or any
blob reachable from any commit. A per-item mapping therefore cannot be derived
from evidence, and none is asserted here. This is recorded as **UA-1** below.

| Item | Text available at `a3dad49` | Mapping |
|---|---|---|
| 140A | No | Deferred — see UA-1 |
| 140B | No | Deferred — see UA-1 |
| 140C | No | Deferred — see UA-1 |
| 140D | No | Deferred — see UA-1 |

What follows is the claim inventory that a per-item mapping would draw on: every
claim the committed evidence supports, partially supports, or leaves
unaddressed. Supplying the four reviewer texts is sufficient to complete the
mapping; no rerun is required.

## Supported claims

Each claim below is entailed by committed JSON and reproduces from the bundle.

**S-1 — Frozen same-instance scope.** Ten clean-correct MNIST and ten
clean-correct Fashion-MNIST instances at `k=5`, `epsilon=0.05`, each consumed by
all five methods with identical `sample_id`, `image_idx`, `label`, and
`selected_indices`. `analyze.py` raises on any identity mismatch, and
`validation.json` records `export_count`, `export_sample_ids`, `solver_count`,
and `solver_sample_ids` checks for both datasets and all six solver shards.

**S-2 — Bounded non-falsification.** `paired-analysis.json:hypothesis_verdict`
is `NOT_FALSIFIED_BOUNDED`, set by `analyze.py` solely on the emptiness of
`paired_disagreements`. The stored `claim_boundary` confines the verdict to the
frozen packet.

**S-3 — Independent PASS.** `independent-verdict.json:verdict` is `PASS`;
`validation.json` records 50 checks, 0 failures, `status: PASS`, with the
charter, paired-analysis, and validation SHA-256 values cross-recorded in the
verdict.

**S-4 — Zero paired outcome disagreements.** 45 of 80 method-versus-DCS
comparison cells are jointly resolved; all 45 agree; `paired_disagreements` is
empty. Independently confirmed by
`independent-verdict.json:evidence.resolved_method_dcs_disagreements = 0`.

**S-5 — Distinct outcome classes with no coercion.** 35 of 40 SMT rows are
`timeout`; all 35 appear in `unresolved_method_rows` with
`outcome: "timeout"`; none is reported as `U`. `analyze.py:STATUS_MAP` is
injective over `certified→C`, `counterexample→NR`, `unknown→U`,
`timeout→timeout`, `error→error`, and `RESOLVED` is `{C, NR}` only, so timeouts
cannot enter runtime ratios or agreement counts.

**S-6 — Corrected-interval consistency.** 100 checks (5 selected coordinates x 20 instances),
0 mismatches, per `independent-verdict.json:evidence`.

**S-7 — Ledger and artifact binding.** 8 attempts, 8 unique `run_id`s, all
terminal and `completed`; per-attempt `record_matches_ledger`, `config_hash`,
and `artifact_hash` checks all pass in `validation.json`.

**S-8 — Budget compliance.** 1.7999 wall-hours (limit 2.5), 6.3349
process-hours (limit 7.0), max concurrency 4, matching the charter.

**S-9 — Paper untouched.** `independent-verdict.json:paper_modified` is `false`.

## Partially supported claims

Each of these has real evidence and a stated shortfall. None should be quoted
without its qualifier.

**PS-1 — "Methods agree on `C` versus `NR`."** Supported for the three
solver-backed methods, whose statuses map through the full five-value
vocabulary. For `full` and `adaptive`, `analyze.py` derives the outcome from a
single boolean: `"C" if instance[...]["certified"] else "U"`. There is no `NR`
branch on those two paths, so a genuine counterexample from full enumeration or
the Adaptive diagnostic would be recorded as `U` and excluded as unresolved
rather than counted as a disagreement. The situation did not arise here — all 40
`full` and `adaptive` rows are `C` — but the `C`-versus-`NR` agreement claim is
only *testable* for `banerjee_smt`, `seong_smt`, and `seong_dcs`.

**PS-2 — Runtime ratios versus DCS.** Well-sampled for `full` (n=20, median
2.60) and `adaptive` (n=20, median 36.7). For `banerjee_smt` (n=4) and
`seong_smt` (n=1) the ratios are descriptive statistics on the instances those
solvers happened to finish inside 600 s — a selected, not random, subsample.
They do not support a speedup claim.

**PS-3 — Manifest replay completeness.** `artifact-manifest.sha256` holds 69
entries and all 69 replay byte-identical at `a3dad49`
(`shasum -a 256 -c`, 69/69 OK). The independent verifier records
`audited_manifest_entries_replayed = 68` of `audited_manifest_entries_total =
68`. The one-entry difference is consistent with the verdict being written
before `finalize_bundle.py` regenerated the manifest — the manifest lists
`independent-verdict.json` as entry 42, which the verifier could not have hashed
in advance — but the bundle does not record which entry was excluded, so the
reconciliation is inferred, not evidenced.

**PS-4 — Charter pre-registration.** The charter SHA-256 recorded in the verdict
matches the committed file, and the ledger timestamps postdate it. Sequencing
rests on local filesystem and ledger timestamps only; there is no externally
timestamped pre-run hash. The bundle states this limitation itself.

**PS-5 — Reproducibility from a clean clone.** The replay stage is fully
reproducible from the bundle: `exports/*/…_k5_instances.json` and
`exports/*/…_weights.npz` are committed and manifest-bound, and
`experiments/run_smt_baselines.py` needs nothing else to regenerate the six
solver shards. The export stage is not: both attempts read
`experiments/outputs/table1_fresh_models/…/ftf_mlp_checkpoint.pt`, which is
untracked and excluded by `.gitignore:214` (`experiments/outputs/`). A fresh
clone can re-verify and re-solve, but cannot re-derive the exported instances.

**PS-6 — "Adapted encoding" labelling.** The adaptation is stated in prose — the
`run_smt_baselines.py` module docstring ("adapted SMT/DCS baselines") and each
`baseline_comparison_report.md` ("use the released baseline encodings as
templates but feed our exported F2F model, fixed pixel set, latency choices, and
strict-margin counterexample query"). It is not carried as a machine-readable
field in `smt_baseline_summary.json` or `paired-analysis.json`, where the method
keys read `banerjee_smt` and `seong_smt` without qualification. Any table
generated from the JSON alone will drop the qualifier.

## Unaddressed claims

No evidence in this bundle bears on these. They must not be asserted from it.

**UA-1 — Reviewer items 140A–140D.** Verbatim text not committed at `a3dad49`;
per-item coverage cannot be determined. Blocked pending the reviewer text.

**UA-2 — Scalability.** One network per dataset (784-64-10 and 784-128-10,
`T=10`), one epsilon, one `k`, twenty instances. Nothing here constrains
behaviour at other widths, depths, horizons, or perturbation budgets.

**UA-3 — Dataset-wide SMT performance.** 35 of 40 SMT rows are censored at the
600 s bound. The observed solved fractions (`banerjee_smt` 1/10 MNIST and 3/10
Fashion-MNIST; `seong_smt` 1/10 and 0/10) are fixed-set fractions on twenty
pre-selected instances, not population estimates, and carry no confidence
interval.

**UA-4 — General runtime or speedup conclusion.** Follows from UA-3 and PS-2.
No cactus curve, no per-method cap sweep, no peak-memory or LP-solve comparison
is present in this bundle.

**UA-5 — Empirical `NR`, `U`, and error behaviour.** Zero occurrences across all
100 method-instance cells. Witness replay, counterexample soundness, and error
handling are untested by this packet; the bundle's own `limitations` field says
so.

**UA-6 — Hard-case frontier and multi-layer, CIFAR-10, or NIR external
validity.** Out of scope for EXP-PILOT-001; no artifact in the bundle addresses
them.
