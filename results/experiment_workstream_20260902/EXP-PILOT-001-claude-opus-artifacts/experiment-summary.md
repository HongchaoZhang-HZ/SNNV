# EXP-PILOT-001 — Experiment Summary

Source commit: `a3dad49d9501dbc3e23be8191c27d8d33c8dda4e`
Evidence bundle: [`../EXP-PILOT-001`](../EXP-PILOT-001) (read-only)
Every number below is derived from committed JSON in that bundle. Source path
and SHA-256 for each claim are in [`verification-matrix.json`](verification-matrix.json).

## Scope

Frozen packet: the first ten clean-correct MNIST and the first ten clean-correct
Fashion-MNIST cases from the canonical Table-1 pixel source, at `k=5` and
`epsilon=0.05`. Twenty instances total; no other query, epsilon, `k`, dataset,
or network is covered.

- Pixel source SHA-256 `95c8ccdb9b65e7b55f2db142f2e6635f6351ea2c7c941db7226fb9e54eb29bea`
- MNIST checkpoint SHA-256 `387db267dd9debefc517a640e4ae2b049f674d36a1720d6f029e422d4fbcb86f`
- Fashion-MNIST checkpoint SHA-256 `dd47668ee74fd1e1a87565ad102b2281d5918b8d0a1680189608ef6ea5c655fc`
- Treatment revision `4d5e627033f272603d55cc50e6ff006a89d3b284`
- MNIST `image_idx` covered: 0–7, 10, 11. Fashion-MNIST `image_idx` covered: 0–9.

Five methods run on each instance: corrected full enumeration (`full`), the
Adaptive diagnostic (`adaptive`), adapted Banerjee-style SMT (`banerjee_smt`),
adapted Seong-style temporal SMT (`seong_smt`), and Seong-style exhaustive
direct cell search (`seong_dcs`). Each SMT call has a 600 s internal bound.

## Verdict

`hypothesis_verdict = NOT_FALSIFIED_BOUNDED` in `paired-analysis.json`;
`verdict = PASS` and `hypothesis_verdict_supported = NOT_FALSIFIED_BOUNDED` in
`independent-verdict.json`. The bundle's own `claim_boundary` field states that
the verdict covers only the frozen 10+10, `k=5`, `epsilon=0.05` packet and that
unresolved SMT rows support neither runtime ratios nor outcome agreement.

## Outcome distribution

Outcome vocabulary is `C`, `NR`, `U`, `timeout`, `error`, held distinct
throughout. No timeout or error was converted to `U`.

| Method | MNIST C / NR / U / timeout / error | Fashion-MNIST C / NR / U / timeout / error | Total rows |
|---|---|---|---:|
| `full` | 10 / 0 / 0 / 0 / 0 | 10 / 0 / 0 / 0 / 0 | 20 |
| `adaptive` | 10 / 0 / 0 / 0 / 0 | 10 / 0 / 0 / 0 / 0 | 20 |
| `seong_dcs` | 10 / 0 / 0 / 0 / 0 | 10 / 0 / 0 / 0 / 0 | 20 |
| `banerjee_smt` | 1 / 0 / 0 / 9 / 0 | 3 / 0 / 0 / 7 / 0 | 20 |
| `seong_smt` | 1 / 0 / 0 / 9 / 0 | 0 / 0 / 0 / 10 / 0 | 20 |

**35 of the 40 SMT rows timed out** (`banerjee_smt` 16, `seong_smt` 19); five
SMT rows resolved, all `C`. `unresolved_method_rows` in `paired-analysis.json`
lists exactly those 35 rows, every one with `outcome = "timeout"`. No `NR`, `U`,
or `error` outcome occurred anywhere in the packet.

## Paired agreement

`seong_dcs` is the paired reference and resolved on all 20 instances. Each of
the four remaining methods is compared against it per instance: 4 x 20 = 80
comparison cells.

- 45 cells jointly resolved: 45 agreements, **0 disagreements**
  (`paired_disagreements` is empty).
- 35 cells not jointly resolved, all because the SMT side timed out.
- Jointly resolved cells by method: `full` 20, `adaptive` 20, `banerjee_smt` 4,
  `seong_smt` 1.

The independent verifier reports the same figures: `dcs_resolved` 20,
`resolved_method_dcs_agreements` 45, `resolved_method_dcs_disagreements` 0,
`unresolved_smt_timeouts` 35, `corrected_interval_checks` 100 (5 selected coordinates x 20
instances) with `corrected_interval_mismatches` 0.

## Runtime ratios versus DCS

Ratios exist only on jointly resolved, agreeing pairs; unresolved rows carry
`runtime_ratio_vs_dcs: null` and are excluded.

| Method | n | min | median | max |
|---|---:|---:|---:|---:|
| `full` | 20 | 1.69 | 2.60 | 3.65 |
| `adaptive` | 20 | 4.11 | 36.7 | 254.7 |
| `banerjee_smt` | 4 | 4.99e4 | 6.19e4 | 2.25e5 |
| `seong_smt` | 1 | 1.12e5 | 1.12e5 | 1.12e5 |

The `banerjee_smt` and `seong_smt` rows are descriptive statistics over 4 and 1
observation. They are not a runtime comparison result.

## Integrity and budget

- `validation.json`: 50 checks, 0 failures, `status = PASS`; ledger SHA-256
  `87be8d770d0a1bd65db6212ffabb7733dbe1a2177c8da804fb66f0b2e6d743d3`.
- Attempt ledger: 8 attempts, 8 unique `run_id`s, all `completed`, all
  `exit_code` 0.
- `artifact-manifest.sha256` holds 69 entries; all 69 replay byte-identical at
  the source commit. The independent verifier records 68 of 68 entries replayed
  (see [`reviewer-coverage-140A-D.md`](reviewer-coverage-140A-D.md), item PS-3).
- Budget: 1.7999 wall-hours against a 2.5-hour limit; 6.3349 process-hours
  against a 7.0-hour limit; max concurrency 4.
- Environment: Python 3.13.7, z3-solver 4.15.3.0, numpy 2.3.3, torch 2.8.0,
  torchvision 0.23.0, highspy 1.14.0, macOS arm64.

## What this experiment does not establish

1. **No scalability conclusion.** One network size per dataset, one epsilon, one
   `k`, twenty instances.
2. **No dataset-wide SMT conclusion.** 35 of 40 SMT rows are censored at 600 s.
   Solved fractions of 1/10, 3/10, 9/10-timeout, and 10/10-timeout do not
   generalize beyond these twenty instances.
3. **No general runtime conclusion.** The `banerjee_smt` and `seong_smt` ratio
   samples are n=4 and n=1 and are conditioned on the instances those solvers
   happened to finish, which is not a random subsample.
4. **`NR`, `U`, and error paths are untested empirically.** All 45 resolved
   comparisons were `C`-versus-`C`. The bundle's own limitations field states
   this.
5. **Charter pre-registration is not externally timestamped.** Sequencing rests
   on local filesystem and ledger timestamps only.
