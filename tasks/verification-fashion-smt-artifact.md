# Verification: Fashion-MNIST Table-1 SMT Artifact Repair

## Status

Complete

## Requirement coverage

| Requirement | Evidence | Status |
|---|---|---|
| Fashion-MNIST export without retraining | Existing checkpoint hash bound; export attempt completed in 1.767 s | Pass |
| Exact canonical pixels in every verifier path | 33 targeted tests and `export-gate.json` | Pass |
| Fail-closed source/checkpoint validation | Missing/malformed/mismatched hash and model-config tests | Pass |
| Source/checkpoint provenance in payload | Export payload records expected/actual hashes and source row | Pass |
| Backward-compatible top-k behavior | Regression test | Pass |
| Isolated bounded SMT attempts | One retained attempt per method; separate directories; 600 s solver and 660 s external bounds | Pass |
| Independent audit | `ai-dev-verifier` independently replayed code, tests, hashes, ledger, rows, and claim boundary | Pass |

## Validation commands and results

- `uv run --extra smt pytest tests/test_export_baseline_instances.py tests/test_smt_baselines.py -q`: 33 passed locally.
- `uv run --extra test ruff check` on the five owned files: passed.
- `uv run --extra smt pytest -q`: 364 passed, 1 skipped, 2 xfailed, 9 warnings locally.
- MI targeted test command under the frozen CPU environment: 33 passed.
- Bounded export runner: completed, exit 0, duration 1.767027 s.
- Export gate: PASS; sample/image/label/prediction 0/0/9/9, pixels `[387,408,475,511,566]`, choice counts `[1,2,2,1,1]`, four cells, exact gap 4, certified.

## Diff review

Two-axis review against HEAD `5b62c325f720ea6164513b2185698d2e639a9275` found no hard standards violations. The first spec review found three issues: hashes were recorded but not enforced, the canonical dataset display field was not checked, and loaded LIF parameters could diverge from the SMT payload. The same worker corrected them. The original spec reviewer then marked all three findings closed and found no new P1/P2 issue. Targeted tests increased from 24 to 33.

## Experiment evidence

- Source SHA-256: `95c8ccdb9b65e7b55f2db142f2e6635f6351ea2c7c941db7226fb9e54eb29bea`.
- Checkpoint SHA-256: `dd47668ee74fd1e1a87565ad102b2281d5918b8d0a1680189608ef6ea5c655fc`.
- Exported instance SHA-256: `797ad8a344a017f47650c561ad08c6162a5ca9ab30b0869d6897dbb582aae157`.
- Exported weights SHA-256: `38ae02107a7b4ce2ed210fc4a117785cf101a6435a5b0c7080f7ad51876554ae`.
- Banerjee SMT summary SHA-256: `d8c8a053683c5301dea2ec845a83e5bb1fd0d1a0338b91fe5fc97dfd3bb4e4a8`; `unsat`, certified, 116.836411 s total method time.
- Seong SMT summary SHA-256: `8b20ada732c42f7fefe2602460e67f1b44e539e647ebfd1fc3a4b6009b6f302b`; internal solver timeout, 602.402583 s total method time.
- Append-only ledger SHA-256: `9da77c84dacfe18ac049702f3b562d0f3217ec10a449eb41ec611b7aebf8aabc`; three unique terminal records, all runner exit 0.
- Code fingerprint replay: `7e367957322b74338fdd9ce4bb35ac2dfede780f99163f33cd597f13fcf46f48` locally and on MI.
- Updated 34-entry manifest SHA-256: `d94c5b81124d201c2f7b86e024bb3b7b95dd02ff794c676676783644cf5521e6`; local and MI validation PASS.

## Independent verdict

PASS. The independent verifier recomputed the source/checkpoint hashes, compared exported weights with all four checkpoint tensors, replayed the four exact latency cells, matched all ledger lines to attempt records and all JSONL rows to summaries, reran 33 targeted tests, and confirmed the full-suite evidence. Missing blocking evidence: none.

Acceptable wording:

> For the frozen Fashion-MNIST image-0 query (epsilon=0.05, k=5, pixels [387,408,475,511,566]), our adapted Banerjee SMT encoding returned UNSAT and certified the query in 116.84 s total. Our adapted Seong SMT encoding reached the 600 s solver timeout; build-plus-solve time was 602.40 s.

Boundary:

> These are adapted single-query encodings on the frozen exported F2F instance; they do not establish dataset-wide SMT coverage or a cross-regime speedup.

## Overall verdict

PASS. Residual limitations: the generated baseline reports contain generic command examples and unavailable upstream commit strings, so the attempt records—not those narrative reports—are the provenance source. The retained package proves one recorded attempt per method but cannot rule out unrelated unretained executions elsewhere.
