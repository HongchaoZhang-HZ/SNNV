# Fashion-MNIST Table-1 SMT Evidence Repair

## Scope

Regenerate the two existing Fashion-MNIST single-query SMT comparisons for the exact Table-1 query. This is an evidence repair, not a new research question.

## Frozen query

- Dataset: Fashion-MNIST
- Correct sample ordinal: 0
- Test image index: 0
- Label/prediction: 9/9
- Architecture: 784-128-10
- T/beta/threshold: 10/0.9/1.0
- Epsilon/k/seed: 0.05/5/0
- Uniform non-background pixels: `[387, 408, 475, 511, 566]`
- Exact full-depth baseline: certified, gap 4, four latency cells

## Frozen inputs

- Canonical source SHA-256: `95c8ccdb9b65e7b55f2db142f2e6635f6351ea2c7c941db7226fb9e54eb29bea`
- Checkpoint SHA-256: `dd47668ee74fd1e1a87565ad102b2281d5918b8d0a1680189608ef6ea5c655fc`
- Combined code fingerprint: `7e367957322b74338fdd9ce4bb35ac2dfede780f99163f33cd597f13fcf46f48`

## Attempts

1. Export one exact instance under a 300 s external guard.
2. Run Banerjee SMT with a 600 s solver timeout and 660 s external guard.
3. Run Seong SMT with a 600 s solver timeout and 660 s external guard.

Each method uses a separate output directory. The bounded runner retains immutable config, stdout, stderr, exit state, artifact hash, and one append-only ledger record. A timeout or missing artifact is not converted into a successful `>600` result.

## Stop gate

Do not start SMT unless the export reproduces the frozen hashes, sample identity, exact pixels, choice counts `[1, 2, 2, 1, 1]`, four cells, exact certified outcome, and gap 4. Do not rerun or expand the budget after either terminal attempt.
