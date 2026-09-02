# PRD: Fashion-MNIST Table-1 SMT Artifact Repair

## Status

Approved. This is a bounded evidence repair inside the user-authorized ATVA experiment campaign. It does not add a research question or authorize paper-source edits.

## Problem

The paper's Fashion-MNIST Table-1 SMT rows cite an artifact that is absent from the repository. Existing exported Fashion-MNIST instances use top-k pixels and do not match the canonical uniform non-background pixel set in `experiments/outputs/table1_uniform_k5_eps005_full_depth.json`.

## Frozen evidence inputs

- Canonical Table-1 source: `experiments/outputs/table1_uniform_k5_eps005_full_depth.json`
- Source SHA-256: `95c8ccdb9b65e7b55f2db142f2e6635f6351ea2c7c941db7226fb9e54eb29bea`
- Fashion-MNIST row: sample 0, image index 0, label/prediction 9, pixels `[387, 408, 475, 511, 566]`, epsilon 0.05, k=5.
- Existing checkpoint: `experiments/outputs/fashion_mnist_ftf_mlp_dedicated/ftf_mlp_checkpoint.pt`
- Checkpoint SHA-256: `dd47668ee74fd1e1a87565ad102b2281d5918b8d0a1680189608ef6ea5c655fc`
- Network/config: 784-128-10, T=10, beta=0.9, threshold=1.0.

## Intended users and workflow

The camera-ready experiment operator exports one exact, provenance-bound Fashion-MNIST instance, then runs Banerjee SMT and Seong SMT separately with solver timeout 600 s and external process timeout 660 s. The resulting artifacts support or correct only the existing Table-1 comparison.

## Functional requirements

1. The exporter accepts Fashion-MNIST and reuses the specified checkpoint without retraining.
2. The exporter accepts a canonical pixel-source artifact and applies its exact pixel indices consistently to explicit enumeration, endpoint evaluation, symbolic verification, bounds, and latency choices.
3. The exporter fails closed on a missing checkpoint or a source-row mismatch in dataset, sample/image identity, k, pixel count, duplicate/out-of-range indices, or canonical epsilon.
4. The exported payload records source path, source SHA-256, source row identity, checkpoint path, checkpoint SHA-256, and exact selected indices.
5. Existing top-k export behavior remains backward compatible when no canonical pixel source is supplied.
6. Banerjee SMT and Seong SMT run in separate output directories so one run cannot overwrite the other.
7. Every compute attempt has an immutable config/status record, a 600 s solver timeout, a 660 s external timeout, retained stdout/stderr, exit code, and artifact hash when present.

## Non-functional requirements

- No retraining, new dataset, new research question, or paper-source edit.
- Minimal changes limited to the exporter, exact pixel plumbing in the benchmark helper, and targeted tests.
- Deterministic source binding and fail-closed validation.
- Preserve failed and timed-out attempts as evidence.

## Acceptance criteria

- Targeted tests demonstrate exact pixel propagation through full, endpoint, and symbolic calls and fail-closed source/checkpoint validation.
- The existing test suite remains green.
- A local or MI preflight export identifies Fashion-MNIST image 0, label/prediction 9, and exactly `[387, 408, 475, 511, 566]` using the frozen checkpoint hash.
- Each SMT method produces either a valid summary row or an explicitly retained timeout/failure record; absent output is never reported as success.
- An independent verifier checks code diff, tests, input hashes, run records, output hashes, and the wording permitted by the evidence.

## Stop conditions

- Stop before SMT compute if checkpoint/source hashes drift, image/label/prediction/pixels differ, retraining would occur, or exact pixel plumbing cannot be demonstrated.
- Stop and report blocked if the MI environment cannot load the frozen checkpoint/data or if output directories contain stale artifacts that cannot be isolated safely.

## Open questions

None for implementation. The measured solver outcomes remain unknown until the bounded runs complete.
