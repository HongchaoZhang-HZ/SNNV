# CIFAR-10 stronger-checkpoint gate report

## Decision

No verifier-compatible candidate met the frozen model-quality gate. The best candidate was H3 at 43.52% clean test accuracy, 6.71 percentage points above the 36.81% retained-checkpoint baseline. The required thresholds were 50% clean test accuracy and an 8-point improvement. No checkpoint is promoted, and no epsilon sweep was run.

This is a negative result about the tested flattened F2F MLP recipes. It does not show that the verifier fails on CIFAR-10; it shows that the current conditional robustness result is confounded by weak clean classification performance.

## Clean classification results

All test accuracies use the full fixed 10,000-image CIFAR-10 test set. Checkpoints were selected only by the fixed 5,000-image validation split; the test set was evaluated once per selected checkpoint. Robustness outcomes were unavailable during training and selection.

| Run | Architecture and training change | Best validation | Clean test | Change from baseline | Gate |
|---|---|---:|---:|---:|---|
| Retained baseline | 3072-256-10, retained checkpoint | -- | 36.81% | -- | Baseline |
| H1 | 3072-512-10, crop+flip, 40 epochs | 42.74% | 42.51% | +5.70 pp | Fail |
| H2 | 3072-1024-10, no augmentation/regularization, 80 epochs | 38.60% | 37.72% | +0.91 pp | Fail |
| H3 | 3072-1024-10, crop+flip+regularization, 80 epochs | 43.84% | 43.52% | +6.71 pp | Fail |
| H4 | 3072-1024-10, horizontal-flip only, 80 epochs | 41.32% | 40.13% | +3.32 pp | Fail |

Authoritative sources are `baseline/result.json`, `treatment/result.json`, `treatment_h2/result.json`, `treatment_h3/result.json`, and `treatment_h4/result.json` in this directory. The append-only attempt ledger is `experiment-ledger.jsonl` (SHA-256 `5251353383786ea450a8a0a371b8ffb150383192a46bc244922fe19cae78733c`).

## Interpretation

H1 remained underfit: final augmented-train accuracy was 40.89%, while best validation accuracy was 42.74%. H2 established that the 1024-neuron model has enough capacity to fit the training set, but it overfit without augmentation or regularization: final train accuracy was 93.94% and final validation accuracy was 34.44%. H3 combined capacity and regularization and produced the best clean test result, but remained below both gates. H4 removed random crop because flattened dense layers do not share weights across translated coordinates; it instead overfit, reaching 80.08% final train accuracy and 40.82% final validation accuracy.

The evidence does not support replacing the retained checkpoint and then reporting a new epsilon curve as if the model-quality issue were resolved. A materially better CIFAR-10 model likely requires an architecture change, such as convolutional feature extraction, or a separately validated deeper flattened F2F model. Convolutional and BatchNorm layers are outside the current symbolic verifier. A deeper dense F2F model is supported by the core symbolic propagation but increases the time-expanded verification state and is a new experimental hypothesis.

## Required result semantics

- `C` means every competing-class joint margin has a strictly positive sound lower bound, or every concrete reachable latency cell has been exhaustively checked with a strictly positive margin.
- `NR` requires a replayable concrete input whose production encoder yields the retained latency vector and whose true-label margin is non-positive.
- `U` means neither a certificate nor a replayable counterexample was obtained within the frozen depth, case, and time bounds.

The new sweep runner enforces these rules, rejects clean-incorrect image indices before writing a ledger, and defines CIFAR-10 `k` as flattened scalar RGB channel coordinates rather than spatial RGB locations. Concrete enumeration uses production-float32 endpoint closure and parent-process witness replay. The legacy adaptive LP result is retained only as a diagnostic until its latency-choice helper is repaired. A positive exact margin at or below the frozen numerical certificate tolerance is `U`, not `NR`. The runner reports fixed-set fractions and does not compute confidence intervals.

Independent replay passed the float32 false-C, non-finite score, tolerance-boundary, tie, parent-replay, and run-contract tests. The final regression suite passed 22 runner/verifier tests, and an additional boundary check covered 2,048 CIFAR value/epsilon intervals. The runner is retained for future use with a fresh, single-writer ledger. It must not ingest manually edited or concurrently written ledgers because resume validation does not yet reject duplicate case IDs or revalidate every imported evidence payload. Future runs should use `--mode full`; the adaptive LP path is diagnostic only.

## Manuscript implications

The retained 66.9% CIFAR-10 number is a conditional query-level certified fraction over the first 1,000 correctly classified images; it is not clean classification accuracy and is not a probabilistic guarantee. A 95% Wilson interval should not be attached to this fixed deterministic set unless the paper introduces an explicit random-sampling estimand and sampling protocol.

The existing full-depth result path also needs a targeted rerun and replay audit. Its shared `feasible_latencies` helper uses ideal-real quantization boundaries, while the production encoder evaluates the quantizer in float32. The mismatch can both add a boundary latency that the production encoder cannot realize and omit a production-reachable latency. Retained `C` and `NR` rows therefore cannot be called production-exact until the paper freezes one quantizer semantics and the queries are rerun under that contract. The corrected runner enumerates the complete production-float32 latency closure, requires an independently replayed concrete witness for `NR`, and treats the legacy adaptive result as diagnostic only; these corrections are not retroactive to the retained table.

Any manuscript text added from this report must be marked red, per the author instruction. No manuscript source was edited in this campaign.
