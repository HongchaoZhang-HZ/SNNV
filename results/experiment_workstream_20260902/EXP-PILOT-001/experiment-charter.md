# EXP-PILOT-001: Corrected Float32 Same-Instance Pilot

## Frozen hypothesis

For the first ten clean-correct MNIST cases and first ten clean-correct
Fashion-MNIST cases in the canonical Table-1 source, at `k=5` and
`epsilon=0.05`, all completed exact methods consume identical
production-float32 latency cells and agree on `C` versus `NR`.

The hypothesis is falsified by any completed pair with different outcomes.
`U`, `timeout`, and `error` remain distinct and do not enter runtime ratios.

## Control

The pre-fix control is `EXP-QTZ-001/control`. Its manifest was validated before
this treatment. Archived E2, E3, and Fashion-SMT packets remain retained as
pre-fix evidence and are not overwritten.

## Treatment

- Git revision: `4d5e627033f272603d55cc50e6ff006a89d3b284`
- Canonical pixel source SHA-256:
  `95c8ccdb9b65e7b55f2db142f2e6635f6351ea2c7c941db7226fb9e54eb29bea`
- MNIST checkpoint SHA-256:
  `387db267dd9debefc517a640e4ae2b049f674d36a1720d6f029e422d4fbcb86f`
- Fashion-MNIST checkpoint SHA-256:
  `dd47668ee74fd1e1a87565ad102b2281d5918b8d0a1680189608ef6ea5c655fc`
- Methods: corrected full enumeration, Adaptive diagnostic, Banerjee SMT,
  Seong SMT, and Seong DCS.
- Each SMT call has a 600-second internal bound. Each method/dataset shard has
  a 6,300-second external bound.
- At most four method shards run concurrently.
- Campaign stop limit: 2.5 wall-hours or 7 process-hours.

## Outcome contract

- `C`: complete corrected enumeration or sound method result proves the strict
  class margin.
- `NR`: a production-float32 concrete witness yields a nonpositive margin.
- `U`: the bounded method completes without a proof or witness.
- `timeout`: an internal or external limit is reached.
- `error`: execution or artifact failure.

No timeout or error is converted to `U`. Runtime comparisons use only paired
queries with identical resolved outcomes.

## Acceptance

The attempt ledger, configs, exports, method outputs, hashes, paired analysis,
and independent verdict must be retained. The paper remains read-only.
