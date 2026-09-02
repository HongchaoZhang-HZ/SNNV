---
name: verify-snn-reachability
description: Domain skill for locating and confirming existing local temporal spiking-neural-network reachability research when the user names the domain, and for validating exactness, sound over-approximation, incompleteness, or counterexamples when explicitly requested or authorized by a validate/audit charter.
application: Locate and validate reachability methods for temporal spiking neural networks.
triggers: [SNN reachability, temporal SNN, exact verification, counterexample]
---

# Verify SNN Reachability

## Local confirmation

When the request names temporal spiking neural networks, SNN reachability, or
an associated verifier, first use this skill in `local-confirm` mode.

1. Read `references/source-provenance.md`.
2. Inspect only the relevant current local wiki, repository, manuscript, or
   recorded artifact named by those sources.
3. Report the located technique, its current evidence status, known gaps, and
   source freshness. Include the local path and current revision, hash, version,
   or modification time when available.
4. Mark stale or conflicting local evidence as `drift`; mark inaccessible
   required sources as `blocked`.

At `explore` or `trace`, stop after this read-only confirmation. Do not run the
validator, enumerate traces, create a verification case, or claim exactness,
soundness, incompleteness, or empirical support from the local-confirm pass.

## Validate or audit contract

Treat neuron semantics and evidence status as part of the result. Never infer
exactness from a successful run, a plot, or the absence of a found violation.

1. Freeze the temporal semantics and property in
   `assets/verification-case-template.md`.
2. Read `references/snn-semantics.md` when threshold, reset, update order, output
   mode, or latency semantics are ambiguous.
3. Read `references/reachability-modes.md` before assigning an evidence class.
4. Compare a small bounded instance with explicit enumeration.
5. Classify the result as exactly one of:
   `exact`, `sound_overapprox`, `incomplete`, or `empirical`.
6. Preserve every missing trace, violating trace, timeout, and case-limit event.
7. Require a hashed artifact and successful replay record for every reported
   counterexample or completeness gap.
8. Run:

   ```bash
   python3 scripts/validate_snn_reachability.py path/to/record.json
   ```

9. Report `PASS` only when the record validates. Otherwise report `FAIL` with
   the validator errors. Use `BLOCKED` when the required raw artifact is
   unavailable.

## Evidence rules

- `exact`: symbolic and explicitly enumerated trace sets are equal.
- `sound_overapprox`: every enumerated trace is present in the symbolic set;
  additional symbolic traces are allowed and must be reported.
- `incomplete`: at least one enumerated trace is missing from the symbolic set,
  and the gap has replayable evidence.
- `empirical`: report only sampled behavior; do not claim soundness or
  completeness.
- A pass-through branch omitted by symbolic Leaky Integrate-and-Fire case
  splitting is a completeness gap, even when all retained branches are valid.
- Do not repair or relabel a result after seeing the validation outcome. Create
  a new record and retain the failed one.

Use the deterministic fixtures in `assets/fixtures/` to verify changes to this
skill or a backend contract. Source hashes and private-wiki provenance are in
`references/source-provenance.md`; do not copy private note prose into outputs.
