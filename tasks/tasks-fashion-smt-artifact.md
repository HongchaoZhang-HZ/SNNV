# Task Plan: Fashion-MNIST Table-1 SMT Artifact Repair

## Status

Complete

## Requirements summary

Repair the missing Table-1 Fashion-MNIST SMT evidence by exporting the exact canonical sample/pixels with the existing checkpoint and running two isolated, bounded SMT attempts. Do not retrain or edit the paper.

## Verification strategy

- Unit tests for explicit pixel propagation and fail-closed validation.
- Regression tests for default top-k export behavior.
- Full repository test suite after integration.
- Hash-bound MI preflight and artifact ledger validation.
- Independent `ai-dev-verifier` review after implementation and experiment execution.

## Task 1: Freeze source and checkpoint

- Owner: main agent
- Status: Done
- Evidence: hashes and exact row recorded in `tasks/prd-fashion-smt-artifact.md`.

## Task 2: Implement canonical pixel export

- Owner: `ai-dev-worker`
- Status: Done
- Allowed files:
  - `experiments/export_baseline_instances.py`
  - `experiments/ftf_mlp_benchmark.py`
  - `experiments/run_smt_baselines.py`
  - `tests/test_export_baseline_instances.py`
  - `tests/test_smt_baselines.py`
- Deliverable: minimal Fashion-MNIST support, exact pixel plumbing, provenance, fail-closed checkpoint/source checks, dataset-correct LaTeX rows, and targeted tests.
- Exclusions: no paper, result artifact, unrelated experiment, aggregate, or runner edits.

## Task 3: Integrate and validate code

- Owner: main agent
- Status: Done
- Deliverable: inspect the diff, run targeted tests, run the full suite, and confirm no unrelated files changed.

## Task 4: Export the frozen instance on MI

- Owner: main agent or bounded experiment runner
- Status: Done
- Deliverable: immutable config, environment record, exact input hashes, exported instance/weights hashes, and baseline agreement with the canonical row.
- Stop gate: no SMT compute unless all frozen identities match.

## Task 5: Run isolated SMT attempts

- Owner: bounded experiment runner
- Status: Done
- Deliverable: one Banerjee SMT attempt and one Seong SMT attempt in separate clean directories, each with solver timeout 600 s and external timeout 660 s.

## Task 6: Independent verification

- Owner: `ai-dev-verifier`
- Status: Done
- Deliverable: PASS/BLOCKED/FAIL verdict covering requirements, diff, tests, hashes, ledgers, and claim boundary.

## Task 7: Update campaign report

- Owner: main agent
- Status: Done
- Deliverable: append verified outcomes to the Markdown report and redline proposal; keep `sections/Experiments.tex` untouched until user approval.
