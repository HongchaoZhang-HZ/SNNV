# EXP-PILOT-001 — Reproduction and Audit

Source commit: `a3dad49d9501dbc3e23be8191c27d8d33c8dda4e`
Evidence bundle: [`../EXP-PILOT-001`](../EXP-PILOT-001) (read-only)
Digests: [`verification-matrix.json`](verification-matrix.json)

All paths below are repository-relative and all commands are run from the
repository root. Nothing in this document modifies the bundle.

## 1. Integrity replay (no compute)

```bash
cd results/experiment_workstream_20260902/EXP-PILOT-001
shasum -a 256 -c artifact-manifest.sha256
```

Expected: 69 lines, each `: OK`. This binds every config, attempt record,
stdout/stderr log, export, solver output, analysis, validation, and verdict file
in the bundle.

Cross-check the three digests the independent verifier recorded:

```bash
shasum -a 256 experiment-charter.md paired-analysis.json validation.json
```

Expected:

- `experiment-charter.md` → `5eb229b82c8f672c974d04d1b83076f4cc3b6418ef9066480c265cfe6a91d3b5`
- `paired-analysis.json` → `6f75b93364fa4f207f4b958e745d6682223990c28f0e30b6fa7defcc75d4c654`
- `validation.json` → `d0d66337395e080dc5a4637dd3dd74bae4c94f2a81ba4757ad0c1eeec068f502`

## 2. Re-derive the paired analysis (seconds, no solver)

`analyze.py` is a pure function of the six `smt_baseline_summary.json` files and
the two export instance files. Write the output outside the bundle:

```bash
.venv/bin/python results/experiment_workstream_20260902/EXP-PILOT-001/analyze.py \
  --root results/experiment_workstream_20260902/EXP-PILOT-001 \
  --output /tmp/paired-analysis.rebuilt.json
shasum -a 256 /tmp/paired-analysis.rebuilt.json
```

Expected digest: `6f75b93364fa4f207f4b958e745d6682223990c28f0e30b6fa7defcc75d4c654`.

## 3. Re-derive the validation report (seconds)

```bash
.venv/bin/python results/experiment_workstream_20260902/EXP-PILOT-001/validate_bundle.py \
  --root results/experiment_workstream_20260902/EXP-PILOT-001 \
  --output /tmp/validation.rebuilt.json
```

Expected: 50 checks, `"failures": []`, `"status": "PASS"`, digest
`d0d66337395e080dc5a4637dd3dd74bae4c94f2a81ba4757ad0c1eeec068f502`.

## 4. Re-run the solver shards (~1.8 wall-hours at concurrency 4)

Six shards, each reading only a committed export file. Authoritative commands
are the `command` arrays in `attempts.jsonl`; the form is:

```bash
.venv/bin/python experiments/run_smt_baselines.py \
  --instances results/experiment_workstream_20260902/EXP-PILOT-001/exports/mnist/mnist_ftf_mlp_k5_instances.json \
  --output-dir <writable-dir>/mnist-banerjee \
  --timeout-s 600 --limit-samples 10 --methods banerjee_smt
```

Repeat with `--methods seong_smt` and `--methods seong_dcs`, and with the
Fashion-MNIST instances file, for six shards total. Do not write into
`../EXP-PILOT-001`.

Runtime and timeout counts are wall-clock dependent. The 35 timeouts are
expected to reproduce in kind, but which specific SMT rows resolve inside 600 s
may shift on different hardware. Outcome *agreement* on jointly resolved rows is
the reproducible claim; the resolved/timeout split is not.

## 5. Re-run the export stage — blocked from a clean clone

The two export attempts read
`experiments/outputs/table1_fresh_models/{mnist,fashion-mnist}/ftf_mlp_checkpoint.pt`.
That directory is excluded by `.gitignore:214` (`experiments/outputs/`) and the
checkpoints are untracked. A fresh clone cannot execute this stage. The
checkpoint SHA-256 values are recorded in the charter, the environment record,
and each export's `provenance` block, so a supplied checkpoint can be
authenticated — but it must be supplied out of band.

The exported artifacts themselves *are* committed and manifest-bound, so steps
1–4 remain fully reproducible without the checkpoints.

## Audit findings

Three defects found while deriving these artifacts. None changes the verdict.

**A-1 — The `Commands` block in every `baseline_comparison_report.md` is a
template, not the executed command.** Each of the six reports prints

```
uv run python experiments/export_baseline_instances.py --verify-samples 20 --epsilon 0.20 --k 1
uv run python experiments/run_smt_baselines.py --timeout-s 60 --method-limit banerjee_smt=1 seong_smt=1 seong_dcs=20
uv run python experiments/run_smt_baselines.py --timeout-s 1800
```

which contradicts the packet on `--verify-samples`, `--epsilon`, `--k`, and
`--timeout-s`. `write_report` in `experiments/run_smt_baselines.py` emits these
lines as literals rather than from `args`. A reviewer following the report
verbatim reproduces a different experiment. **Use `attempts.jsonl` as the
authoritative command record.**

**A-2 — Manifest entry count differs from the audited count.** 69 committed
entries against `audited_manifest_entries_total = 68` in the verdict. See PS-3
in [`reviewer-coverage-140A-D.md`](reviewer-coverage-140A-D.md); the excluded
entry is not recorded anywhere in the bundle.

**A-3 — `NR` is unreachable on the `full` and `adaptive` paths.** `analyze.py`
maps `certified: false` to `U` for both, with no counterexample branch. See
PS-1. The charter's `C`-versus-`NR` agreement condition is testable only for the
three solver-backed methods.

## Reviewer checklist

1. `shasum -a 256 -c artifact-manifest.sha256` → 69/69 OK.
2. Rebuild `paired-analysis.json` and `validation.json`; digests match §2, §3.
3. Confirm `paired_disagreements` is empty and `unresolved_method_rows` has 35
   entries, all `outcome: "timeout"`.
4. Confirm no claim in any derived table extends past the frozen 10+10, `k=5`,
   `epsilon=0.05` packet.
5. Treat A-1: ignore the reports' `Commands` blocks.
