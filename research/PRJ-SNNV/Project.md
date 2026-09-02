---
id: PRJ-SNNV
title: "SNNV: First-to-Fire Spiking Neural Network Verification"
type: de-project
mode: source-backed
owner: human
tags:
  - de/project
---

# PRJ-SNNV · SNNV: First-to-Fire Spiking Neural Network Verification

> [!important] Project-first workspace
> Sources and background belong to the Project. Notation, Hypotheses, and
> theorem-derivation cases are attached modules; creating this Project does not
> create any of them automatically.

## Readiness

| Next module | State | Meaning |
| --- | --- | --- |
| Notation | ready | Requires a problem basis and resolved related-project review. |
| Hypothesis | ready | Requires complete background; Notation is the default first step for formal work. |

## Sources

- `SRC-001` · latex · [[Sources/SRC-001-samplepaper.tex|samplepaper]]
- `SRC-002` · code · [[Sources/SRC-002-README|SNNV repository overview at snapshot commit 29d734e]]
- `SRC-003` · document · [[Sources/SRC-003-independent_evidence_audit|Independent audit of current experiment evidence]]
- `SRC-004` · data · [[Sources/SRC-004-summary.json|Current experiment analysis summary]]
- `SRC-005` · document · [[Sources/SRC-005-usepackage.tex|Current manuscript source: usepackage.tex]]
- `SRC-006` · document · [[Sources/SRC-006-ref.bib|Current manuscript source: ref.bib]]
- `SRC-007` · document · [[Sources/SRC-007-intro.tex|Current manuscript source: sections/intro.tex]]
- `SRC-008` · document · [[Sources/SRC-008-related.tex|Current manuscript source: sections/related.tex]]
- `SRC-009` · document · [[Sources/SRC-009-problem.tex|Current manuscript source: sections/problem.tex]]
- `SRC-010` · document · [[Sources/SRC-010-representation.tex|Current manuscript source: sections/representation.tex]]
- `SRC-011` · document · [[Sources/SRC-011-verification.tex|Current manuscript source: sections/verification.tex]]
- `SRC-012` · document · [[Sources/SRC-012-Experiments.tex|Current manuscript source: sections/Experiments.tex]]
- `SRC-013` · document · [[Sources/SRC-013-conclusion.tex|Current manuscript source: sections/conclusion.tex]]
- `SRC-014` · code · [[Sources/SRC-014-ftf_mlp_benchmark.py|Quantizer and verifier implementation at SNNV commit 29d734e]]
- `SRC-015` · code · [[Sources/SRC-015-test_run_cifar10_eps_sweep.py|Quantizer boundary regression tests at SNNV commit 29d734e]]
- `SRC-016` · document · [[Sources/SRC-016-report|CIFAR-10 quantizer correction report]]
- `SRC-017` · document · [[Sources/SRC-017-baseline-scout-20260902|DROID Z team baseline scout report]]
- `SRC-018` · document · [[Sources/SRC-018-experiment-audit-20260902|DROID Z team experiment audit]]
- `SRC-019` · document · [[Sources/SRC-019-paper-clarity-audit-20260902|DROID Z team paper clarity audit]]
- `SRC-020` · data · [[Sources/SRC-020-pytest-20260902.xml|SNNV pytest JUnit evidence on 2026-09-02]]
- `SRC-021` · data · [[Sources/SRC-021-e3_frontier.csv|Existing hard-case frontier analysis]]
- `SRC-022` · data · [[Sources/SRC-022-foreground_fraction_frontier_mnist_k20.json|Existing MNIST foreground-fraction frontier evidence]]
- `SRC-023` · code · [[Sources/SRC-023-run_smt_baselines.py|Adapted SMT and DCS baseline runner at SNNV commit 29d734e]]
- `SRC-024` · document · [[Sources/SRC-024-verification-fashion-smt-artifact|Fashion-MNIST SMT artifact verification boundary]]
- `SRC-025` · code · [[Sources/SRC-025-gitignore|SNNV tracked artifact ignore policy after DE initialization]]
- `SRC-026` · document · [[Sources/SRC-026-SKILL|SNN reachability evidence classification contract]]
- `SRC-027` · document · [[Sources/SRC-027-index|Current local SNN verification Wiki index]]

See [[Sources/README|Source Inventory]].

## Background

See [[Background]].

- Basis: `sources`
- Related-project decision: `no-related`

## Attached modules

- Notation: not attached.
- Hypotheses: none attached.
- Theorem cases: none attached.
- Application Validation campaigns: none attached.

## Module lineage

This table projects `.de/project.json` only. Each attached module keeps its own
authoritative state; run the Project status command for the current observation.

| Module | Identity | Recorded state | Path | Digest |
| --- | --- | --- | --- | --- |
| - | - | No module is attached | - | - |

## Next Project actions

- Derive and publish the project Notation Registry.
- Discuss and create a Hypothesis only when one is needed.

## Interaction rule

Use Codex App to create or recover the Project, inspect sources, resolve whether
to reuse or separate related work, and decide which module to add. Use Obsidian
for the durable Project, Notation, Hypothesis, and derivation views. Enter Herdr
only after a specific Hypothesis needs live Dialogue or Worker execution.
