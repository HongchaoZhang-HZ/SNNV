# Experiment Evidence Resolution

Date: 2026-09-03

This note resolves the evidence items that were not staged for the first Claude
content audit. It is read-only and does not approve the provisional C/NR labels.

## RQ2 dataset

All three canonical 300-query RQ2 files identify the dataset as MNIST in every
input metadata record:

- `results/atva_camera_ready_20260814/e4_analysis/canonical_17d3l_eps005.json`
- `results/atva_camera_ready_20260814/e4_analysis/canonical_17d3l_eps010.json`
- `results/atva_camera_ready_20260814/e4_analysis/canonical_19d1l_eps020.json`

Required paper change: say “three 300-query MNIST regimes” at the start of the
RQ2 answer.

## Table 1

`experiments/outputs/table1_uniform_k5_eps005_full_depth.json` confirms the four
20-image “Our” rows:

- MNIST: 20/0/0, median gap 5.0, median 0.022077 s.
- Fashion-MNIST: 19/1/0, median gap 4.0, median 0.021013 s.
- CIFAR-10: 14/6/0, median gap 1.0, median 0.045670 s.
- GTSRB: 17/3/0, median gap 3.0, median 0.036941 s.

`experiments/outputs/baselines/mnist_table1_uniform_k5_eps005_seed0/smt_600s/smt_baseline_results.jsonl`
confirms 235.333961 s for Banerjee SMT and 66.290108 s for Seong SMT.
`results/atva_camera_ready_20260814/fashion_smt_table1/paired-analysis.json`
confirms 116.836411 s Certified for Banerjee SMT and 602.402583 s Timeout for
Seong SMT on the exact Fashion-MNIST query.

The same Table 1 JSON confirms the MNIST training statement: three epochs and a
12,000-image training limit.

These values match the current table after rounding. They remain subject to the
paper's unified-quantizer replay caveat.

## Depth-20 split-order follow-up

`results/atva_camera_ready_20260814/e2_split/depth20_rank2_followup/paired-analysis.json`
confirms:

- all three strategies end as timeout/unknown;
- through common completed depth 11, influence solves 9,208 subproblems while
  selected and choice-influence each solve 13,810;
- influence completes depth 12; its depth-12 level has 537 certified nodes out
  of 9,216.

The current prose matches these fields. The file also reports 18,424 total
retained influence subproblems because it includes the extra completed depth;
this number must not replace the common-depth comparison.

## Server hardware

`results/atva_camera_ready_20260814/e2_split/environment_extended.json` confirms
64 logical CPUs on an AMD Ryzen Threadripper PRO 7975WX 32-core host.
`g0_env/environment.json` does not record RAM, and the reviewed environment
files contain no `MemTotal` capture. Therefore “124 GiB RAM” is not auditable
from the retained evidence and should be removed or backed by a new immutable
environment capture.

## Still unresolved

The current code audit finds a proof/implementation mismatch and an incomplete
NR witness contract. Numerical agreement with result files does not resolve
those method-level issues. Preserve the provisional-label caveat until a
canonical replay passes.
