## Exact Temporal ConvSNN Verifier

This branch adds an exact spiking-star verifier for the temporal ConvSNN
prototype. The earlier interval and case-split code is retained as baseline
comparison infrastructure; the main review target is the exact verifier path.

## What To Review First

1. `src/snn_decomp/temporal_convsnn_prototype/input_star.py`
2. `src/snn_decomp/temporal_convsnn_prototype/pattern_enumeration.py`
3. `src/snn_decomp/temporal_convsnn_prototype/semantics_exact.py`
4. `src/snn_decomp/temporal_convsnn_prototype/pipeline_exact.py`
5. `src/snn_decomp/temporal_convsnn_prototype/verifier_exact.py`

## Main Ideas

- Compact input stars keep predicates only for uncertain temporal input
  dimensions.
- IF firing-time patterns are pruned by feasibility instead of materializing the
  full Cartesian product.
- Conv/linear propagation is handled blockwise over time slices.
- Final earliest-spike certification uses exact per-branch LP checks, with a
  sound box pre-screen for fast certified branches.

## Useful Tests

```bash
python -m pytest \
  tests/temporal_convsnn_prototype/test_compact_input_star.py \
  tests/temporal_convsnn_prototype/test_joint_feasibility_enumeration.py \
  tests/temporal_convsnn_prototype/test_prefilter_equivalence.py \
  tests/temporal_convsnn_prototype/test_semantics_exact.py \
  tests/temporal_convsnn_prototype/test_exact_branch_certification.py \
  tests/temporal_convsnn_prototype/test_verifier_exact.py \
  -q
```
