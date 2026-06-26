"""Pytest configuration for SNNV.

The repository contains two verifiers:

* **Paper version** — the LP-relaxation + adaptive latency-splitting verifier in
  ``experiments/`` (``ftf_mlp_benchmark.build_symbolic_relaxation_lp[_split]``,
  ``exp1-5``, ``adaptive_deep_cert_search``) plus the robust LP solver in
  ``src/snn_decomp/sets/lp_solve.py``. This is what produces the table results.

* **Old / secondary** — the symbolic star-set *propagation* path in
  ``src/snn_decomp/`` (``FTFStarRep``, ``DecompositionEngine``,
  ``TemporalZono`` / ``TemporalStar``, ``DecomposedLayer``, ``SNNContainer``,
  ``EffectiveSynapses``, the image sets, and symbolic ``Star`` mode). No paper
  experiment uses it.

Tests covering the old path are auto-marked ``legacy`` here and **deselected in
CI** (``pytest -m "not legacy"``), keeping CI focused on the paper version.
They still run locally with a plain ``pytest``, or in isolation with
``pytest -m legacy``. New test files default to NON-legacy (they run in CI)
unless their file stem is added to ``LEGACY_TEST_MODULES`` below.
"""

import pytest

# Test modules (by file stem) that exercise the OLD symbolic propagation path.
LEGACY_TEST_MODULES = {
    "test_ConvSNN",
    "test_DecomposedLayer",
    "test_DecompositionEngine",
    "test_EffectiveSynapses",
    "test_end_to_end_integration",
    "test_ftf_boolean_spikes_alignment",
    "test_ftf_latency",
    "test_ftf_star_rep",
    "test_image_star",
    "test_image_zono",
    "test_lif_analysis",
    "test_multilayer_propagation",
    "test_propagate_symbolic_temporal",
    "test_rate_coding_pipeline",
    "test_set_conversions",
    "test_smt_symbolic_analysis",
    "test_SNNContainer",
    "test_SpikingPattern",
    "test_symbolic_completeness",
    "test_symbolic_lif_complete",
}


def pytest_collection_modifyitems(config, items):
    """Mark tests in old-path modules as ``legacy`` so CI can deselect them."""
    for item in items:
        if item.fspath.purebasename in LEGACY_TEST_MODULES:
            item.add_marker(pytest.mark.legacy)
