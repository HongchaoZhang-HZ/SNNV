# Proposal: First-to-Fire Star Representation

## Why

The current star_snn_regressor.py example demonstrates complete reachability analysis for first-to-fire encoded SNNs, but the logic is procedural and embedded in example code. We need a reusable class (`FTFStarRep`) that encapsulates first-to-fire spike time enumeration, layer-wise SNN propagation using `SNNContainer`, and output reachability computation, enabling systematic verification of LIF MLPs with first-to-fire encoding.

## What Changes

- Add `FTFStarRep` class to `src/snn_decomp/sets/` module for first-to-fire star-based reachability analysis
- Support layer-wise propagation through LIF MLPs using `SNNContainer`, `SpikingPattern`, and `EffectiveSynapses`
- Provide input-to-output reachability mapping: input `Star` → output `Star` (or bounding box)
- Enumerate spike time combinations from vertex-derived bounds for complete overapproximation
- Integrate with existing `Star` and `Zono` classes for geometric set representations
- Export `FTFStarRep` from `src/snn_decomp/sets/__init__.py`

## Impact

- Affected specs: **ftf-star-representation** (new capability)
- Affected code:
  - `src/snn_decomp/sets/ftf_star_rep.py` (new file)
  - `src/snn_decomp/sets/__init__.py` (add export)
  - `examples/star_snn_regressor.py` (can be refactored to use `FTFStarRep` later)
- Dependencies: Requires `SNNContainer`, `SpikingPattern`, `EffectiveSynapses`, `Star`, `Zono`
- No breaking changes
