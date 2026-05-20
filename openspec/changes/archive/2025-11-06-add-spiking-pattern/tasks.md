# Tasks: Add SpikingPattern

## Dependencies
- [x] Verify `torch>=2.8.0` exists in `pyproject.toml` dependencies
- [x] Verify `numpy>=2.2.1` exists in `pyproject.toml` dependencies
- [x] Verify `matplotlib>=3.10.6` exists for visualization methods
- [x] Run `uv sync` to update lock file

## Implementation
- [x] Verify `src/snn_decomp/SpikingPattern.py` exists with complete implementation
- [x] Ensure `SpikingPattern` class implements all methods from design spec:
  - Constructor with adaptive storage parameters
  - `record_spikes()` and `record_membrane()` for data capture
  - `get_spikes()`, `get_firing_indices()`, `get_spike_mask()` for retrieval
  - `to_dense()` and `to_sparse()` for format conversion
  - `get_spike_rate()`, `get_spike_count()`, `get_firing_rates()` for analysis
  - Operator overloads: `__getitem__`, `__setitem__`, `__eq__`, `__ne__`, `__sub__`
  - Temporal operations: `negate()`, `first_spike_only()`
  - Visualization: `plot_raster()`, `plot_spike_histogram()`
  - Serialization: `to_dict()`, `save()`, `load()`
- [x] Verify `src/snn_decomp/__init__.py` exports `SpikingPattern` in `__all__`

## Testing
- [x] Create `tests/test_SpikingPattern.py` with comprehensive test suite (32 tests total)
- [x] Add import smoke test: `test_import_spiking_pattern`
- [x] Add skip decorator for optional matplotlib: `@unittest.skipIf(not MATPLOTLIB_AVAILABLE, "matplotlib not installed")`
- [x] Test sparse/dense storage switching based on spike rate
- [x] Test all retrieval methods (`get_spikes`, `get_firing_indices`, `get_spike_mask`)
- [x] Test operator overloads (`==`, `!=`, `-`, `[]`)
- [x] Test temporal operations (`negate`, `first_spike_only`)
- [x] Test analysis methods (`get_spike_rate`, `get_spike_count`, `get_firing_rates`)
- [x] Test serialization round-trips (`.pt`, `.npz`, `.json`)
- [x] Test error cases:
  - RuntimeError for uninitialized access
  - ValueError for dimension mismatches
  - NotImplementedError for incremental sparse recording
- [x] Test integration with real SNN spike trains
- [x] Run full test suite: `uv run pytest tests/test_SpikingPattern.py -v` (32 passed)
- [x] Run unit tests: `uv run pytest tests/test_SpikingPattern.py -v -m unit`

## Integration
- [x] Verify `SpikingPattern` is importable from package: `from snn_decomp import SpikingPattern`
- [x] Test integration with `DecompositionEngine` (already uses SpikingPattern) - 10 tests pass
- [x] Test integration with `EffectiveSynapses` for weight propagation
- [x] Verify backward compatibility with existing decomposition code

## Documentation
- [x] Ensure docstrings follow Google-style format
- [x] Verify design doc exists at `docs/classes/spiking_pattern_design.md`
- [x] Add usage examples to README.md demonstrating spike pattern capture and analysis

## Validation
- [x] Run Black formatter: `uv run black src/snn_decomp/SpikingPattern.py tests/test_SpikingPattern.py`
- [x] Run all decomposition tests: `uv run pytest tests/ -v -k "SpikingPattern"` (32 passed)
- [x] Verify GPU/CPU device compatibility (tested with CPU device)
- [x] Verify sparse/dense memory efficiency for different spike rates
- [x] Verify no import errors in Python 3.13+
