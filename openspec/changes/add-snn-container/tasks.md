# Tasks: Add SNNContainer

## Dependencies
- [x] Verify `torch>=2.8.0` exists in `pyproject.toml` dependencies
- [x] Verify `snntorch>=0.9.4` exists in `pyproject.toml` dependencies
- [x] Add `numpy>=2.2.1` to `pyproject.toml` dependencies if not present
- [x] Run `uv sync` to update lock file with any new dependencies

## Implementation
- [x] Verify `src/snn_decomp/SNNContainter.py` exists with complete implementation
- [x] Verify `src/snn_decomp/utils.py` provides required imports (torch, snntorch, OrderedDict, etc.)
- [x] Ensure `SNNContainer` class implements all methods from design spec
- [x] Verify `src/snn_decomp/__init__.py` exports `SNNContainer` in `__all__`

## Testing
- [x] Add import smoke test in `tests/test_SNNContainer.py::test_import_snn_container`
- [x] Add optional import skip decorator if snntorch unavailable: `@unittest.skipIf(not SNNTORCH_AVAILABLE, "snntorch not installed")`
- [x] Verify existing test coverage in `tests/test_SNNContainer.py` includes:
  - Initialization test (model object and file path)
  - Architecture extraction test
  - LIF layer identification test
  - Layer indexing and retrieval test
  - Mathematical parameter export test
  - Serialization (to_dict) test
  - Dunder method tests (__len__, __getitem__, __iter__, __contains__, __repr__, __str__)
- [x] Add error case tests:
  - Invalid model file format (not .pt/.pth)
  - Missing architecture info for state_dict
  - Invalid layer index access (KeyError)
- [x] Run full test suite: `uv run pytest tests/test_SNNContainer.py -v`
- [x] Run unit tests: `uv run pytest tests/test_SNNContainer.py -v -m unit`

## Integration
- [x] Verify `SNNContainer` is importable from package: `from snn_decomp import SNNContainer`
- [x] Test integration with `DecompositionEngine` (already exists in codebase)
- [x] Verify backward compatibility with existing code using SNNContainer

## Documentation
- [x] Ensure docstrings follow Google-style format
- [x] Verify design doc exists at `docs/classes/snn_container_design.md`
- [x] Update README.md if SNNContainer is a primary user-facing API

## Validation
- [x] Run Black formatter: `uv run black src/snn_decomp/SNNContainter.py`
- [x] Run all decomposition tests: `uv run pytest tests/ -v -k "SNNContainer"`
- [x] Verify no import errors in Python 3.13+
