# SNNV illustration site

Sphinx site explaining SNNV: the core idea, how the spiking-star representation
works, an interactive playground, and a benchmark results browser.

## Build (run from the repo root)

    pip install -r site/requirements.txt
    python scripts/build_results_viz_data.py          # refresh results-panel data
    python -m sphinx -b html site site/_build/html
    open site/_build/html/index.html

## Tests

    node site/_static/spikestar_playground/spikestar_core.test.mjs   # playground soundness
    python -m pytest tests/test_build_results_viz_data.py            # results-data projection
