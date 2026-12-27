# SNNV paper companion

Sphinx site explaining SNNV: the core idea, how the spiking-star representation
works, an interactive playground, and a benchmark results browser.

The results browser reads the bundled `site/_static/results_viz/data/results.json`.

## Build (run from the repo root)

    pip install -r site/requirements.txt
    python -m sphinx -b html site site/_build/html
    python -m http.server 8000 --directory site/_build/html

Open <http://localhost:8000/> to load the interactive pages.

## Tests

    node site/_static/spikestar_playground/spikestar_core.test.mjs   # playground soundness
    uv run --extra test python -m pytest -q tests/test_readme_quickstart.py

The quickstart test checks that the website and README use the same command.
It runs the verifier on a small in-memory dataset. The separate tests in
`tests/test_build_results_viz_data.py` require the original experiment output
and skip on a fresh clone.
