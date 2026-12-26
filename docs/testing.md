# Running the tests

SNNV splits dependencies into a lightweight core and optional extras, so the
core verifier (set geometry + LP reachability) can be tested without the SNN
vision / SMT stack.

## Core (no vision/SMT stack)

    uv sync --extra test
    uv run --extra test python -m pytest -m "not legacy"

This runs the paper tests with the core dependencies. Tests for unavailable
optional backends and generated outputs skip automatically. The README
quickstart test uses a small in-memory dataset and runs the real verifier.

## Full suite

    uv sync --extra all
    uv run --extra all python -m pytest -m "not legacy" --cov=src --cov-report=term

## Lint

    uv run --extra test ruff check .          # gate: syntax / undefined-name / bad-assert rules
    uv run --extra test ruff format --check . # advisory for now

## Extras

- `vision` — `torchvision` (MNIST / dataset loaders)
- `smt` — `z3-solver` (SMT baseline comparisons)
- `test` — `pytest`, `pytest-cov`, `ruff`
- `nir` — Neuromorphic Intermediate Representation support
- `crossbackend` — Norse and compatible versions of PyTorch and snnTorch for NIR comparisons
- `all` — everything above

## Paper version vs. legacy path

The repo has two verifiers. The **paper version** is the LP-relaxation +
adaptive latency-splitting verifier in `experiments/`
(`ftf_mlp_benchmark.build_symbolic_relaxation_lp[_split]`, `exp1-5`,
`adaptive_deep_cert_search`) plus the robust LP solver
`src/snn_decomp/sets/lp_solve.py`. The older **symbolic star-set propagation**
path (`FTFStarRep`, `DecompositionEngine`, `TemporalZono`/`TemporalStar`, …) is
not used by any paper experiment.

Tests covering the old path are auto-marked `legacy` (see `tests/conftest.py`)
and **deselected in CI** so CI stays focused on the paper version. They still
run locally:

    pytest                 # everything (paper + legacy)
    pytest -m "not legacy" # paper version only (what CI runs)
    pytest -m legacy       # only the old symbolic-path tests

## CI

`.github/workflows/ci.yml` runs three jobs on push / PR to `main` and
`SpikingStar`: `lint`, `core` (lightweight install), and `full` (everything +
coverage), the latter two across Python 3.13 and 3.14. `core` and `full` run
`pytest -m "not legacy"` — the paper version only.

## Known quarantined tests

A small number of tests are marked `xfail` / `expectedFailure` with a reason
string describing a genuine, still-open bug (e.g. CNN numeric reachability
shape mismatch; the first-to-fire input encoding being a `t=0`-only
placeholder). Grep the test tree for `REAL BUG` to find them. These are
tracked, not hidden — CI stays green while the underlying bugs are open.
