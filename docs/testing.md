# Running the tests

SNNV splits dependencies into a lightweight core and optional extras, so the
core verifier (set geometry + LP reachability) can be tested without the SNN
vision / SMT stack.

## Core (no vision/SMT stack)

    uv sync --extra test
    uv run pytest

Runs the whole suite except the SMT baselines, which skip cleanly when the
`smt` extra (z3-solver) is not installed.

## Full suite

    uv sync --extra all
    uv run pytest --cov=src --cov-report=term

## Lint

    uv run ruff check .          # gate: syntax / undefined-name / bad-assert rules
    uv run ruff format --check . # advisory for now

## Extras

- `vision` — `torchvision` (MNIST / dataset loaders)
- `smt` — `z3-solver` (SMT baseline comparisons)
- `test` — `pytest`, `pytest-cov`, `ruff`
- `all` — everything above

## CI

`.github/workflows/ci.yml` runs three jobs on push / PR to `main` and
`SpikingStar`: `lint`, `core` (lightweight install), and `full` (everything +
coverage), the latter two across Python 3.13 and 3.14.

## Known quarantined tests

A small number of tests are marked `xfail` / `expectedFailure` with a reason
string describing a genuine, still-open bug (e.g. CNN numeric reachability
shape mismatch; the first-to-fire input encoding being a `t=0`-only
placeholder). Grep the test tree for `REAL BUG` to find them. These are
tracked, not hidden — CI stays green while the underlying bugs are open.
