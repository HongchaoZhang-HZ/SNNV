# SNNV Illustration Site — Design Spec

**Date:** 2026-06-26
**Status:** Approved design (pending user spec review)
**Goal:** A Sphinx documentation site that explains SNNV — the core idea, how the
spiking-star ("spike star") representation works — and provides two interactive
panels: a live concept playground and a results browser over the real benchmark
runs. Modeled on the sibling `AIxOPT/` site.

---

## 1. Background (what we are illustrating)

SNNV = robustness verification for First-to-Fire (F2F) Leaky Integrate-and-Fire
(LIF) spiking neural networks. The verification challenge: an SNN's output
depends on spike *timing*, membrane memory, threshold crossings, and resets —
temporal structure that standard NN verifiers can't represent and that naive
verifiers handle by exhaustively enumerating firing behaviors.

SNNV's contribution is the **spiking star set** (`FTFStarRep`,
`src/snn_decomp/sets/ftf_star_rep.py`): a symbolic star-set IR
`x = V·[1; α], C·α ≤ d` that **separates the temporal spike pattern (discrete
latency assignments) from affine propagation (a star map)**, propagates input
sets symbolically layer-by-layer, accumulates over time via Minkowski sum, and
certifies robust / non-robust using robust LP bound-solving + adaptive latency
splitting — without exhaustive latency enumeration. Validated on MNIST,
Fashion-MNIST, CIFAR-10, GTSRB.

Source-of-truth files this site draws from:
- `README.md` — abstract, results.
- `src/snn_decomp/sets/ftf_star_rep.py`, `star.py`, `temporal_star.py` — the method.
- `src/snn_decomp/EffectiveSynapses.py`, `SpikingPattern.py`, `DecompositionEngine.py`.
- `experiments/outputs/table1_uniform_k5_eps005_full_depth.json` — per-case results.
- `experiments/outputs/baselines/**/smt_baseline_summary.json` — SMT comparison.

**Accuracy rule (hard):** every user-facing number traces to one of those source
files, or is the live playground's own in-browser computation. No fabricated
results. The build script copies only fields present in the source and skips the
rest.

---

## 2. Tech stack (mirror AIxOPT)

- Sphinx + `furo` theme + `sphinx_design` + `myst_parser` (same `conf.py` shape
  as `AIxOPT/site/conf.py`).
- `_static/custom.css` adapted from AIxOPT (hero-banner, feature-grid,
  feature-card, hero-badge, metric-table classes reused).
- Accent color: **indigo / neuro-violet `#5e35b1`** (light) / `#b39ddb` (dark),
  to distinguish from AIxOPT's blue.
- Interactive panels: vanilla-JS apps in `_static/<panel>/{app.js,style.css}`,
  embedded into an `.rst` page via a `<div id="...">` placeholder + `<script>`
  tag (the AIxOPT pattern). No build tooling / npm.
- Lives in `site/` at the SNNV repo root.

### Page map

| File | Purpose |
|---|---|
| `site/index.rst` | Hero banner + badges + feature-card grid linking the pages below |
| `site/core_idea.rst` | The problem (why SNN verification is hard) → the spiking-star insight |
| `site/spike_star.rst` | How spike star works: star set, F2F encoding, LIF dynamics, EffectiveSynapses, affine-map propagation, Minkowski sum, robust LP, adaptive latency splitting |
| `site/playground.rst` | Interactive panel #1 — concept playground (embeds `spikestar_playground`) |
| `site/results.rst` | Results: datasets table + SMT comparison + interactive panel #2 (embeds `results_viz`) |
| `site/setup.rst` | Install with `uv`, run `examples/ftf_star_rep_demo.py` |
| `site/conf.py`, `site/requirements.txt` | Sphinx config + doc build deps |

---

## 3. Interactive panel #1 — Concept Playground

**Location:** `site/_static/spikestar_playground/{app.js,style.css}`, embedded in
`site/playground.rst`. Pure client-side; **no precomputed data**; computes a
real, sound + complete result for a fixed toy network. Labeled clearly as
"an illustrative 2-input toy, not the paper's models."

### 3.1 Toy network (fixed, hard-coded weights)

- 2 inputs `x = (x₁, x₂) ∈ [0,1]²`; hidden layer of 4 LIF units; 2 output classes.
- Fixed `W₁∈ℝ^{4×2}, b₁∈ℝ⁴, W₂∈ℝ^{2×4}, b₂∈ℝ²`, decay `β`, threshold `θ`,
  horizon `T` (small, e.g. T = 5). Weights chosen so the input box can straddle
  latency-cell boundaries and so both robust and non-robust verdicts are
  reachable as the user drags.

### 3.2 The spike-star decomposition (what makes it faithful)

This is the requested **full multi-cell partition**. Two parts, exactly mirroring
the method's "separate temporal spike pattern from affine propagation":

**(a) Temporal / discrete part — latency cells.**
F2F encoding: input `i` fires at timestep `kᵢ(vᵢ) = clamp(floor((1−vᵢ)·T), 0, T−1)`
(brighter → earlier). The boundaries `{v : (1−v)·T ∈ ℤ}` partition the input box
`B = [c₁−ε, c₁+ε] × [c₂−ε, c₂+ε]` into axis-aligned **latency cells**, each with a
constant firing schedule `(k₁, k₂)`. The panel renders this grid over the input box.

**(b) Affine part — star map per cell.**
Within a cell the firing schedule is fixed, so each hidden unit's readout
membrane is **affine in the continuous input** `v`:
`Vₕ[T−1] = Σ_t β^{(T−1−t)} I[t]`, where input `i`'s graded spike contributes
`β^{(T−1−kᵢ)} · W₁[:,i] · vᵢ`. Output scores `y = W₂ · Vₕ[T−1] + b₂` (a linear
readout — documented simplification: the toy splits latency only at the input
encoding and treats hidden→output as affine, with no hidden-spike case split).
So per cell `C`, `y = A_C · v + g_C`. The image of the cell box under this affine
map is a **parallelogram** (2 generators) — exact, no LP needed.

**(c) Reachable set & verdict.**
Reachable output set over `B` = union of per-cell parallelograms. Predicted class
`p` = argmax at the center. **Robust iff** `min over the union of (y_p − y_q) > 0`
for every other class `q`. With 2 classes this is `min(y_p − y_other)` over the
parallelogram vertices (a linear function on a polytope → attained at vertices).
Exact: sound **and** complete for this toy.

### 3.3 UI / layout

A responsive panel with these linked sub-views (canvas/SVG, no chart libs):
1. **Input view** — `[0,1]²` plane; draggable center `c`; ε slider → ε-box; the
   latency-cell grid overlaid; current cell highlighted.
2. **LIF traces** — membrane `Vₕ[t]` vs `t` for the hidden units, threshold line
   `θ`, spike-time markers, for the cell under the center (updates on drag).
3. **Output view** — output plane `(y₁, y₂)`; the union of per-cell parallelograms
   (the reachable set); the decision boundary `y_p = y_q`; verdict badge
   ✓ ROBUST / ✗ NOT ROBUST + the margin value.
4. **Caption** — one honesty line: faithful toy of the spike-star decomposition;
   latency cells = temporal pattern, parallelograms = affine propagation; exact
   for this toy; links to `spike_star.rst` for the full method.

### 3.4 Acceptance

- Dragging the input / changing ε updates all views < ~16 ms (a few cells).
- Verdict matches a brute-force check (dense sample of `B`, argmax per sample)
  in a JS unit test — no robust verdict where a sampled point flips class.
- Works offline (open the Sphinx-built HTML directly).

---

## 4. Interactive panel #2 — Results Browser

**Location:** `site/_static/results_viz/{app.js,style.css,data/results.json}`,
embedded in `site/results.rst`. AIxOPT-style per-case viewer over real data.

### 4.1 Data pipeline

`scripts/build_results_viz_data.py`:
- Reads `experiments/outputs/table1_uniform_k5_eps005_full_depth.json` →
  per dataset: `dataset`, `arch`, `summary{n, certified_count, not_robust_count,
  certified_pct, median_gap, median_time_s, median_cases, max_cases, conclusion}`,
  and `rows[]{sample_id, image_idx, label, pred, pixels, choice_counts, n_cases,
  gap, certified, runtime_s, skipped}`.
- Reads the SMT baseline summaries
  (`experiments/outputs/baselines/**/smt_baseline_summary.json`) → per method
  `{method, samples, resolved, certified, certified_pct, counterexample, timeout,
  median_runtime_s}` for the comparison table.
- Also records top-level `epsilon`, `k`, `seed`, and the source file paths.
- Emits compact `site/_static/results_viz/data/results.json`. **Copies only
  fields present; skips missing — never invents.** Re-runnable; the page notes
  the command (AIxOPT convention).
- Confirmed present: all 4 datasets (MNIST, Fashion-MNIST, CIFAR-10, GTSRB),
  20 rows each, with the fields above.

### 4.2 UI / layout

1. **Summary table** (top) — one row per dataset: arch, n, certified %,
   not-robust, median gap, median time, conclusion. `metric-table` class.
2. **SMT comparison table** — SNNV vs `banerjee_smt` / `seong_smt` / `seong_dcs`:
   resolved %, certified %, median runtime. (Whatever methods/files are present.)
3. **Per-case browser** — dataset tabs (MNIST / Fashion-MNIST / CIFAR-10 / GTSRB);
   inside, a sortable/filterable list of the 20 samples. Each case shows:
   label vs pred (✓/✗ on agreement), perturbed `pixels` and their `choice_counts`,
   `n_cases` (latency cells explored), `gap`, `certified` verdict, `runtime_s`.
   Deep-link `#<dataset>.<sample_id>` (AIxOPT convention).

### 4.3 Acceptance

- Every number on the page is present in `results.json`, which is a pure
  projection of the source JSONs (spot-checkable against them).
- Opening `results.html` offline renders all four dataset tabs and the tables.

---

## 5. Styling

- Port `AIxOPT/site/_static/custom.css` → `site/_static/custom.css`, swap the
  brand color to the indigo accent. Reuse `.hero-banner`, `.feature-grid`,
  `.feature-card`, `.hero-badge`, `.metric-table`, `.dr-heading`.
- Each panel owns its `style.css`; panel styles are namespaced under the panel's
  root `#id` to avoid leaking into furo / the other panel.

## 6. Out of scope (YAGNI)

- No autodoc/API page in v1 (can add `api.rst` later like AIxOPT).
- No live verification of the real MNIST/CIFAR models in-browser (results browser
  shows precomputed runs; the playground uses the toy network only).
- No server/backend; static site only.
- No new experiment runs; the site only reads existing `experiments/outputs/`.

## 7. Build & deploy

- `cd site && pip install -r requirements.txt && sphinx-build -b html . _build/html`
  (mirrors AIxOPT). Open `_build/html/index.html`.
- `scripts/build_results_viz_data.py` run once (and whenever results change)
  before building.
- Deployable as static HTML (GitHub Pages / any static host).

## 8. Honesty checklist (applied before "done")

- [ ] Playground labeled as an illustrative toy, distinct from paper models.
- [ ] Playground verdict validated against brute-force sampling.
- [ ] `results.json` is a pure projection of source JSONs; no added numbers.
- [ ] Results page cites the source run file + the regenerate command.
- [ ] No banned filler register in prose (per user style: concise, result-focused).
