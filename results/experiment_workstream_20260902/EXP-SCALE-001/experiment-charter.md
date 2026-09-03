# EXP-SCALE-001: Corrected Large-Sample Scalability Campaign

Status: frozen before treatment execution.

## Evidence boundary

- Repository revision: `5407e447b83f34feb075b517e02e1f2dcf4e826b`.
- Runner SHA-256: `bdb9e4c082535a7325f8df0107288c72c69a9dfc14899a1697af4540b2de28db`.
- Canonical verifier SHA-256: `9bf8543975306daba84c65374c776074ed8ee79d89fe1c1a9c9470d9a6fd049c`.
- Adaptive worker SHA-256: `158fa0cd3c77bbb3ca196584219bfdd47889fdfeaa6092fa233868442fcb7f08`.
- MNIST checkpoint SHA-256: `387db267dd9debefc517a640e4ae2b049f674d36a1720d6f029e422d4fbcb86f`.
- `EXP-QTZ-001` is the completed quantizer control. `EXP-PILOT-001` is the
  completed corrected same-instance pilot. Pre-fix frontier artifacts are
  retained as historical controls and are not pooled with this campaign.

## Frozen hypotheses

H1, outcome agreement: on every jointly resolved query, corrected Adaptive,
Full-depth enumeration, and direct cell search (DCS) agree on certified (`C`)
versus not robust (`NR`). One disagreement falsifies H1.

H2, bounded scalability: under matched resources, corrected Adaptive has a
higher resolved fraction than Full-depth and DCS in the two hard strata
`19D+1L, epsilon=0.20` and `17D+3L, epsilon=0.10`. H2 is supported only when
the image-clustered 95% interval for the paired resolved-fraction difference
excludes zero at both the 60-second screen and the 600-second confirmation.

The `17D+3L, epsilon=0.05` stratum is a crossover control. It may favor exact
enumeration and is not required to support H2.

## Frozen query frame

- Dataset/model: MNIST test set and the bound checkpoint above.
- Images: first 200 clean-correct test images found while scanning indices
  `[0, 10000)`. This is a deterministic fixed set, not a population sample.
- Pixel seeds: `0,1,2,3,4`.
- Random pixel selection seed state:
  `[pixel_seed, image_idx, n_dark, n_light]`.
- Three strata:
  - `19D+1L`, `epsilon=0.20`, `k=20`;
  - `17D+3L`, `epsilon=0.05`, `k=20`;
  - `17D+3L`, `epsilon=0.10`, `k=20`.
- Adaptive treatment size: 200 images x 5 pixel seeds x 3 strata = 3,000
  queries.

## Paired baseline schedule

1. Screen: Full-depth and DCS on all 200 images at pixel seed 0 in every
   stratum, with a 60-second cap per method/query.
2. Confirmation: Full-depth and DCS on 50 images per stratum at pixel seed 0,
   with a 600-second cap. Before observing screen outcomes, choose the 50 by
   sorting the frozen image indices on SHA-256 of
   `"EXP-SCALE-001|<stratum>|<image_idx>"` and taking the first 50.
3. Adaptive uses a 600-second cap per query, maximum split depth 6, and four
   inner workers. Three stratum processes may run concurrently.

The 60-second and 600-second results are separate estimands. They are never
pooled into one runtime distribution.

## Outcome and statistics contract

- `C`: a sound whole-domain certificate or exhaustive corrected enumeration.
- `NR`: a production-float32 replayable witness with nonpositive true-class
  margin.
- `U`: bounded execution ends without a certificate or witness.
- `timeout`: the internal or external time limit is reached.
- `error`: execution or artifact failure.

Timeout and error remain unresolved. Runtime ratios use only jointly resolved
queries with the same outcome. Primary intervals resample the 200 image
clusters; the five pixel seeds are repeated measurements inside each image and
do not increase the independent sample count. Report per-seed sensitivity and
the distribution of feasible latency-cell counts. Do not attach a population
confidence interval to the deterministic first-clean-correct image frame.

## Execution and acceptance

- Environment: local macOS arm64, Python 3.13.7, PyTorch 2.8.0, NumPy 2.3.3,
  HiGHS 1.14.0, 12 logical CPUs, 32 GiB RAM.
- Every shard writes atomically to a distinct path and is resumable.
- Preserve commands, stdout/stderr, exit status, timing, environment, query
  manifests, results, analysis, validation, and SHA-256 manifest.
- Acceptance requires 3,000 unique Adaptive query keys, exact baseline query
  counts, no duplicate keys, complete outcome vocabulary, source-hash replay,
  and independent validation.
- Stop only for host safety, corrupt provenance, or a semantic disagreement.
  Preserve partial and negative results. Do not edit the manuscript.
