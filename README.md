# Missing directions: code and stored results

Code and stored results for D. Chelidze, "Missing directions: how a single free decay keeps reduced models of forced nonlinear structures from inventing chaos," manuscript in preparation for *Nonlinear Dynamics* (2026).
Nonlinear Dynamics Laboratory, University of Rhode Island.
Archive DOI: [10.5281/zenodo.24237520](https://doi.org/10.5281/zenodo.24237520) (reserved; it is published when the paper is submitted). License: code MIT (`LICENSE`); stored data under `data/` and in `data.tar.gz` CC BY 4.0 (`LICENSE-DATA`). Citation: `CITATION.cff`.

## What the paper shows

Reduced models of forced nonlinear structures can invent chaos the full structure does not have. The paper tests one explanation: as the
forcing amplitude grows, the motion visits directions that the reduced model lacks, and a single simulated free decay already records
those directions. The difficulty is that the shape families identified along the decay, one family per resonance, overlap heavily, so
stacking them counts the same direction many times. Stacked orthonormal bases form a sum of projectors, so one singular value
decomposition merges them through a singular-value tolerance. The result is a 12-dimensional union basis, U12a. A five-history forced census of a 40-mass chain with one
grounded quadratic-cubic spring compares it with three bases of the same dimension: modal truncation (MT12), modal derivatives (MD12) and
proper orthogonal decomposition (POD12). The union basis reaches record agreement tau = 0.8117 with the full model, against 0.5040,
0.6984 and 0.6275 for the three comparison bases. It also gives 9 spurious aperiodic records (full model periodic, A >= 50), against 32, 38 and 23. On the period-one orbits it shares with the full model, U12a is as accurate as MT12 and MD12
(median displacement error 0.049 against 0.049 and 0.050), and POD12 is less accurate (0.13). Every number, table and figure of the paper is produced by this code from the model. There are no measured data.

## Layout

| path | contents |
|---|---|
| `src/paths.py` | the only place data and output locations are set (`DATA_ROOT`, `OUTPUT_ROOT`, `STUDY_ROOT`, `NCVD_PATH`) |
| `src/identification/` | basis construction from the accepted free decay (`build_ladder.py`: U9b-U12a and same-dimension MT/MD/POD; `angle_union.py`, `build_bundle.py`: alternative merges), the second-release stability check (`second_release.py`, `second_release_spans.py`, `build_variants.py`), the windowed CVD tracker (`sm_basis.py`) and the free-decay release of the chain (`s5_release.py`), and the linear limiting control (`limiting_controls.py` with `stable_union.py`) |
| `src/engine/` | the frozen census and continuation engine: Galerkin models, settle-and-classify census, pseudo-arclength continuation, seed addenda, event audit (`code/`) and its numerical core (`vendor/`, numba) |
| `src/census/` | census runners: rest-start ladder (`run_ladder.py`), second-release variants (`run_variants.py`), five-history P = 12 census (`run_census12.py`) |
| `src/continuation/` | continuation and event audit of the four P = 12 models (`drive12.py`) and event and coverage scoring (`score_events12.py`) |
| `src/scoring/` | census scoring with the protocol's rules (`score_census12.py`, `score_ladder.py`, `score_variants.py`) and optional diagnostics (`review_checks.py`: pairwise versus collective dependence in the union spectrum, nesting of the ladder bases, types of spurious records, velocity projection residuals) |
| `src/manuscript/` | figures (`plot_figures_U12.py`, `plot_portraits_U12.py`), the strobe-offset check of the portrait figure (`portrait_strobe_check.py`), the analytic-versus-finite-difference Jacobian check of the engine (`check_jacobian_P12.py`), and the LaTeX macros and tables of every quoted number (`export_results_U12.py`, `export_events_U12.py`) |
| `tools/` | `check_reproduction.py` (quick check), `verify_manifest.py` (data checksums) |
| `data/` | small stored inputs and results, in git; the large records are unpacked here from the Zenodo tarball |

## Data: what is in git and what is on Zenodo

Git holds the small files: the identified shapes and candidate diagnostics, the accepted free-decay record (`freedecay/rin_S5.npz`), the
second release (`release_s0.03162.npz`), all bases, the protocol with its SHA-256 and addenda, the basis-rule declaration, and every scored result
(`*_scores.json`, `second_release*.json`, `review_checks.json`). The Zenodo record (10.5281/zenodo.24237520) adds `data.tar.gz`, which holds the census, continuation and
event-audit records of the full model and the four P = 12 models (`study/results/`), the ladder and variant rest-start records
(`ladder_rest/`, `variant_rest/`), and the full-model census and continuation used for release energy and continuation seeds
(`freedecay/census_scored_amp.pkl`, `freedecay/cont_scored_amp.pkl`). Unpack it in the repository root:

```
tar -xzf data.tar.gz          # creates/extends data/
python tools/verify_manifest.py   # checks every file in MANIFEST.sha256
```

## Setup

Python 3.11 or 3.12 with `pip install -r requirements.txt`. The NCVD toolbox (Chelidze, Li and Stein, version 1.1.2,
doi:10.5281/zenodo.24046838; the study ran 1.1.1, whose defaults are identical) is needed by the second-release scripts only: install it, or
set `NCVD_PATH` to its `python/` folder. Figures use real LaTeX if `latex` is on the path and fall back to mathtext otherwise.

## Reproducing the results

Scripts write to `OUTPUT_ROOT` (default `./output`) with the same layout as `data/`, so the stored results are never overwritten. Times below are
single-process wall times measured on a 10-core Apple laptop; census and continuation times are taken from the stored records and logs.

| stage | command | time |
|---|---|---|
| quick check | `python tools/check_reproduction.py` | < 1 min |
| bases | `python src/identification/build_ladder.py` (also `angle_union.py`, `build_bundle.py`) | < 1 s |
| second release | `python src/identification/second_release.py`, `second_release_spans.py`, `build_variants.py` | 5 s each |
| census scoring | `python src/scoring/score_census12.py`, `score_ladder.py`, `score_variants.py` | 1-5 s each |
| event scoring | `python src/continuation/score_events12.py` | 2 s |
| macros, tables | `python src/manuscript/export_results_U12.py`, `export_events_U12.py` (after the figure step, which writes `portraits_types.json`) | 1 s each |
| figures | `python src/manuscript/plot_portraits_U12.py`, then `portrait_strobe_check.py` (writes `portraits_macros.tex`), then `plot_figures_U12.py` | 10-30 s, 1 s, 10-30 s |
| Jacobian check | `python src/manuscript/check_jacobian_P12.py` (any time after the data are in place; writes `jacobian_macros.tex`) | about 1 min |
| linear control | `python src/identification/limiting_controls.py` (needs NCVD) | 1 s |
| diagnostics (optional) | `python src/scoring/review_checks.py` | 1 s |
| ladder census | `python src/census/run_ladder.py --workers 3` | 1.1 CPU-h (816 records) |
| variant census | `python src/census/run_variants.py --workers 3` | 2.6 CPU-h (306 records) |
| P = 12 census | `python src/census/run_census12.py` | 2.5 CPU-h (1020 records, 3 workers) |
| continuation, audit | `STUDY_ROOT=<work copy> python src/continuation/drive12.py` | 5.6 h wall on 4 workers (MD12 dominates; U12a 36 min, MT12 and POD12 10 min) |

`plot_portraits_U12.py` and `portrait_strobe_check.py` re-integrate short orbit segments (a few forcing periods) from stored end states; `check_jacobian_P12.py` integrates one forcing period per state for the monodromy comparison. Every other figure and macro script reads stored results only.

The quick check rebuilds every ladder basis (projector difference to the stored bases: 0) and rescores the stored five-history census,
reproducing tau = 0.8117, 0.6984, 0.6275, 0.5040 for U12a, MD12, POD12, MT12. The census and continuation scripts resume from records
already present. The engine reads and writes inside `STUDY_ROOT` (default `data/study`). To recompute the continuation from scratch, copy
`data/study` without `results/continuation` and `results/event_audit` to a work folder and set `STUDY_ROOT` to it. The full-model reference
census and continuation in `study/results/*/FULL` were produced by the same engine (`engine.census_task`, `continuation.unit_continuation`
and the seed addenda). Every launcher waits until the one-minute load average is below 12.

`score_ladder.py` and `score_census12.py` also print calibration rows for earlier 11- and 15-dimensional census units. Those records are not part of
this archive, so the rows appear only if the unit folders are present under `study/results/census/`. No result of the paper uses them.
