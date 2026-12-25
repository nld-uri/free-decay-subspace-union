# Missing directions: code and stored results

Code and stored results for D. Chelidze, "Missing directions: spurious chaos in reduced models of forced structures with a local nonlinearity," manuscript prepared for *Journal of Sound and Vibration* (2026).
Nonlinear Dynamics Laboratory, University of Rhode Island.
Archive DOI: [10.5281/zenodo.24237520](https://doi.org/10.5281/zenodo.24237520) (reserved, not yet published; the link resolves once the record is published).
License: code MIT (`LICENSE`); stored data under `data/`, in `data.tar.gz` and in `data_directions_ssm.tar.gz` CC BY 4.0 (`LICENSE-DATA`). Citation: `CITATION.cff`.

## What the paper shows

Reduced-order models of strongly forced nonlinear structures can respond chaotically where the structure itself is periodic.
On a forty-mass chain with one quadratic-cubic spring at mass 29, six standard twelve-coordinate bases do this in 23 to 55 of
the 85 strongly forced records (A >= 50) in which the chain is periodic. These bases come from modal truncation, the
static modal derivative, POD, SOD, Craig-Bampton reduction and static augmentation of both inputs. At 2.05 w1, the most accurate of them on matched
period-one records invents the most chaos; this does not carry over to the other two frequencies.

The paper tests one explanation, for structures with one local nonlinearity: these bases cannot represent the structure's response to its own nonlinear force. That force
always acts in one direction, g = e_29, so the response to it is the one-parameter family (K - lambda I)^-1 g. The family runs
from the static shape K^-1 g, through the modes of the chain pinned at the spring (reached at the antiresonances), to g and Kg
at the fast end.

- **Test 1.** Adding the three shapes K^-1 g, g and Kg to nine linear modes (M9F3) gives agreement tau = 0.913, leaves 5
  spurious aperiodic records (at 1 of 17 amplitudes), keeps 11 of the 12 real ones, and matches 90 of 94 full-model bifurcation candidates.
  At 1.03 w3 it keeps 25 of the 35 real chaotic records, fewer than MD12 (34).
- **Test 2.** A free decay of the stiffening chain, released in modes chosen from the forced census (target-informed), runs from the pinned limit toward the free one. Windowed characteristic value
  decomposition with a merge returns the union of the two modal sets without knowledge of the spring location (U12a, using linear modes only as tracking references). On noise-free data it ties the basis built from free
  and pinned modes (FP12) and lies 0.07 to 0.10 below M9F3; its agreement degrades from 140 dB signal-to-noise ratio, and it fails at 100 dB.
  On the membrane the decay-built basis is not better than POD12 or FP12. POD and SOD of the same record discard the spring direction,
  because almost nothing moves there.
- **The twist.** The shapes that decide the response type carry about a thousandth of the motion, so a basis can fit the
  response and still mistake its type.
- **Test 3.** Of the 275 spurious aperiodic states of ten bases, all return to a periodic response when restarted in the full chain.
  Removing the shapes from a basis brings the failure back; random directions, or the shapes computed for the mirror mass, added to linear
  modes do not prevent it. Random directions added to POD modes lower the count but lose every real chaotic record. The three-shape
  basis beats the standard bases at 12 to 16 coordinates (16 is the largest size tested), not at 9 to 11.
- **Membrane.** The count of a basis there depends on the arbitrary choice within a pair of equal-frequency modes, and at a second
  forcing frequency the shapes give no advantage.
- **Spectral submanifolds.** Models computed with SSMTool 2.6 are compared by the same rules (`ssm_comparator`).

Tables, figures, and the macros that print results in the paper and its supplement are produced by this code from the model;
there are no measured data. A few run settings and rounded bounds are typed in the text. The stored records let every table, macro and figure be regenerated without integration. The census and continuation
can be recomputed with the archived engine.

## Basis names

| paper name | stored unit | contents | built by | continued |
|---|---|---|---|---|
| M9F3 | `KRY12b` | linear modes 1-9 + K^-1 g, g, Kg | `comparators_apriori/build_apriori.py` | yes |
| M10F2 | `KRY12a` | linear modes 1-10 + K^-1 g, g | `comparators_apriori/build_apriori.py` | yes |
| M10U2 | `SHB12` | linear modes 1-10 + e_21, e_29 | `comparators_apriori/build_apriori.py` | no |
| M10S2 | `MC12` | linear modes 1-10 + K^-1 g, K^-1 b | `comparators_apriori/build_apriori2.py` | yes |
| CB12 | `CB12` | K^-1 g + pinned-chain modes 1-11 (Craig-Bampton) | `comparators_apriori/build_apriori3.py` | yes |
| FP12 | `LP12` | linear modes 1-6 + pinned-chain modes 1-6 | `comparators_apriori/build_apriori3.py` | yes |
| U12a | `U12a` | union basis from one free decay | `identification/build_ladder.py` | yes |
| MD12 | `MD12` | linear modes 1-11 + K^-1 g (static modal derivative) | stored with the ladder bases | yes |
| MT12 | `MT12` | linear modes 1-12 | stored with the ladder bases | yes |
| POD12 | `POD12` | leading POD modes of the decay record | stored with the ladder bases | yes |
| SOD12 | `SOD12` | twelve smoothest SOD modes of the decay record | `comparators_sod/build_sod.py` | yes |
| exchange bases | `MDu84`, `MDu40`, `Um84`, `Um40` | MD12 or U12a with one of their two differing directions exchanged | `comparators_sod/build_hybrids.py` | `MDu84`, `MDu40` |
| two- and three-shape ladders | `KRa9`-`KRa11`, `KRb9`-`KRb11` | modes 1 to P-2 + K^-1 g, g; modes 1 to P-3 + K^-1 g, g, Kg | `comparators_apriori/build_apriori2.py` | no |

The full model is `FULL`. The three forcing frequencies are 2.05 w1 (primary; `census`), 1.03 w3 (`transfer/w3`) and
1.03 w2 (`transfer/w2`). The last column marks the bases whose period-one branches were continued at the primary
frequency, with stability and an audit of every bifurcation candidate.

## Layout

| path | contents |
|---|---|
| `src/paths.py` | the only place where data and output locations are set (`DATA_ROOT`, `OUTPUT_ROOT`, `STUDY_ROOT`, `NCVD_PATH`) |
| `src/engine/` | the frozen census and continuation engine: Galerkin models, settle-and-classify census, pseudo-arclength continuation, seed addenda and event audit (`code/`), with its numba core (`vendor/`) |
| `src/identification/` | the windowed CVD tracker (`sm_basis.py`), the free-decay release (`s5_release.py`), the union and ladder bases (`build_ladder.py`), alternative merges (`angle_union.py`, `build_bundle.py`), repeated identification (`second_release.py`, `second_release_spans.py`, `build_variants.py`) and the linear limiting control (`limiting_controls.py`, `stable_union.py`) |
| `src/census/` | census runners for the ladder (`run_ladder.py`), the repeated identifications (`run_variants.py`) and the five-history P = 12 census of U12a, MT12, MD12 and POD12 (`run_census12.py`) |
| `src/continuation/` | continuation and event audit of U12a, MT12, MD12 and POD12 (`drive12.py`) and their event scoring (`score_events12.py`) |
| `src/scoring/` | census scoring with the study rules (`score_census12.py`, `score_ladder.py`, `score_variants.py`) and optional diagnostics (`review_checks.py`) |
| `src/comparators_sod/` | SOD bases (`build_sod.py`) and exchange bases (`build_hybrids.py`); their census (`run_new_units.py`); the frequency-selection probe of the full model (`probe_full.py`); the census at the two further frequencies (`run_transfer.py`); scoring (`score_new_units.py`, `score_transfer.py`, `response_class_breakdown.py`, `stability_compare.py`); continuation of SOD12 and the exchange bases (`setup_shadow.py`, `drive_swaps.py`) |
| `src/comparators_apriori/` | bases built from the model (`build_apriori.py`, `build_apriori2.py`, `build_apriori3.py`); their census at the three frequencies (`run_apriori*.py`); scoring (`score_apriori.py`, `score_apriori_transfer.py`, `score_apriori_ladder.py`); leverage map (`locate_nonlinearity.py`), share of the motion carried by the shapes (`motion_share.py`), force representation over all bases (`force_representation.py`); continuation of M9F3 and M10F2 (`setup_shadow_apriori.py`, `drive_apriori.py`) and of FP12, CB12 and M10S2 (`setup_shadow_apriori2.py`, `drive_apriori2.py`) |
| `src/distributed_probe/` | the distributed-nonlinearity probe cited under Limitations (`dist_systems.py`, `probe_step1.py`, `probe_score.py`; `probe_step2.py` and `probe_step3.py` are the later steps, which its stopping rule did not reach) |
| `src/stage1_mechanisms/` | Balanced-realization, noise, and stability checks on the 40-DOF chain: balanced realizations (`run_1a_balanced_realization.py`), noise floor and census-independent releases (`run_1b_noise_and_blind.py`), exact multi-branch Floquet stability audit (`run_1c_exact_continuation.py`), and `plot_stage1_summary.py` |
| `src/stage2_membrane/` | Second-structure (membrane) benchmark (`membrane_common.py`, `run_membrane_benchmark.py`, `calibrate_membrane.py`, `plot_stage2_second_structure.py`) and clamped--clamped FE Euler--Bernoulli beam control (`beam_common.py`, `calibrate_fe_beam.py`, `calibrate_fe_beam_modal.py`) |
| `src/direction_tests/` | `rerun_records.py` recomputes stored records of the direction tests with the archived engine. `as_run/` holds the scripts of 7-8 December 2026 as they were run, with machine paths and work notes in comments removed; they expect the original workspace (`STUDY_WORKSPACE`, `STAGE2_DIR`, `engine_copy/`) and are kept as a record of the method, not as launchers. `validation/` holds the scripts of the 25 December check (recount, rebuilt bases, fixed-step RK4 rerun), also as run |
| `src/ssm_comparator/` | spectral-submanifold models: `build_ssm.m` (needs MATLAB and SSMTool 2.6, doi:10.5281/zenodo.13909795, not included), `ssm_model.py`, `ssm_census.py`, `run_tasks.py`, scoring (`score_gko_v2.py`, `summarize_gko_v2.py`) and diagnostics |
| `src/manuscript/` | macro, table and figure generators (`export_*.py`, `export_stage12_U12.py`, `plot_*.py`, `plot_stage12_U12.py`, `portrait_strobe_check.py`, `check_jacobian_P12.py`), the identity checks (`check_kb_identity.py`, `check_family_members.py`), the TikZ sources of the chain and membrane schematics (`chain_schematic.tex`, `membrane_schematic.tex`), and a reference-ordering tool for the manuscript source (`order_references.py`) |
| `tools/` | `check_reproduction.py` (headline numbers from the stored records), `verify_manifest.py` (data checksums) |
| `data/` | small stored inputs and results, in git; the large records are unpacked here from the Zenodo tarball |

The study scripts keep the relative paths of the folders in which they were written (for example
`bundle_svd_check_2026-11-12/ladder_bases.npz` or `sod_comparator_2026-11-15/census`). `src/paths.py` maps those names to
`data/`, and sends every write to `OUTPUT_ROOT`.

## Data: what is in git and what is on Zenodo

Git holds the small files (`MANIFEST.sha256`, column 2 = `git`). These are:

- the identified shapes and the accepted free-decay record (`freedecay/rin_S5.npz`);
- every basis (`ladder_bases.npz`, `variant_bases.npz`, `sod_comparator/sod_bases.npz`, `sod_comparator/hybrid_bases.npz`,
  `apriori_comparator/apriori_bases*.npz`);
- the protocols and declarations with their SHA-256;
- every score and information file that the export scripts read (`*_scores.json`, `events12_scores.json`,
  `apriori_info*.json`, `transfer_protocol.json`, `response_class_breakdown.json`, `stability_compare.json`,
  `locate_nonlinearity.json`, `motion_share.json`, `force_representation.json`, `probe_FPU.json`, `probe_FND.json`);
- `data/stage1_mechanisms/`: JSON results (`results_1a_br12.json`, `results_1b_noise_blind.json`, `results_1c_*.json`), bases (`*.npz`), and `STAGE1_SUMMARY.md`;
- `data/stage2_membrane/`: 2D Q1 FE membrane and beam probe JSONs (`results_stage2.json`, `results_stage2_g_aligned_diagnostic.json`, `calibration_*.json`, `membrane_protocol.*`), bases (`*.npz`), and `STAGE2_SUMMARY.md`;
- the small configuration files of the continuation work trees (`*/shadow_*/`).

The Zenodo record (10.5281/zenodo.24237520) adds `data.tar.gz` (column 2 = `zenodo`) with the large records:

- the five-history census of the full model and of every P = 12 basis at the primary frequency (`study/results/census`,
  `sod_comparator/census`, `apriori_comparator/census`);
- the census at 1.03 w3 and 1.03 w2 of the full model and every basis (`sod_comparator/transfer`,
  `apriori_comparator/transfer`);
- the rest-start records of the ladders and repeated identifications (`ladder_rest`, `variant_rest`);
- the continuation traces and event audits (`study/results`, `sod_comparator/shadow_swaps/results`,
  `apriori_comparator/shadow_apriori/results`);
- the frequency-selection probe (`sod_comparator/probe`) and the distributed-nonlinearity probe (`distributed_probe/census`);
- the full-model census used for the release energy and continuation seeds (`freedecay/*.pkl`);
- the balanced-realization census (`stage1_mechanisms/census_1a`) and the 2D membrane census (`stage2_membrane/census_M1`, `stage2_membrane/census_M2`).

New in version 1.1.0:

- `data/direction_tests/` (git): bases, per-record tables and plan files (with their hashes, unedited) of the direction tests (`g_knockout`, `leverage_placebo`), the size
  comparison (`p_sweep`), the lifted states and doubled durations (`lift_and_duration`), and the membrane rotations, sizes and second frequency
  (`membrane_rotation`, `p_rule`), and the results of the check of 25 December (`validation`). The hash lists also name work notes that are not included;
- `data/ssm_comparator/` (git): model coefficients (`models/*.mat`), scores and the plan;
- `data_directions_ssm.tar.gz` (column 2 = `zenodo2`): the raw records of both, unpacked to `data/direction_tests/raw/` and
  `data/ssm_comparator/census/`. No table or macro needs it.

Unpack both in the repository root and check them:

```
tar -xzf data.tar.gz              # extends data/
tar -xzf data_directions_ssm.tar.gz
python tools/verify_manifest.py   # checks every file in MANIFEST.sha256
```

## Setup

Python 3.11 or 3.12 with `pip install -r requirements.txt`. The NCVD toolbox (Chelidze, Li and Stein, version 1.1.2,
doi:10.5281/zenodo.24046838; the study ran 1.1.1, whose defaults are identical) is needed only by the identification scripts and
`distributed_probe/probe_step2.py`. Install it, or set `NCVD_PATH` to its `python/` folder. Figures use real LaTeX when `latex`
is on the path, and the chain schematic needs `pdflatex` with TikZ.

## Reproducing the results

Scripts write to `OUTPUT_ROOT` (default `./output`) with the same layout as `data/`, so the stored results are never overwritten.
Times are single-process wall times measured on a 10-core Apple laptop. Census and continuation times are sums of the
per-record times stored in the records, or come from the run logs. Every launcher waits until the one-minute load average is
below 12.

| stage | command | time |
|---|---|---|
| quick check | `python tools/check_reproduction.py` | 6 s |
| macros and tables | `python src/manuscript/export_results_U12.py`, then `export_events_U12.py`, `export_swaps_U12.py`, `export_transfer_U12.py`, `export_arc_U12.py`, `export_stage12_U12.py`, `export_part1_counts_U12.py`, `export_ssm_U12.py`, `export_directions_U12.py`, in this order | 1 s each |
| recompute direction-test records | `python src/direction_tests/rerun_records.py` | 20 s |
| recompute SSM records | `python src/ssm_comparator/run_tasks.py UNIT:HISTORY:J1-J2` | varies |
| portraits and Jacobian check | `python src/manuscript/plot_portraits_U12.py`, then `portrait_strobe_check.py`, `check_jacobian_P12.py` | 2-30 s, 1 s, 10 s |
| figures | `python src/manuscript/plot_figures_U12.py`, `plot_arc_U12.py`, `plot_stage12_U12.py`; `pdflatex src/manuscript/chain_schematic.tex` and `membrane_schematic.tex` | 30 s, 25 s, 5 s, 2 s each |
| identity checks | `python src/manuscript/check_kb_identity.py`, `check_family_members.py` | < 1 s |
| bases | `python src/identification/build_ladder.py`, `src/comparators_sod/build_sod.py`, `build_hybrids.py`, `src/comparators_apriori/build_apriori.py`, `build_apriori2.py`, `build_apriori3.py` | 1 s each |
| scores from records | `python src/scoring/score_census12.py`, `src/comparators_sod/score_new_units.py`, `score_transfer.py`, `response_class_breakdown.py`, `stability_compare.py`, `src/comparators_apriori/score_apriori.py`, `score_apriori_transfer.py`, `score_apriori_ladder.py`, `src/continuation/score_events12.py` | 1-5 s each |
| leverage, motion share, force representation | `python src/comparators_apriori/locate_nonlinearity.py`, `motion_share.py`, `force_representation.py` | 1-2 s each |
| distributed probe scores | `python src/distributed_probe/probe_score.py FPU` (and `FND`) | 1 s |
| repeated identification | `python src/identification/second_release.py`, `second_release_spans.py`, `build_variants.py` (needs NCVD) | 5 s each |
| census, P = 12 (U12a, MT12, MD12, POD12) | `python src/census/run_census12.py` | 2.5 CPU-h |
| census, SOD and exchange bases | `python src/comparators_sod/run_new_units.py` | 2.2 CPU-h |
| census, bases from the model | `python src/comparators_apriori/run_apriori.py`, `run_apriori2.py`, `run_apriori2_mc.py`, `run_apriori3.py` | 3.2 CPU-h |
| census at 1.03 w3 and 1.03 w2 | `python src/comparators_sod/run_transfer.py`; `src/comparators_apriori/run_apriori_transfer.py`, `run_apriori2_mc_transfer.py`, `run_apriori3_transfer.py` | 12.7 and 9.1 CPU-h |
| rest-start ladders | `python src/census/run_ladder.py`, `run_variants.py` | 1.1 and 2.6 CPU-h |
| continuation, U12a, MT12, MD12, POD12 | `STUDY_ROOT=<copy of data/study> python src/continuation/drive12.py` | 5.6 h wall on 4 workers |
| continuation, SOD12 and exchange bases | `python src/comparators_sod/setup_shadow.py`, then `drive_swaps.py` | 1.7 h wall on 2 workers |
| continuation, M9F3 and M10F2 | `python src/comparators_apriori/setup_shadow_apriori.py`, then `drive_apriori.py` | 0.5 h wall on 2 workers |
| continuation, FP12, CB12 and M10S2 | after `setup_shadow_apriori.py`: `python src/comparators_apriori/setup_shadow_apriori2.py`, then `drive_apriori2.py` | 0.3 h wall on 3 workers |
| distributed probe census | `python src/distributed_probe/probe_step1.py FPU` (and `FND`) | 8.8 CPU-h for both |

`tools/check_reproduction.py` does the following:

- rebuilds the ladder bases;
- rescores the stored census and transfer records with the engine's rules and recomputes tau and the spurious aperiodic counts
  of M9F3, M10F2, FP12, U12a, MD12, M10S2 and CB12 at the three frequencies;
- recomputes the event-candidate matching of M9F3, FP12, CB12 and M10S2 from their stored continuations and audits, and
  the fraction of the amplitude grid on which each agrees with the full model on the existence of a stable period-one
  response;
- recomputes the leverage of mass 29 for U12a, MD12, MT12, POD12, SOD12, FP12 and CB12;
- runs the Kumar-Burton and family-member identity checks;
- compares every value with the macro that `export_arc_U12.py` writes from the stored score files.

Three scripts integrate short segments: `plot_portraits_U12.py` and `portrait_strobe_check.py` re-integrate a few forcing
periods from stored end states, and `check_jacobian_P12.py` integrates single forcing periods for its monodromy comparison. The
other figure and macro scripts read stored results only. The census and continuation runners resume from records already
present under `OUTPUT_ROOT`. The engine reads and writes inside `STUDY_ROOT`. To recompute a continuation, build the work tree
with the matching setup script, or copy `data/study` without `results/continuation` and `results/event_audit` for `drive12.py`.

## Which script produces which table and figure

| item | file | produced by |
|---|---|---|
| Fig. 1 (the failure) | `arc_failure.pdf` | `plot_arc_U12.py` |
| Fig. 2 (the chain) | `chain_schematic.pdf` | `chain_schematic.tex` |
| Fig. 3 (the three shapes) | `arc_shapes.pdf` | `plot_arc_U12.py` |
| Table 1 (census at the primary frequency) | `tables/arc_census.tex` | `export_arc_U12.py` |
| Fig. 4 (Test 1) | `arc_test1.pdf` | `plot_arc_U12.py` |
| Table 2 (two- and three-shape ladders) | `tables/arc_ladder.tex` | `export_arc_U12.py` |
| Fig. 5 (decay record and leverage) | `arc_leverage.pdf` | `plot_arc_U12.py` |
| Fig. 6 (Test 2) | `arc_test2.pdf` | `plot_arc_U12.py` |
| Table 3 (tests of directions) | `tables/directions.tex` | `export_directions_U12.py` |
| Table 4 (size comparison) | `tables/size_sweep.tex` | `export_directions_U12.py` |
| Table 5 (event-candidate matching) | `tables/events.tex` | `export_events_U12.py` |
| Fig. 7 (Floquet multipliers of MD12, U12a, M9F3) | `arc_bifurcations.pdf` | `plot_arc_U12.py` |
| Table 6 (three frequencies) | `tables/arc_freq.tex` | `export_arc_U12.py` |
| Fig. 8 (three frequencies) | `arc_frequencies.pdf` | `plot_arc_U12.py` |
| Table 7 (balanced-realization checks) | `tables/br12_census.tex` | `export_stage12_U12.py` |
| Fig. 9 (mechanistic checks) | `arc_stage1_mechanisms.pdf` | `plot_stage12_U12.py` |
| Fig. 10 (the membrane) | `membrane_schematic.pdf` | `membrane_schematic.tex` |
| Table 8 (stable-P1 agreement at the two further frequencies) | `tables/partb_stability.tex` | `export_part1_counts_U12.py` |
| Table 9 (SSM models) | `tables/ssm_census.tex` | `export_ssm_U12.py` |
| Table 10 (2D membrane census) | `tables/stage2_census.tex` | `export_stage12_U12.py` |
| Tables A.1 and A.2 (notation) | typed in the manuscript | none |
| Fig. 11 (2D membrane results) | `arc_stage2_structure.pdf` | `plot_stage12_U12.py` |
| supplement figures | `system_and_workflow.pdf`, `singular_values.pdf`, `census_P12.pdf`, `period_one_errors.pdf`, `ladder_tau.pdf`, `second_release.pdf`, `continued_stability.pdf` | `plot_figures_U12.py` |
| supplement, attractor portraits | `portraits.pdf` | `plot_portraits_U12.py` |
| supplement tables | `tables/tolerances.tex`, `families.tex`, `angles.tex`, `census.tex`, `comparisons.tex`, `classes.tex`, `ladder_full.tex`, `second_release.tex` | `export_results_U12.py` |
| supplement tables | `tables/pinned_residuals.tex`, `force_representation.tex` | `export_arc_U12.py` |
| supplement tables | `tables/swaps.tex` | `export_swaps_U12.py` |
| supplement tables | `tables/transfer_probe.tex`, `transfer_hist.tex` | `export_transfer_U12.py` |
| supplement Tables S14-S16 | `tables/membrane_rotation.tex`, `membrane_sizes.tex`, `membrane_heldout.tex` | `export_directions_U12.py` |
| numbers in the text (version 1.1.0) | `directions_macros.tex`, `ssm_macros.tex` | `export_directions_U12.py`, `export_ssm_U12.py` |
| numbers in the text | `results_macros.tex`, `events_macros.tex`, `swaps_macros.tex`, `transfer_macros.tex`, `arc_macros.tex`, `stage12_macros.tex`, `part1_macros.tex`, `portraits_macros.tex`, `jacobian_macros.tex` | `export_results_U12.py`, `export_events_U12.py`, `export_swaps_U12.py`, `export_transfer_U12.py`, `export_arc_U12.py`, `export_stage12_U12.py`, `export_part1_counts_U12.py`, `portrait_strobe_check.py`, `check_jacobian_P12.py` |

All of these are written to `OUTPUT_ROOT/manuscript/`.

The stored results were computed with NumPy built on OpenBLAS. With Apple Accelerate the regenerated tables and macros are the same except
`\JacobianNormErr`, a roundoff-level check value (1.1e-9 instead of 6.1e-10).
