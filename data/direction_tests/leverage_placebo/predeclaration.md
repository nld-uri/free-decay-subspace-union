# Track 7: leverage-matched placebo for the g family — predeclaration

Written 8 Dec 2026, about 04:45 UTC (7 Dec, 23:45 EST), after the advisor consultation (`advisor.md`) and before any production census record of the bases below was computed. Requested by David on 8 Dec 2026 ("run the leverage-matched placebo"). It closes the gap left by track 2 (`../g_knockout/RESULTS.md`, point 6 and "What was not done"). A change after this file's SHA-256 is recorded goes into an addendum, never an edit.

## 1. Question and what can be tested

Track 2 showed, on the chain at 2.05 w1 and P = 12, that bases holding the family F = {K^-1 g, g, K g} (g = e_29, the direction of the nonlinear spring force) have few spurious aperiodic records, and that the mirror family and random directions in the same slots do not. Every g-holder had lev29 = |Q^T e_29|^2 = 1; every placebo had lev29 between 0.05 and 0.81. Because g = e_29, "holding g" and "lev29 = 1" are the same statement, so the open question is:

> Is lev29 = 1 (the spring station has its own coordinate, i.e. g in the span) **sufficient** for the family's effect, or is the rest of the family (K^-1 g, K g) also needed?

What cannot be tested: "the family carries the effect without leverage". No basis can hold a family member exactly at low leverage: holding K g forces lev29 >= 0.671 for any basis (cos^2(K g, e_29)); on linear modes 1-9, adding K^-1 g gives lev29 0.778, adding K g 0.885, adding both 0.990. The family's new content beyond modes 1-9 is mostly the leverage residual r = (I - P_B) e_29 (cos^2 with r: 0.705 for K^-1 g, 0.848 for K g). The brief's arm L3 ("family without exact leverage") therefore becomes a leverage-matched **low** placebo that holds no family member; it is not a test of the family. The outcome "family" in the brief is reported as untestable.

## 2. Protocol (unchanged from track 2)

- System, forcing, census settings, histories, scorer and spurious count exactly as track 2 (`../g_knockout/predeclaration.md`, section 2): 40-mass chain, spring at mass 29, forcing at mass 21, Omega = 2.05 w1; 51 amplitudes x 5 histories = 255 records per basis; frozen engine (`fix_exploration_2026-11-10/full_revised_study/`, all 17 files byte-identical to the tree, SHA-256 in `engine_sha256.csv` = track 2's list, re-verified in this workspace) and frozen scorer `score_numeric.py` (SHA-256 a22a785f...) through `score_lev.py`, a byte-identical copy of track 2's `score_gko_v2.py`. Galerkin projection `gatecore.galerkin_rom` (re-orthonormalizes by QR).
- Runner `run_lev_census.py` = track 2's `run_gko_census_v2.py` with one change, the basis file (`lev_bases.npz`).
- Engine check (run before this declaration, not a test result): rest records j = 38, 41, 46 of the stored M9F3 census recomputed with this copy give the stored types (P2, CH, CH) and final strobe states equal to the stored ones with maximum absolute difference 0.0 (`repro_check_M9F3_rest.csv`).
- Compute: up to 8 single-threaded workers (OMP/MKL/OPENBLAS/VECLIB/NUMBA = 1); a task starts only when the 1-minute load is <= 14 and the 5-minute load is <= 20.
- Order of computation (fixed; unrun bases are listed as not done): FG_A3, FKg_A3, L1_A3_R1-3, PAIR_A3_R1-3, ROT_M9F3, ROT_M10F2, ROT_KO_M9F3_Kig, L3_A3_K, L3_A3_R1-3, L2_A3_loc, DOSE_lev090, DOSE_lev099, DOSE_Kig01, L1_P3_n, L1_P3_R1-3, L1_C2_R1-3 (26 bases, 6630 records).
- Reference arms reuse track 2's per-record files (`../g_knockout/stored_records_v2.csv`, `../g_knockout/new_records.csv`) without recomputation.

## 3. Bases (all P = 12; built by `build_lev_bases.py`; geometry and compliance covariates in `lev_geometry.csv`)

Random draws R_s = `numpy.random.default_rng(20261207 + s).standard_normal((40, 3))`, s = 1, 2, 3, the draws of track 2 (asserted in the build script). V_k = linear mode k.

| basis | columns | role | lev29 | res(K^-1 g) | res(g) | res(K g) |
|---|---|---|---|---|---|---|
| FG_A3 | V1-V11 + g | factorial cell 'g only'; one-column swap of MT12 (V12 -> g), MD12 (K^-1 g -> g), M10F2 (K^-1 g -> V11) | 1.000 | 0.026 | 0.000 | 0.371 |
| FKg_A3 | V1-V11 + K g | factorial cell 'K g only' | 0.899 | 0.040 | 0.318 | 0.000 |
| L1_A3_R{s} | V1-V9 + g + R_s[:, 0:2] | leverage-matched placebo; track 2's A3_R{s} with R_s[:, 2] -> g | 1.000 | 0.028-0.030 | 0.000 | 0.341-0.389 |
| PAIR_A3_R{s} | V1-V9 + g + K^-1 g + R_s[:, 0] | pair test; one-column swap of L1_A3_R{s} (R_s[:, 1] -> K^-1 g) and of M9F3 (K g -> R_s[:, 0]) | 1.000 | 0.000 | 0.000 | 0.157-0.172 |
| L3_A3_K | V1-V9 + (I - P_B)(I - P_r) span{K^-1 g, g, K g, K^2 g} | leverage-matched low placebo (holds no family member) | 0.247 | 0.047 | 0.868 | 0.919 |
| L3_A3_R{s} | V1-V9 + the two family directions orthogonal to r + R_s[:, 0] projected off B, r and the family | leverage-matched low placebo | 0.247 | 0.047 | 0.868 | 0.919 |
| L2_A3_loc | V1-V9 + e_28, e_29, e_30 = g + K g + (e_28 - e_30) | one-column contrast with KO_M9F3_Kig (V10 -> e_28 - e_30) | 1.000 | 0.013 | 0.000 | 0.000 |
| ROT_M9F3, ROT_M10F2, ROT_KO_M9F3_Kig | stored basis times a random orthogonal 12 x 12 matrix (seed 20261208) | noise floor: same span, same model in rotated coordinates | as parent | | | |
| DOSE_lev090, DOSE_lev099 | V1-V11 + a column rotated from V12 toward the g residual | leverage dose between MT12 (0.318) and FG_A3 (1.000) | 0.900, 0.990 | 0.018, 0.022 | 0.316, 0.100 | 0.601, 0.431 |
| DOSE_Kig01 | V1-V10 + g + a column rotated from the K^-1 g residual toward V11 | M10F2 with res(K^-1 g) = 0.010 | 1.000 | 0.010 | 0.000 | 0.164 |
| L1_P3_n | POD1-POD11 + g | secondary, POD arm | 1.000 | 0.178 | 0.000 | 0.447 |
| L1_P3_R{s} | POD1-POD9 + g + R_s[:, 0:2] | secondary, POD arm | 1.000 | 0.166-0.181 | 0.000 | 0.387-0.447 |
| L1_C2_R{s} | K^-1 g + pinned 1-9 + g + R_s[:, 0] | secondary, Craig-Bampton arm | 1.000 | 0.000 | 0.000 | 0.260-0.278 |

The 2^3 factorial over {K^-1 g, g, K g} on linear modes with linear-mode fill (all cells P = 12): none = MT12 (stored), K^-1 g = MD12 (stored), g = FG_A3 (new), K g = FKg_A3 (new), K^-1 g + g = M10F2 (stored), K^-1 g + K g = KO_M9F3_g (stored), g + K g = KO_M9F3_Kig (stored), all = M9F3 (stored).

## 4. Measures

For every basis (from per-record files only, `summarize_lev.py`):
- N_ap (records) and n_amp (amplitudes) of spurious aperiodic records, as track 2 (85 records at 17 amplitudes with A >= 50 where the full model is periodic; reduced CH, QP or UND).
- Real aperiodic reproduced: the full model has 10 aperiodic records at A >= 50, all CH, five histories at each of j = 41 (A = 301.19) and j = 44 (A = 541.24); a record counts as reproduced when the frozen scorer gives 1 (same class and branch). Reported per amplitude.
- tau over all scored records and tau_A50 over scored records with A >= 50.
- wrongP: records where full and reduced are both periodic with periods <= 7 and the periods differ; simpl: records where the full model is CH or QP and the reduced model is periodic (period <= 7). Both over all amplitudes and at A >= 50.
- Geometry and compliance covariates (from `lev_geometry.csv`): lev29, residuals, static compliance error at mass 29, receptance errors (29 <- 29, 29 <- 21) at Omega, 2 Omega, 3 Omega.

## 5. Classes and the joint adequacy rule (fixed before any new result)

- Spurious-count classes, unchanged from track 2: **LOW** N_ap <= 13 records and n_amp <= 3 amplitudes; **HIGH** N_ap >= 20 and n_amp >= 5; **MID** otherwise. An amplitude-only reading (LOW n_amp <= 3, HIGH n_amp >= 5) is reported as a sensitivity check and enters no rule.
- Sensitivity guard **SG**: at each of j = 41 and j = 44, at least 3 of the 5 histories reproduced.
- **Adequate** (= "G-like") if and only if: LOW, AND tau_A50 >= tau_A50 of the arm's parent standard basis (A3 arm, noise and dose bases: MT12 0.1895; P3 arm: POD12 0.3684; C2 arm: CB12 0.2737), AND SG.
- The brief's two-condition rule (LOW and tau_A50 >= parent) is reported beside it for every basis as `brief_adequate`.
- Why SG was added (amendment to the brief, declared as a deviation): applied to the stored records, the brief's rule calls the three P3 random placebos adequate (LOW; tau_A50 0.4421, 0.5053, 0.4737 above POD12's 0.3684) although they reproduce 0 of the 10 real chaotic records; on A3 the parent-relative condition is vacuous (MT12 tau_A50 0.1895, 0 real chaotic records reproduced).
- Consequences known before running (computed on stored records, `ref_summary.csv`): M9F3 and M10F2 are adequate (10 of 10 real chaotic records). U12a, FP12 and M10U2 are LOW but fail SG (j = 44: 0 of 5), so they are not adequate under this rule. P3_F fails both tau_A50 (0.3158) and SG (0 of 10). The rule is used here to classify this track's bases; it is not a re-scoring of the paper's bases.

## 6. Decision rules (primary arm A3; `analyze_lev.py`, written and hashed with this file)

- Per-seed gap closure on n_amp, for X in {L1_A3_R{s}, PAIR_A3_R{s}}: f_s = [n_amp(A3_R{s}) - n_amp(X)] / [n_amp(A3_R{s}) - n_amp(M9F3)], denominators 6, 7, 7.
- Seed group label: **carries** if all three seeds are adequate and f_s >= 0.8 for all three; **suppression** if at least two seeds are LOW but fail SG; **nothing** if at least two seeds are HIGH with f_s <= 0.3; **partial** otherwise.
- L3 group (L3_A3_K, L3_A3_R1-3): **HIGH** if at least 3 of 4 are HIGH; **G-like** if at least 3 of 4 are adequate; **split** otherwise.
- Noise floor: **ok** if each ROT basis has the same class as its original and |delta n_amp| <= 1; otherwise **exceeded**, and every contrast that differs by one class step only is reported as within noise.

Verdict (the deterministic cell FG_A3 decides; the L1 seed group qualifies):

| outcome | condition |
|---|---|
| **LEVERAGE SUFFICES** | FG_A3 adequate, and L3 group HIGH. Scope if reached: "exact g plus linear-mode fill suffices on modes 1-9 to avoid spurious aperiodic responses and keep the real chaos, on this chain at 2.05 w1, P = 12"; nothing about K structure being irrelevant, or about other bases or frequencies. |
| **BOTH NEEDED: leverage necessary, not sufficient** | FG_A3 not adequate, and L3 group HIGH. Graded **NONE** if FG_A3 is HIGH and the L1 seed group is 'nothing' (leverage alone gives nothing), **PARTIAL** otherwise (leverage contributes but does not reach the family level). |
| **NEITHER NECESSARY** | L3 group G-like (leverage-matched low bases reach the family level; leverage is not necessary). |
| **UNRESOLVED** | L3 group split. |
| *FAMILY* (structure without leverage) | untestable (section 1); not an outcome. Closest cells reported: MD12 (K^-1 g exact, lev 0.809), FKg_A3 (K g exact, lev 0.899), KO_M9F3_g (both, lev 0.991). |

Flags (reported with the verdict, never change it): random fill disagrees (L1 seed group 'carries' while FG_A3 is not adequate, or FG_A3 adequate while the group is not 'carries'); **SUPPRESSION** (FG_A3 LOW but failing SG, or seed group 'suppression'); **INCONSISTENCY** (FG_A3 adequate while KO_M9F3_Kig, which holds g and K g, is MID; this would mean K g or mode 10 harms, and the noise floor decides whether the MID is real); NOISE FLOOR EXCEEDED.

Secondary question (which member completes g, A3): PAIR seed group 'carries' supports "g + K^-1 g suffices with an arbitrary third column"; any other label means the third column matters (K g in M9F3, V11 in M10F2). Reported with the full factorial table.

Descriptive only (no rule): L2_A3_loc against KO_M9F3_Kig (third-column robustness of that MID); the dose series MT12 -> DOSE_lev090 -> DOSE_lev099 -> FG_A3 and M10F2 -> DOSE_Kig01 -> FG_A3 (does exactness or proximity matter); the P3 and C2 arms (P3: the family variant P3_F is itself not adequate and the P3 random placebos were already LOW, so the arm cannot show a G-like effect; C2: the family variant C2_gKg is MID); Spearman rank correlation of n_amp with each covariate of section 4 over all complete bases (coefficient only).

Recorded prediction (advisor, before any run): L1 MID or worse, because KO_M9F3_Kig (g + K g, lev 1) is already MID 15/3 with 0 real chaotic records.

Scope of any verdict: this chain, this forcing frequency, P = 12. No p-values; counts as records and amplitudes.

## 7. Files

`build_lev_bases.py`, `lev_bases.npz`, `lev_geometry.csv`, `run_lev_census.py`, `score_lev.py`, `summarize_lev.py`, `analyze_lev.py`, `engine_sha256.csv`, `repro_check.py`, `repro_check_M9F3_rest.csv`, `ref_summary.csv` (stored references through `summarize_lev.py`), `advisor.md`. SHA-256 of each in `predeclaration_sha256.txt`.
