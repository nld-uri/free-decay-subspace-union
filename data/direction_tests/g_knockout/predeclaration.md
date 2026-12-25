# Track 2: knock-out and placebo test for g — predeclaration

Written 7 Dec 2026, before any production census record of the bases below was computed. Findings addressed: R2-04, R2-05, C1-07, W-12 (lanes R2, C1, W). A change after this file's SHA-256 is recorded goes into an addendum, never an edit.

## 1. Question

Is the g-response family {K^-1 g, g, K g} (g = e_29, the direction of the nonlinear spring force) the cause of the difference in spurious aperiodic responses between the bases that hold it and the standard bases, or does any extra direction help? Three interventions at fixed P = 12:

- **Knock-out:** remove the family from bases that hold it and replace it by the next linear modes.
- **Addition:** put the family into standard bases that lack it, in place of their last columns.
- **Placebo:** put other directions of the same number into the same slots: (a) the same family built at the mirror mass 12 (|V_k(12)| = |V_k(29)| for every linear mode of the symmetric chain, so the placebo has the same modal magnitudes at the wrong location), (b) Gaussian random directions, three seeds, (c) the next linear (or POD, or pinned) modes, which are the stored standard bases.

The claim under test (H): "holding g prevents invented chaos", read causally: removing the family raises the spurious count, adding it lowers it, and other directions in the same slots do not do what it does.

## 2. Protocol (the headline census, unchanged)

- System: 40-mass chain (unit masses, K = tridiag(-1, 2.0176, -1)), Rayleigh damping (damping ratio 0.01 at modes 1 and 3), quadratic-cubic spring at mass 29 (coefficients 0.4 and 1.0), forcing at mass 21, Omega = 2.05 w1 = 0.31404767 rad per unit time.
- Engine: the frozen engine of `fix_exploration_2026-11-10/full_revised_study/` (the one imported by `apriori_comparator_2026-11-16/code/run_apriori.py`), copied byte-identical into the workspace (SHA-256 of every file in `engine_sha256.csv`; all 17 files equal the tree copies; the 255 FULL reference records are byte-identical). Census settings from its `protocol.json` (SHA-256 b2ad9bb1...): n_set 1500, n_samp 400, n_lyap 1000, rtol 1e-10, atol 1e-12, mmax 64, per_tol 1e-6, lam_chaos 0.01, lam_qp 0.003, transient check applied per record. Galerkin projection `gatecore.galerkin_rom` (re-orthonormalizes the basis).
- Amplitudes: the 51-point log grid A = 0.1 to 1747.8. Histories: up and down (carried 51-record chains), rest, rand1, rand2 (random scales 0.5, 0.15; seed 100003*k + j). 255 records per basis. Job structure identical to `run_apriori.py` (rest and random in 4-record chunks).
- Scoring: frozen `score_numeric.py` (SHA-256 a22a785f...) through the `rows_of` logic of `sod_comparator_2026-11-15/code/score_new_units.py` (copied verbatim into `score_gko.py`): P1-P7 separate, CH one class, QP + P>=8 pooled. tau = mean record score over the 255 records. Spurious aperiodic N_ap = records with A >= 50 where FULL is periodic (85 records at 17 amplitudes) and the reduced model is CH, QP or UND. n_amp = number of those 17 amplitudes carrying at least one spurious aperiodic record.
- Scorer check (done before this declaration, on stored records): re-scoring the stored census reproduces the paper's values: M9F3 0.9130 and 5/85, FP12 0.8219 and 13/85, U12a 0.8117 and 9/85, M10F2 0.8057 and 9/85, MD12 0.6984 and 38/85, M10U2 0.6964 and 0/85, CB12 0.6356 and 49/85, POD12 0.6275 and 23/85, M10S2 0.6235 and 55/85, SOD12 0.5223 and 42/85, MT12 0.5040 and 32/85 (`stored_summary.csv`).
- Engine check (run before this declaration, not a test result): the rest history of M10F2 recomputed with the copy gives the stored record type at 51 of 51 amplitudes, and the final strobe states equal the stored ones to a maximum absolute difference of 0.0 (`repro_check_M10F2_rest.csv`).
- Compute: two workers, single-threaded BLAS, a task starts only when the 1-minute load is at most 10.

### Bases (all P = 12; geometry in `gko_geometry.csv`; built by `build_gko_bases.py`)

Random directions: `numpy.random.default_rng(20261207 + s)`, s = 1, 2, 3, one 40 x 3 standard-normal draw per seed; the one-, two- and three-direction arms use its first 1, 2, 3 columns. m = e_12, Fm = {K^-1 m, m, K m}.

| arm | base (kept columns) | g variant | next-mode variant | new placebo variants |
|---|---|---|---|---|
| A1 (one slot) | linear modes 1-10 + K^-1 g | + g = M10F2 (stored) | + mode 11 = MD12 (stored) | + m (A1_m12); + random (A1_R1-3) |
| A3 (three slots) | linear modes 1-9 | + F = M9F3 (stored) | + modes 10-12 = MT12 (stored) | + Fm (A3_Fm); + random (A3_R1-3) |
| P3 (three slots) | POD modes 1-9 of the decay | + F = P3_F (new) | + POD 10-12 = POD12 (stored) | + Fm (P3_Fm); + random (P3_R1-3) |
| C2 (two slots) | K^-1 g + pinned-chain modes 1-9 | + {g, K g} = C2_gKg (new) | + pinned 10-11 = CB12 (stored) | + random (C2_R1-3) |

Knock-outs (parent -> child):
- M9F3 -> MT12 and M10F2 -> MT12 (the rule "replace the family by the next linear modes" returns MT12 exactly; stored).
- M10F2 -> MD12 (g alone replaced by mode 11; stored).
- U12a -> KO_U12a and FP12 -> KO_FP12 (new): keep the 9-dimensional subspace of the basis nearest linear modes 1-9 (projection of modes 1-9 onto it), drop the rest, add linear modes 10-12. KO_U12a lies within 1.62 deg and KO_FP12 within 2.26 deg of MT12. U12a and FP12 hold linear modes 1-9 (residual at most 0.06 and 0.09), so the dropped three-dimensional part is their family content.
- Single-member removals of M9F3 (R2-05(a) literally; new, secondary): KO_M9F3_g = modes 1-10 + K^-1 g + K g; KO_M9F3_Kig = modes 1-10 + g + K g. Geometry shows both still hold g (res(g) 0.097 and 0.000) because K g and modes 1-10 contain it; they test redundancy inside the family, not removal of g.

Order of computation (fixed; if the track is stopped, unrun groups are listed as not done): A1 placebos; A3 placebos; P3 (P3_F first); KO_U12a, KO_FP12; C2 (C2_gKg first); KO_M9F3_g, KO_M9F3_Kig.

Geometry predicts H's outcome without ambiguity: every new basis either holds g (res(g) <= 0.10: P3_F, C2_gKg, KO_M9F3_g, KO_M9F3_Kig) or lacks it (res(g) >= 0.43: all placebo variants, KO_U12a, KO_FP12). Random directions add almost no leverage at mass 29 (A1_R: 0.78-0.81 vs MD12 0.81; A3_R: 0.27-0.29 vs MT12 0.32).

## 3. Classes and thresholds (fixed from the stored separation, before any new result)

The stored P = 12 bases fall into two groups with a gap: g-holders 0-13 records at 0-3 amplitudes; standard bases 23-55 records at 5-11 amplitudes. Records at one amplitude are correlated (five histories), so the amplitude count leads.

- **LOW:** N_ap <= 13 records and n_amp <= 3 amplitudes.
- **HIGH:** N_ap >= 20 records and n_amp >= 5 amplitudes.
- **MID:** anything else.

## 4. Outcomes that FALSIFY H (any one suffices)

- **F-KO (knock-out does not raise):** of the four family knock-outs with a LOW parent (M9F3 -> MT12, M10F2 -> MD12, U12a -> KO_U12a, FP12 -> KO_FP12), two or more children are LOW.
- **F-ADD (adding g does not lower):** of the four addition contrasts with a HIGH parent (MT12 -> M9F3, MD12 -> M10F2, POD12 -> P3_F, CB12 -> C2_gKg), two or more children are HIGH.
- **F-PLACEBO (other directions help as much as g):** in an arm whose g variant is LOW, the placebo "matches g" if the mirror variant is LOW or at least two of the three random seeds are LOW. H is falsified if this happens in two or more arms; one arm is reported as a partial contradiction.

## 5. Outcomes that SUPPORT H

No falsifier triggers, and: at least three of the four knock-out children are HIGH; at least three of the four addition children are LOW; and in every arm whose g variant is LOW, no placebo variant (any seed, mirror) is LOW. Anything between is reported as MIXED, with the counts.

Scope of any verdict: this chain, this forcing frequency, P = 12. Support would not test the membrane or the two other frequencies, and would not license "sufficient" (already contradicted by Um40, MDu84 and M10U2 at 1.03 w3).

Secondary, descriptive only (no threshold): tau of every basis; fraction of the g effect recovered by each placebo, (N_ap(next-mode) - N_ap(placebo)) / (N_ap(next-mode) - N_ap(g)); CH-only counts; real aperiodic records reproduced; single-member removals (H predicts LOW; a HIGH there is a sufficiency counterexample, reported as such).

## 6. Protocol choices made where the brief was ambiguous

- Five histories, not rest-only (closest to the headline census).
- "Next linear modes" taken literally: for M9F3, M10F2 and the family part of U12a and FP12 this gives MT12 or a basis within 2.3 deg of it, so the full knock-outs of the two a priori bases are the stored MT12 census.
- Placebo "last columns": MT12, MD12 and POD12 lose their highest-order columns; CB12 loses pinned modes 10-11 (it already holds K^-1 g, so the family adds two columns there).
- The mirror family was added to the brief's random and next-mode placebos because it matches the family's modal content and differs only in location.
- MD12's family addition uses one slot (g), as in the stored M10F2, because MD12 already holds K^-1 g.
