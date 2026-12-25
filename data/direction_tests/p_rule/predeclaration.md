# Predeclaration: an a priori rule for the basis size P (Track 6)

Written 7 Dec 2026 (about 20:45 local), after the advisor consultation (`advisor.md`) and BEFORE any metric of this file was computed and before any metric-vs-spurious agreement was computed. Any later change goes into an addendum; this file is not edited after its sha256 is recorded.

## 0. What I had seen before writing this (disclosure)

- The chain sweep table of spurious amplitudes vs P (p_sweep/RESULTS.md, P = 9 to 16, nine families).
- The membrane interim table (membrane_rotation/RESULTS_interim.md): P = 11, 12, 13 units of MF2, MS2, MT and the stored P = 12 units.
- Track 5's provisional table of spurious amplitudes at the cluster-complete sweep sizes (P = 10 to 16, both cases), read in its transcript while locating its record file.
- Precomputed numbers already in the tree: e_x at 1.85 w1 and the span residuals res_g, res_Kinv_g, res_Kg of the membrane sweep bases (membrane_rotation/sweep_geometry.csv; I saw the first four rows), and the chain residuals in p_sweep/basis_check.csv (first two rows).
Therefore every agreement on the chain and on the membrane at 1.85 w1 is POST HOC. The only test this file can make is the held-out membrane census at Omega = 1.10 w7 (Sect. 7), never run before by any track.

## 1. Question

David (7 Dec 2026): "come up with a metric for the membrane that would determine the value of needed P. It should be either based on some kind of change in the metric like drop or inflection point, or on some preset measure of error magnitude or energy captured." Is there a metric, computable without running any nonlinear reduced forced model, whose threshold or knee predicts the basis size at which a family stops inventing aperiodic responses?

## 2. Systems, families, data

- Membrane: `membrane_common.build_membrane_system(**membrane_protocol.json m_args)` (36 DOF, mass-orthonormal coordinates, M = I), Case M1 (C_ray) and Case M2 (C_np). Families as in track 5 addendum 02 (MT, MF3, MF2, MS2, MD, FP, CB, BRso, BRfo, U, POD), each built by its stage-2 rule at size P with the native eigh member, for every P in its valid range up to N = 36 (MF3 P >= 3, MF2 and MS2 P >= 2, the rest P >= 1). U and POD come from `build_free_decay_bases` (8 single-mode releases, 2000 energy per mode, 100 periods, case damping); U_P = U_36[:, :P] and POD_P = POD_36[:, :P] exactly (the function truncates and fills in order), checked against the stored sweep bases.
- Chain: `engine.model('FULL')` (40 DOF, unit masses, Rayleigh) with the basis rules of p_sweep/build_sweep_bases.py (MF3, U, MF2, MT, MD, POD, SOD, CB, MS2), P = 1 to 40 (U to 15, the union rank; SOD and POD to the snapshot rank). Free-decay record: code_archive_v1/data/freedecay/rin_S5.npz (displacements), the record that built POD and SOD.
- Norm: Euclidean in mass-orthonormal coordinates (equal to the mass norm, M = I in both systems).

## 3. Admissible sizes (structural condition)

A family's basis at size P is admissible when its span is independent of the member returned inside each degenerate eigenspace (cluster: consecutive eigenvalues with relative gap < 1e-6). Test: rebuild the basis with V replaced by V R (R a random rotation inside every free-spectrum cluster, numpy default_rng(20261207 + k), k = 1, 2, 3; the pinned spectrum has no clusters on the membrane and the chain has none at all, both checked in code); admissible if the largest principal angle to the native basis is < 1e-6 deg for all three. U and POD are member-dependent at every P (track 5, observation 4); they are admitted at every P with the flag `member_dependent` because no size of theirs can be made invariant. BR is built from Gramians; admissible unless the rotation test fails. On the chain every size is admissible.
Every metric's predicted P is rounded up to the next admissible size.

## 4. Metrics (fixed here; no metric is tuned after this point)

For each system, case, family and admissible P (Q = orthonormal basis, Galerkin reduced matrices Q^T K Q, Q^T C Q, Q^T b, Q^T g):
- M-E (energy captured): E(P) = 1 - ||X - Q Q^T X||_F^2 / ||X||_F^2, X = the free-decay displacement snapshot matrix (membrane: the 8 releases of the case stacked, the POD data; chain: rin_S5). Rules E3 and E4: smallest admissible P with E >= 0.999 and >= 0.9999. (For POD, E equals the cumulative singular-value energy.)
- M-K (knee/drop): Kgap: for POD the singular values s_k of X, for U the union singular values (membrane: s_union of build_free_decay_bases; chain: sa of the two-stage union), for every other family the residual curve r(P) = 1 - E(P) on the square-root scale sqrt(r(P)); Kgap = the k maximizing log10 y_k - log10 y_{k+1} over consecutive admissible-or-not sizes k = 1..N_f - 1 with y_{k+1}/y_1 >= 1e-8 (ten times the integration rtol floor of 1e-9), then rounded up to admissible. Kknee: Kneedle (Satopaa et al. 2011) on E(P), P = 1..N_f: x_n = (P - 1)/(N_f - 1), y_n = (E - E(1))/(E(N_f) - E(1)), knee = argmax (y_n - x_n) (with S = 1 the detection threshold does not change the argmax), rounded up.
- M-F (linear error, forcing channel): e_x(Omega) = ||X_red - X_full|| / ||X_full||, X = (K - Omega^2 I + i Omega C)^-1 b, computed with `frf_cols`, `frf_set`, `errs` copied unchanged from br12_frf/frf_check.py. Rule F: threshold 0.1 (sensitivity 0.05, 0.2). Reason: the scorer's state tolerance is 0.5 and at weak forcing the state distance of a matched P1 orbit tracks e_x (track 4); 0.1 leaves a factor 5 for the growth of the error with forcing amplitude. This is a convention, not a derived value.
- M-G (nonlinear-force family residual): res(v) = ||v - Q Q^T v|| / ||v||. Rule G2: max(res(K^-1 g), res(g)) <= 1e-2. Rule G3: max(res(K^-1 g), res(g), res(K g)) <= 1e-2 (sensitivity 1e-3, 1e-1). The nonlinear force is always along g (rank one), so "the nonlinear force along the full-model free decay" equals res(g) and is not a separate metric. M-G was proposed after MF3 (which holds these three vectors) was seen to do well; disclosed.
- M-H (harmonic nonlinear-force response): e_g(w) = whole-field relative Galerkin error of the response X = (K - w^2 I + i w C)^-1 g at w in {0, Omega, 2 Omega, 3 Omega} (0 and 2 Omega from the quadratic term, Omega and 3 Omega from the cubic term). Rule H: max over the four <= 0.1 (sensitivity 0.05, 0.2). Rule FH: max(e_x(Omega), the four e_g) <= 0.1.
- M-L (drive-point loop error): H_gg(w) = g^T (K - w^2 I + i w C)^-1 g and its Galerkin counterpart on a uniform grid of 8001 points on [0, 1.1 x 3 Omega]; e_L = sqrt(sum |H_gg,red - H_gg|^2 / sum |H_gg|^2); e_gb = |g^T (X_red - X_full)| / |g^T X_full| at Omega for forcing along b. Rule L: max(e_L, e_gb) <= 0.1.

For every threshold rule the predicted P is the smallest admissible P such that the criterion holds at P AND at every admissible P' > P up to the family's largest buildable size (the metrics need not be monotone). If the criterion fails at the largest buildable size, the prediction is "not reached" (only possible for chain U, rank 15).
The ten PRIMARY rules eligible for the hold-out: E3, E4, Kgap, Kknee, F, G2, G3, H, FH, L. Sensitivity thresholds are reported, never selected.

## 5. Empirical needed P (P*)

Unit: a strong amplitude where the full model is periodic and the record is scored (membrane: A >= 100, 3 histories, an amplitude is spurious if at least one of its records is CH, QP or UND, exactly track 5's count; chain: A >= 50, rest start, 17 amplitudes, p_sweep/per_record.csv `spurious_aperiodic`, engine-check units excluded). Tested sizes: chain 9..16 (U 9..15); membrane the sizes of track 5's sweep (10..16) that are admissible by Sect. 3 (cluster-cutting sizes are not used); U and POD all tested sizes (flagged). Membrane records: track 5's records_scored.csv as published to membrane_rotation/; only families whose admissible units are all complete (75 records each) in the published file are used; a family missing there is listed as not scored.
- Adequate(P): spurious amplitudes <= 1 (the one-history noise floor measured on the chain: one amplitude per basis under a representation change).
- PRIMARY P*: the smallest tested admissible P with Adequate(P) and Adequate(P_next), P_next = the next larger tested admissible size. If the qualifying P is the largest tested size (no P_next), it is an "end point" and P* is right-censored. If no tested size qualifies, P* is right-censored (> Pmax).
- SECONDARY P* (the task's): the smallest tested admissible P such that for every tested admissible P' >= P the count is <= (the family's minimum over tested admissible sizes) + 1.
- P* is scored as an interval [L, U]: a finite P* gives L = (previous tested admissible size) + 1 (or the family's minimum valid size if P* is the smallest tested size, i.e. left-censored) and U = P*; a right-censored P* gives L = Pmax + 1 (end point: L = previous tested admissible size + 1) and U = infinity. Missing sizes are therefore handled by widening the interval, never by imputation.

## 6. Post hoc agreement and selection of the hold-out rule

- A prediction P_pred is exact if L <= P_pred <= U, within +-k if L - k <= P_pred <= U + k (k = 1, 2). "Not reached" agrees with a right-censored P* only.
- Cells: chain (9 families) and membrane M1 and M2 (up to 11 families each). Reported per rule: exact, +-1, +-2 counts for both P* definitions, per system and in total. Baseline: the constant predictor P_c for every c = 1..40 (best constant reported).
- Descriptive dose-response: Spearman rank correlation, over all scored (family, P) cells per system and case, between spurious amplitudes and each metric's value (E as 1 - E, Kgap/Kknee have no value per P and are omitted). No p-values.
- SELECTION (fixed now): the primary rule with the most +-1 hits under the PRIMARY P* over all post hoc cells; ties broken by more exact hits, then Omega-aware rules (F, H, FH, L) over Omega-independent ones, then the order G2, G3, E3, E4, Kgap, Kknee, F, H, FH, L (fewest inputs first).

## 7. Held-out test: membrane at Omega = 1.10 w7

- Omega = 1.10 x w_hat[6] (0-based index 6, the 7th mode; the definition of calibration_membrane.py), all other settings from membrane_protocol.json (25 amplitudes 10..6000, histories rest/up/down, n_set 1000, n_samp 300, n_lyap 800, rtol 1e-9, atol 1e-11, mmax 32, per_tol 1e-6, lam_chaos 0.01, lam_qp 0.003; A_hi 100; rest in chunks of five amplitudes, up/down as continuation chains). Engine: `run_membrane_benchmark.run_job` unchanged (workspace copy, sha256 recorded), with the protocol dict's Om replaced; the FULL census at 1.10 w7 is run first for both cases. Scoring: track 5's scorer logic (score_rotation_census.py) copied without change of logic, FULL reference at 1.10 w7.
- Before ANY run at 1.10 w7, addendum_holdout.md is written and hashed with: the selected rule, its P_pred per family and case at 1.10 w7, the run sizes, and the persistence prediction (the primary P* interval at 1.85 w1).
- Run sizes per family and case: P_pred; lower = the largest admissible size <= P_pred - 2 within the valid range (none if it does not exist); upper = the smallest admissible size >= P_pred + 2 and <= 36 (if P_pred >= 35, upper = 36 = full model, adequate by definition, not run). Bases built by the same rules (U, POD from the same free decays, Omega-independent; BR at the case damping).
- Adequacy as in Sect. 5 (<= 1 spurious amplitude at A >= 100 over FULL-periodic strong amplitudes, three histories).
- HIT for a family and case: inadequate at lower (if it exists), adequate at P_pred, adequate at upper. If the pattern is (inadequate, inadequate, adequate) and P_pred + 1 is admissible, P_pred + 1 is run and the cell is a hit if adequate at P_pred + 1 (P* within +1); otherwise a miss. Any other pattern is a miss (adequate at lower = over-prediction by >= 2, reported as "conservative miss").
- A case is UNINFORMATIVE if the FULL model at 1.10 w7 is periodic at fewer than 8 strong amplitudes (fewer than 8 scorable units).
- PASS: hits in at least 8 of the 11 families in EACH informative case. FAIL otherwise. Reported beside, not part of pass/fail: the persistence predictor and the best post hoc constant, scored on the same runs where their predicted adequacy at a run size is determined (size outside their P* interval).
- If budget remains after the verdict runs, the other admissible sizes in 10..16 are run at 1.10 w7 as a non-verdict extension.

## 8. Predeclared readings

- If the selected rule passes: the rule is supported on one held-out frequency of one structure (effective number of independent cells small; stated).
- If it fails: no a priori P rule among those tested predicts the size at which spurious aperiodic responses stop on the membrane; and if most P* are right-censored in the post hoc tables, the reading is that basis composition, not P, sets adequacy in the tested range.

## 9. Compute and rules

Two single-threaded worker processes; no dispatch while the 1-minute load exceeds 14; pause while the 5-minute load exceeds 20. Drive read-only to code; outputs via host.save_to_folder into part2_compute_2026-12-07/p_rule/ (.csv, .npz, .md, .py only; never overwrite). Every number stored; summaries computed by saved scripts from stored files and re-read.
