# Addendum 02 to predeclaration.md (sha256 b28db611dce17bf1be46bcf991df789911e8477fa9ee13915c0f8633a54e88c9): basis-size sweep on the membrane

Written 7 Dec 2026 on David's request ("Consider the size of the basis and its effect on the second system"), before any sweep record was computed. The rotation study of the predeclaration is unchanged and keeps priority in the job queue.

## Question

Is the membrane ranking of bases set by the basis size P, or by which directions a basis holds?

## Bases and sizes

Eleven families, each built by its own stage-2 rule at size P (`membrane_common.py`, unchanged helpers; native eigh member of every degenerate pair, as in the stage-2 census):
- MT_P: modes 1..P.
- MF3_P: modes 1..P-3 + K^-1 g, g, K g (M9F3 at P = 12).
- MF2_P: modes 1..P-2 + K^-1 g, g (M10F2 at P = 12).
- MS2_P: modes 1..P-2 + K^-1 g, K^-1 b (M10S2 at P = 12).
- MD_P: modes 1..P-1 + K^-1 g.
- FP_P: the stage-2 interleaved free/pinned selection, stopped at P.
- CB_P: K^-1 g + pinned modes 1..P-1.
- BRso_P, BRfo_P: `build_br_bases(K, C_case, b, g, P)`.
- U_P, POD_P: `build_free_decay_bases(..., P=P)`, unchanged release protocol (eight single-mode releases, native members). Where the union rank at 1e-6 is below P, the function's own fill rule (append free modes in order) applies and is flagged.
There are no SOD bases on the membrane; CB is included.

P list: 10, 11, 12, 13, 14, 15, 16. With the degenerate pairs at 0-based indices (6,7), (9,10), (11,12), (13,14), a truncation to n modes cuts a pair when n is 7, 10, 12, 14 or 16. Cluster-complete sizes in the list therefore are: MT at 11, 13, 15; MF2 and MS2 at 10, 11, 13, 15; MF3 at 11, 12, 14, 16; MD at 10, 12, 14, 16. FP was tested with three random rotations at each P: it moves by 1.9 deg at P = 11 and 0.007 deg at P = 16 and below 1e-5 deg at the other sizes; P = 11 and 16 are flagged as cutting. U and POD depend on the rotation at every P (predeclaration, observation 4). Every unit carries a `cuts_cluster` flag in `sweep_geometry.csv`.

Units: 11 families x 7 sizes x 2 cases = 154 unit-cases of 75 records. Units identical to ones already computed are not rerun but reused after an exact basis check (largest principal angle below 1e-8 deg): the 22 stored stage-2 P = 12 units, and MF2_11, MF2_13, MS2_11, MS2_13, MT11, MT13 from the rotation study. New: 120 unit-cases (9000 records).

Census and scoring: stage-2 protocol unchanged (`membrane_protocol.json`), frozen score_numeric.py with STATE_TOL = 0.5, stored FULL reference, same metrics as the predeclaration (spurious records and spurious amplitudes at A >= 100, CH-only, real aperiodic matched, tau, tau_lo, tau_hi).

Linear whole-field FRF error at the forcing frequency, per basis, P and case, with the formulas of track 4 (`br12_frf/frf_check.py`, functions `frf_cols`, `frf_set`, `errs`, copied unchanged): e_x = ||X_red - X_full|| / ||X_full|| at Omega = 1.85 w1, X = (K - Omega^2 I + i Omega C)^-1 b and its Galerkin counterpart; e_g and e_b are stored too.

Tolerance disclosure: STATE_TOL stays 0.5. Every per-record row stores the state distance (`sc.state_distance`, k = period of the FULL class) for FULL-periodic records. For every unit whose linear state distance lies within 0.45-0.55, judged by e_x(Omega) or by the mean state distance at the weakest amplitude A = 10 (track 4 showed the two agree), tau is also reported at STATE_TOL 0.45 and 0.55, recomputed from the stored distances by track 4's rule (a record whose score was decided by the distance gate is rescored as distance <= tol; every other record keeps its score).

## Predeclared pattern tests (each case separately; S_f(P) = spurious amplitudes of family f at size P)

Two-way table S over the 11 families and 7 sizes. Family effect = range over families of the family means (mean over P); size effect = range over sizes of the size means (mean over families).
- T1 (leader stability): the family with the fewest spurious amplitudes at P = 12 keeps strictly the fewest at k of the six other sizes.
- T2 (effect sizes): family effect versus size effect.
- T3 (directions at equal size): at each P, MF2_P and MF3_P (the families holding K^-1 g and g exactly) versus the median family at that P.

"The membrane ranking is set by P rather than by the directions a basis holds" is supported if, in both cases, the size effect is at least the family effect (T2) AND the P = 12 leader keeps strictly fewest at fewer than three of the six other sizes (T1).
"The ranking is set by the directions" is supported if, in both cases, the family effect exceeds the size effect (T2) AND MF2_P and MF3_P are at or below the median family at every P (T3).
Anything else is reported as mixed. Ties count against the claim being tested. A descriptive comparison of cut versus cluster-complete sizes within MT, MF2, MS2, MF3 and MD is reported but is not a test.

## Compute

At most three worker processes in total for this track (the rotation census keeps two until it finishes; the sweep uses one until then and three afterwards), single-threaded BLAS, no dispatch while the one-minute load exceeds 10. Rotation jobs keep priority.
