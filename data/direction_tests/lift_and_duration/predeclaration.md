# Track 3 predeclaration: lifted-state test of "invent" and doubled-duration check

Written 7 Dec 2026 before any production run. Findings addressed: C2-01, C2-03 (review_JSV_2026-12-07/lanes/lane_C2.md); CONSOLIDATED_REVIEW Sect. 3 Tier 3, "Lifted-state test of 'invent'" and "Doubled-duration check per spurious amplitude". Any change after this file's sha256 is recorded goes into an addendum, not an edit.

## 1. Questions

(a) Lift. For a spurious reduced record (reduced model aperiodic, full model periodic, same history and amplitude), is the reduced model's aperiodic attractor a full-model attractor that the full census simply did not reach (multistability), or does the full model, started on the reduced attractor, return to a periodic solution (the reduced model invented the aperiodic response)?

(b) Duration. Is a spurious aperiodic label a long transient? Does the reduced record stay aperiodic when the run is doubled?

## 2. Protocol

Census: the paper's headline chain census at Omega = 2.05 w1 (Om = 0.31404767321325877 in the engine's time scale), 40-mass chain with the grounded quadratic-cubic spring at mass 29, 51 log-spaced amplitudes, five histories (up, down, rest, rand1, rand2), protocol.json sha256 b2ad9bb11564d7745f222592dcbf3b0ded13632f28524acae2838dbebbe0e9e6 (matches every record's protocol_hash).

Records. Spurious = A >= 50, full-model record of the same (j, history) periodic (P<m>), reduced record CH, QP or UND (rule of manuscript_U12_2026-11-14/code/export_part1_counts_U12.py). Enumerated from the stored census pickles by scripts/enumerate_spurious.py and cross-checked against apriori_scores.json (counts asserted equal). Result: 275 records at 59 basis-amplitude instances over ten P = 12 bases (M9F3 5 records at 1 amplitude, M10F2 9 at 2, FP12 13 at 3, U12a 9 at 2, MD12 38 at 9, M10S2 55 at 11, CB12 49 at 10, POD12 23 at 5, SOD12 42 at 9, MT12 32 at 7; M10U2 0). Reduced types: 268 CH, 6 QP, 1 UND. The 59 instances match part1_lostp1.csv (59 rows). Record list: spurious_records.csv (sha256 729c5cf7de01cb628cc64cf7b1d52f325e599fb5b0d61a938c5d5ef7848928cd); end states: lift_inputs.npz (sha256 99afbd460856139bdd4c28b2a104784935600bef1a6798efda9491c8c26f5fbe).

Engine (code_archive_v1/src/engine, copied unchanged; imported through scripts/lift_engine.py with STUDY_ROOT pointed at a workspace copy of protocol.json, protocol.sha256, sparse_kernel_validation.json, bases.npz). sha256:
- gatecore.py ab6f8b07fada7734d20396af3e7ef527ed7b8c1cc115edbeb671969e196ffaff
- gatecore_sparse.py bf0b1c7b1b6af52ea3b334affa9a74f10f0a3141b714b915cea90f2b58f0146f
- transient_numeric.py 68e3bc41fb0072680aab64d8150f43b81f47e6029556ac4a74acc6c90e925505
- score_numeric.py a22a785fb51b937d3f2919a60cdcda58d02eae052935ad11c830a498bbcc5c34 (not called; the pooled rule is applied as in the exporter)
- engine.py dcc6233eefc856bdcae180e0a31e459a12c0b9ac342efd8d805311fd1e08948c
- paths.py 8ac741de38ef30f426d3e5b4ada3ca27a00e7871ea304c807e2f807ce21cc3ef
- study/bases.npz 656e8bfa7102bcc88eeacf66b732f683d85c0c4fb998e96f4828f2b5e8707577; study/sparse_kernel_validation.json 2279a63e91df823127b64878405b513df47afa4164ac4bfe94c71f9eedac6b4a
- Environment: Python 3.11, numpy 2.4.6, scipy 1.17.1, numba 0.68.0 (the archive's requirements.txt versions). Single-threaded BLAS and numba.
- Harness check already done: for every one of the 275 records, lift(Q, z_end_red) with Q from gc.galerkin_rom(full, stored basis) reproduces the stored z_end exactly (max relative difference 0.0 for all ten bases). The U12a rest record at A = 247.7 (j = 40) was re-integrated from rest for 1505 periods: its strobe states match the stored float32 strobes to 3.4e-8 relative (float32 storage), so the harness reproduces the census integration.
- Code-path smoke test: scripts/run_lift_duration.py was executed once on record index 3 with n_set 5, n_samp 20, n_lyap 10 and 5 shadow periods, outputs deleted. Those settings cannot classify an attractor; that run is not evidence.

Bases: KRY12b (M9F3), KRY12a (M10F2), LP12 (FP12), MC12 (M10S2), CB12 from apriori_comparator_2026-11-16/apriori_bases{,2,3}.npz; U12a, MD12, POD12, MT12 from bundle_svd_check_2026-11-12/ladder_bases.npz; SOD12 from sod_comparator_2026-11-15/sod_bases.npz; P = 12 each. Reduced model = gc.galerkin_rom(full, basis), as in the census scripts. M = I for the chain, so x = Q q, xdot = Q qdot.

(a) Lift, all 275 records. Initial state: the stored reduced end state z_end_red (end of the census Lyapunov run, t = 2900 T, forcing phase zero), lifted to z = (Q q, Q qdot). Integrate the FULL model from t = 0 with the same A and Om and classify with the engine's census_record (identical to the census: settle 1500 T, 401 strobes, period test m <= 64 at 1e-6 on the last 201 strobes, Newton confirmation and minimal-period reduction, else Benettin Lyapunov exponent over 1000 T: CH if lambda > 0.01 and both halves > 0.005, QP if all three below 0.003 in magnitude, else UND; then the transient relabel test; rtol 1e-10, atol 1e-12; tangent seed = j). Same sparse full-model kernel as the census. Census duration: 1900 T for a periodic outcome, 2900 T for an aperiodic one.
Extras (descriptive only, not part of the verdict): (i) shadowing over the first 100 periods from the same state: strobe distance between the full trajectory and the lifted reduced trajectory, normalized by the largest reduced strobe-state norm, and the fraction of the full state outside span(Q); (ii) for a periodic lifted outcome, the relative distance of its Newton orbit point to the nearest of the m strobe points of the full census orbit of the same history; "same solution" if the period matches and the distance is below 1e-3 (the engine's Newton-acceptance tolerance).
Run order: one primary record per instance first (59 lifts; the first spurious history in the order rest, down, up, rand1, rand2: 53 rest, 5 down, 1 up), then (b), then the remaining 216 lifts.

(b) Duration, 59 records (the same primary record per instance). Continue the reduced model from its stored end state z_end_red (t = 2900 T) with the same census_record call. The new strobe window covers 4400 to 4800 T and the Lyapunov run 4800 to 5800 T, so the total run is 5800 T = 2 x 2900 T, twice the census duration. Classified as above.

Pooled classes: periodic = P<m> (any m, including a transient relabel to P1); aperiodic = CH, QP or UND (the paper's N_ap rule). DIV (integration failure) is reported separately and excluded from denominators; the engine treats it as INCOMPLETE, never as a physical outcome.

Compute: two workers (ProcessPoolExecutor), new task started only when the 1-minute load is at most 10 (gc.wait_for_load(10)), progress log logs/progress.log, one result file per task (atomic write), finished tasks skipped on restart. Driver scripts/run_lift_duration.py sha256 2f5f833f0879e80218d8592f30f1acd0fcf6fb6285090010b9e9f72ae170ec77; task list tasks.csv sha256 6162646307f8d4015b13277c42c1f1da674a6c6e960c4dfb40101fe651aef5f8.

Ambiguities resolved toward the existing census: the lift uses the census's own record end state and census_record settings, not a new protocol; "census duration" is the census's own run length; the doubled run is the continuation of the same trajectory (deterministic, same integrator), so it tests the same record at twice the time, not a new initial state.

## 3. Outcome that FALSIFIES the paper's claim

- Record level: "invent" is falsified for a record if its lifted full-model trajectory is aperiodic (CH, QP or UND).
- Paper level (fixed share, stated before running): the word "invent", used without qualification for the spurious aperiodic records, survives only if at least 90 % of the lifted records (denominator: non-DIV lifts among the 275) return to a periodic response. Below 90 % the unqualified word is falsified: the paper must say that some spurious aperiodic responses are full-model attractors reached from other states. Below 50 % "invent" is falsified as a description of the spurious records altogether. The same 90 % share is reported for the 59 primary records and per basis (U12a and M9F3 named), but the verdict uses all non-DIV lifts.
- Even when the 90 % share is met, every aperiodic lift is reported by basis, amplitude and history; if any exist, the paper cannot say "every" spurious record was invented.
- Duration: a spurious label is falsified if the doubled run is periodic. Any such record is reported as transient chaos. If 10 % or more of the 59 instances become periodic, the census duration is judged insufficient for the spurious count.

## 4. Outcome that SUPPORTS the claim

- At least 90 % of non-DIV lifted records return to a periodic full-model response (ideally the same solution as the full census record of that history), and
- no more than 10 % of the 59 doubled-duration records become periodic (0 of 59 is the clean result).

A periodic lifted outcome shows only that the full model does not hold an aperiodic attractor at that one state; it does not exclude a full-model aperiodic attractor elsewhere in state space. The lift tests the reduced attractor itself, which is what "invent" claims.
