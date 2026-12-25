# Predeclaration: membrane bases on rotation-invariant subspaces (Track 5)

Written 7 Dec 2026 before any production census record of this track was computed. Findings addressed: C1-01, R2-03, R2-08, R2-10 (CH-only and real-aperiodic columns only). Any later change goes into an addendum; this file is not edited after its sha256 is recorded.

## Pre-study observations (made while reading the engine; they shaped the protocol)

1. The 7x7 membrane spectrum (`membrane_common.build_membrane_system`, stage-2 `m_args`) has exactly degenerate pairs at 0-based indices (1,2), (4,5), (6,7), (9,10), (11,12), (13,14), ... with relative gaps at most 5e-15. The smallest relative gap between distinct frequencies is 0.0016, so at the 1e-6 tolerance the only clusters are the exact pairs.
2. Rebuilding the stored stage-2 bases on this machine reproduces `bases_M1.npz` and `bases_M2.npz` to principal angles below 2e-6 deg, so the stored census used this platform's native eigh member. The native member of pair (9,10) has |v^T g| = 0.029 and 0.160: it is neither the g-active nor the g-nodal member.
3. Truncations that cut a pair: M10F2 and M10S2 (modes 1-10 cut pair (9,10)), MT12 (modes 1-12 cut pair (11,12)). Not cut: M9F3 (modes 1-9), MD12 (modes 1-11). CB12, BR12_so and BR12_fo do not use free modes. FP12, rebuilt with five random rotations and with the g-active and g-nodal members, moved by at most 1.7e-6 deg (the nodal member of each pair is also a pinned mode, so the interleaved free/pinned selection always spans the whole pair). FP12 is treated as rotation-invariant.
4. U12 and POD12 are NOT rotation-invariant. They are built from single-mode releases of eigenvectors 0-7, which release one member at a time of pairs (1,2), (4,5), (6,7); the nonlinear decays depend on which members are released. Exploratory rebuilds (three random rotations and the g-aligned rotation per case; no census) moved the U12 span by 63-89 deg in its weakest direction and the POD12 span by 5-31 deg. U12 and POD12 are therefore added to the rerun list.

## 1. Question

Does the stage-2 membrane statement that M10F2 "led under both dampings" (fewest spurious aperiodic responses at strong forcing, highest tau) survive when the eigenvector-based bases no longer depend on the arbitrary member that the eigensolver returns inside a degenerate eigenspace? Secondary: how large is the rotation range of every affected basis, and would a full-model-only frequency rule have chosen Omega = 1.85 w1?

## 2. Protocol

Engine, unchanged, imported from byte-identical workspace copies of the stage-2 tree: `membrane_common.py` (model, basis helpers, free-decay builder), `run_membrane_benchmark.run_job` (census driver: `gc.galerkin_rom`, `gc.settle_and_classify`, `tn.check_record` slow-transient relabel), and the per-record scoring of `run_membrane_benchmark.score_case` (`sc.record_score('S5', ...)`, frozen `score_numeric.py`), copied line for line into the scoring script without change of logic. The sha256 of every engine file is recorded in `engine_sha256.csv`.

Census settings: `membrane_protocol.json` (sha256 390c4015cf93...): Omega = 1.85 w1, 25 amplitudes 10 <= A <= 6000 (log), histories rest, up, down (75 records per basis and case), n_set 1000, n_samp 300, n_lyap 800, rtol 1e-9, atol 1e-11, mmax 32, per_tol 1e-6, lam_chaos 0.01, lam_qp 0.003; Case M1 (Rayleigh) and Case M2 (Rayleigh plus dashpot, cd_hat 1.174). Rest jobs run in chunks of five amplitudes and up/down as continuation chains, exactly as in stage 2.

Full-model reference: the stored stage-2 FULL records (`census_M1/FULL`, `census_M2/FULL`), not rerun (the full model has no basis). Rivals that are rotation-invariant (M9F3, MD12, FP12, CB12, BR12_so, BR12_fo) are scored from their stored stage-2 records, not rerun.

Rotations. A cluster is a set of consecutive eigenvalues with relative gap below 1e-6. Each rotation acts on every two-member cluster of V at once (V -> V R(theta_c) inside cluster c):
- `native`: the eigh output (reproduces the stored bases);
- `active`, `nodal`: the member holding the projection of g placed first (active) or the g-orthogonal member placed first (nodal), via `membrane_common._active_degenerate_modes`;
- `r1` to `r5`: theta_c uniform in [0, pi) from numpy default_rng(20261207 + k) for rotation k, one angle per cluster; angles stored in `rotation_angles.csv`. The same rotated V is used in both cases.

Units rerun per case (75 records each):
- M10F2 at P = 12: native, active, nodal, r1 to r5 (eight variants). Rotation-invariant versions: M11F2 = modes 1-11 + K^-1 g, g (P = 13, whole pair included; PRIMARY invariant version, since it keeps all of M10F2's span) and M9F2 = modes 1-9 + K^-1 g, g (P = 11, pair excluded; secondary).
- M10S2 at P = 12: the same eight variants; invariant versions M11S2 (modes 1-11 + K^-1 g, K^-1 b; P = 13) and M9S2 (P = 11).
- MT12 at P = 12: the same eight variants; invariant versions MT13 (modes 1-13) and MT11 (modes 1-11).
- U12 and POD12 at P = 12: native, gal (g-aligned; active and nodal release the same set of vectors, so one variant), r1 to r5 (seven variants each), built by the unchanged `build_free_decay_bases` with the rotated V substituted for `mem['V']` (energy 2000 per mode, 100 periods, 12 windows, top-12 truncation of the union as in stage 2).
Total: 44 units per case, 88 unit-cases, 6600 records. Budget: two worker processes, single-threaded BLAS; no new job is dispatched while the one-minute load exceeds 10.

Metrics (computed only from the stored per-record file): strong forcing A >= 100 (j = 9..24, 16 amplitudes, 48 records). A strong record is scorable for spuriousness when FULL is periodic (P-number type) and the record is scored (FULL UND excluded). Spurious record: reduced type CH, QP or UND on such a record (the `spur` field of `score_case`). Spurious amplitude: an amplitude with at least one spurious record. Reported per unit: spurious records / n_hp_hi, spurious amplitudes / scorable strong amplitudes, CH-only spurious records, real aperiodic matched (FULL CH or QP reproduced), tau, tau_hi, tau_lo. The headline count is spurious amplitudes, with records beside it.

Platform check: the `native` reruns of M10F2, M10S2, MT12, U12 and POD12 are compared record by record with the stored stage-2 records; type flips are reported. If any unit flips more than 3 of 75 records, the stored rival records are flagged as platform-sensitive in the report.

Frequency question (R2-08). The chain's full-model-only rule (supplement, "Other forcing frequencies") is an exclusion rule: a candidate is dropped if it is a combination resonance 2 Omega = w_i + w_j or lies within 3 % of the primary frequency; only the full model is probed; all remaining candidates were used. Applied to the three probed membrane candidates (1.85 w1, 2.05 w1, 1.10 w7) using only the FULL rows of `calibration_membrane_probe.json`: (a) combination-resonance test with tolerance |2 Omega - (w_i + w_j)| / (2 Omega) < 0.5 % over all i <= j up to mode 13 (i = j included, which is the primary resonance Omega ~ w_i); the 3 % proximity rule has no primary frequency to apply to here. (b) Because the chain rule does not rank admissible candidates, a full-model-only tie-break is declared here: prefer the candidate whose FULL rest-history responses at the probe's strong amplitudes (probe index j >= 6, the split used in `calibrate_membrane.py`) are periodic at the most amplitudes (most scorable records for spurious aperiodic), ties broken by the larger number of distinct FULL response types at those amplitudes. The report states whether 1.85 w1 is admissible under (a) and selected under (b). Rule (b) is my operationalization, not a rule in the paper.

## 3. Outcome that falsifies "M10F2 led under both dampings"

The claim is falsified if either condition holds in either case (M1 or M2):
- F1: among rotation-invariant bases, the primary invariant version M11F2 does not have strictly fewer spurious amplitudes than every compared rotation-invariant basis (M9F3, MD12, FP12, CB12, BR12_so, BR12_fo, M11S2, M9S2, MT13, MT11). A tie for fewest counts as not led.
- F2: the range [min, max] of spurious amplitudes of M10F2 at P = 12 over its eight variants overlaps a rival: max(M10F2) >= min(rival), where a rival's value is its single value (invariant bases) or its minimum over variants (U12, POD12, and M10S2 and MT12 at P = 12).

## 4. Outcome that supports the claim

Neither F1 nor F2 holds, in both cases. Support is called strong if, in addition, M9F2 (P = 11, one direction fewer than the P = 12 rivals) also has strictly the fewest spurious amplitudes among the invariant bases in both cases.

## Ambiguities resolved toward the existing census

- Equal P cannot be kept by a rotation-invariant modal truncation that would otherwise cut a pair; P = 13 and P = 11 are reported with that label. The P = 12 variants keep the paper's P.
- Rivals' stored records are used rather than rerun (same engine, same platform per observation 2).
- Spurious counting follows `score_case` exactly; amplitude counting is added on top of it.
- tau is reported but is not part of the falsification test (the task names spurious amplitudes).
