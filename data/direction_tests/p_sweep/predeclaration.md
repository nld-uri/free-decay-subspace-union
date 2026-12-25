# Predeclaration: basis-size sweep P = 9 to 16 (Track 1, review finding R2-07)

Written 7 Dec 2026, before any production run of this track. Any later change goes into `addendum_*.md`; this file is not edited after its sha256 is recorded.

## 1. Question

At the headline forcing (2.05 w1) the paper compares twelve-coordinate bases only. P = 12 was fixed where the union basis U12a had its best rest-start record agreement (declaration_P12.md). Does the split between bases that hold the response family of the nonlinear force (M9F3 type: linear modes + K^-1 g, g, K g; and the decay union U) and the six standard bases of the paper persist for P = 9 to 16, or is P = 12 a one-size coincidence?

## 2. Protocol

**System, forcing and engine.** The 40-mass chain with the quadratic-cubic spring at mass 29 (`engine.model`), forcing frequency Om from `study/protocol.json` (2.05 w1), integrated and classified by the frozen engine `engine.census_record` (settle-and-classify, including the transient check), imported unchanged from the code archive copy in the workspace. Census settings are the protocol's own and are not changed: n_set 1500, n_samp 400, n_lyap 1000 forcing periods, rtol 1e-10, atol 1e-12, mmax 64, per_tol 1e-6, lam_chaos 0.01, lam_qp 0.003. Single-threaded BLAS and numba.

**Amplitudes.** The 19 grid amplitudes with A >= 50 (grid indices j = 32 to 50, A = 51.90 to 1747.79), the strongly forced range of the headline census. In the stored full-model rest-start census the full model is periodic at 17 of them and chaotic at j = 41 and 44 (read from `FULL/rest_jj.pkl`; full-model labels are taken from the stored census and not recomputed).

**History.** Rest start only (zero initial state), one record per basis and amplitude. Records therefore equal amplitudes in the primary analysis.

**Bases (9 families x 8 sizes, 71 bases).** Built by the paper's own construction rules (`build_sweep_bases.py`, copied from `build_apriori.py`, `build_apriori2.py`, `build_apriori3.py`, `build_sod.py`, `build_ladder.py`); g = e_29, f = e_21, unit masses.

| family | paper name at P = 12 | content at size P | group |
|---|---|---|---|
| MF3_P | M9F3 | linear modes 1..P-3 + K^-1 g, g, K g | g-holding (primary) |
| U_P | U12a | leading P columns of the two-stage union Ua (sigma-hat order), P <= 15 | g-holding (primary) |
| MF2_P | M10F2 | linear modes 1..P-2 + K^-1 g, g | g-holding (secondary only) |
| MT_P | MT12 | linear modes 1..P | standard |
| MD_P | MD12 | linear modes 1..P-1 + K^-1 g | standard |
| POD_P | POD12 | leading P POD modes of the free decay | standard |
| SOD_P | SOD12 | P smoothest SOD modes of the free decay | standard |
| CB_P | CB12 | K^-1 g + pinned-chain modes 1..P-1 | standard |
| MS2_P | M10S2 | linear modes 1..P-2 + K^-1 g, K^-1 f | standard |

The six standard families are the paper's six standard constructions. The task names "MT, MD, POD, SOD" and R2-07 names MT, MD, POD, CB; I take the paper's full set of six, the option closest to the existing census. FP12 and M10U2 are not swept (no unique size rule for FP at odd P; M10U2 is not in either group of the task).

**U beyond P = 12.** Ua has rank 15 (family ranks 2 + 3 + 5 + 5). Its relative singular values beyond column 12 are 2.4e-8, 5.3e-10, 2.8e-12 (printed by `build_sweep_bases.py`), so U13 to U15 add directions below the paper's own union cutoff (1e-6). U16 cannot be built; at P = 16 the primary g-holding set is MF3_16 alone. **U at P = 9** is the truncation Ua[:, :9] (the paper's ladder used the bundle basis U9b at P = 9; the task specifies truncation; U9b's stored rest records are reported as a side row, not used in the verdict).

**Reuse of stored records.** Where the paper's census already holds rest-start records at A >= 50 for a basis of the same rule, I reuse those records with their stored matrix (same frozen engine, same protocol hash): MT, MD, POD at P = 9 to 12 (`ladder_rest`), 14 (`variant_rest`) and 15 (`full_revised_study` census); SOD at 9 to 12 (`sod_comparator/census`); U at 10 to 12 (`ladder_rest`, U10a, U11a, U12a); MF2 and MF3 at 9 to 11 (`apriori_comparator/census` KRa, KRb) and 12 (KRY12a, KRY12b); CB12 and MS2_12 (CB12, MC12). Each stored matrix spans the same subspace as the rule-built one (largest principal angle 4.2e-8 deg or less, `basis_check.csv`). Every other basis (36 of them) is computed new with the rule-built matrix.

**Engine checks (not part of the verdict).**
1. Determinism: the rule-built MF3_12 equals the stored KRY12b entry for entry (max difference 0). I rerun its 19 records; they must reproduce the stored labels and strobe states.
2. Representation sensitivity: the rule-built MT12, MD12, POD12 span the stored subspaces but differ in column order or sign. I rerun their 19 records each and report the label flip rate against the stored records. This sets the one-history noise floor.

**Scoring.** The frozen `score_numeric.record_score` through `score_new_units.rows_of` and `summ` (unchanged), against the stored five-history full-model reference. Classes: P1 to P7 separate, CH one class, QP and P >= 8 pooled. A record is **spurious aperiodic** when the full model is periodic there and the reduced label is CH, QP or UND (the paper's N_ap). Reported per basis: spurious amplitudes (of 17), CH-only spurious amplitudes, real chaos reproduced (of 2), and tau over the 19 strong records.

**Compute.** Three worker processes, load gate: no new record starts while the 1-minute load exceeds 10. Each record is checkpointed to its own file as soon as it finishes.

## 3. Primary statistic and the falsifying outcome

For each P, the split **holds** when

max over G(P) of spurious amplitudes  <  min over the six standard bases at P of spurious amplitudes,

with G(P) = {MF3_P, U_P} for P = 9 to 15 and G(16) = {MF3_16}. Strict inequality; ties count as not holding.

**Falsified:** the split holds at fewer than 4 of the 8 P values (X = 4).
**Supported:** the split holds at 6 or more of the 8 P values.
**Size-dependent (neither):** 4 or 5 of 8. The claim must then be restricted to the sizes where it holds and the text must say so.

Reasoning for X = 4. P = 12 was chosen where the union scores best, so a split at P = 12 and at one or two neighboring sizes is what a one-size selection effect plus noise would produce; at most 3 of 8 is therefore read as coincidence. The opposite threshold allows two failures because the one-history noise floor is about one amplitude per basis (one record flipped by a 2.7e-7 deg basis shift, R1-07; three of 75 records flipped on rerun of the same basis, C1-12), and a strict comparison against six standard bases can fail by a single flip; demanding 8 of 8 would let noise falsify the claim.

## 4. Secondary outcomes (reported, no verdict attached)

- The same test with G'(P) = {MF2_P, MF3_P, U_P} (the advisor's suggestion that the robust remedy is the pair K^-1 g, g).
- The same test with G''(P) = {MF3_P} alone, and with {U_P} alone.
- Margin per P: min over standard minus max over G, in amplitudes.
- Spurious amplitudes versus P for each family; tau over the 19 strong records.

## 5. Five-history step (if time allows)

If the rest-start split fails at some P, I run the five histories of the census (rest, up, down, rand1, rand2; `up` carries from j = 0, so it runs all 51 amplitudes) for the G and standard bases at up to two such P values, nearest to 12 first (ties to the smaller P). If it fails nowhere, I run the two P values with the smallest margin. These results are reported beside the rest-start verdict; they do not replace it.

## 6. What I had seen before writing this

- The stored rest-start tau over all 51 amplitudes for the ladders at P = 9 to 12 (union, MD, POD, SOD, MT), from a comment line in `score_apriori_ladder.py`, and the paper's statement that the third shape helps at P = 12 and hurts at P = 9 and 11.
- The archive numbers quoted in R2-07 (MT11 60, MT15 35, MD11 35, MD15 47, POD11 15, POD15 46 spurious records over five histories).
- While estimating run times I printed the rest-start labels at A >= 50 of the stored KRY12b (MF3_12), CB12, MT12, MT14 and MT15 records. I did not count spurious amplitudes from them.
- The headline five-history counts at P = 12 in the paper.

## 7. Engine files used (sha256, workspace copy of code_archive_v1)

Recorded in `engine_sha256.txt`, saved beside this file.
