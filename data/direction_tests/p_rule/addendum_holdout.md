# Addendum (held-out prediction) to predeclaration.md (sha256 3f08ac52e236eab68aaafb9393a2794b559fff6c5b8248284c11636a1ca8b43a)

Written 7 Dec 2026 before ANY census record at Omega = 1.10 w7 (FULL or reduced) was computed. It fixes the selected rule, its predictions, the run sizes and three procedural rules (A1-A3) for cases the predeclaration did not anticipate. It changes no metric, threshold, P* definition or pass criterion.

## Selection (predeclaration Sect. 6; post hoc data: chain 9 families, membrane 11 families x 2 cases = 31 cells, primary P*)

| rule | cells | exact | within +-1 | within +-2 | chain +-1 | membrane +-1 | selected |
|---|---|---|---|---|---|---|---|
| H | 31 | 26 | 28 | 28 | 8 | 20 | yes |
| FH | 31 | 26 | 28 | 28 | 8 | 20 |  |
| G2 | 31 | 25 | 25 | 25 | 7 | 18 |  |
| G3 | 31 | 25 | 25 | 25 | 7 | 18 |  |
| L | 31 | 24 | 24 | 24 | 4 | 20 |  |
| F | 31 | 20 | 20 | 21 | 2 | 18 |  |
| E4 | 31 | 19 | 19 | 20 | 1 | 18 |  |
| Kgap | 31 | 8 | 8 | 8 | 2 | 6 |  |
| E3 | 31 | 4 | 6 | 6 | 0 | 6 |  |
| Kknee | 31 | 1 | 3 | 3 | 0 | 3 |  |

Selected: **H** (tie with FH broken by the predeclared order). Best constant predictor on the same cells: within +-1 = 27 (any constant P >= 16, rounded up to admissible sizes). The selected rule exceeds the best constant by 1 cell(s): on the post hoc data it is barely distinguishable from "predict a size above the tested range", because 27 of the 31 primary P* are right-censored or end points.

## Procedural rules added here (not anticipated in Sect. 7)

- A1 ("not reached"): if the rule's criterion fails at the family's largest buildable admissible size Pb (BRso in M1: build_br_bases returns fewer than P columns above P = 21), the prediction is "inadequate at every buildable size"; Pb and the largest admissible size <= Pb - 2 are run; the cell is a hit if both are inadequate.
- A2: if no buildable admissible size >= P_pred + 2 exists (MF3 at P_pred = 34: MF3 at P = 36 fails the rule's own rank check, and 35 < P_pred + 2), the upper check is the full model, adequate by definition, not run (the same treatment Sect. 7 gives P_pred >= 35).
- A3: if P_pred = 36 the basis spans the whole configuration space, i.e. it is the full model; P_pred is adequate by definition and is not run; the cell is decided by the lower size alone (hit if inadequate there).
- Admissibility note: by the predeclared rotation test, FP is member-dependent at P = 3, 8, 11 and 13-35 (one of the three rotations moves it by 38-87 deg at 13-16; track 5's three rotations did not), so FP's admissible sizes are 1, 2, 4, 5, 6, 7, 9, 10, 12, 36 and its post hoc P* used the tested sizes 10 and 12 only.

## Predictions at Omega = 1.10 w7 (rule H) and run sizes

Hit (Sect. 7): inadequate at lower, adequate at P_pred and at upper (adequate = at most 1 spurious amplitude at A >= 100 over FULL-periodic strong amplitudes, three histories). Persistence = the primary P* interval at 1.85 w1 [L, U].

| case | family | P_pred (1.85 w1) | P_pred (1.10 w7) | lower | at P_pred | upper | run sizes | persistence [L, U] |
|---|---|---|---|---|---|---|---|---|
| M1 | MT | 35 | 36 | 33 | full | full | 33 | [16, inf] |
| M1 | MF3 | 33 | 34 | 31 | 34 | full | 31 34 | [17, inf] |
| M1 | MF2 | 32 | 35 | 33 | 35 | full | 33 35 | [16, inf] |
| M1 | MS2 | 35 | 35 | 33 | 35 | full | 33 35 | [16, inf] |
| M1 | MD | 34 | 36 | 34 | full | full | 34 | [17, inf] |
| M1 | FP | 36 | 36 | 12 | full | full | 12 | [13, inf] |
| M1 | CB | 34 | 36 | 34 | full | full | 34 | [17, inf] |
| M1 | BRso |  | not reached | 19 | 21 |  | 19 21 | [17, inf] |
| M1 | BRfo | 30 | 31 | 29 | 31 | 33 | 29 31 33 | [17, inf] |
| M1 | U | 25 | 25 | 23 | 25 | 27 | 23 25 27 | [16, inf] |
| M1 | POD | 21 | 23 | 21 | 23 | 25 | 21 23 25 | [17, inf] |
| M2 | MT | 35 | 36 | 33 | full | full | 33 | [16, inf] |
| M2 | MF3 | 33 | 34 | 31 | 34 | full | 31 34 | [15, inf] |
| M2 | MF2 | 32 | 35 | 33 | 35 | full | 33 35 | [2, 10.0] |
| M2 | MS2 | 35 | 35 | 33 | 35 | full | 33 35 | [16, inf] |
| M2 | MD | 34 | 36 | 34 | full | full | 34 | [17, inf] |
| M2 | FP | 36 | 36 | 12 | full | full | 12 | [13, inf] |
| M2 | CB | 34 | 36 | 34 | full | full | 34 | [17, inf] |
| M2 | BRso | 31 | 26 | 24 | 26 | 28 | 24 26 28 | [17, inf] |
| M2 | BRfo | 32 | 32 | 30 | 32 | 34 | 30 32 34 | [14, 14.0] |
| M2 | U | 33 | 33 | 31 | 33 | 35 | 31 33 35 | [17, inf] |
| M2 | POD | 23 | 28 | 26 | 28 | 30 | 26 28 30 | [17, inf] |

Persistence predicts inadequate at a run size below L and adequate at a run size at or above a finite U; inside [L, U] (for right-censored intervals, at or above L) its prediction is undetermined and that size is not scored for it.

## Pass criterion (unchanged from Sect. 7)

PASS if hits in at least 8 of the 11 families in each informative case (a case is uninformative if FULL is periodic at fewer than 8 strong amplitudes at 1.10 w7). Expected structure, stated before running: the numeric predictions lie at P = 23 to 36 of N = 36, so the test turns mainly on whether the lower size (two below P_pred) is inadequate; adequacy at the lower size counts as a conservative miss.

## Census

Engine `run_membrane_benchmark.run_job` unchanged (workspace copy, sha256 in engine_sha256.csv), protocol membrane_protocol.json with Om = 1.10 x w_hat[6] (holdout_protocol_dump.txt), FULL for both cases first, then the units listed above (bases_holdout_<case>.npz, built by build_holdout_bases.py with the same rules as compute_metrics.py), scorer score_holdout.py (track 5 logic).
