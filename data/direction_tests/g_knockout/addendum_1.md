# Addendum 1 to predeclaration.md (SHA-256 67d66a162439cc8f4a6a20bd8eacb0fa8e24e849031661d6f5b3328835f27220)

Written 7 Dec 2026, about 12:20 EST, after the first production records had started and before any production record was scored.

Cause: a note from the lead relaying David's ruling on the scorer tolerance: keep the frozen state tolerance 0.5 everywhere; for any basis whose state distance lies within 0.45-0.55 at the scored amplitudes, also report tau at 0.45 and 0.55.

Change: none to the protocol, the scores, the classes or the falsification rules. Two scripts gain disclosure columns only:
- `score_gko_v2.py` = `score_gko.py` plus a column `state_dist`, the frozen `score_numeric.state_distance` for every record whose class and branch match the full model (the quantity the frozen rule compares with 0.5). Scores, types and reasons are identical to `score_gko.py` (checked on the 3825 stored records of 15 bases: 0 differences; score 1 if and only if state_dist <= 0.5 on all 2497 records with a distance).
- `summarize_gko_v2.py` = `summarize_gko.py` plus `n_dist_045_055`, `max_state_dist`, `tau_tol045`, `tau_tol055`.
Stored bases: no record of the 15 stored bases has a state distance in [0.45, 0.55]; the largest is 0.2216 (`stored_summary_v2.csv`).
