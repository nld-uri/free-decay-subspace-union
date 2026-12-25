# Addendum 1 to predeclaration.md (Track 3), 7 Dec 2026, about 17:10

Predeclaration sha256 1b5656b3c9fafe1661e511223b71c7a28b28da1d274516f3dcb56728f45c915b (unchanged). This addendum changes compute scheduling and adds one post hoc run. It changes no classification setting, tolerance, record set or falsification criterion.

## A1. Load gate raised from 10 to 14 (instruction from the coordinating lead, 7 Dec about 17:05)

Reason: the five parallel tracks' own single-threaded workers hold the 1-minute load near 10, so the gate at 10 starved every track. The lead raised the gate to 1-minute load at most 14 for tonight, keeping this track at two workers; if the load stays above 20 for more than 5 minutes, pause.

State at the change: 216 of 334 tasks done under the gate at 10 (all 59 primary lifts, all 59 doubled-duration runs, 98 of the 216 remaining lifts). 118 lifts remain.

Mechanics: the running driver (gate 10) cannot be stopped from the sandbox. To hand over without changing results: (i) a zero-byte placeholder file is written for every remaining task, so the old driver skips them; (ii) a second driver, scripts/run_lift_duration_g14.py (identical to run_lift_duration.py except gate 14 and treating zero-byte files as not done), runs the remaining tasks with two workers and replaces each placeholder with the result. Up to two tasks already held by the old driver's workers (task order 216 and 217, lift indices 126 and 127) may later run a second time in the old driver when the load falls below 10; the engine is deterministic, so a second run rewrites the same result. Any such duplicate is listed in RESULTS.md.

## A2. Post hoc doubled-duration run (labeled post hoc)

The doubled run of the SOD12 rest record at A = 167.6068 (index 216) became P1, which the predeclaration counts as a falsified spurious label (transient chaos). Seen after that result: the second spurious SOD12 record at that amplitude (index 217, down history) is also run at twice the duration with the same protocol, to say whether the whole instance or one record is transient. This run is post hoc and is reported separately; it does not enter the predeclared 59-instance count.
